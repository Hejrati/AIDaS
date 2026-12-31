"""Bind Step 1 Analyze outputs to the exact SDB used to produce them."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath

from aidas import __version__
from aidas.utils.cloud_storage import is_cloud_path


METADATA_NAME = ".aidas-crop.json"
MISMATCH_MESSAGE = (
    "The saved crop could not be verified against the current SDB. "
    "Use Crop & Scale in Step 1 before continuing."
)


def file_sha256(path) -> str:
    """Read in bounded chunks, including for large multi-scan archives."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CropRecord:
    source: str
    source_sha256: str
    image_sha256: str
    header_sha256: str
    version: str = __version__
    source_in_parent: bool = False

    def matches(self, source) -> bool:
        return os.path.normcase(self.source) == os.path.normcase(os.path.basename(source))

    def crop_key(self, folder) -> tuple[str, str, str, str]:
        """Identify the same source and pixels in a shared or per-SDB folder."""
        directory = Path(folder).absolute()
        if self.source_in_parent:
            directory = directory.parent
        return (os.path.normcase(str(directory / self.source)), self.source_sha256,
                self.image_sha256, self.header_sha256)


@dataclass(frozen=True, kw_only=True)
class LegacyCropRecord(CropRecord):
    """An in-memory verification only. Never published as a saved crop record."""

    version: str = "legacy"
    scan_index: int
    header: bytes = field(repr=False)


def stage_crop_record(folder, source, expected_digest, *, source_in_parent=False) -> CropRecord:
    """Write a record in the staging directory before publishing any outputs."""
    directory = Path(folder)
    digest = file_sha256(source)
    if digest != expected_digest:
        raise ValueError("The SDB changed after it was opened. Reopen it and crop again.")
    record = CropRecord(
        Path(source).name, digest, file_sha256(directory / "light.img"),
        file_sha256(directory / "light.hdr"), source_in_parent=source_in_parent,
    )
    path = directory / METADATA_NAME
    path.write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")
    if os.name == "nt":
        # A leading dot alone does not hide a file in Windows Explorer.
        import ctypes
        import stat
        attrs = path.stat().st_file_attributes | stat.FILE_ATTRIBUTE_HIDDEN
        ctypes.windll.kernel32.SetFileAttributesW(str(path), attrs)
    return record


def _individual_folder(directory):
    return re.fullmatch(r".+\.sdb\.crop(?:-\d+)?", directory.name, re.IGNORECASE) is not None


def _verify_legacy_crop(directory: Path, *, allow_parent: bool) -> LegacyCropRecord | None:
    image = directory / "light.img"
    header = directory / "light.hdr"
    if not (image.is_file() and header.is_file()):
        return None
    from aidas.utils.legacy_crop import matching_scans, read_legacy_light

    in_parent = allow_parent and _individual_folder(directory)
    if in_parent:
        name = re.sub(r"\.crop(?:-\d+)?$", "", directory.name, flags=re.IGNORECASE)
        sources = [directory.parent / name]
    else:
        sources = [p for p in directory.iterdir() if p.suffix.lower() == ".sdb" and p.is_file()]
    # A folder scan can reach this check before opening an individual SDB.
    # Never download an offline source or guess which of several sources owns the crop.
    if not sources or any(is_cloud_path(p) for p in (image, header, *sources)):
        return None

    header_bytes, image_bytes, rectangles = read_legacy_light(directory)
    match = None
    for source in sources:
        before = source.stat()
        try:
            indices = list(matching_scans(source, rectangles))
        except ValueError:
            # A malformed SDB cannot be the verified source of this crop.
            continue
        if not indices:
            continue
        if len(indices) != 1 or match is not None:
            # Do not guess which source or scan owns a shared Light pair.
            return None
        match = source, before, indices[0]
    if match is None:
        return None
    source, before, index = match
    record = LegacyCropRecord(
        source.name, file_sha256(source), hashlib.sha256(image_bytes).hexdigest(),
        hashlib.sha256(header_bytes).hexdigest(), source_in_parent=in_parent,
        scan_index=index, header=header_bytes,
    )
    after = source.stat()
    if ((before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns)
            or file_sha256(image) != record.image_sha256 or file_sha256(header) != record.header_sha256
            or os.path.lexists(directory / METADATA_NAME)):
        return None
    return record


def verified_crop(folder, *, allow_parent=False) -> CropRecord | None:
    """Verify stored fingerprints first. Only a missing record permits pixel matching."""
    directory = Path(folder)
    metadata = directory / METADATA_NAME
    try:
        try:
            metadata.lstat()
        except FileNotFoundError:
            return _verify_legacy_crop(directory, allow_parent=allow_parent)
        if not metadata.is_file() or is_cloud_path(metadata):
            return None
        with metadata.open("rb") as stream:
            payload = stream.read(8193)
        if len(payload) > 8192:
            return None
        fields = json.loads(payload)
        if not isinstance(fields, dict) or not isinstance(fields.get("version"), str):
            return None
        record = CropRecord(**fields)
        name = record.source
        # The record is external data. Only allow an SDB leaf name, even when
        # reading a Windows dataset on another platform.
        if (not isinstance(name, str) or PureWindowsPath(name).name != name
                or ":" in name or Path(name).suffix.lower() != ".sdb"
                or not isinstance(record.source_in_parent, bool)):
            return None
        source_dir = directory
        if record.source_in_parent:
            if not (allow_parent and _individual_folder(directory)
                    and directory.name.lower().startswith(name.lower() + ".crop")):
                return None
            source_dir = directory.parent
        source = source_dir / name
        header = directory / "light.hdr"
        image = directory / "light.img"
        if not (source.is_file() and header.is_file() and image.is_file()):
            return None
        if any(is_cloud_path(p) for p in (source, header, image)):
            return None
        if (file_sha256(source) == record.source_sha256
                and file_sha256(header) == record.header_sha256
                and file_sha256(image) == record.image_sha256):
            return record
    except (OSError, ValueError, TypeError, RecursionError, OverflowError, MemoryError):
        pass
    return None


def require_current_light(path, *, expected_key=None) -> CropRecord | None:
    """Also protect Step 2's direct folder picker and delayed batch reads.

    Standalone Analyze inputs with no SDB or AIDaS metadata are still supported.
    """
    path = Path(path)
    if path.name.lower() not in {"light.img", "light.hdr"}:
        return
    folder = path.parent
    if (expected_key is None and not _individual_folder(folder) and not os.path.lexists(folder / METADATA_NAME)
            and not any(p.suffix.lower() == ".sdb" and p.is_file() for p in folder.iterdir())):
        return
    record = verified_crop(folder, allow_parent=True)
    if record is None or (expected_key is not None and record.crop_key(folder) != expected_key):
        raise ValueError(MISMATCH_MESSAGE)
    return record
