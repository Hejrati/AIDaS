"""Bind Step 1 Analyze outputs to the exact SDB used to produce them."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

from aidas import __version__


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


def verified_crop(folder, *, allow_parent=False) -> CropRecord | None:
    """Return only a complete, matching record. Never infer ownership from a pair."""
    directory = Path(folder)
    try:
        with (directory / METADATA_NAME).open("rb") as stream:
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
        if (file_sha256(source_dir / name) == record.source_sha256
                and file_sha256(directory / "light.hdr") == record.header_sha256
                and file_sha256(directory / "light.img") == record.image_sha256):
            return record
    except (OSError, ValueError, TypeError, RecursionError):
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
