"""Extract one native OCT scan and its four companion images from a CMDb E2E.

The single-directory SDB layout and additive checks were measured against
Examples/E2Es and sdbs. Only the destination database IDs and the two unused
bytes per directory slot can come from a reference. All five image records
(including their 20-byte image headers) are always read from the E2E.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import struct
from typing import BinaryIO

import numpy as np

from aidas.utils.sdb_reader import (
    _CHUNK, _DIRECTORY, _ENTRY, _IMAGE, _IMAGE_TYPE, _INFRARED_ENCODING,
    _Record, _oct_images, _read_at, _records,
)

_AUX_TYPES = (0x40002710, 0x40002711, 0x40002712)
_KINDS = (_IMAGE_TYPE, _IMAGE_TYPE, *_AUX_TYPES)
_SLOTS = 512
_DIRECTORY_START = 36 + _DIRECTORY.size
_TABLE_START = _DIRECTORY_START + _DIRECTORY.size
_DATA_START = _TABLE_START + _SLOTS * _ENTRY.size
_UINT32 = 0xFFFFFFFF


@dataclass(frozen=True)
class E2EScan:
    width: int
    height: int
    oct_record: _Record
    companions: tuple[_Record | None, ...]  # Infrared followed by three auxiliary records.

    @property
    def slice_id(self) -> int:
        return self.oct_record.identity[3]

    @property
    def exportable(self) -> bool:
        return len(self.companions) == 4 and all(self.companions)

    def export_records(self) -> tuple[_Record, ...]:
        if not self.exportable:
            raise ValueError("This scan lacks a unique infrared image or one of the three auxiliary images.")
        return (self.oct_record, *(record for record in self.companions if record is not None))


@dataclass(frozen=True)
class E2ESeries:
    ids: tuple[int, ...]
    scans: tuple[E2EScan, ...]


@dataclass(frozen=True)
class E2EArchive:
    path: Path
    stamp: tuple[int, int, int]
    series: tuple[E2ESeries, ...]

    def check_source(self, scan: E2EScan | None = None) -> None:
        if scan is not None and not any(scan is item for group in self.series for item in group.scans):
            raise ValueError("Select a scan from the current E2E.")
        if _stamp(self.path) != self.stamp:
            raise ValueError("The E2E changed. Reopen it before continuing.")


def _stamp(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def open_e2e(path: str | Path) -> E2EArchive:
    """Index active image headers without loading entire volumes into RAM."""
    path = Path(path).absolute()
    stamp = _stamp(path)
    with path.open("rb") as stream:
        records = _records(stream, stamp[0])
        if records is None:
            raise ValueError("This file has no supported Heidelberg CMDb header.")
        images = _oct_images(stream, stamp[0], records)
    if not images:
        raise ValueError("No supported OCT scans were found in this E2E.")

    by_start = {record.start: record for record in records}
    related = defaultdict(list)
    for record in records:
        if record.kind in _KINDS and record.identity[-1] == 0:
            related[record.identity, record.kind].append(record)

    groups = defaultdict(list)
    for image in images:
        oct_record = by_start[image.offset - _CHUNK.size - _IMAGE.size]
        ids = image.identity[:3]
        # Prefer an infrared image for this slice, otherwise use the shared
        # volume image. Auxiliary strips must belong to the same infrared group.
        key = (*ids, image.identity[3], 0)
        if (key, _IMAGE_TYPE) not in related:
            key = (*ids, -1, 0)
        companions = []
        for kind in (_IMAGE_TYPE, *_AUX_TYPES):
            choices = related.get((key, kind), ())
            companions.append(choices[0] if len(choices) == 1 else None)
        groups[ids].append(E2EScan(image.width, image.height, oct_record, tuple(companions)))
    archive = E2EArchive(path, stamp, tuple(E2ESeries(k, tuple(v)) for k, v in groups.items()))
    archive.check_source()
    return archive


def _image_sum(payload: bytes) -> int:
    return (0x12435687 + int(np.frombuffer(payload, dtype=np.uint8).sum())) & _UINT32


def _read_image(stream: BinaryIO, size: int, record: _Record) -> bytes:
    """Validate native byte counts and the stored image check, when present."""
    header = _CHUNK.unpack(_read_at(stream, size, record.start, _CHUNK.size))
    if record.size < _IMAGE.size:
        raise ValueError("Truncated E2E image header.")
    if record.identity[-1] == 0:
        length, encoding, count, height, width = _IMAGE.unpack(
            _read_at(stream, size, record.payload, _IMAGE.size)
        )
        if (encoding != _INFRARED_ENCODING or not width or not height
                or count != width * height or length != record.size or length != count + _IMAGE.size):
            raise ValueError("Invalid or unsupported infrared or auxiliary image in the E2E.")
    payload = _read_at(stream, size, record.payload, record.size)
    if header[1] and header[1] != _image_sum(payload):
        raise ValueError("An E2E image failed its stored checksum. Recheck the source file.")
    return payload


def read_e2e_preview(
    archive: E2EArchive, scan: E2EScan, *, include_infrared: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read the native OCT words, optionally skipping an already loaded infrared image."""
    archive.check_source(scan)
    size = archive.stamp[0]
    infrared = None
    with archive.path.open("rb") as stream:
        oct_bytes = _read_image(stream, size, scan.oct_record)
        oct_image = np.frombuffer(oct_bytes, "<u2", offset=_IMAGE.size).reshape(scan.height, scan.width)
        if include_infrared and scan.companions[0]:
            ir_bytes = _read_image(stream, size, scan.companions[0])
            height, width = _IMAGE.unpack_from(ir_bytes)[3:]
            infrared = np.frombuffer(ir_bytes, np.uint8, offset=_IMAGE.size).reshape(height, width)
    archive.check_source()
    return oct_image, infrared


def _payloads(archive: E2EArchive, scan: E2EScan) -> tuple[bytes, ...]:
    archive.check_source(scan)
    with archive.path.open("rb") as stream:
        result = tuple(_read_image(stream, archive.stamp[0], record)
                       for record in scan.export_records())
    archive.check_source()
    return result


def _build_sdb(payloads: tuple[bytes, ...], ids: tuple[int, ...], padding: tuple[int, ...]) -> bytes:
    """Serialize the five native records in the single-scan SDB layout."""
    data = bytearray(_DATA_START)
    struct.pack_into("<12sI3IiHH", data, 0, b"CMDb", 100, *ids, -1, 0xFFFF, 0)
    for offset, name, seed in ((36, b"MDbMDir", 0x56789ABC), (_DIRECTORY_START, b"MDbDir", 0x3456789A)):
        struct.pack_into("<12sI3Iii4I", data, offset, name, 100, *ids, -1, -1,
                         _SLOTS, _DIRECTORY_START, 0, seed + _SLOTS + _DIRECTORY_START)

    for i in range(_SLOTS):
        pos = _TABLE_START + i * _ENTRY.size
        # An inactive slot has five signed fields set to -1. CMDb keeps
        # its original empty-slot check in each corresponding data header.
        empty_check = 0x87654321 + pos - 5
        if i >= len(payloads):
            _ENTRY.pack_into(data, pos, pos, 0, 0, 0, _UINT32, _UINT32, _UINT32,
                             -1, 0xFFFF, padding[i], 0, empty_check)
            continue
        payload = payloads[i]
        subtype = int(i == 0)
        kind = _KINDS[i]
        # A selected slice becomes slice zero in a single-scan export.
        fields = (pos, len(data), len(payload), 0, *ids, 0, subtype)
        check = (0x87654321 + sum(fields) + kind) & _UINT32
        _ENTRY.pack_into(data, pos, *fields, padding[i], kind, check)
        data.extend(_CHUNK.pack(b"MDbData", _image_sum(payload), *fields, 65, kind, empty_check))
        data.extend(payload)
    return bytes(data)


@dataclass(frozen=True)
class _Reference:
    data: bytes
    ids: tuple[int, ...]
    padding: tuple[int, ...]
    oct_record: _Record


def _read_reference(path: Path, archive: E2EArchive) -> _Reference:
    """Accept only a single-scan reference with the example directory layout."""
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        records = _records(stream, size)
        if (not records or tuple(r.kind for r in records) != _KINDS
                or records[0].start != _DATA_START
                or len(_oct_images(stream, size, records)) != 1
                or size != _DATA_START + sum(_CHUNK.size + r.size for r in records)):
            raise ValueError("Choose a single-scan SDB with one infrared and three auxiliary images.")
        sizes = tuple(record.size for record in records)
        if not any(scan.exportable and tuple(r.size for r in scan.export_records()) == sizes
                   for series in archive.series for scan in series.scans):
            raise ValueError("The reference image sizes do not match a complete scan in this E2E.")
        data = _read_at(stream, size, 0, size)
    ids = struct.unpack_from("<3I", data, 16)
    padding = tuple(_ENTRY.unpack_from(data, _TABLE_START + i * _ENTRY.size)[9] for i in range(_SLOTS))
    return _Reference(data, ids, padding, records[0])


def match_reference(archive: E2EArchive, reference: str | Path) -> tuple[int, int]:
    """Find a unique (series, scan) pair by verifying the entire rebuilt SDB."""
    archive.check_source()
    ref = _read_reference(Path(reference), archive)
    target = ref.data[ref.oct_record.payload:ref.oct_record.payload + ref.oct_record.size]
    target_sum = _image_sum(target)
    matches = []
    with archive.path.open("rb") as stream:
        for group, series in enumerate(archive.series):
            for index, scan in enumerate(series.scans):
                record = scan.oct_record
                if record.size != len(target) or not scan.exportable:
                    continue
                # Use the cheap header check only to narrow the candidates.
                stored = _CHUNK.unpack(_read_at(stream, archive.stamp[0], record.start, _CHUNK.size))[1]
                if stored and stored != target_sum:
                    continue
                if _read_image(stream, archive.stamp[0], record) != target:
                    continue
                if _build_sdb(_payloads(archive, scan), ref.ids, ref.padding) == ref.data:
                    matches.append((group, index))
    archive.check_source()
    if not matches:
        raise ValueError("No scan in this E2E reproduces the complete reference SDB.")
    if len(matches) != 1:
        raise ValueError("Several scans match this SDB. Clear the reference and select a scan manually.")
    return matches[0]


def export_sdb(
    archive: E2EArchive, scan: E2EScan, destination: str | Path, *, reference: str | Path | None = None,
) -> Path:
    """Create a new SDB and verify every byte. Never overwrite an existing file."""
    destination = Path(destination).absolute()
    if destination.suffix.lower() != ".sdb":
        raise ValueError("Choose a filename ending in .sdb.")
    payloads = _payloads(archive, scan)
    if reference is not None:
        ref = _read_reference(Path(reference), archive)
        data = _build_sdb(payloads, ref.ids, ref.padding)
        if data != ref.data:
            raise ValueError("The selected scan does not reproduce the reference byte for byte.")
    else:
        data = _build_sdb(payloads, scan.oct_record.identity[:3], (0,) * _SLOTS)

    # Reparse independently through Step 1's reader, including all offsets.
    stream = BytesIO(data)
    records = _records(stream, len(data))
    if (not records or tuple(r.kind for r in records) != _KINDS
            or len(_oct_images(stream, len(data), records)) != 1
            or tuple(data[r.payload:r.payload + r.size] for r in records) != payloads):
        raise ValueError("The generated SDB failed image verification.")
    archive.check_source()
    try:
        output = destination.open("x+b")
    except FileExistsError:
        raise FileExistsError("This file already exists. Choose a new SDB name or folder.") from None
    try:
        with output:
            output.write(data)
            output.seek(0)
            if output.read() != data:
                raise OSError("The saved SDB failed byte verification.")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return destination
