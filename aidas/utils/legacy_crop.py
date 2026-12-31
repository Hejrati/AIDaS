"""Exact pixel checks for Light pairs saved before Step 1 wrote crop records."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import struct

import numpy as np

from aidas.core.config import Config
from aidas.utils.oct_alignment import detect_lateral_shift
from aidas.utils.sdb_reader import detect_sdb_image, iter_sdb_images, read_sdb_view


def _light_layout(header):
    """Accept only the 16-bit Analyze layouts that Step 1 can read losslessly."""
    if len(header) != 348:
        raise ValueError("Incomplete Analyze header")
    order = "<" if struct.unpack_from("<i", header)[0] == 348 else ">"
    dims, width, height, slices, times = struct.unpack_from(order + "5h", header, 40)
    if (struct.unpack_from(order + "i", header)[0] != 348 or dims not in (2, 3, 4)
            or width <= 0 or height <= 0 or slices not in (1, 2) or times not in (0, 1)
            or struct.unpack_from(order + "2h", header, 70) != (4, 16)
            or struct.unpack_from(order + "f", header, 108)[0] != 0):
        raise ValueError("Unsupported legacy Light layout")
    return order, width, height, slices


def read_legacy_light(directory: Path):
    """Return the original bytes for hashing and the exact possible source rectangles."""
    header_path = directory / "light.hdr"
    image_path = directory / "light.img"
    if header_path.stat().st_size != 348:
        raise ValueError("Invalid Analyze header size")
    header = header_path.read_bytes()
    order, width, height, slices = _light_layout(header)
    expected = width * height * slices * 2
    if image_path.stat().st_size != expected:
        raise ValueError("Invalid Light image length")
    payload = image_path.read_bytes()
    stack = np.frombuffer(payload, dtype=order + "u2").reshape(slices, height, width)
    if slices == 2 and not np.array_equal(stack[0], stack[1]):
        raise ValueError("The Light slices differ")

    # Analyze stores rows bottom-up. Compare unsigned words in SDB byte order
    # to preserve all 16 bits, including values that display as negative.
    crop = np.ascontiguousarray(stack[0, ::-1], dtype="<u2")
    rectangles = [crop]
    if width % 3 == 0:
        # Crop & Scale repeated each column three times without interpolation.
        # Taking every third column alone would hide changes in the other two.
        original = crop[:, ::3]
        if np.array_equal(original, crop[:, 1::3]) and np.array_equal(original, crop[:, 2::3]):
            rectangles.insert(0, original)
    return header, payload, rectangles


def write_legacy_copy(directory: Path, header: bytes, crop: np.ndarray):
    """Preserve the old header and slice count when staging a shared-folder crop."""
    order, width, height, slices = _light_layout(header)
    if crop.shape != (height, width):
        raise ValueError("The saved Light dimensions changed")
    (directory / "light.hdr").write_bytes(header)
    plane = np.ascontiguousarray(crop[::-1], dtype=order + "i2")
    with (directory / "light.img").open("wb") as stream:
        for _ in range(slices):
            stream.write(plane)


def _contains_rectangle(pixels, crop):
    """Find a row-aligned exact match, without building all sliding windows."""
    height, width = crop.shape
    rows, columns = pixels.shape
    if height > rows or width > columns:
        return False
    # A textured row is much more selective than a common black border.
    anchor = int(np.argmax(np.count_nonzero(crop[:, 1:] != crop[:, :-1], axis=1)))
    needle = crop[anchor].tobytes()
    data = pixels.tobytes()
    stride = columns * 2
    offset = anchor * stride
    end = (rows - height + anchor + 1) * stride
    while (position := data.find(needle, offset, end)) != -1:
        offset = position + 1
        if position % 2:
            continue
        row, x = divmod(position // 2, columns)
        y = row - anchor
        if x + width <= columns and np.array_equal(pixels[y:y + height, x:x + width], crop):
            return True
    return False


def _raw_pixels(path):
    """Respect the saved manual import layout, excluding synthetic zero padding."""
    width = int(Config.peek("sdb_raw_width"))
    height = int(Config.peek("sdb_raw_height"))
    offset = int(Config.peek("sdb_raw_offset"))
    if width <= 0 or height <= 0 or offset < 0:
        raise ValueError("Invalid raw SDB dimensions")
    height = min(height, (path.stat().st_size - offset) // (width * 2))
    if height <= 0:
        return None
    dtype = "<u2" if Config.peek("sdb_little_endian") else ">u2"
    words = np.fromfile(path, dtype=dtype, count=height * width, offset=offset)
    return words.reshape(height, width).astype("<u2", copy=False)


def matching_scans(path: Path, rectangles):
    """Yield matching scan indices. Never join rows from different OCT scans."""
    info = detect_sdb_image(path, read_companion=False)
    if info is None:
        pixels = _raw_pixels(path)
        if pixels is not None and any(_contains_rectangle(pixels, crop) for crop in rectangles):
            yield 0
        return

    with closing(iter_sdb_images(path, info)) as scans:
        for index, pixels in enumerate(scans):
            if any(_contains_rectangle(pixels, crop) for crop in rectangles):
                if not detect_lateral_shift(pixels):
                    yield index
            elif info.frame_count == 1 and any(
                crop.shape[0] > info.height and crop.shape[1] == info.width for crop in rectangles
            ):
                # Whole Image saved the aligned Step 1 view, including the IR.
                # Only compare the complete view, never an isolated header or IR strip.
                view = read_sdb_view(path, info)
                if any(np.array_equal(view.pixels, crop) for crop in rectangles) and not detect_lateral_shift(pixels):
                    yield index
