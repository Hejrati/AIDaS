"""Integer boundary tracing and nearest-neighbor sampling for Step 2 exports."""

from collections.abc import Iterable, Sequence

import numpy as np


STANDARD_OUTPUT_SLICES = 2
STANDARD_OUTPUT_HEIGHT = 177  # Fallback only. Actual exports keep the input height.
STANDARD_OUTPUT_WIDTH = 2133

Point = Sequence[float]
Pixel = tuple[int, int]


def _bresenham_line(start: Point, end: Point) -> list[Pixel]:
    """Rasterize a segment, truncating coordinates and including both endpoints."""
    x0, y0 = int(start[0]), int(start[1])
    x1, y1 = int(end[0]), int(end[1])
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    points = []
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return points
        twice_err = 2 * err
        if twice_err > -dy:
            err -= dy
            x0 += sx
        if twice_err < dx:
            err += dx
            y0 += sy


def polyline_pixels(points: Iterable[Point]) -> list[Pixel]:
    """Rasterize consecutive segments without duplicating shared endpoints."""
    vertices = (tuple(map(int, point)) for point in points)
    previous = next(vertices, None)
    if previous is None:
        return []

    pixels = [previous]
    for point in vertices:
        pixels.extend(_bresenham_line(previous, point)[1:])
        previous = point
    return pixels


def polyline_pixel_count(points: Iterable[Point]) -> int:
    """Count Bresenham samples without allocating the rasterized polyline."""
    vertices = (tuple(map(int, point)) for point in points)
    previous = next(vertices, None)
    if previous is None:
        return 0
    count = 1
    for point in vertices:
        # Each segment shares one endpoint, even for zero-length segments.
        count += max(abs(point[0] - previous[0]), abs(point[1] - previous[1]))
        previous = point
    return count


def _source_indices(current: int, target: int) -> np.ndarray:
    """Match ImageJ pixel replication using the left edge of each output pixel."""
    if current == target:
        return np.arange(current, dtype=np.int64)
    indices = np.floor(np.arange(target) * current / target).astype(np.int64)
    return np.clip(indices, 0, current - 1)


def resize_volume_to_shape(volume_3d: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    """Sample each slice independently, dropping surplus slices or padding with zeros."""
    if volume_3d.ndim != 3:
        raise ValueError(f"Expected 3-D volume, got shape {volume_3d.shape}")

    slices, height, width = map(int, target_shape)
    if volume_3d.shape == (slices, height, width):
        return volume_3d.copy()

    current_slices, current_height, current_width = volume_3d.shape
    indices = np.ix_(_source_indices(current_height, height), _source_indices(current_width, width))
    resized = [
        np.ascontiguousarray(volume_3d[index][indices])
        for index in range(min(current_slices, slices))
    ]
    while len(resized) < slices:
        resized.append(np.zeros((height, width), dtype=volume_3d.dtype))
    return np.stack(resized, axis=0)


def resize_to_standard_format(volume_3d: np.ndarray) -> np.ndarray:
    """Preserve the annotation height and use the standard output slice count and width."""
    if volume_3d.ndim != 3:
        raise ValueError(f"Expected 3-D volume, got shape {volume_3d.shape}")
    return resize_volume_to_shape(
        volume_3d, (STANDARD_OUTPUT_SLICES, volume_3d.shape[1], STANDARD_OUTPUT_WIDTH)
    )
