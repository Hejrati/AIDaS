"""Detect clear lateral displacement in native OCT pixels."""

import numpy as np


def detect_lateral_shift(words: np.ndarray) -> str | None:
    """Return the direction of a lateral shift when the stored borders support it.

    Work on the native unsigned OCT words. Retinal curvature and depth are
    unrelated to the positions of full-height digital fill columns.
    """
    if words.ndim != 2 or min(words.shape) < 48:
        return None
    _, width = words.shape
    fill = np.all(words == 0, axis=0) | np.all(words == 65535, axis=0)
    data = np.flatnonzero(~fill)
    if not data.size:
        return None

    left = int(data[0])
    right = width - 1 - int(data[-1])
    # Allow ordinary border fill. The reference archive has edge imbalances
    # as large as 6.8% of the frame width.
    if abs(left - right) >= 0.10 * width:
        return "right" if left > right else "left"

    # A stream of pixels wrapped within a row may carry the old outer border
    # into a single interior band while leaving neighboring pixels at the edges.
    if left or right:
        return None
    band = np.flatnonzero(fill)
    edge_margin = max(4, 0.015 * width)
    if (not band.size or band[-1] - band[0] + 1 != band.size
            or band[0] < edge_margin or width - 1 - band[-1] < edge_margin
            or not _outer_columns_connect(words)):
        return None

    midpoint = (width - 1) / 2
    if band[0] <= midpoint <= band[-1]:
        return "horizontal"
    return "right" if band[-1] < midpoint else "left"


def _outer_columns_connect(words: np.ndarray) -> bool:
    """Compare continuity across the wrap with ordinary adjacent columns."""
    pixels = words.astype(np.int32)
    valid = (pixels != 0) & (pixels != 65535)
    adjacent = valid[:, 1:] & valid[:, :-1]
    if not adjacent.any():
        return False
    typical_difference = np.median(np.abs(np.diff(pixels, axis=1))[adjacent])

    # Depending on how the wrap was stored, the ends may meet on the same row
    # or across one row boundary.
    left, right = pixels[:, 0], pixels[:, -1]
    left_valid, right_valid = valid[:, 0], valid[:, -1]
    pairs = (
        (left, right, left_valid & right_valid),
        (left[1:], right[:-1], left_valid[1:] & right_valid[:-1]),
        (left[:-1], right[1:], left_valid[:-1] & right_valid[1:]),
    )
    minimum_rows = pixels.shape[0] / 4
    return any(
        joined.sum() >= minimum_rows
        and np.median(np.abs((start - end)[joined])) <= 1.5 * max(1, typical_difference)
        for start, end, joined in pairs
    )
