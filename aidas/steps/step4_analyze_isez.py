"""Step 4 - MCP/AR.

This module is intentionally a close translation of the lab's original Step 4
workflow:

1. ``Rotated_Rescaled_Human_ISez6_8bit_JS.m`` computes the ROI intensity
   profile, adjusts the clicked IS band bounds, rotates the selected IS band
   baseline, rescales the surrounding profile, and saves an ISez plot.
2. ``Step 4 analyze ISez.txt`` is the ImageJ macro that opens those ISez plot
   frames, runs ``doWand(512, 179)``, measures with
   ``Set Measurements... fit shape invert redirect=None decimal=3``, and then
   saves ``ROI_to_move_stck.tif``, ``MAX_Stack.tif``, and the results table.

ImageJ reference source used for the measurement port:
- Wand selection:
  https://github.com/imagej/ImageJ/blob/master/ij/gui/Wand.java
- Ellipse fit:
  https://github.com/imagej/ImageJ/blob/master/ij/process/EllipseFitter.java
- Result columns and shape descriptors:
  https://github.com/imagej/ImageJ/blob/master/ij/plugin/filter/Analyzer.java
- Statistics-to-ellipse handoff:
  https://github.com/imagej/ImageJ/blob/master/ij/process/ImageStatistics.java

Important limitation: the macro pauses after each ``doWand`` call with
``waitForUser("Pause","Do Wand")``. If the user manually edits the wand ROI in
ImageJ during that pause, the saved rr_MCPAR.xlsx can contain values that cannot
be reproduced from the plot image alone because that manual ROI state is not
stored in ``ROI_to_move_stck.tif``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import queue
import threading
import math
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk
from io import BytesIO

import customtkinter as ctk
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from aidas.core.config import (
    STEP4_AUTO_DETECTION_DEFAULTS,
    validate_step4_auto_detection_preferences,
)
from aidas.core.display import centered_position, work_area_bounds
from aidas.services.step4_results import (
    STEP4_RESULTS_FILENAME,
    STEP4_RESULTS_HEADERS,
    STEP4_STACK_FILENAMES,
    encode_step4_measurements,
    has_step4_measurements,
    write_step4_measurement_workbook,
)
from aidas.ui.batch_selection import BatchSelectionMixin, make_table_checkbox_images
from aidas.ui.components import AppButton, AppRunButton
from aidas.ui.images import close_icon
from aidas.ui.tabs import ClosableTabView
from aidas.ui.theme import COLOR_PAIRS, COLORS
from aidas.ui.title_bar import install_dialog_title_bar
from aidas.ui.windowing import apply_windows_titlebar_colors, logical_window_size, synchronize_window_chrome
from aidas.utils.batch_summary import format_batch_summary
from aidas.utils.io_utils import read_analyze, read_tiff
from aidas.utils.filesystem import (
    DirectoryScanLimitExceeded,
    find_candidate_directories,
    skipped_directories_warning,
)
from aidas.utils.worker_polling import WorkerCompletionGuard
from aidas.utils.ui_layout import LAYOUT
from aidas.utils.ui_utils import (
    HoverToolTip,
    notify_workflow_cancelled,
    notify_workflow_invalidated,
    SidebarStepFrame,
    action_button,
    apply_app_icon_to,
    load_ctk_image,
)

MATLAB_ROI_LOW = 300
MATLAB_ROI_HIGH = 450
MATLAB_ROI_TOP_LINE = 450
MATLAB_A_LIMIT = 1.0
PROFILE_LOCAL_MINIMUM_RADIUS = 6
AUTO_START_RANGE = (
    STEP4_AUTO_DETECTION_DEFAULTS["step4_auto_start_min"],
    STEP4_AUTO_DETECTION_DEFAULTS["step4_auto_start_max"],
)
AUTO_END_RANGE = (
    STEP4_AUTO_DETECTION_DEFAULTS["step4_auto_end_min"],
    STEP4_AUTO_DETECTION_DEFAULTS["step4_auto_end_max"],
)
AUTO_SMOOTH_WINDOW = STEP4_AUTO_DETECTION_DEFAULTS["step4_auto_savgol_window"]
AUTO_POLYNOMIAL_ORDER = 2
AUTO_CONFIDENCE_THRESHOLD = (
    STEP4_AUTO_DETECTION_DEFAULTS["step4_auto_confidence_percent"] / 100.0
)
AUTO_MIN_QUADRATIC_R2 = STEP4_AUTO_DETECTION_DEFAULTS["step4_auto_min_quadratic_r2"]
AUTO_CONSISTENCY_MIN_TOLERANCE = STEP4_AUTO_DETECTION_DEFAULTS[
    "step4_auto_consistency_tolerance"
]
AUTO_MIN_BOUNDARY_SPAN = 8
AUTO_END_RETRY_SAMPLES = 6
AUTO_END_RETRY_MIN_CONFIDENCE = 0.90
AUTO_MANUAL_ONLY_ROI_INDEX = 20


def _plot_palette() -> dict[str, str]:
    """Return theme-resolved colors for embedded Matplotlib figures."""

    return {
        "figure": COLORS.surface,
        "axes": COLORS.surface_subtle,
        "text": COLORS.text,
        "muted": COLORS.muted_text,
        "border": COLORS.border_strong,
        "grid": COLORS.border,
        "line": COLORS.text,
        "primary": COLORS.primary,
        "primary_soft": COLORS.primary_soft,
        "success": COLORS.success,
        "success_soft": COLORS.success_soft,
        "warning": COLORS.warning,
        "warning_soft": COLORS.warning_soft,
        "danger": COLORS.danger,
    }


def _theme_matplotlib_figure(figure, *axes) -> dict[str, str]:
    """Apply the active AIDaS palette to a figure and its axes."""

    palette = _plot_palette()
    figure.set_facecolor(palette["figure"])
    for ax in axes:
        if ax is None:
            continue
        ax.set_facecolor(palette["axes"])
        ax.tick_params(colors=palette["text"])
        ax.xaxis.label.set_color(palette["text"])
        ax.yaxis.label.set_color(palette["text"])
        ax.title.set_color(palette["text"])
        for spine in ax.spines.values():
            spine.set_color(palette["border"])
    return palette

# These are the Step 4 macro/MATLAB plot properties. The GT
# ``ROI_to_move_stck.tif`` frames are 969 x 513 px, the macro applies
# ``doWand(512, 179)``, then measures with
# ``fit shape invert redirect=None decimal=3``.
IMAGEJ_ISEZ_CANVAS_SIZE = (969, 513)
IMAGEJ_WAND_POINT = (512, 179)
IMAGEJ_RESULTS_DECIMALS = 3
MATLAB_ISEZ_X_HALF_WIDTH = 40.0
MATLAB_ISEZ_Y_LIMITS = (-20.0, 120.0)
MATLAB_ISEZ_X_TICK_STEP = 10.0
MATLAB_ISEZ_Y_TICK_STEP = 20.0
MATLAB_AXIS_LINE_WIDTH = 1
MATLAB_DATA_LINE_WIDTH = 2
MATLAB_AXIS_TICK_FONT_SIZE = 14
IMAGEJ_PLOT_BOX = (126.0, 38.0, 876.0, 456.0)
IMAGEJ_PLOT_BOX_ASPECT = (IMAGEJ_PLOT_BOX[3] - IMAGEJ_PLOT_BOX[1]) / (IMAGEJ_PLOT_BOX[2] - IMAGEJ_PLOT_BOX[0])

# Column order and text match the ImageJ Results table produced by the macro's
# "fit shape" measurement options and 3-decimal precision.
RESULTS_HEADERS = list(STEP4_RESULTS_HEADERS)
ROI_MEASUREMENT_LABELS = {"Round": "rrMCP/AR"}
STEP4_LEGACY_RESULTS_FILENAMES = ("rr_MCPAR.xlsx", "Results.xlsx", "Results_org.xlsx")
STEP4_OUTPUT_GROUPS = (
    ("MAX_Stack.tif",),
    STEP4_STACK_FILENAMES,
)


def _open_directory(path: str | os.PathLike) -> Path:
    """Open an existing directory in the platform file manager."""

    folder = Path(path).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {folder}")
    if os.name == "nt":
        os.startfile(str(folder))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])
    return folder


@dataclass(frozen=True)
class ISezROI:
    """One MATLAB-style ISez ROI definition.

    Coordinates are 1-based and inclusive to match the source MATLAB script.
    """

    suffix: str
    left: int
    right: int
    low: int = MATLAB_ROI_LOW
    high: int = MATLAB_ROI_HIGH


@dataclass(frozen=True)
class ProfileBoundaryDetection:
    """Automatic Start/Peak/End detection for one intensity profile."""

    start: int
    peak: int
    end: int
    confidence: float
    accepted: bool
    prominence: float
    quadratic_r2: float
    reason: str
    extended_end_search: bool = False


@dataclass
class ISezResult:
    roi: ISezROI
    start: int
    end: int
    adjusted_start: int
    adjusted_end: int
    center: float
    slope: float
    max_index: int
    min_intensity: float
    max_intensity: float
    normalized_x: np.ndarray
    normalized_y: np.ndarray
    baseline_x: np.ndarray
    baseline_y: np.ndarray
    manual_bounds: bool = False


@dataclass
class AutoDetectionRunResult:
    """Thread-safe data returned by one automatic ROI detection run."""

    completed: dict[str, ISezResult]
    reviews: dict[str, ProfileBoundaryDetection | str]
    roi_clicks: dict[str, list[float]]
    removed_clicks: set[str]
    review_count: int
    current_roi_idx: int


@dataclass
class _ROITabLoad:
    selection: tuple[object, dict]
    results: queue.SimpleQueue
    guard: WorkerCompletionGuard | None
    saved_stack: tuple | None
    cancelled: threading.Event


def default_isez_rois() -> list[ISezROI]:
    """Return the 20 peripheral ROIs plus the fovea ROI from the MATLAB file."""

    rois = [
        ISezROI(
            suffix=f"{idx:02d}",
            left=2851 - (120 * idx),
            right=2850 - (120 * (idx - 1)),
        )
        for idx in range(1, 21)
    ]
    rois.append(ISezROI(suffix="fovea", left=95, right=105))
    return rois


def _file_snapshot(paths):
    """Identify file-backed data without rereading image pixels on Tk's thread."""
    try:
        snapshot = []
        for value in paths:
            path = Path(value)
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                return None
            snapshot.append((path, (info.st_dev, info.st_ino, info.st_size,
                                    info.st_mtime_ns, info.st_ctime_ns)))
        return tuple(snapshot)
    except OSError:
        return None


def _source_snapshot(path):
    if not path:
        return None
    path = Path(path)
    paths = [path.with_suffix(".hdr"), path.with_suffix(".img")] if path.suffix.lower() in {".hdr", ".img"} else [path]
    return _file_snapshot(paths)


def _snapshot_is_current(snapshot):
    return snapshot is None or _file_snapshot(path for path, _stamp in snapshot) == snapshot


def _require_current_source(snapshot):
    if not _snapshot_is_current(snapshot):
        raise RuntimeError("The source image was deleted or changed. Reopen the image from Step 3 before building its results.")


def load_oct_volume(path: str | os.PathLike) -> np.ndarray:
    """Load a supported OCT image as a stack shaped ``(slices, height, width)``."""

    path = str(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in {".hdr", ".img"}:
        data = read_analyze(path)
    elif ext in {".tif", ".tiff"}:
        data = read_tiff(path)
    else:
        data = np.asarray(Image.open(path).convert("L"))

    data = np.asarray(data)
    if data.ndim == 2:
        return data[np.newaxis, :, :]
    if data.ndim == 3 and data.shape[-1] in (3, 4):
        gray = Image.fromarray(data).convert("L")
        return np.asarray(gray)[np.newaxis, :, :]
    if data.ndim == 3:
        return data
    raise ValueError("Step 4 expects a 2-D grayscale image or a 3-D image stack.")


def _read_roi_tab_source(path, signature):
    """Prepare a tab without accepting pixels from a source changed mid-read."""
    try:
        volume = load_oct_volume(path)
        if _source_snapshot(path) != signature:
            raise RuntimeError("The source image was deleted or changed while opening it. Select the tab again.")
    except Exception as exc:
        return "error", exc.with_traceback(None)
    return "loaded", volume


def roi_bounds_for_image(roi: ISezROI, image_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Convert a 1-based/inclusive ROI into clipped Python slice bounds."""

    height, width = image_shape
    left = max(0, roi.left - 1)
    right = min(width, roi.right)
    low = max(0, roi.low - 1)
    high = min(height, roi.high)
    if left >= right or low >= high:
        raise ValueError(
            f"ROI {roi.suffix} is outside this image "
            f"({width} x {height}); MATLAB bounds are x={roi.left}:{roi.right}, "
            f"y={roi.low}:{roi.high}."
        )
    return left, right, low, high


def intensity_profile(image: np.ndarray, roi: ISezROI) -> np.ndarray:
    """Return MATLAB ``Int=mean(oct(low:450,left:right)/3,2)`` for one ROI."""

    arr = np.asarray(image)
    left, right, low, high = roi_bounds_for_image(roi, arr.shape)
    # Convert and scale only the selected pixels. The full OCT may be much
    # larger than this strip, and automatic detection visits twenty strips.
    strip = np.asarray(arr[low:high, left:right], dtype=np.float64) / 3.0
    return np.nanmean(strip, axis=1)


def to_uint8_display(image: np.ndarray) -> np.ndarray:
    """Scale any grayscale array to uint8 for JPEG/preview output."""

    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return np.array(arr, copy=True)

    work = arr.astype(np.float64, copy=False)
    finite = np.isfinite(work)
    if not np.any(finite):
        return np.zeros(work.shape, dtype=np.uint8)
    lo = float(np.nanmin(work[finite]))
    hi = float(np.nanmax(work[finite]))
    if hi > lo:
        work = (work - lo) / (hi - lo) * 255.0
    return np.nan_to_num(np.clip(work, 0, 255), nan=0.0).astype(np.uint8)


def roi_overlay_image(image: np.ndarray, roi: ISezROI) -> np.ndarray:
    """Return a uint8 copy of the image with the MATLAB ROI box drawn in white."""

    out = to_uint8_display(image)
    left, right, low, high = roi_bounds_for_image(roi, out.shape)
    high_line = min(out.shape[0] - 1, max(0, MATLAB_ROI_TOP_LINE - 1))
    low_line = low
    out[high_line, left:right] = 255
    out[low_line, left:right] = 255
    out[low: high_line + 1, left] = 255
    out[low: high_line + 1, right - 1] = 255
    return out


def _jpeg_roundtrip_uint8(image: np.ndarray) -> np.ndarray:
    """Match MATLAB ``imwrite(...jpg)`` before ImageJ stacks the ROI overlays."""

    buffer = BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="JPEG")
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("L"), dtype=np.uint8)


def max_stack_projection_image(image: np.ndarray, rois: list[ISezROI]) -> np.ndarray:
    """Create ``MAX_Stack`` from the original image plus MATLAB ROI JPGs."""

    original = to_uint8_display(image)
    roi_arrays = [_jpeg_roundtrip_uint8(roi_overlay_image(image, roi)) for roi in rois]
    return np.maximum.reduce([original, *roi_arrays])



def _clamp_profile_index(value: float | int, n_points: int) -> int:
    return max(1, min(int(round(float(value))), n_points))


def _focused_profile_limits(
    n_points: int,
    start: float | int,
    end: float | int,
    *,
    margin_ratio: float = 0.25,
    minimum_margin: int = 5,
) -> tuple[int, int]:
    """Return a compact 1-based profile window around two selected bounds."""

    if n_points < 1:
        raise ValueError("A profile must contain at least one value.")
    first = _clamp_profile_index(start, n_points)
    last = _clamp_profile_index(end, n_points)
    if first > last:
        first, last = last, first
    selected_width = max(1, last - first)
    margin = max(int(minimum_margin), int(math.ceil(selected_width * float(margin_ratio))))
    return max(1, first - margin), min(n_points, last + margin)


def _nearest_profile_sample(profile: np.ndarray, x_value: float | int) -> tuple[int, float]:
    """Return the nearest 1-based sample index and its exact profile value."""

    values = np.asarray(profile, dtype=np.float64).reshape(-1)
    if values.size < 1:
        raise ValueError("A profile must contain at least one value.")
    sample = _clamp_profile_index(x_value, values.size)
    return sample, float(values[sample - 1])


def _nearest_local_minimum(
    profile: np.ndarray,
    x_value: float | int,
    *,
    search_radius: int = PROFILE_LOCAL_MINIMUM_RADIUS,
    boundary: str | None = None,
) -> tuple[int, float]:
    """Return the deterministic minimum near a clicked 1-based sample.

    The search window is fixed so the same profile and click always produce the
    same boundary. If equal minima exist, the sample closest to the click wins;
    a remaining tie is resolved toward the lower sample index. A selected
    minimum plateau uses its right edge for Start and its left edge for End.
    Only consecutive samples with exactly the same value form that plateau;
    separate equal minima retain the click-distance rule.
    """

    if boundary not in (None, "start", "end"):
        raise ValueError(f"Unknown profile boundary: {boundary}")
    values = np.asarray(profile, dtype=np.float64).reshape(-1)
    if values.size < 1:
        raise ValueError("A profile must contain at least one value.")
    try:
        clicked = float(x_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("A profile click must be numeric.") from exc
    if not np.isfinite(clicked):
        raise ValueError("A profile click must be finite.")

    clicked = max(1.0, min(clicked, float(values.size)))
    center = _clamp_profile_index(clicked, values.size)
    radius = max(0, int(search_radius))
    first = max(1, center - radius)
    last = min(values.size, center + radius)
    window = values[first - 1:last]
    finite_offsets = np.flatnonzero(np.isfinite(window))
    if finite_offsets.size == 0:
        raise ValueError("No finite profile values were found near that click.")

    minimum = float(np.min(window[finite_offsets]))
    candidates = [
        first + int(offset)
        for offset in finite_offsets
        if float(window[offset]) == minimum
    ]
    sample = min(candidates, key=lambda candidate: (abs(candidate - clicked), candidate))
    if boundary == "start":
        while sample < values.size and values[sample] == minimum:
            sample += 1
    elif boundary == "end":
        while sample > 1 and values[sample - 2] == minimum:
            sample -= 1
    return sample, float(values[sample - 1])


def _profile_local_minima(values: np.ndarray, first: int, last: int) -> list[tuple[int, bool]]:
    """Return deterministic 1-based minimum candidates inside a search range."""

    n_points = int(values.size)
    first = max(1, min(int(first), n_points))
    last = max(first, min(int(last), n_points))
    candidates: list[tuple[int, bool]] = []
    for sample in range(first, last + 1):
        index = sample - 1
        left = values[index - 1] if index > 0 else np.inf
        right = values[index + 1] if index + 1 < n_points else np.inf
        current = values[index]
        is_local = current <= left and current <= right and (current < left or current < right)
        if is_local:
            candidates.append((sample, True))

    window = values[first - 1:last]
    fallback = first + int(np.argmin(window))
    if all(sample != fallback for sample, _strict in candidates):
        candidates.append((fallback, False))
    return sorted(candidates)


def _quadratic_bell_fit(
    values: np.ndarray,
    start: int,
    end: int,
) -> tuple[float, bool]:
    """Return quadratic R² and whether its downward vertex is inside the bounds."""

    segment = np.asarray(values[start - 1:end], dtype=np.float64)
    if segment.size < 5:
        return 0.0, False
    # Closed-form orthogonal quadratic fit on centered x in [-(n-1)/2, (n-1)/2]
    # avoids calling np.polyfit (SVD) for every candidate pair.
    n = segment.size
    mean_y = float(np.mean(segment))
    dy = segment - mean_y
    total_sum = float(np.dot(dy, dy))
    half = 0.5 * (n - 1)
    centered_x = np.arange(n, dtype=np.float64) - half
    s2 = n * (n * n - 1.0) / 12.0
    s4 = s2 * (3.0 * n * n - 7.0) / 20.0
    denom_a = max(np.finfo(float).eps, s4 - (s2 * s2) / n)
    linear = float(np.dot(centered_x, dy)) / max(np.finfo(float).eps, s2)
    curvature = float(np.dot(centered_x * centered_x, dy)) / denom_a
    explained = (linear * linear) * s2 + (curvature * curvature) * denom_a
    residual_sum = max(0.0, total_sum - explained)
    r_squared = 0.0 if total_sum <= np.finfo(float).eps else 1.0 - residual_sum / total_sum
    if curvature >= 0.0 or abs(curvature) <= np.finfo(float).eps:
        return max(0.0, min(1.0, r_squared)), False
    vertex = start + half - linear / (2.0 * curvature)
    valid_vertex = start + 1 <= vertex <= end - 1
    return max(0.0, min(1.0, r_squared)), valid_vertex


def detect_profile_boundaries(
    profile: np.ndarray,
    *,
    start_range: tuple[int, int] = AUTO_START_RANGE,
    end_range: tuple[int, int] = AUTO_END_RANGE,
    smoothing_window: int = AUTO_SMOOTH_WINDOW,
    confidence_threshold: float = AUTO_CONFIDENCE_THRESHOLD,
    minimum_quadratic_r2: float = AUTO_MIN_QUADRATIC_R2,
    require_local_minima: bool = False,
) -> ProfileBoundaryDetection:
    """Detect a bell-shaped peak bounded by two minima in constrained ranges.

    Values use MATLAB-compatible 1-based sample positions. A quadratic
    Savitzky-Golay smoother suppresses small fluctuations without moving a
    broad peak. Candidate minimum pairs are scored by peak prominence,
    left/right rise, quadratic fit, and whether both endpoints are strict local
    minima. Low-confidence detections are returned for review, never discarded.
    """

    values = np.asarray(profile, dtype=np.float64).reshape(-1)
    if values.size < 5:
        raise ValueError("The profile is too short for automatic boundary detection.")
    finite = np.isfinite(values)
    if np.count_nonzero(finite) < 5:
        raise ValueError("The profile has too few finite values for automatic detection.")
    if not np.all(finite):
        samples = np.arange(values.size, dtype=np.float64)
        values = np.interp(samples, samples[finite], values[finite])

    start_first = max(1, int(start_range[0]))
    start_last = min(values.size, int(start_range[1]))
    end_first = max(1, int(end_range[0]))
    end_last = min(values.size, int(end_range[1]))
    if start_first > start_last or end_first > end_last:
        raise ValueError(
            f"The profile does not contain the required Start {start_range} and End {end_range} ranges."
        )

    from scipy.signal import savgol_filter

    requested_window = int(smoothing_window)
    if requested_window < 3 or requested_window % 2 == 0:
        raise ValueError("The Savitzky-Golay window length must be an odd integer of 3 or greater.")
    largest_window = values.size if values.size % 2 else values.size - 1
    window = min(requested_window, largest_window)
    smoothed = np.asarray(
        savgol_filter(
            values,
            window_length=window,
            polyorder=AUTO_POLYNOMIAL_ORDER,
            mode="interp",
        ),
        dtype=np.float64,
    )

    residual = values - smoothed
    residual_center = float(np.median(residual))
    noise = 1.4826 * float(np.median(np.abs(residual - residual_center)))
    search_first = max(1, min(start_first, end_first))
    search_last = min(values.size, max(start_last, end_last))
    search_values = smoothed[search_first - 1:search_last]
    low, high = np.percentile(search_values, [5.0, 95.0])
    signal_scale = max(float(high - low), np.finfo(float).eps)
    noise = max(noise, signal_scale * 1e-6, np.finfo(float).eps)

    start_candidates = _profile_local_minima(smoothed, start_first, start_last)
    end_candidates = _profile_local_minima(smoothed, end_first, end_last)
    best: ProfileBoundaryDetection | None = None
    best_rank: tuple[float, float, float, int, int] | None = None

    for start, start_is_local in start_candidates:
        for end, end_is_local in end_candidates:
            if end - start < 5 or (require_local_minima and not (
                start_is_local and end_is_local and 1 < start < end < values.size
            )):
                continue
            segment = smoothed[start - 1:end]
            peak = start + int(np.argmax(segment))
            if peak <= start or peak >= end:
                continue

            start_value = float(smoothed[start - 1])
            peak_value = float(smoothed[peak - 1])
            end_value = float(smoothed[end - 1])
            fraction = (peak - start) / float(end - start)
            baseline_at_peak = start_value + fraction * (end_value - start_value)
            prominence = peak_value - baseline_at_peak
            left_rise = peak_value - start_value
            right_rise = peak_value - end_value
            quadratic_r2, valid_quadratic = _quadratic_bell_fit(smoothed, start, end)

            prominence_score = min(
                1.0,
                max(0.0, prominence) / max(signal_scale * 0.16, noise * 4.0),
            )
            left_score = min(1.0, max(0.0, left_rise) / max(signal_scale * 0.18, noise * 2.5))
            right_score = min(1.0, max(0.0, right_rise) / max(signal_scale * 0.18, noise * 2.5))
            minimum_score = (float(start_is_local) + float(end_is_local)) / 2.0
            quadratic_score = quadratic_r2 if valid_quadratic else 0.0
            confidence = (
                0.32 * prominence_score
                + 0.16 * left_score
                + 0.16 * right_score
                + 0.26 * quadratic_score
                + 0.10 * minimum_score
            )

            prominence_floor = max(signal_scale * 0.04, noise * 2.0)
            side_floor = max(signal_scale * 0.02, noise)
            shape_valid = (
                peak >= start + 2
                and peak <= end - 2
                and prominence > prominence_floor
                and left_rise > side_floor
                and right_rise > side_floor
                and valid_quadratic
                and quadratic_r2 >= float(minimum_quadratic_r2)
            )
            accepted = shape_valid and confidence >= float(confidence_threshold)
            if not valid_quadratic:
                reason = "quadratic fit is not a downward bell with an internal maximum"
            elif quadratic_r2 < float(minimum_quadratic_r2):
                reason = f"quadratic fit is weak (R²={quadratic_r2:.2f})"
            elif prominence <= prominence_floor:
                reason = "peak prominence is too weak relative to profile noise"
            elif left_rise <= side_floor or right_rise <= side_floor:
                reason = "the maximum is not clearly surrounded by two minima"
            elif confidence < float(confidence_threshold):
                reason = f"confidence {confidence:.0%} is below the acceptance threshold"
            else:
                reason = "accepted"

            detection = ProfileBoundaryDetection(
                start=start,
                peak=peak,
                end=end,
                confidence=max(0.0, min(1.0, confidence)),
                accepted=accepted,
                prominence=float(prominence),
                quadratic_r2=quadratic_r2,
                reason=reason,
            )
            preferred_distance = abs(start - 80) + abs(end - 100)
            rank = (
                float(confidence),
                float(prominence_score),
                float(quadratic_score),
                -preferred_distance,
                -start,
            )
            if best is None or rank > best_rank:
                best = detection
                best_rank = rank

    if best is None:
        start = start_first + int(np.argmin(smoothed[start_first - 1:start_last]))
        end = end_first + int(np.argmin(smoothed[end_first - 1:end_last]))
        if end <= start:
            end = min(values.size, max(start + 1, end_last))
        peak = start + int(np.argmax(smoothed[start - 1:end]))
        return ProfileBoundaryDetection(
            start=start,
            peak=peak,
            end=end,
            confidence=0.0,
            accepted=False,
            prominence=0.0,
            quadratic_r2=0.0,
            reason="no valid minimum-maximum-minimum sequence was found",
        )
    return best


def apply_profile_detection_consistency(
    detections: list[ProfileBoundaryDetection],
    *,
    minimum_tolerance: float = AUTO_CONSISTENCY_MIN_TOLERANCE,
    reference: list[ProfileBoundaryDetection] | None = None,
) -> list[ProfileBoundaryDetection]:
    """Check for boundary outliers when at least three accepted references exist."""

    candidates = detections if reference is None else reference
    reference = [item for item in candidates if item.accepted]
    if len(reference) < 3:
        return list(detections)
    starts = np.asarray([item.start for item in reference], dtype=np.float64)
    ends = np.asarray([item.end for item in reference], dtype=np.float64)
    median_start = float(np.median(starts))
    median_end = float(np.median(ends))
    start_mad = 1.4826 * float(np.median(np.abs(starts - median_start)))
    end_mad = 1.4826 * float(np.median(np.abs(ends - median_end)))
    minimum_tolerance = max(0.0, float(minimum_tolerance))
    start_tolerance = max(minimum_tolerance, 3.0 * start_mad)
    end_tolerance = max(minimum_tolerance, 3.0 * end_mad)

    consistent: list[ProfileBoundaryDetection] = []
    for item in detections:
        start_deviation = abs(item.start - median_start)
        end_deviation = abs(item.end - median_end)
        agrees = start_deviation <= start_tolerance and end_deviation <= end_tolerance
        if agrees:
            consistent.append(item)
        else:
            reason = (
                f"boundaries {item.start}-{item.end} disagree with the 21-ROI consensus "
                f"near {median_start:.0f}-{median_end:.0f}"
            )
            consistent.append(
                replace(
                    item,
                    confidence=max(0.0, item.confidence * 0.65),
                    accepted=False,
                    reason=reason,
                )
            )
    return consistent


def _profile_selection_boundary(
    profile: np.ndarray,
    start: float | int,
    end: float | int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the selected curve and its straight closing baseline."""

    values = np.asarray(profile, dtype=np.float64).reshape(-1)
    if values.size < 2:
        raise ValueError("A profile must contain at least two values.")
    first = _clamp_profile_index(start, values.size)
    last = _clamp_profile_index(end, values.size)
    if first > last:
        first, last = last, first
    if first == last:
        last = min(values.size, first + 1)
        if first == last:
            first = max(1, last - 1)

    x_values = np.arange(first, last + 1, dtype=np.float64)
    curve_values = values[first - 1:last]
    baseline_values = np.linspace(curve_values[0], curve_values[-1], curve_values.size)
    return x_values, curve_values, baseline_values


def _updated_profile_bounds(
    start: float | int,
    end: float | int,
    *,
    boundary: str,
    sample: float | int,
    n_points: int,
) -> tuple[int, int]:
    """Move one boundary while preserving an ordered, non-empty selection."""

    if n_points < 2:
        raise ValueError("A profile must contain at least two values.")
    first = _clamp_profile_index(start, n_points)
    last = _clamp_profile_index(end, n_points)
    if first > last:
        first, last = last, first
    if first == last:
        last = min(n_points, first + 1)
        if first == last:
            first = max(1, last - 1)

    target = _clamp_profile_index(sample, n_points)
    if boundary == "start":
        first = min(target, last - 1)
    elif boundary == "end":
        last = max(target, first + 1)
    else:
        raise ValueError(f"Unknown profile boundary: {boundary}")
    return first, last


def _profile_zoom_window_geometry(
    bounds: tuple[int, int, int, int],
    dpi_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Return a responsive popup size and its centered monitor position."""

    left, top, right, bottom = (int(value) for value in bounds)
    available_width = max(1, right - left)
    available_height = max(1, bottom - top)
    scale = max(0.75, min(float(dpi_scale), 2.5))

    maximum_width = max(1, round(available_width * 0.90))
    maximum_height = max(1, round(available_height * 0.90))
    desired_width = max(round(720 * scale), round(available_width * 0.72))
    desired_height = max(round(600 * scale), round(available_height * 0.78))
    width = min(maximum_width, round(1100 * scale), desired_width)
    height = min(maximum_height, round(820 * scale), desired_height)
    x, y = centered_position(bounds, width, height)
    return width, height, x, y


def adjust_isez_bounds(
    profile: np.ndarray,
    start: int,
    end: int,
    *,
    right_click_x: float | None = None,
    a_limit: float = MATLAB_A_LIMIT,
) -> tuple[int, int, float]:
    """Apply the four MATLAB while-loop adjustments to the selected bounds.

    Reference: ``Rotated_Rescaled_Human_ISez6_8bit_JS.m`` after the two
    ``ginput`` calls. MATLAB indexes are 1-based, so this function keeps the
    public ``s`` and ``e`` variables as 1-based values and only subtracts one
    when reading from the NumPy array.
    """

    values = np.asarray(profile, dtype=np.float64)
    n_points = values.size
    if n_points < 4:
        raise ValueError("The selected ROI profile is too short to analyze.")

    s = _clamp_profile_index(start, n_points)
    e = _clamp_profile_index(end, n_points)
    if s > e:
        s, e = e, s
    if s == e:
        e = min(n_points, s + 1)
    s = max(2, min(s, n_points - 1))
    e = max(s + 1, min(e, n_points - 1))
    x_right = float(right_click_x if right_click_x is not None else e)

    def slope(current_s: int, current_e: int) -> float:
        if current_e == current_s:
            return 0.0
        return float((values[current_e - 1] - values[current_s - 1]) / (current_e - current_s))

    slop = slope(s, e)
    max_iterations = n_points * 4

    iterations = 0
    while (
        s < n_points
        and s > 1
        and e < x_right + a_limit
        and values[s - 1] + slop - values[s] > 0
        and values[s - 1] - slop - values[s - 2] < 0
    ):
        if e > s + 1:
            s += 1
            slop = slope(s, e)
        else:
            break
        iterations += 1
        if iterations > max_iterations:
            break

    iterations = 0
    while (
        s < n_points
        and s > 1
        and e < x_right + a_limit
        and values[s - 1] + slop - values[s] < 0
        and values[s - 1] - slop - values[s - 2] > 0
    ):
        s -= 1
        slop = slope(s, e)
        iterations += 1
        if iterations > max_iterations:
            break

    iterations = 0
    while (
        e < n_points
        and e > 1
        and e < x_right + a_limit
        and values[e - 1] + slop - values[e] < 0
        and values[e - 1] - slop - values[e - 2] > 0
    ):
        if e > s + 1:
            e -= 1
            slop = slope(s, e)
        else:
            break
        iterations += 1
        if iterations > max_iterations:
            break

    iterations = 0
    while (
        e < n_points
        and e > 1
        and e < x_right + a_limit
        and values[e - 1] + slop - values[e] > 0
        and values[e - 1] - slop - values[e - 2] < 0
    ):
        e += 1
        slop = slope(s, e)
        iterations += 1
        if iterations > max_iterations:
            break

    return s, e, slop


def _auto_boundary_rejection(
    profile: np.ndarray, detection: ProfileBoundaryDetection, *, require_adjusted_peak: bool = False,
) -> str | None:
    """Discard automatic suggestions that cannot produce a usable selection."""
    adjusted_start, adjusted_end, _ = adjust_isez_bounds(
        profile, detection.start, detection.end, right_click_x=detection.end,
    )
    span = min(detection.end - detection.start, adjusted_end - adjusted_start)
    if span < AUTO_MIN_BOUNDARY_SPAN:
        return f"Automatic boundaries are too close ({span} samples apart). Select Start and End manually."
    if detection.confidence <= 0 or not detection.start + 2 <= detection.peak <= detection.end - 2:
        return "No reliable peak was found between the automatic boundaries. Select Start and End manually."
    if require_adjusted_peak and not adjusted_start + 2 <= detection.peak <= adjusted_end - 2:
        return "The adjusted selection does not contain the detected peak."
    return None


def _extended_end_suggestion(
    profile: np.ndarray, *, start_range: tuple[int, int], end_range: tuple[int, int],
    smoothing_window: int, confidence_threshold: float, minimum_quadratic_r2: float,
    reference: list[ProfileBoundaryDetection], minimum_tolerance: float,
) -> ProfileBoundaryDetection | None:
    """Look for a nearby right-side minimum for review without changing accepted ROIs."""
    nominal_end = end_range[1]
    last = min(nominal_end + AUTO_END_RETRY_SAMPLES, profile.size - 1)
    if last <= nominal_end:
        return None
    candidate = detect_profile_boundaries(
        profile, start_range=start_range, end_range=(nominal_end + 1, last),
        smoothing_window=smoothing_window,
        confidence_threshold=max(confidence_threshold, AUTO_END_RETRY_MIN_CONFIDENCE),
        minimum_quadratic_r2=minimum_quadratic_r2, require_local_minima=True,
    )
    if (
        not candidate.accepted or candidate.peak > nominal_end
        or not np.isfinite(profile[candidate.start - 2:candidate.end + 1]).all()
        or _auto_boundary_rejection(profile, candidate, require_adjusted_peak=True) is not None
    ):
        return None
    checked, = apply_profile_detection_consistency(
        [candidate], minimum_tolerance=minimum_tolerance, reference=reference,
    )
    if not checked.accepted:
        return None
    return replace(checked, accepted=False, extended_end_search=True, reason="Confirm the wider End suggestion.")


def rotated_rescaled_isez(profile: np.ndarray, start: int, end: int) -> dict[str, np.ndarray | float | int]:
    """Rotate the IS band baseline and rescale the surrounding region to 0-100.

    This is the Python equivalent of the MATLAB block beginning at
    ``IS=Int(s:e);`` and ending after:

    ``Int_region = (Int_region - min_Int_region) / ... * 100``.

    The matrix multiplication from MATLAB,
    ``R * [x_points - x_rotation_point; y_points - y_rotation_point]``, is
    expanded below into scalar/vector operations. The math is identical, but it
    avoids a native BLAS crash seen on the Windows test environment.
    """

    values = np.asarray(profile, dtype=np.float64)
    n_points = values.size
    s = _clamp_profile_index(start, n_points)
    e = _clamp_profile_index(end, n_points)
    if s > e:
        s, e = e, s
    if e <= s:
        raise ValueError("ISez end must be greater than start.")

    is_region = values[s - 1:e]

    # MATLAB:
    # x_rotation_point = (e + s)/2;
    # y_rotation_point = (Int(s) + Int(e)) / 2;
    # theta_radians = acos((e-s)/sqrt((e-s)^2 + (IS(end)-IS(1))^2));
    x_rotation_point = (e + s) / 2.0
    y_rotation_point = (values[s - 1] + values[e - 1]) / 2.0
    adjacent_length = float(e - s)
    hypotenuse_length = float(np.sqrt(adjacent_length**2 + (is_region[-1] - is_region[0]) ** 2))
    if hypotenuse_length <= 0:
        theta_radians = 0.0
    else:
        ratio = max(-1.0, min(1.0, adjacent_length / hypotenuse_length))
        theta_radians = float(np.arccos(ratio))

    x_points = np.linspace(s, e, is_region.size)
    x_shifted = x_points - x_rotation_point
    y_shifted = is_region - y_rotation_point

    # MATLAB clockwise rotation matrix:
    # R = [cos(-theta) -sin(-theta); sin(-theta) cos(-theta)]
    # We only need new_y for the peak index used during rescaling.
    cos_t = float(np.cos(-theta_radians))
    sin_t = float(np.sin(-theta_radians))
    new_y = (sin_t * x_shifted) + (cos_t * y_shifted) + y_rotation_point
    max_index_zero = int(np.nanargmax(new_y))

    # MATLAB uses Int(s-3:e+5), then normalizes by the minimum of IS and the
    # original IS intensity at the rotated maximum index.
    region_start = max(1, s - 3)
    region_end = min(n_points, e + 5)
    x_region = np.arange(region_start, region_end + 1, dtype=np.float64)
    int_region = values[region_start - 1:region_end]

    max_intensity = float(is_region[max_index_zero])
    min_intensity = float(np.nanmin(is_region))
    denom = max_intensity - min_intensity
    if abs(denom) < np.finfo(np.float64).eps:
        normalized = np.zeros_like(int_region, dtype=np.float64)
    else:
        normalized = ((int_region - min_intensity) / denom) * 100.0

    baseline_y = np.array(
        [
            normalized[int(s - region_start)] if region_start <= s <= region_end else np.nan,
            normalized[int(e - region_start)] if region_start <= e <= region_end else np.nan,
        ],
        dtype=np.float64,
    )

    return {
        "x": x_region,
        "y": normalized,
        "baseline_x": np.array([s, e], dtype=np.float64),
        "baseline_y": baseline_y,
        "max_index": max_index_zero + 1,
        "max_intensity": max_intensity,
        "min_intensity": min_intensity,
    }


def _profile_selection_plot_data(
    profile: np.ndarray,
    start_click: float,
    end_click: float,
    *,
    adjust_bounds: bool = True,
) -> dict[str, np.ndarray | float | int]:
    """Use the saved ROI analysis for any preview of the same selection."""

    values = np.asarray(profile, dtype=np.float64).reshape(-1)
    start = _clamp_profile_index(start_click, values.size)
    end = _clamp_profile_index(end_click, values.size)
    if start > end:
        start, end = end, start
        start_click, end_click = end_click, start_click
    if adjust_bounds:
        adjusted_start, adjusted_end, slope = adjust_isez_bounds(
            values, start, end, right_click_x=end_click,
        )
    else:
        if end <= start:
            raise ValueError("ISez end must be greater than start.")
        adjusted_start, adjusted_end = start, end
        slope = float((values[end - 1] - values[start - 1]) / (end - start))
    data = rotated_rescaled_isez(values, adjusted_start, adjusted_end)
    data.update(
        start=start, end=end, adjusted_start=adjusted_start, adjusted_end=adjusted_end,
        center=(start + end) / 2.0, slope=slope,
    )
    return data


def make_isez_plot_image(result: ISezResult) -> Image.Image:
    """Render one result as the ImageJ-stack ISez plot frame.

    The original MATLAB script used ``saveas(gcf, *_ISez_*.png)`` and the
    ImageJ macro later opened those PNGs. This function creates the equivalent
    final frame in memory so Step 4 only writes ``ROI_to_move_stck.tif`` when
    the user presses the stack button.
    """

    image = Image.new("RGB", IMAGEJ_ISEZ_CANVAS_SIZE, "white")
    draw = ImageDraw.Draw(image)
    tick_font = ImageFont.load_default(size=MATLAB_AXIS_TICK_FONT_SIZE)
    x0, y0, x1, y1 = IMAGEJ_PLOT_BOX
    x_min = result.center - MATLAB_ISEZ_X_HALF_WIDTH
    x_max = result.center + MATLAB_ISEZ_X_HALF_WIDTH
    y_min, y_max = MATLAB_ISEZ_Y_LIMITS

    def to_pixel(px: float, py: float) -> tuple[float, float]:
        x = x0 + ((float(px) - x_min) / (x_max - x_min)) * (x1 - x0)
        y = y0 + ((y_max - float(py)) / (y_max - y_min)) * (y1 - y0)
        return x, y

    draw.rectangle((x0, y0, x1, y1), outline="black", width=MATLAB_AXIS_LINE_WIDTH)
    for tick in np.arange(
        x_min,
        x_max + (MATLAB_ISEZ_X_TICK_STEP / 2.0),
        MATLAB_ISEZ_X_TICK_STEP,
    ):
        tx, _ = to_pixel(tick, y_min)
        draw.line((tx, y1, tx, y1 + 5), fill="black", width=MATLAB_AXIS_LINE_WIDTH)
        draw.text(
            (tx, y1 + 9),
            f"{float(tick):g}",
            fill="black",
            font=tick_font,
            anchor="mt",
        )
    for tick in np.arange(
        y_min,
        y_max + (MATLAB_ISEZ_Y_TICK_STEP / 2.0),
        MATLAB_ISEZ_Y_TICK_STEP,
    ):
        _, ty = to_pixel(x_min, tick)
        draw.line((x0 - 5, ty, x0, ty), fill="black", width=MATLAB_AXIS_LINE_WIDTH)
        draw.text(
            (x0 - 10, ty),
            f"{float(tick):g}",
            fill="black",
            font=tick_font,
            anchor="rm",
        )

    curve = [to_pixel(px, py) for px, py in zip(result.normalized_x, result.normalized_y)]
    curve = [(x, y) for x, y in curve if x0 - 2 <= x <= x1 + 2 and y0 - 2 <= y <= y1 + 2]
    if len(curve) >= 2:
        draw.line(curve, fill="black", width=MATLAB_DATA_LINE_WIDTH)
    baseline = [to_pixel(px, py) for px, py in zip(result.baseline_x, result.baseline_y)]
    if len(baseline) >= 2:
        draw.line(baseline, fill="black", width=MATLAB_DATA_LINE_WIDTH)
    return image


def analyze_and_save_roi(
    image: np.ndarray,
    roi: ISezROI,
    *,
    start_click: float,
    end_click: float,
    adjust_bounds: bool = True,
    profile: np.ndarray | None = None,
) -> ISezResult:
    """Run the MATLAB ISez analysis for one ROI without writing files.

    Confirming a ROI stores the data in memory. The TIFF stacks and their
    embedded measurements are generated only by ``_build_stack_outputs``.
    Automatic detection may pass the same ROI's already-computed profile.
    """

    if profile is None:
        profile = intensity_profile(image, roi)
    rescaled = _profile_selection_plot_data(profile, start_click, end_click, adjust_bounds=adjust_bounds)

    return ISezResult(
        roi=roi,
        start=int(rescaled["start"]),
        end=int(rescaled["end"]),
        adjusted_start=int(rescaled["adjusted_start"]),
        adjusted_end=int(rescaled["adjusted_end"]),
        center=float(rescaled["center"]),
        slope=float(rescaled["slope"]),
        max_index=int(rescaled["max_index"]),
        min_intensity=float(rescaled["min_intensity"]),
        max_intensity=float(rescaled["max_intensity"]),
        normalized_x=np.asarray(rescaled["x"], dtype=np.float64),
        normalized_y=np.asarray(rescaled["y"], dtype=np.float64),
        baseline_x=np.asarray(rescaled["baseline_x"], dtype=np.float64),
        baseline_y=np.asarray(rescaled["baseline_y"], dtype=np.float64),
        manual_bounds=not adjust_bounds,
    )


def _imagej_wand_mask(image: Image.Image, point: tuple[int, int] = IMAGEJ_WAND_POINT) -> np.ndarray:
    """Select the macro's wand region at doWand(512,179).

    Source reference: ImageJ ``ij.gui.Wand``. For these generated black/white
    ISez frames, the wand selection is equivalent to choosing the connected
    component with the same grayscale value as the seed pixel. The macro uses
    the fixed seed point ``(512, 179)`` on every slice.
    """

    arr = np.asarray(image.convert("L"))
    x, y = point
    if not (0 <= y < arr.shape[0] and 0 <= x < arr.shape[1]):
        raise ValueError("ImageJ wand point is outside the ISez plot frame.")

    seed = int(arr[y, x])
    mask = arr == seed
    # SciPy is only needed when Step 4 performs this measurement. Importing it
    # here keeps application and debugger startup out of SciPy's large import
    # graph without changing the measurement implementation.
    from scipy import ndimage

    labels, _count = ndimage.label(mask)
    label = int(labels[y, x])
    if label == 0:
        return np.zeros(arr.shape, dtype=bool)
    return labels == label


def _imagej_ellipse_fit(mask: np.ndarray) -> tuple[float, float, float]:
    """Port of ImageJ EllipseFitter.getEllipseParam() for an ROI mask.

    Source reference:
    ``ij.process.EllipseFitter.getEllipseParam()``.

    Key details copied from ImageJ:
    - compute second-order central moments from mask pixels;
    - derive ``a11``, ``a12``, ``a22`` from ``u20``, ``u02``, ``u11``;
    - use the same theta quadrant logic;
    - scale the ellipse so its area equals the selected pixel count;
    - return major/minor lengths and angle in degrees.
    """

    ys, xs = np.where(mask)
    bit_count = int(xs.size)
    if bit_count == 0:
        return 0.0, 0.0, 0.0

    left = int(xs.min())
    top = int(ys.min())
    local_x = xs.astype(np.float64) - left
    local_y = ys.astype(np.float64) - top

    xsum = float(np.sum(local_x))
    ysum = float(np.sum(local_y))
    x2sum = float(np.sum(local_x * local_x))
    y2sum = float(np.sum(local_y * local_y))
    xysum = float(np.sum(local_x * local_y))
    n = float(bit_count)
    xm = xsum / n
    ym = ysum / n
    u20 = x2sum / n - xm * xm
    u02 = y2sum / n - ym * ym
    u11 = xysum / n - xm * ym

    # The following block mirrors ImageJ's getEllipseParam() variable names.
    # Keeping those names makes it easier to compare line-by-line with the
    # Java source while debugging GT differences.
    half_pi = 1.5707963267949
    m4 = 4.0 * abs(u02 * u20 - u11 * u11)
    if m4 < 0.000001:
        m4 = 0.000001
    a11 = u02 / m4
    a12 = u11 / m4
    a22 = u20 / m4
    tmp = a11 - a22
    if tmp == 0.0:
        tmp = 0.000001
    theta = 0.5 * math.atan(2.0 * a12 / tmp)
    if theta < 0.0:
        theta += half_pi
    if a12 > 0.0:
        theta += half_pi
    elif a12 == 0.0:
        if a22 > a11:
            theta = 0.0
            tmp = a22
            a22 = a11
            a11 = tmp
        elif a11 != a22:
            theta = half_pi

    sin_theta = math.sin(theta)
    if sin_theta == 0.0:
        sin_theta = 0.000001
    z = a12 * math.cos(theta) / sin_theta
    major = math.sqrt(1.0 / abs(a22 + z))
    minor = math.sqrt(1.0 / abs(a11 - z))
    scale = math.sqrt(bit_count / (math.pi * major * minor))
    major = major * scale * 2.0
    minor = minor * scale * 2.0
    angle = 180.0 * theta / math.pi
    if angle == 180.0:
        angle = 0.0
    if major < minor:
        major, minor = minor, major
    return major, minor, angle


def _imagej_boundary_points(mask: np.ndarray) -> np.ndarray:
    """Trace the selected wand region boundary using Moore-neighbor tracing.

    ImageJ circularity uses ``roi.getLength()`` as perimeter in
    ``Analyzer.saveResults``. For the binary wand region here, tracing the outer
    boundary with 8-neighbor steps reproduces the perimeter used by ImageJ
    closely enough to match the GT rows that were not manually edited.
    """

    ys, xs = np.where(mask)
    if xs.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    # np.where already returns coordinates in row-major order, including for
    # strided masks. Its first point is the same topmost-leftmost pixel.
    start = (int(ys[0]), int(xs[0]))
    directions = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    height, width = mask.shape
    point = start
    backtrack = 4
    boundary = []

    for _ in range(mask.size * 4):
        boundary.append(point)
        found = False
        for offset in range(8):
            idx = (backtrack + 1 + offset) % 8
            dy, dx = directions[idx]
            candidate = (point[0] + dy, point[1] + dx)
            if 0 <= candidate[0] < height and 0 <= candidate[1] < width and mask[candidate]:
                backtrack = (idx + 4) % 8
                point = candidate
                found = True
                break
        if not found or (point == start and len(boundary) > 1):
            break

    return np.asarray([(x, y) for y, x in boundary], dtype=np.float64)


def _imagej_perimeter(boundary_points: np.ndarray) -> float:
    """Length of the wand boundary polygon used for ImageJ circularity."""

    if len(boundary_points) < 2:
        return 0.0
    shifted = np.roll(boundary_points, -1, axis=0)
    return float(np.sum(np.hypot(shifted[:, 0] - boundary_points[:, 0], shifted[:, 1] - boundary_points[:, 1])))


def _imagej_convex_hull_area(mask: np.ndarray) -> float:
    """Return the convex hull area used for ImageJ Solidity.

    Source reference: ``Analyzer.saveResults`` computes:
    ``Solidity = stats.pixelCount / getArea(roi.getConvexHull())``.

    Pixel centers make the hull slightly too small. ImageJ's polygon hull is
    effectively around pixel edges for these filled wand regions, so the hull
    is built from each selected pixel's four corners.
    """

    ys, xs = np.where(mask)
    if xs.size < 3:
        return 0.0

    corners = np.empty((xs.size * 4, 2), dtype=np.float64)
    corners[0::4, 0] = xs - 0.5
    corners[0::4, 1] = ys - 0.5
    corners[1::4, 0] = xs + 0.5
    corners[1::4, 1] = ys - 0.5
    corners[2::4, 0] = xs + 0.5
    corners[2::4, 1] = ys + 0.5
    corners[3::4, 0] = xs - 0.5
    corners[3::4, 1] = ys + 0.5

    try:
        from scipy.spatial import ConvexHull

        return float(ConvexHull(corners).volume)
    except Exception:
        return 0.0


def imagej_shape_measurements_from_frame(image: Image.Image) -> dict[str, float]:
    """Measure one ISez plot frame using the Step 4 ImageJ macro workflow.

    Source reference: ``Step 4 analyze ISez.txt`` does:
    ``run("Set Measurements...", "fit shape invert redirect=None decimal=3")``
    then ``doWand(512, 179)`` and ``run("Measure")`` for each stack slice.

    Source reference: ``Analyzer.saveResults`` writes these shape columns:
    - Circ. = min(1, 4*pi*area/perimeter^2)
    - AR = major/minor
    - Round = minor/major for the current uncalibrated square-pixel data,
      equivalent to ImageJ's 4*area/(pi*major^2) after the area-equalized
      ellipse fit
    - Solidity = pixelCount/convexHullArea
    """

    mask = _imagej_wand_mask(image)
    area = float(np.count_nonzero(mask))
    if area <= 0:
        return {key: 0.0 for key in RESULTS_HEADERS[1:]}

    major, minor, angle = _imagej_ellipse_fit(mask)
    boundary_points = _imagej_boundary_points(mask)
    perimeter = _imagej_perimeter(boundary_points)
    circularity = 0.0 if perimeter <= 0 else min(1.0, 4.0 * math.pi * area / (perimeter * perimeter))
    aspect_ratio = 0.0 if minor <= 0 else major / minor
    roundness = 0.0 if major <= 0 else minor / major
    hull_area = _imagej_convex_hull_area(mask)
    solidity = min(1.0, area / hull_area) if hull_area > 0 else 0.0

    return {
        "Major": round(major, IMAGEJ_RESULTS_DECIMALS),
        "Minor": round(minor, IMAGEJ_RESULTS_DECIMALS),
        "Angle": round(angle, IMAGEJ_RESULTS_DECIMALS),
        "Circ.": round(circularity, IMAGEJ_RESULTS_DECIMALS),
        "AR": round(aspect_ratio, IMAGEJ_RESULTS_DECIMALS),
        "Round": round(roundness, IMAGEJ_RESULTS_DECIMALS),
        "Solidity": round(solidity, IMAGEJ_RESULTS_DECIMALS),
    }


class Step4BatchROITable(BatchSelectionMixin, ttk.Frame):
    """Folder selection table for Step 4 batch ROI review."""

    COLUMNS = ("folder", "status", "outputs")

    def __init__(self, parent, *, on_selection_changed=None):
        super().__init__(parent)
        self.on_selection_changed = on_selection_changed
        self.rows = []
        self._row_by_iid = {}
        self._hide_processed = False
        self._placeholder_iid = "no_visible_folders"
        self._checkbox_images = self._make_checkbox_images()
        self._tree_font = tkfont.nametofont("TkDefaultFont")
        self._heading_font = self._tree_font.copy()
        self._heading_font.configure(weight="bold")

        self._tree_style = "Step4BatchROI.Treeview"
        self._style = ttk.Style(self)
        try:
            self._style.configure(self._tree_style, indent=0)
        except tk.TclError:
            pass

        self.tree = ttk.Treeview(
            self,
            columns=self.COLUMNS,
            show=("tree", "headings"),
            selectmode="none",
            style=self._tree_style,
        )
        self.yscroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.xscroll = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=self.yscroll.set, xscrollcommand=self.xscroll.set)

        self.tree.heading("#0", text="", image=self._checkbox_images["unchecked"], anchor="center", command=self._toggle_all_ready)
        self.tree.heading("folder", text="Folder")
        self.tree.heading("status", text="Status")
        self.tree.heading("outputs", text="Outputs")
        self.tree.column("#0", width=40, minwidth=40, stretch=False, anchor="center")
        self.tree.column("folder", width=520, minwidth=220, stretch=False, anchor="w")
        self.tree.column("status", width=220, minwidth=120, stretch=False, anchor="w")
        self.tree.column("outputs", width=120, minwidth=80, stretch=False, anchor="center")
        self.tree.tag_configure("locked", foreground=COLORS.muted_text)

        self.tree.grid(row=0, column=0, sticky="nsew")
        self.yscroll.grid(row=0, column=1, sticky="ns")
        self.xscroll.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.tree.bind("<Button-1>", self._on_click, add="+")
        self.tree.bind("<Configure>", self._on_tree_configure, add="+")

    def set_rows(self, rows):
        self._replace_rows(rows)
        if self.rows:
            self._fit_columns_to_content()
        self._apply_processed_filter()
        self._refresh_header_checkbox()
        self._notify_selection_changed()

    def set_hide_processed(self, hide_processed):
        self._hide_processed = bool(hide_processed)
        self._apply_processed_filter()
        self._notify_selection_changed()

    def _apply_processed_filter(self):
        self._filter_processed_rows(self._placeholder_iid, "No _flat_LIGHT folders were found.")

    @staticmethod
    def _values_for_row(row):
        values = row.get("values") or {}
        return values.get("folder", ""), values.get("status", ""), values.get("outputs", "")

    def _measure_text(self, text, *, heading=False, padding=18):
        font = self._heading_font if heading else self._tree_font
        key = (heading, str(text or ""), int(padding))
        cache = self.__dict__.setdefault("_text_width_cache", {})
        if key not in cache:
            cache[key] = int(font.measure(key[1])) + key[2]
        return cache[key]

    def _fit_columns_to_content(self):
        self._text_width_cache = {}
        widths = {
            "folder": self._measure_text("Folder", heading=True),
            "status": self._measure_text("Status", heading=True),
            "outputs": self._measure_text("Outputs", heading=True),
        }
        for row in self.rows:
            folder, status, outputs = self._values_for_row(row)
            widths["folder"] = max(widths["folder"], self._measure_text(folder))
            widths["status"] = max(widths["status"], self._measure_text(status))
            widths["outputs"] = max(widths["outputs"], self._measure_text(outputs))
        self.tree.column("folder", width=max(220, widths["folder"]))
        self.tree.column("status", width=max(120, widths["status"]))
        self.tree.column("outputs", width=max(80, widths["outputs"]))
        self._expand_folder_to_view()

    def _on_tree_configure(self, _event=None):
        self._expand_folder_to_view()

    def _expand_folder_to_view(self):
        try:
            view_width = max(1, int(self.tree.winfo_width()))
            checkbox_width = int(self.tree.column("#0", "width"))
            folder_width = int(self.tree.column("folder", "width"))
            status_width = int(self.tree.column("status", "width"))
            outputs_width = int(self.tree.column("outputs", "width"))
        except tk.TclError:
            return
        desired = max(220, view_width - checkbox_width - status_width - outputs_width - 2)
        if desired > folder_width:
            try:
                self.tree.column("folder", width=desired)
            except tk.TclError:
                pass

    def _notify_selection_changed(self):
        callback = getattr(self, "on_selection_changed", None)
        if callback is not None:
            callback(len(self.selected_rows()))


class Step4BatchROISelectionPanel(ttk.Frame):
    """Embedded panel for selecting Step 4 ROI folders to process."""

    SCAN_POLL_MS = 50

    def __init__(self, step_frame, parent, root_dir):
        super().__init__(parent)
        self.step_frame = step_frame
        self.root_dir = Path(root_dir)
        self.table = None
        self.rows = []
        self._scan_summary_counts = None
        self._scan_events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._scan_cancel = None
        self._scan_after_id = None
        self._scan_guard = None
        self._build_ui()
        self._start_scan()

    def _build_ui(self):
        wrapper = ttk.Frame(self, padding=12)
        wrapper.pack(fill="both", expand=True)
        self.filter_row = ttk.Frame(wrapper)
        self.filter_row.pack(side="top", fill="x", pady=(0, 8))
        ttk.Label(self.filter_row, text="Batch ROI", font=("", 12, "bold")).pack(side="left")
        self.hide_processed_var = tk.BooleanVar(master=self, value=True)
        self.hide_processed_check = ttk.Checkbutton(
            self.filter_row,
            text="Hide processed folders",
            variable=self.hide_processed_var,
            command=self._on_hide_processed_changed,
        )
        self.hide_processed_check.pack(side="right", padx=(12, 0))

        run_box = ttk.Frame(wrapper)
        run_box.pack(side="bottom", fill="x", pady=(10, 0))
        self.action_footer = run_box
        self.summary_row = ttk.Frame(run_box)
        self.summary_row.pack(side="top", fill="x", pady=(0, 8))
        self.summary_var = tk.StringVar(value="Scanning folders...")
        self.more_label = ttk.Label(
            self.summary_row, text="", style="AIDaS.Link.TLabel", cursor="hand2",
        )
        self.more_label.pack(side="right", anchor="n", padx=(8, 0))
        self.more_tooltip = HoverToolTip(self.more_label, "")
        self.summary_label = ttk.Label(
            self.summary_row,
            textvariable=self.summary_var,
            width=1,
            wraplength=320,
            anchor="nw",
            justify="left",
        )
        self.summary_label.pack(side="left", fill="x", expand=True)
        self.summary_label.bind("<Configure>", self._resize_summary, add="+")

        action_row = ttk.Frame(run_box)
        action_row.pack(side="bottom", fill="x")
        self.process_button = AppRunButton(
            action_row,
            command=self._process_selected,
        )
        HoverToolTip(self.process_button, "Run ROI analysis for the selected folders.")
        self.process_button.pack(side="right")
        self.process_button.state(["disabled"])
        action_button(action_row, self, "Cancel", self._cancel, "cancel").pack(side="left")

        self.table_host = ttk.Frame(wrapper)
        self.table_host.pack(side="top", fill="both", expand=True)
        self.scan_label = ttk.Label(self.table_host, text="Scanning folders...", anchor="center", justify="center")
        self.scan_label.pack(fill="both", expand=True)

    def _resize_summary(self, event):
        wraplength = max(1, event.width - 4)
        if int(float(self.summary_label.cget("wraplength"))) != wraplength:
            self.summary_label.configure(wraplength=wraplength)

    def _on_hide_processed_changed(self):
        if self.table is not None:
            self.table.set_hide_processed(self.hide_processed_var.get())

    def _start_scan(self):
        self._stop_scan()
        cancelled = self._scan_cancel = threading.Event()
        events = self._scan_events = queue.Queue()
        self.step_frame.status_var.set(f"Scanning Step 4 ROI folders under {self.root_dir}...")
        try:
            worker = threading.Thread(target=self._scan_worker, args=(cancelled, events), daemon=True)
            worker.start()
        except Exception as exc:
            events.put(("error", exc))
        else:
            self._scan_guard = WorkerCompletionGuard(worker)
        self._scan_after_id = self.after(
            self.SCAN_POLL_MS, lambda: self._poll_scan_events(cancelled, events),
        )

    def _scan_worker(self, cancelled=None, events=None):
        cancelled = cancelled if cancelled is not None else self._scan_cancel
        events = events if events is not None else self._scan_events
        try:
            rows, scanned, skipped, access_errors = self.step_frame._scan_batch_roi_folders(
                self.root_dir, cancel_event=cancelled,
            )
        except Exception as exc:
            if cancelled is None or not cancelled.is_set():
                events.put(("error", exc))
            return
        if cancelled is None or not cancelled.is_set():
            events.put(("done", (rows, scanned, skipped, access_errors)))

    def _poll_scan_events(self, cancelled=None, events=None):
        """Deliver scan results on Tk's owning thread."""

        cancelled = cancelled if cancelled is not None else self._scan_cancel
        events = events if events is not None else self._scan_events
        if cancelled is not self._scan_cancel:
            return
        self._scan_after_id = None
        if cancelled is not None and cancelled.is_set():
            return
        try:
            kind, payload = events.get_nowait()
        except queue.Empty:
            if self._scan_guard is not None and self._scan_guard.missing_result():
                kind, payload = "error", RuntimeError("The folder scan stopped without returning a result. Please select another folder.")
            else:
                try:
                    if self.winfo_exists():
                        self._scan_after_id = self.after(
                            self.SCAN_POLL_MS, lambda: self._poll_scan_events(cancelled, events),
                        )
                except tk.TclError:
                    pass
                return

        self._scan_guard = None
        if kind == "error":
            self._scan_failed(payload)
            return
        rows, scanned, skipped, access_errors = payload
        self._scan_done(rows, scanned, skipped, access_errors)

    def _scan_failed(self, exc):
        if not self.winfo_exists():
            return
        self.rows = []
        self._scan_summary_counts = None
        limited = isinstance(exc, DirectoryScanLimitExceeded)
        message = str(exc) if limited else f"Could not scan folders. {exc}"
        self.summary_var.set(message if limited else "Scan failed.")
        if self.table is not None:
            self.table.destroy()
            self.table = None
        try:
            self.scan_label.configure(text=message, wraplength=520)
        except tk.TclError:
            self.scan_label = ttk.Label(
                self.table_host, text=message, wraplength=520,
                anchor="center", justify="center",
            )
            self.scan_label.pack(fill="both", expand=True)
        self.more_label.configure(text="" if limited else "More")
        self.more_tooltip.text = "" if limited else message
        self.step_frame.status_var.set(message if limited else "Batch ROI scan failed.")
        self.process_button.state(["disabled"])

    def _stop_scan(self):
        cancelled = self.__dict__.get("_scan_cancel")
        if cancelled is not None:
            cancelled.set()
        self._scan_cancel = None
        job = self.__dict__.get("_scan_after_id")
        self._scan_after_id = None
        self._scan_guard = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass

    def destroy(self):
        self._stop_scan()
        super().destroy()

    def _show_results_table(self, rows):
        for child in self.table_host.winfo_children():
            try:
                child.destroy()
            except tk.TclError:
                pass
        table = Step4BatchROITable(self.table_host, on_selection_changed=self._on_selection_changed)
        table.set_rows(rows)
        table.set_hide_processed(self.hide_processed_var.get())
        table.pack(fill="both", expand=True)
        self.table = table

    def _on_selection_changed(self, selected):
        if self._scan_summary_counts is None:
            return
        self.summary_var.set(format_batch_summary(**self._scan_summary_counts, selected=selected))
        self.process_button.state(["!disabled"] if selected else ["disabled"])

    def _scan_done(self, rows, scanned, skipped, access_errors):
        if not self.winfo_exists():
            return
        self.rows = rows
        for row in rows:
            try:
                folder_text = os.path.relpath(row["folder"], self.root_dir)
                if folder_text == ".":
                    folder_text = str(self.root_dir)
            except ValueError:
                folder_text = str(row["folder"])
            row["values"] = {
                "folder": folder_text,
                "status": row.get("status", ""),
                "outputs": row.get("outputs", ""),
            }
        ready = sum(1 for row in rows if not row.get("locked"))
        complete = sum(1 for row in rows if row.get("locked"))
        self._scan_summary_counts = dict(
            scanned=scanned, ready=ready, processed=complete,
            skipped=skipped, unavailable=len(access_errors),
        )
        self._show_results_table(rows)
        self.more_label.configure(text="More" if access_errors else "")
        self.more_tooltip.text = skipped_directories_warning(access_errors) if access_errors else ""
        self.step_frame.status_var.set("Batch ROI scan complete. Select folders to process.")

    def _process_selected(self):
        if self.table is None:
            return
        rows = self.table.selected_rows()
        if not rows:
            messagebox.showwarning("Batch ROI", "Select at least one ready folder.", parent=self)
            return
        self.step_frame._start_batch_roi_from_rows(rows)

    def _cancel(self):
        notify_workflow_cancelled(self, 4)
        self.step_frame._close_batch_roi_panel(restore_previous=True)


def _cancel_tk_plot_jobs(canvas) -> None:
    widget = canvas.get_tk_widget()
    for name in ("_idle_draw_id", "_event_loop_id"):
        job = getattr(canvas, name, None)
        if job is not None:
            try:
                widget.after_cancel(job)
            except tk.TclError:
                pass
            setattr(canvas, name, None)


def _load_roi_inclusion_icons(owner):
    return {
        "Include": load_ctk_image(owner, "flat-color-icons--checkmark.png"),
        "Exclude": load_ctk_image(owner, "flat-color-icons--cancel.png"),
    }


def _update_roi_inclusion_button(button, icons, *, excluded: bool, enabled: bool) -> None:
    text = "Include" if excluded else "Exclude"
    state = "normal" if enabled else "disabled"
    if button.cget("text") != text:
        button.set_variant("primary" if excluded else "exclude")
        button.configure(text=text, image=icons[text], state=state)
    elif button.cget("state") != state:
        button.configure(state=state)


class Step4ProfileZoomDialog(ctk.CTkToplevel):
    """Focused profile editor for browsing and reviewing an OCT image's ROIs."""

    CROSSHAIR_COLOR = "#7c3aed"
    CONTEXT_SAMPLES = 20
    NAVIGATION_FEEDBACK_MS = 120

    def __init__(
        self,
        owner,
        *,
        roi_index: int,
        roi_suffix: str,
        profile: np.ndarray,
        start: float | int | None,
        end: float | int | None,
        on_preview,
        on_apply,
        on_save,
        on_close,
        saved_bounds: tuple[float | int, float | int] | None = None,
        adjust_bounds: bool = True,
        saved_adjust_bounds: bool | None = None,
        navigation_indices: list[int] | None = None,
        on_navigate=None,
        on_foveola=None,
        foveola_after_index: int | None = None,
        requires_confirmation: bool = False,
        review_required: bool = False,
        excluded: bool = False,
        can_change_exclusion: bool = False,
        read_only: bool = False,
        on_set_excluded=None,
        source_folder: str = "",
    ):
        super().__init__(owner)
        self.withdraw()
        apply_app_icon_to(self)
        self._apply_aidas_theme()
        self.roi_index = int(roi_index)
        self.profile = np.asarray(profile, dtype=np.float64).reshape(-1)
        if self.profile.size < 2:
            self.destroy()
            raise ValueError("The selected ROI profile is too short to revise.")

        self._on_preview_callback = on_preview
        self._on_apply_callback = on_apply
        self._on_save_callback = on_save
        self._on_close_callback = on_close
        self._on_navigate_callback = on_navigate
        self._on_foveola_callback = on_foveola
        self._on_set_excluded_callback = on_set_excluded
        self._requires_confirmation = bool(requires_confirmation or review_required)
        self._review_required = review_required
        self._excluded = excluded
        self._can_change_exclusion = can_change_exclusion
        self._read_only = read_only
        self._foveola_after_index = foveola_after_index
        self._navigation_indices = sorted(set(navigation_indices or [self.roi_index]))
        self._profile_drafts = {}
        self._roi_suffix = str(roi_suffix)
        self._source_folder_label = (
            source_folder.upper() if source_folder.casefold() in {"nasal", "temporal"} else source_folder
        )
        self._closing = False
        self._drag_boundary = None
        self._drag_view = None
        self._context_window = None
        self._set_profile_selection(start, end, saved_bounds, adjust_bounds, saved_adjust_bounds)
        self._actions_busy = False

        self._update_profile_title()
        try:
            self.transient(owner.winfo_toplevel())
        except tk.TclError:
            pass
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _event: self.close())

        self.measurement_vars = {
            name: tk.StringVar(value="--") for name in RESULTS_HEADERS[1:]
        }

        instructions = ttk.Frame(self, padding=(10, 9, 10, 5), style="ProfileZoom.TFrame")
        instructions.pack(fill="x")
        self.instructions_label = ttk.Label(
            instructions,
            style="ProfileZoom.TLabel",
            justify="left",
            wraplength=860,
        )
        self.instructions_label.pack(side="left", fill="x", expand=True)

        heading = "Ellipse fitting measurements"
        if self._source_folder_label:
            heading = f"{self._source_folder_label} \u2014 {heading}"
        measurements = ttk.LabelFrame(self, text=heading, padding=(8, 4, 8, 7),
                                      style="ProfileZoom.TLabelframe")
        measurements.pack(fill="x", padx=10, pady=(0, 5))
        for column, name in enumerate(RESULTS_HEADERS[1:]):
            measurements.columnconfigure(column, weight=1, uniform="step4_measurement")
            label = ROI_MEASUREMENT_LABELS.get(name, name)
            ttk.Label(measurements, text=label, anchor="center", style="ProfileZoom.TLabel").grid(
                row=0,
                column=column,
                sticky="ew",
                padx=3,
            )
            ttk.Label(
                measurements,
                textvariable=self.measurement_vars[name],
                style="ProfileZoom.TLabel",
                anchor="center",
            ).grid(row=1, column=column, sticky="ew", padx=3, pady=(2, 0))
        footer = ttk.Frame(self, padding=(10, 5, 10, 10), style="ProfileZoom.TFrame")
        footer.pack(side="bottom", fill="x")
        navigation = ttk.Frame(footer, style="ProfileZoom.TFrame")
        navigation.pack(pady=(0, 10))
        self.previous_plot_button = AppButton(
            navigation, text="Previous", width=112, variant="primary",
            raised=True,
            image=load_ctk_image(self, "flat-color-icons--left.png", size=20),
            compound="left", anchor="center",
            bg_color=COLOR_PAIRS["surface_elevated"],
            command=lambda: self._navigate_profile(-1),
        )
        self.previous_plot_button.pack(side="left")
        self.plot_number_label = ttk.Label(
            navigation, text=f"ROI {roi_suffix}", anchor="center", width=12,
            style="ProfileZoom.TLabel",
        )
        self.plot_number_label.pack(side="left", padx=12)
        self._forward_icon = load_ctk_image(self, "flat-color-icons--right.png", size=20)
        self.next_plot_button = AppButton(
            navigation, text="Next", width=112, variant="primary",
            raised=True,
            image=self._forward_icon, compound="right", anchor="center",
            bg_color=COLOR_PAIRS["surface_elevated"],
            command=lambda: self._navigate_profile(1),
        )
        self.next_plot_button.pack(side="left")
        actions = ttk.Frame(footer, style="ProfileZoom.TFrame")
        actions.pack(anchor="e")
        self._roi_inclusion_icons = _load_roi_inclusion_icons(self)
        self.exclusion_button = action_button(
            actions, self, "Exclude", self._toggle_exclusion, None,
            variant="exclude", image=self._roi_inclusion_icons["Exclude"],
            width=112, bg_color=COLOR_PAIRS["surface_elevated"],
            tooltip="Exclude leaves this ROI blank in Excel. Choose Include to restore it.",
        )
        self.exclusion_button.grid(row=0, column=0, padx=(0, 6))
        self.save_button = action_button(
            actions, self, "Save and Exit", self._save, None,
            image=load_ctk_image(self, "ic--baseline-save.png"),
            variant="success", width=132, bg_color=COLOR_PAIRS["surface_elevated"],
        )
        self.save_button.grid(row=0, column=1, padx=(0, 6))
        self.apply_button = action_button(
            actions, self, "Apply", self._apply, None,
            variant="primary", width=112, bg_color=COLOR_PAIRS["surface_elevated"],
        )
        self._cancel_icon = close_icon(self, size=18)
        self.cancel_button = action_button(
            actions, self, "Cancel", self.close, None, variant="danger", image=self._cancel_icon,
            width=104, bg_color=COLOR_PAIRS["surface_elevated"],
        )
        self.cancel_button.grid(row=0, column=3)
        self._update_review_controls()
        self._update_action_states()

        chart_frame = ttk.Frame(self, style="ProfileZoom.TFrame")
        chart_frame.pack(fill="both", expand=True, padx=10)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self.figure = Figure(figsize=(8.8, 5.0), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.09, right=0.97, bottom=0.12, top=0.95)
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        self._draw_profile()
        self._refresh_measurements()
        self._motion_cid = self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._leave_cid = self.canvas.mpl_connect("axes_leave_event", self._on_axes_leave)
        self._press_cid = self.canvas.mpl_connect("button_press_event", self._on_press)
        self._release_cid = self.canvas.mpl_connect("button_release_event", self._on_release)

        self._size_and_center_on_active_screen()
        self._bind_profile_navigation_keys()
        self.after_idle(self._focus_window)

    def _bind_profile_navigation_keys(self) -> None:
        """Handle editor shortcuts before canvas or child-control key bindings."""
        self._profile_navigation_key_tag = f"AIDaSProfileNavigation{self._w}"
        for sequence in ("<Left>", "<Right>"):
            self.bind_class(self._profile_navigation_key_tag, sequence, self._on_profile_navigation_key)
        for sequence in ("<Return>", "<space>"):
            self.bind_class(self._profile_navigation_key_tag, sequence, self._on_plot_include_key)

        def visit(widget):
            if widget is not self and isinstance(widget, tk.Toplevel):
                return
            widget.bindtags((self._profile_navigation_key_tag, *widget.bindtags()))
            for child in widget.winfo_children():
                visit(child)

        visit(self)

    def _on_profile_navigation_key(self, event) -> str:
        self._navigate_profile(1 if event.keysym == "Right" else -1)
        return "break"

    def _on_plot_include_key(self, event) -> str | None:
        if self._excluded and event.widget is self.canvas.get_tk_widget() and self._allows_exclusion_changes():
            self._toggle_exclusion()
            return "break"
        return None

    def destroy(self) -> None:
        self._closing = True
        canvas = self.__dict__.get("canvas")
        if canvas is not None:
            _cancel_tk_plot_jobs(canvas)
        for name in ("_navigation_load_after_id", "_navigation_release_after_id"):
            job = self.__dict__.pop(name, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
        self._release_navigation_feedback()
        tag = self.__dict__.pop("_profile_navigation_key_tag", None)
        if tag is not None:
            for sequence in ("<Left>", "<Right>", "<Return>", "<space>"):
                try:
                    self.unbind_class(tag, sequence)
                except tk.TclError:
                    pass
        super().destroy()

    def _update_navigation(self) -> None:
        indices = self._navigation_indices
        previous = any(index < self.roi_index for index in indices)
        following = any(index > self.roi_index for index in indices)
        review_required = self.__dict__.get("_review_required", False)
        enabled = not self._actions_busy and self._on_navigate_callback is not None
        self.previous_plot_button.state(["!disabled"] if enabled and previous else ["disabled"])
        self.next_plot_button.state(["!disabled"] if enabled and following else ["disabled"])
        self.plot_number_label.configure(text=f"ROI {self._roi_suffix}")
        button = self.__dict__.get("cancel_button")
        if button is not None:
            foveola_action = (
                not review_required
                and self.__dict__.get("_on_foveola_callback") is not None
                and self.roi_index == self.__dict__.get("_foveola_after_index")
            )
            text = "Now do foveola" if foveola_action else "Cancel"
            if button.cget("text") != text:
                button.set_variant("success" if foveola_action else "danger")
                button.configure(
                    text=text, command=self._continue_to_foveola if foveola_action else self.close,
                    width=156 if foveola_action else 104,
                    image=self._forward_icon if foveola_action else self._cancel_icon,
                    compound="right" if foveola_action else "left",
                )
            button.state(["disabled"] if self._actions_busy else ["!disabled"])

    def _continue_to_foveola(self) -> None:
        """Dismiss the final peripheral review and select the manual fovea."""
        if self._actions_busy or self._closing:
            return
        callback = self.__dict__.get("_on_foveola_callback")
        if callback is None or self.roi_index != self.__dict__.get("_foveola_after_index"):
            return
        self.close()
        callback()

    def _navigate_profile(self, direction: int) -> None:
        if self._closing or self._actions_busy or self._on_navigate_callback is None:
            return
        candidates = [index for index in self._navigation_indices
                      if (index - self.roi_index) * direction > 0]
        if not candidates:
            return
        target = min(candidates) if direction > 0 else max(candidates)
        self._release_navigation_feedback()
        token = self._navigation_feedback_token = object()
        button = self.next_plot_button if direction > 0 else self.previous_plot_button
        self._navigation_feedback_button = button
        self._navigation_feedback_started = time.monotonic()
        self._actions_busy = True
        button.set_pressed(True)
        self._update_action_states()
        try:
            # Yield to Tk so the pressed button is painted before profile work.
            self._navigation_load_after_id = self.after_idle(
                lambda: self._perform_profile_navigation(target, token),
            )
        except tk.TclError:
            self._actions_busy = False
            self._release_navigation_feedback(token)
            if not self._closing:
                self._update_action_states()

    def _can_confirm_and_advance(self) -> bool:
        return (
            self._on_navigate_callback is not None
            and self.roi_index + 1 in self._navigation_indices
        )

    def _release_navigation_feedback(self, token=None) -> None:
        if token is not None and token is not self.__dict__.get("_navigation_feedback_token"):
            return
        job = self.__dict__.pop("_navigation_release_after_id", None)
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        button = self.__dict__.pop("_navigation_feedback_button", None)
        self.__dict__.pop("_navigation_feedback_token", None)
        if button is not None:
            try:
                button.set_pressed(False)
            except tk.TclError:
                pass

    def _perform_profile_navigation(self, target: int, token) -> None:
        if self._closing or token is not self.__dict__.get("_navigation_feedback_token"):
            return
        self._navigation_load_after_id = None
        loaded = False
        try:
            self.update_idletasks()
            if self._closing or token is not self.__dict__.get("_navigation_feedback_token"):
                return
            options = self._on_navigate_callback(target)
            if options is not None and not self._closing:
                self._load_profile(**options)
                # Finish painting the destination before releasing the button.
                self.canvas.draw()
                loaded = True
        finally:
            self._actions_busy = False
            if not self._closing:
                self._update_action_states()
            if not loaded or self._closing:
                self._release_navigation_feedback(token)
            elif token is self.__dict__.get("_navigation_feedback_token"):
                elapsed = (time.monotonic() - self._navigation_feedback_started) * 1000
                remaining = max(0, int(self.NAVIGATION_FEEDBACK_MS - elapsed))
                if remaining:
                    self._navigation_release_after_id = self.after(
                        remaining, lambda: self._release_navigation_feedback(token),
                    )
                else:
                    self._release_navigation_feedback(token)

    def _load_profile(
        self, *, roi_index, roi_suffix, profile, start, end,
        saved_bounds=None, adjust_bounds=True, saved_adjust_bounds=None,
        requires_confirmation=False, review_required=False,
        excluded=False, can_change_exclusion=False, read_only=False,
    ) -> None:
        """Replace the displayed ROI while retaining unapplied edits for browsing."""
        self._profile_drafts[self.roi_index] = {
            "bounds": (self._start, self._end),
            "applied_bounds": self._applied_bounds,
            "saved_bounds": self._saved_bounds,
            "adjust_bounds": self._adjust_bounds,
            "applied_adjust_bounds": self._applied_adjust_bounds,
            "saved_adjust_bounds": self._saved_adjust_bounds,
            "requires_confirmation": self.__dict__.get("_requires_confirmation", False),
            "pending_boundary_samples": self.__dict__.get("_pending_boundary_samples"),
        }
        self.roi_index = int(roi_index)
        self._roi_suffix = str(roi_suffix)
        self.profile = np.asarray(profile, dtype=np.float64).reshape(-1)
        self._set_profile_selection(start, end, saved_bounds, adjust_bounds, saved_adjust_bounds)
        self._requires_confirmation = bool(requires_confirmation or review_required)
        self._review_required = review_required
        self._excluded = excluded
        self._can_change_exclusion = can_change_exclusion
        self._read_only = read_only
        draft = self._profile_drafts.get(self.roi_index)
        if draft is not None:
            self._start, self._end = draft["bounds"]
            self._applied_bounds = draft["applied_bounds"]
            self._saved_bounds = draft["saved_bounds"]
            self._adjust_bounds = draft["adjust_bounds"]
            self._applied_adjust_bounds = draft["applied_adjust_bounds"]
            self._saved_adjust_bounds = draft["saved_adjust_bounds"]
            self._requires_confirmation = draft["requires_confirmation"] or review_required
            self._pending_boundary_samples = draft["pending_boundary_samples"]
        self._drag_boundary = self._drag_view = self._context_window = None
        self.canvas.get_tk_widget().configure(cursor="")
        self._update_profile_title()
        self._draw_profile()
        self._refresh_measurements()
        self._update_review_controls()
        self._update_navigation()

    def _update_profile_title(self) -> None:
        title = " \u2014 ".join(filter(None, (
            "ROI Profile Editor", self.__dict__.get("_source_folder_label"), f"ROI {self._roi_suffix}",
        )))
        self.title(title)
        title_bar = getattr(self, "_aidas_dialog_title_bar", None)
        if title_bar is not None:
            title_bar.set_title(title)

    def _set_profile_selection(self, start, end, saved_bounds, adjust_bounds, saved_adjust_bounds) -> None:
        self._pending_boundary_samples = None
        if start is None or end is None:
            self._pending_boundary_samples = tuple(
                _clamp_profile_index(sample, self.profile.size)
                for sample in (start, end) if sample is not None
            )
            # The full plot is visible while the user chooses the boundaries.
            start, end, adjust_bounds = 1, self.profile.size, False
        self._start, self._end = _updated_profile_bounds(
            start, end, boundary="end", sample=max(float(start), float(end)),
            n_points=self.profile.size,
        )
        self._applied_bounds = (self._start, self._end)
        self._saved_bounds = self._applied_bounds if saved_bounds is None else tuple(
            sorted(_clamp_profile_index(value, self.profile.size) for value in saved_bounds)
        )
        self._adjust_bounds = self._applied_adjust_bounds = bool(adjust_bounds)
        self._saved_adjust_bounds = self._adjust_bounds if saved_adjust_bounds is None else bool(saved_adjust_bounds)

    def _update_review_controls(self) -> None:
        samples = self._pending_boundary_samples
        if self._excluded:
            instructions = "Excluded from Excel."
            if self._allows_exclusion_changes():
                instructions += " Include this ROI to edit its boundaries."
        elif self._read_only:
            instructions = "This plot was omitted from the saved stack."
        elif self._review_required:
            if samples is None:
                instructions = (
                    "Needs review. Check the blue Start and red End lines. "
                    "Confirm them as shown if they look right, or drag either line to adjust it."
                )
            elif samples:
                instructions = "Needs review. Select the second boundary on the plot, then confirm."
            else:
                instructions = "Needs review. Select the Start and End points on the plot, then confirm."
        elif samples is not None:
            instructions = (
                "Select the second boundary on the plot."
                if samples else "Select the Start and End points on the plot."
            )
        else:
            instructions = (
                "Click the exact profile position you want to move the closest boundary, or "
                "drag the blue Start or red End line."
            )
        style = "ProfileZoom.Review.TLabel" if self._review_required and not self._excluded else "ProfileZoom.TLabel"
        self.instructions_label.configure(text=instructions, style=style)
        if self._review_required:
            self.save_button.configure(
                text="Confirm and Next" if self._can_confirm_and_advance() else "Confirm and Close",
                width=164,
            )
            self.apply_button.grid_forget()
        else:
            self.save_button.configure(text="Save and Exit", width=132)
            self.apply_button.grid(row=0, column=2, padx=(0, 6))

    def _allows_exclusion_changes(self) -> bool:
        return (
            self._can_change_exclusion and not self._read_only
            and self._on_set_excluded_callback is not None
        )

    def _toggle_exclusion(self) -> None:
        if self._closing or self._actions_busy or not self._allows_exclusion_changes():
            return
        self._excluded = self._on_set_excluded_callback(self.roi_index, not self._excluded)
        if not self._closing:
            self._drag_boundary = self._drag_view = None
            self._update_exclusion_overlay()
            self.canvas.get_tk_widget().configure(cursor="")
            self.canvas.draw_idle()
            self._update_review_controls()
            self._update_action_states()

    def _size_and_center_on_active_screen(self) -> None:
        bounds = work_area_bounds(self)
        dpi_scale = max(0.75, float(self.winfo_fpixels("1i")) / 96.0)
        width, height, x, y = _profile_zoom_window_geometry(bounds, dpi_scale)
        logical_width, logical_height = logical_window_size(self, width, height)
        minimum_width, minimum_height = logical_window_size(
            self,
            min(width, round(680 * dpi_scale)),
            min(height, round(500 * dpi_scale)),
        )
        self.minsize(minimum_width, minimum_height)
        self.geometry(f"{logical_width}x{logical_height}{x:+d}{y:+d}")
        self.deiconify()
        synchronize_window_chrome(
            self,
            background=COLOR_PAIRS["window_chrome"],
            foreground=COLOR_PAIRS["text"],
            border=COLOR_PAIRS["window_chrome"],
        )

    def _focus_window(self) -> None:
        try:
            self.deiconify()
            self.lift()
            self.focus_force()
        except tk.TclError:
            pass

    @staticmethod
    def _format_intensity(value: float) -> str:
        return "nan" if not np.isfinite(value) else f"{value:.4f}"

    def _draw_profile(self) -> None:
        from matplotlib.patches import Rectangle

        self.ax.clear()
        palette = _theme_matplotlib_figure(self.figure, self.ax)
        palette["figure"] = COLORS.surface_elevated
        self.figure.set_facecolor(palette["figure"])
        self._refresh_plot_data()
        folder_label = self.__dict__.get("_source_folder_label")
        if folder_label:
            self.ax.text(
                0.015, 0.975, folder_label, transform=self.ax.transAxes,
                ha="left", va="top", fontsize=10, weight="bold", color=palette["text"],
                bbox={"boxstyle": "round,pad=0.25", "facecolor": palette["axes"],
                      "edgecolor": palette["border"], "alpha": 0.95},
                zorder=9,
            )
        (self._boundary_curve,) = self.ax.plot(
            self._plot_data["x"],
            self._plot_data["y"],
            color=palette["line"],
            linewidth=MATLAB_DATA_LINE_WIDTH,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4,
        )
        (self._baseline_line,) = self.ax.plot(
            self._plot_data["baseline_x"],
            self._plot_data["baseline_y"],
            color=palette["line"],
            linewidth=MATLAB_DATA_LINE_WIDTH,
            solid_capstyle="round",
            zorder=4,
        )
        (self._context_curve,) = self.ax.plot(
            self._context_x,
            self._context_y,
            color=palette["muted"],
            linewidth=1.25,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )
        plotted_start, plotted_end = self._displayed_profile_bounds()
        self._start_line = self.ax.axvline(
            plotted_start,
            color=palette["primary"],
            linewidth=1.8,
            label="Start",
            picker=7,
            zorder=4,
        )
        self._end_line = self.ax.axvline(
            plotted_end,
            color=palette["danger"],
            linewidth=1.8,
            label="End",
            picker=7,
            zorder=4,
        )
        samples = self.__dict__.get("_pending_boundary_samples")
        if samples is not None:
            self._boundary_curve.set_visible(False)
            self._baseline_line.set_visible(False)
            self._end_line.set_visible(False)
            self._start_line.set_visible(bool(samples))
            if samples:
                self._start_line.set_xdata([samples[0]] * 2)
        self._crosshair_x = self.ax.axvline(
            self._view_left,
            color=self.CROSSHAIR_COLOR,
            linewidth=0.85,
            linestyle="--",
            visible=False,
            zorder=5,
        )
        self._crosshair_y = self.ax.axhline(
            0.0,
            color=self.CROSSHAIR_COLOR,
            linewidth=0.85,
            linestyle="--",
            visible=False,
            zorder=5,
        )
        self._hover_annotation = self.ax.annotate(
            "",
            xy=(self._view_left, 0.0),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=9,
            color=palette["text"],
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": palette["axes"],
                "edgecolor": self.CROSSHAIR_COLOR,
                "alpha": 0.94,
            },
            visible=False,
            zorder=6,
        )

        self._set_normalized_plot_limits()
        self.ax.set_xlabel("Profile position (1-based sample)")
        self.ax.set_ylabel("Normalized intensity")
        self.ax.grid(True, color=palette["grid"], linewidth=0.55, alpha=0.75)
        if samples is None or samples:
            handles = [self._start_line, self._end_line] if samples is None else [self._start_line]
            legend = self.ax.legend(handles=handles, loc="upper right")
            legend.get_frame().set_facecolor(palette["axes"])
            legend.get_frame().set_edgecolor(palette["border"])
            for label in legend.get_texts():
                label.set_color(palette["text"])
        self._exclusion_shade = self.ax.add_artist(Rectangle(
            (0, 0), 1, 1, transform=self.ax.transAxes, facecolor=palette["axes"],
            edgecolor="none", alpha=0.78, zorder=7,
        ))
        self._exclusion_title = self.ax.text(
            0.5, 0.5, "Excluded", transform=self.ax.transAxes, ha="center", va="center",
            fontsize=30, weight="bold", color=palette["text"], zorder=8,
        )
        self._include_hint = self.ax.annotate(
            "Click the plot to include this ROI", xy=(0.5, 0.5), xycoords="axes fraction",
            xytext=(0, -22), textcoords="offset points", ha="center", va="top",
            fontsize=11, color=palette["text"], zorder=8,
        )
        self._update_exclusion_overlay()
        try:
            self.canvas.get_tk_widget().configure(background=palette["figure"], highlightthickness=0)
        except tk.TclError:
            pass
        self.canvas.draw()

    def _update_exclusion_overlay(self) -> None:
        excluded = self.__dict__.get("_excluded", False)
        self._exclusion_shade.set_visible(excluded)
        self._exclusion_title.set_visible(excluded)
        self._include_hint.set_visible(excluded and self._allows_exclusion_changes())
        if excluded:
            self._set_crosshair_visible(False)

    def _apply_aidas_theme(self) -> None:
        """Keep the editor body distinct from the shared window caption."""

        self.configure(fg_color=COLOR_PAIRS["surface_elevated"])
        style = ttk.Style(self)
        background = COLORS.surface_elevated
        style.configure("ProfileZoom.TFrame", background=background)
        style.configure("ProfileZoom.TLabel", background=background, foreground=COLORS.text)
        style.configure("ProfileZoom.Review.TLabel", background=background, foreground=COLORS.warning)
        style.configure("ProfileZoom.TLabelframe", background=background)
        style.configure("ProfileZoom.TLabelframe.Label", background=background, foreground=COLORS.text)
        if getattr(self, "figure", None) is not None:
            self._draw_profile()

    def _update_closed_boundary(self) -> None:
        self._refresh_plot_data()
        plotted_start, plotted_end = self._displayed_profile_bounds()
        self._start_line.set_xdata([plotted_start, plotted_start])
        self._end_line.set_xdata([plotted_end, plotted_end])
        self._boundary_curve.set_data(self._plot_data["x"], self._plot_data["y"])
        self._baseline_line.set_data(
            self._plot_data["baseline_x"], self._plot_data["baseline_y"],
        )
        self._context_curve.set_data(self._context_x, self._context_y)
        self._set_normalized_plot_limits()
        self._set_crosshair_visible(False)

    def _refresh_plot_data(self) -> None:
        if self.__dict__.get("_pending_boundary_samples") is not None:
            self._view_left, self._view_right = 1, self.profile.size
            self._context_window = (0, self.profile.size + 1)
            self._context_x = np.arange(1, self.profile.size + 1, dtype=np.float64)
            finite = self.profile[np.isfinite(self.profile)]
            minimum = finite.min() if finite.size else 0.0
            spread = finite.max() - minimum if finite.size else 0.0
            self._context_y = (
                ((self.profile - minimum) / spread) * 100.0 if spread > np.finfo(np.float64).eps
                else np.zeros_like(self.profile)
            )
            self._plot_data = {
                "x": self._context_x, "y": self._context_y,
                "baseline_x": np.array([]), "baseline_y": np.array([]),
                "adjusted_start": self._start, "adjusted_end": self._end,
                "center": (self._view_right + self._view_left) / 2,
            }
            return
        self._plot_data = _profile_selection_plot_data(
            self.profile, self._start, self._end, adjust_bounds=self._adjust_bounds,
        )
        full_profile = self.__dict__.get("_review_required", False)
        if full_profile:
            left, right = 0, self.profile.size + 1
        else:
            center = float(self._plot_data["center"])
            window = getattr(self, "_context_window", None)
            left, right = window if window is not None else (
                center - MATLAB_ISEZ_X_HALF_WIDTH, center + MATLAB_ISEZ_X_HALF_WIDTH,
            )
            left = min(left, min(self._start, int(self._plot_data["adjusted_start"])) - self.CONTEXT_SAMPLES)
            right = max(right, max(self._end, int(self._plot_data["adjusted_end"])) + self.CONTEXT_SAMPLES)
        self._context_window = (left, right)
        self._view_left = max(1, math.ceil(left))
        self._view_right = min(self.profile.size, math.floor(right))
        self._context_x = np.arange(self._view_left, self._view_right + 1, dtype=np.float64)
        values = self.profile[self._view_left - 1:self._view_right]
        minimum = float(self._plot_data["min_intensity"])
        denominator = float(self._plot_data["max_intensity"]) - minimum
        if full_profile and abs(denominator) < np.finfo(np.float64).eps:
            finite = values[np.isfinite(values)]
            if finite.size:
                denominator = float(np.ptp(finite))
        self._context_y = (
            np.zeros_like(values, dtype=np.float64) if abs(denominator) < np.finfo(np.float64).eps
            else ((values - minimum) / denominator) * 100.0
        )

    def _set_normalized_plot_limits(self) -> None:
        drag_view = getattr(self, "_drag_view", None)
        if self._drag_boundary is not None and drag_view is not None:
            x_limits, y_limits, aspect = drag_view
            self.ax.set_xlim(*x_limits)
            self.ax.set_ylim(*y_limits)
            self.ax.set_box_aspect(aspect)
            return
        center = float(self._plot_data["center"])
        window = getattr(self, "_context_window", None)
        left, right = window if window is not None else (
            center - MATLAB_ISEZ_X_HALF_WIDTH, center + MATLAB_ISEZ_X_HALF_WIDTH,
        )
        y_min, y_max = MATLAB_ISEZ_Y_LIMITS
        xs = np.concatenate((self._plot_data["x"], self._plot_data["baseline_x"]))
        curve_x = np.asarray(self._plot_data["x"], dtype=np.float64)
        curve_y = np.asarray(self._plot_data["y"], dtype=np.float64)
        baseline_x = np.asarray(self._plot_data["baseline_x"], dtype=np.float64)
        endpoints = baseline_x[np.isfinite(baseline_x)]
        selected = np.isfinite(curve_x) & np.isfinite(curve_y)
        if endpoints.size:
            selected &= (curve_x >= np.min(endpoints)) & (curve_x <= np.max(endpoints))
        # Review needs the surrounding trace. Confirmed plots focus on the selected ROI.
        visible_y = self._context_y if self.__dict__.get("_review_required", False) else curve_y[selected]
        ys = np.concatenate((visible_y, self._plot_data["baseline_y"]))
        finite_x, finite_y = xs[np.isfinite(xs)], ys[np.isfinite(ys)]
        if finite_x.size:
            left -= max(0, math.ceil((left - float(np.min(finite_x)) + 1) / MATLAB_ISEZ_X_TICK_STEP)) * MATLAB_ISEZ_X_TICK_STEP
            right += max(0, math.ceil((float(np.max(finite_x)) + 1 - right) / MATLAB_ISEZ_X_TICK_STEP)) * MATLAB_ISEZ_X_TICK_STEP
        if finite_y.size:
            padding = MATLAB_ISEZ_Y_TICK_STEP / 4
            y_min = min(y_min, math.floor((float(np.min(finite_y)) - padding) / MATLAB_ISEZ_Y_TICK_STEP) * MATLAB_ISEZ_Y_TICK_STEP)
            y_max = max(y_max, math.ceil((float(np.max(finite_y)) + padding) / MATLAB_ISEZ_Y_TICK_STEP) * MATLAB_ISEZ_Y_TICK_STEP)
        x_tick, y_tick = MATLAB_ISEZ_X_TICK_STEP, MATLAB_ISEZ_Y_TICK_STEP
        while (right - left) / x_tick > 10:
            x_tick *= 2
        while (y_max - y_min) / y_tick > 10:
            y_tick *= 2
        self.ax.set_xticks(np.arange(left, right + x_tick / 100, x_tick))
        self.ax.set_yticks(np.arange(y_min, y_max + y_tick / 100, y_tick))
        self.ax.set_xlim(left, right)
        self.ax.set_ylim(y_min, y_max)
        # Keep the MATLAB frame's proportions independent of data ranges;
        # changing normalization must never resize the axes into a thin strip.
        self.ax.set_box_aspect(IMAGEJ_PLOT_BOX_ASPECT)

    def _normalized_sample_intensity(self, sample: int) -> float | None:
        indices = np.flatnonzero(self._context_x == sample)
        if not indices.size:
            return None
        value = float(self._context_y[indices[0]])
        return value if np.isfinite(value) else None

    def _refresh_measurements(self) -> None:
        if self.__dict__.get("_pending_boundary_samples") is not None:
            for variable in self.measurement_vars.values():
                variable.set("--")
            return
        try:
            values = self._on_preview_callback(
                self.roi_index, self._start, self._end, adjust_bounds=self._adjust_bounds,
            )
            for name in RESULTS_HEADERS[1:]:
                self.measurement_vars[name].set(f"{float(values[name]):.3f}")
        except Exception:
            for variable in self.measurement_vars.values():
                variable.set("--")

    def _set_crosshair_visible(self, visible: bool) -> None:
        self._crosshair_x.set_visible(visible)
        self._crosshair_y.set_visible(visible)
        self._hover_annotation.set_visible(visible)

    def _on_motion(self, event) -> None:
        if self._actions_busy or self._closing:
            return
        if self.__dict__.get("_excluded", False):
            cursor = "hand2" if event.inaxes is self.ax and self._allows_exclusion_changes() else ""
            self.canvas.get_tk_widget().configure(cursor=cursor)
            return
        if self._drag_boundary is not None:
            if event.inaxes is not self.ax or event.xdata is None:
                return
            sample, _intensity = _nearest_profile_sample(self.profile, event.xdata)
            self._move_boundary(self._drag_boundary, sample, refresh_measurements=False)
            try:
                self.canvas.get_tk_widget().configure(cursor="sb_h_double_arrow")
            except tk.TclError:
                pass
            self.canvas.draw_idle()
            return
        if event.inaxes is not self.ax or event.xdata is None:
            self._on_axes_leave(event)
            return
        sample, _intensity = _nearest_profile_sample(self.profile, event.xdata)
        intensity = self._normalized_sample_intensity(sample)
        if intensity is None:
            self._on_axes_leave(event)
            return

        self._crosshair_x.set_xdata([sample, sample])
        self._crosshair_y.set_ydata([intensity, intensity])
        self._hover_annotation.xy = (sample, intensity)
        self._hover_annotation.set_text(
            f"Position: {sample}\nNormalized intensity: {self._format_intensity(intensity)}"
        )
        midpoint = (self._view_left + self._view_right) / 2.0
        self._hover_annotation.set_position((-12, 12) if sample > midpoint else (12, 12))
        self._hover_annotation.set_horizontalalignment("right" if sample > midpoint else "left")
        self._set_crosshair_visible(True)
        hovered_boundary = self._boundary_at_event(event)
        if hovered_boundary is None:
            cursor = "crosshair"
        else:
            cursor = "sb_h_double_arrow"
        try:
            self.canvas.get_tk_widget().configure(cursor=cursor)
        except tk.TclError:
            pass
        self.canvas.draw_idle()

    def _on_axes_leave(self, _event) -> None:
        if self._closing or self._drag_boundary is not None:
            return
        self._set_crosshair_visible(False)
        try:
            self.canvas.get_tk_widget().configure(cursor="")
        except tk.TclError:
            pass
        self.canvas.draw_idle()

    def _displayed_profile_bounds(self) -> tuple[int, int]:
        """Return the analyzed endpoints shared by the curve and its handles."""
        data = getattr(self, "_plot_data", None)
        if data is None:
            return self._start, self._end
        return int(data["adjusted_start"]), int(data["adjusted_end"])

    def _boundary_at_event(self, event, *, tolerance_pixels: float = 9.0) -> str | None:
        if (event.inaxes is not self.ax or event.xdata is None
                or self.__dict__.get("_pending_boundary_samples") is not None):
            return None
        plotted_start, plotted_end = self._displayed_profile_bounds()
        event_x = getattr(event, "x", None)
        if event_x is None:
            distances = {
                "start": abs(float(event.xdata) - plotted_start),
                "end": abs(float(event.xdata) - plotted_end),
            }
            tolerance = max(1.5, (self._view_right - self._view_left) * 0.02)
        else:
            distances = {
                "start": abs(float(event_x) - float(self.ax.transData.transform((plotted_start, 0.0))[0])),
                "end": abs(float(event_x) - float(self.ax.transData.transform((plotted_end, 0.0))[0])),
            }
            tolerance = float(tolerance_pixels)
        boundary = min(distances, key=distances.get)
        return boundary if distances[boundary] <= tolerance else None

    def _move_boundary(
        self,
        boundary: str,
        sample: float | int,
        *,
        refresh_measurements: bool,
    ) -> None:
        displayed = self._displayed_profile_bounds()
        updated = _updated_profile_bounds(
            *displayed, boundary=boundary, sample=sample, n_points=self.profile.size,
        )
        if updated != displayed:
            # Once the user edits a handle, both bounds start from the visible
            # analyzed selection. Keep the opposite endpoint where it was.
            self._start, self._end = updated
            self._adjust_bounds = False
            saved_displayed = self._saved_bounds
            if getattr(self, "_plot_data", None) is not None:
                saved = _profile_selection_plot_data(
                    self.profile, *self._saved_bounds, adjust_bounds=self._saved_adjust_bounds,
                )
                saved_displayed = (int(saved["adjusted_start"]), int(saved["adjusted_end"]))
            if updated == saved_displayed:
                self._start, self._end = self._saved_bounds
                self._adjust_bounds = self._saved_adjust_bounds
        self._update_closed_boundary()
        self._update_action_states()
        if refresh_measurements:
            self._refresh_measurements()

    def _on_press(self, event) -> None:
        if self._actions_busy or self._closing:
            return
        if getattr(event, "button", None) != 1:
            return
        if event.inaxes is not self.ax or event.xdata is None:
            return
        restored_roi = self.__dict__.pop("_plot_restored_roi", None)
        if getattr(event, "dblclick", False) and restored_roi == self.roi_index:
            return
        if self.__dict__.get("_excluded", False):
            self._toggle_exclusion()
            if not self._excluded:
                self._plot_restored_roi = self.roi_index
            return
        if not self._can_edit_profile():
            return
        samples = self.__dict__.get("_pending_boundary_samples")
        if samples is not None:
            sample, _intensity = _nearest_profile_sample(self.profile, event.xdata)
            if sample in samples:
                return
            if samples:
                self._start, self._end = sorted((*samples, sample))
                self._pending_boundary_samples = None
                self._context_window = None
            else:
                self._pending_boundary_samples = (sample,)
            self._draw_profile()
            self._refresh_measurements()
            self._update_review_controls()
            self._update_action_states()
            return
        boundary = self._boundary_at_event(event)
        if boundary is None:
            plotted_start, plotted_end = self._displayed_profile_bounds()
            boundary = (
                "start"
                if abs(float(event.xdata) - plotted_start)
                <= abs(float(event.xdata) - plotted_end)
                else "end"
            )
            sample, _intensity = _nearest_profile_sample(self.profile, event.xdata)
            self._move_boundary(boundary, sample, refresh_measurements=True)
            self.canvas.draw_idle()
            return
        self._drag_boundary = boundary
        self._drag_view = (self.ax.get_xlim(), self.ax.get_ylim(), self.ax.get_box_aspect())
        self._set_crosshair_visible(False)
        try:
            self.canvas.get_tk_widget().configure(cursor="sb_h_double_arrow")
        except tk.TclError:
            pass

    def _on_release(self, event) -> None:
        if self._actions_busy or self._closing or not self._can_edit_profile():
            return
        boundary = self._drag_boundary
        if boundary is None:
            return
        self._drag_boundary = None
        self._drag_view = None
        plotted_start, plotted_end = self._displayed_profile_bounds()
        current = plotted_start if boundary == "start" else plotted_end
        x_value = event.xdata if event.inaxes is self.ax and event.xdata is not None else current
        sample, _intensity = _nearest_profile_sample(self.profile, x_value)
        self._move_boundary(boundary, sample, refresh_measurements=True)
        try:
            self.canvas.get_tk_widget().configure(cursor="")
        except tk.TclError:
            pass
        self.canvas.draw_idle()

    def _selection_matches(self, bounds, adjust_bounds: bool) -> bool:
        return (self._start, self._end) == bounds and self._adjust_bounds == adjust_bounds

    def _has_pending_changes(self) -> bool:
        return self.__dict__.get("_requires_confirmation", False) or not self._selection_matches(
            self._applied_bounds, self._applied_adjust_bounds,
        )

    def _can_commit_selection(self) -> bool:
        return (
            not self._actions_busy
            and self._can_edit_profile()
            and self.__dict__.get("_pending_boundary_samples") is None
            and self._has_pending_changes()
        )

    def _can_edit_profile(self) -> bool:
        return not (self.__dict__.get("_excluded", False) or self.__dict__.get("_read_only", False))

    def _update_action_states(self) -> None:
        state = ["!disabled"] if self._can_commit_selection() else ["disabled"]
        self.save_button.state(state)
        self.apply_button.state(["disabled"] if self.__dict__.get("_review_required", False) else state)
        exclusion_button = self.__dict__.get("exclusion_button")
        if exclusion_button is not None:
            enabled = self._allows_exclusion_changes() and not self._actions_busy
            _update_roi_inclusion_button(
                exclusion_button, self._roi_inclusion_icons, excluded=self._excluded, enabled=enabled,
            )
        if hasattr(self, "previous_plot_button"):
            self._update_navigation()

    def _apply(self) -> None:
        if not self._can_commit_selection() or self.__dict__.get("_review_required", False):
            return
        self._actions_busy = True
        self._update_action_states()
        applied = False
        try:
            applied = bool(self._on_apply_callback(
                self.roi_index, self._start, self._end, adjust_bounds=self._adjust_bounds,
            ))
            if applied:
                self._saved_bounds = self._applied_bounds = (self._start, self._end)
                self._saved_adjust_bounds = self._applied_adjust_bounds = self._adjust_bounds
                self._requires_confirmation = False
        finally:
            self._actions_busy = False
            self._update_action_states()

    def _save(self) -> None:
        if not self._can_commit_selection():
            return
        advance = self.__dict__.get("_review_required", False) and self._can_confirm_and_advance()
        self._actions_busy = True
        self._update_action_states()
        saved = False
        try:
            saved = bool(self._on_save_callback(
                self.roi_index, self._start, self._end, adjust_bounds=self._adjust_bounds,
            ))
            if saved:
                self._saved_bounds = self._applied_bounds = (self._start, self._end)
                self._saved_adjust_bounds = self._applied_adjust_bounds = self._adjust_bounds
                self._requires_confirmation = False
                self._review_required = False
        finally:
            self._actions_busy = False
            if not self._closing:
                self._update_action_states()
        if not saved or self._closing:
            return
        if advance:
            self._update_review_controls()
            self._navigate_profile(1)
        else:
            self.close()

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        callback = self._on_close_callback
        try:
            self.destroy()
        finally:
            callback(self)


def _choose_step4_action(owner, title, heading, detail, actions, *, default=None):
    """Show Step 4 choices with explicit action buttons and a safe cancel."""
    parent = owner.winfo_toplevel()
    window = tk.Toplevel(owner, background=COLORS.surface)
    window.withdraw()
    window.title(title)
    window.transient(parent)
    window.resizable(False, False)
    apply_app_icon_to(window)
    body = ctk.CTkFrame(window, fg_color="transparent")
    body.pack(fill="both", expand=True, padx=24, pady=20)
    ctk.CTkLabel(body, text=heading, font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w")
    ctk.CTkLabel(body, text=detail, justify="left", wraplength=370).pack(anchor="w", pady=(6, 18))

    choice = None

    def close(action=None):
        nonlocal choice
        choice = action
        window.destroy()

    buttons = ctk.CTkFrame(body, fg_color="transparent")
    buttons.pack(anchor="e")
    for action, label, variant, width in actions:
        AppButton(
            buttons, text=label, variant=variant, width=width,
            command=lambda value=action: close(value),
        ).pack(side="left", padx=(0, LAYOUT.space_xs))
    AppButton(buttons, text="Cancel", variant="danger", command=close, width=80).pack(side="left")
    window.protocol("WM_DELETE_WINDOW", close)
    window.bind("<Escape>", lambda _event: close())
    if default is not None:
        window.bind("<Return>", lambda _event: close(default))
    if install_dialog_title_bar(window) is None:
        apply_windows_titlebar_colors(
            window, background=COLOR_PAIRS["window_chrome"], foreground=COLOR_PAIRS["text"],
        )
    window.update_idletasks()
    bounds = work_area_bounds(parent)
    x, y = centered_position(bounds, window.winfo_reqwidth(), window.winfo_reqheight())
    window.geometry(f"{x:+d}{y:+d}")
    window.deiconify()
    window.update_idletasks()
    window.grab_set()
    window.focus_set()
    owner.wait_window(window)
    return choice


class Step4Frame(SidebarStepFrame):
    """Step 4 tab UI for interactive ISez profile selection and output saving."""

    ROI_TABLE_VISIBLE_ROWS = 3
    ROI_REVIEW_PULSE_INTERVAL_MS = 650
    BACKGROUND_POLL_MS = 40
    MAX_BACKGROUND_EVENTS_PER_POLL = 64

    def __init__(
        self,
        parent,
        preferences=None,
        source_step=None,
        on_continue_to_step5=None,
    ):
        super().__init__(parent)
        self.preferences = preferences
        self.source_step = source_step
        self.on_continue_to_step5 = on_continue_to_step5

        self.rois = default_isez_rois()
        self.volume = None
        self.image = None
        self.current_path = None
        self.current_stem = "_flat_LIGHT"
        self.current_roi_idx = 0
        self.completed: dict[str, ISezResult] = {}
        self.excluded_rois: set[str] = set()
        self.auto_detection_reviews: dict[str, ProfileBoundaryDetection | str] = {}
        self._flashing_updated_rois: set[str] = set()
        self._roi_update_animation_jobs: dict[str, str] = {}
        self._roi_review_pulse_after_id = None
        self.roi_clicks: dict[str, list[float]] = {}
        self._roi_adjust_bounds: dict[str, bool] = {}
        self.profile_clicks: list[float] = []
        self.figure = None
        self.canvas = None
        self.empty_placeholder = None
        self.ax_profile = None
        self.ax_roi_grid = None
        self._current_profile = None
        self._profile_zoom_dialog = None
        self._opening_profile_zoom = False
        self._automatic_profile_review_ready = False
        self._automatic_profile_review_opened = False
        self._last_results_dir = None
        self._stack_building = False
        self._stack_build_complete = False
        self._automatic_step5_handoff = False
        self._step5_handoff_generation = 0
        self._auto_detection_events = None
        self._stack_build_events = None
        self._roi_context_generation = 0
        self._auto_save_after_id = None
        self._roi_review_handoff_after_id = None
        self._auto_detection_after_id = None
        self._stack_build_after_id = None
        self._batch_roi_open_after_id = None
        self._batch_roi_loading_surface = None
        self._batch_roi_selection = None
        self._batch_roi_selection_after_id = None
        self._batch_roi_selection_worker = None
        self._batch_roi_saved_scan_cancel = None
        self._batch_roi_saved_scan_after_id = None
        self._batch_roi_saved_scan_again = False
        self._updating_roi_selection = False
        self._input_dir_user_selected = False
        self._output_dir_user_selected = False
        self.batch_roi_root = None
        self.batch_roi_paths: list[Path] = []
        self.batch_roi_index = -1
        self.batch_roi_skipped = 0
        self.batch_roi_panel = None
        self.batch_roi_notebook = None
        self.batch_roi_tab_states: dict[str, dict] = {}
        self._active_batch_roi_tab = None
        self.plot_container = None

        self.input_dir_var = tk.StringVar(value=self._default_input_folder())
        self.output_dir_var = tk.StringVar(value=self._default_input_folder())
        self.image_label_var = tk.StringVar(value="No image loaded")
        self.status_var = tk.StringVar(value="Ready - load a flattened OCT image to begin.")
        self.profile_status_var = tk.StringVar(
            value="Click near the start and end minima on the profile canvas."
        )
        self.stats_var = tk.StringVar(value="")
        self.start_var = tk.StringVar(value="")
        self.end_var = tk.StringVar(value="")
        self.disable_line_positioning_var = tk.BooleanVar(master=self, value=False)
        self.confirm_button = None
        self.auto_detect_button = None
        self.build_stacks_button = None
        self.sidebar_footer = None
        self.roi_table = None
        self._auto_saving_roi = False
        self._auto_detecting = False
        # self.auto_advance_var = tk.BooleanVar(value=True)

        self._build_ui()
        self._refresh_roi_list()

    def _build_ui(self) -> None:
        self.build_standard_layout(
            sidebar_width=self.SIDEBAR_WIDTH,
        )

        source_section = self.add_sidebar_section(
            "Input",
            pady=(0, LAYOUT.space_xs),
        )
        source = source_section.body
        # Temporarily disable the file-open and Step 3 load buttons to prevent
        # loading files while the feature is disabled for maintenance/testing.

        self.batch_roi_button = action_button(
            source,
            self,
            "Select folders for ROI…",
            self._browse_batch_roi_root,
            "folder",
            tooltip="Choose a parent folder. AIDaS will find eligible flattened images inside it.",
        )
        self.batch_roi_button.pack(fill="x")

        roi_section = self.add_sidebar_section(
            "ROIs",
            fill="both",
            expand=True,
            pady=(0, LAYOUT.space_xs),
        )
        roi_box = roi_section.body
        list_frame = ttk.Frame(roi_box)
        list_frame.pack(fill="both", expand=True)
        columns = ("roi", *RESULTS_HEADERS[1:])
        self.roi_table = ttk.Treeview(
            list_frame,
            columns=columns,
            show=("tree", "headings"),
            selectmode="browse",
            height=self.ROI_TABLE_VISIBLE_ROWS,
            style="Step4ROI.Treeview",
        )
        self._roi_checkbox_images = make_table_checkbox_images(self.roi_table)
        self.roi_table.tag_configure("roi_review", background=COLORS.warning_soft, foreground=COLORS.warning)
        roi_yscroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.roi_table.yview)
        roi_xscroll = ttk.Scrollbar(list_frame, orient="horizontal", command=self.roi_table.xview)
        self.roi_table.configure(yscrollcommand=roi_yscroll.set, xscrollcommand=roi_xscroll.set)
        self.roi_table.column("#0", width=32, minwidth=32, stretch=False, anchor="center")
        self.roi_table.heading(
            "#0", image=self._roi_checkbox_images["unchecked"], anchor="center",
            command=self._toggle_all_roi_exclusions,
        )
        self._roi_header_checkbox_state = "unchecked"
        self.roi_table.heading("roi", text="ROI")
        self.roi_table.column("roi", width=42, minwidth=38, stretch=False, anchor="center")
        column_widths = {"Round": 76, "Solidity": 62}
        for column in RESULTS_HEADERS[1:]:
            self.roi_table.heading(column, text=ROI_MEASUREMENT_LABELS.get(column, column))
            width = column_widths.get(column, 54)
            self.roi_table.column(column, width=width, minwidth=48, stretch=False, anchor="center")
        self.roi_table.grid(row=0, column=0, sticky="nsew")
        roi_yscroll.grid(row=0, column=1, sticky="ns")
        roi_xscroll.grid(row=1, column=0, sticky="ew")
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)
        self.roi_table.bind("<<TreeviewSelect>>", self._on_roi_selected)
        self.roi_table.bind("<Button-1>", self._on_roi_table_checkbox_click)
        self.roi_table.bind("<space>", self._on_roi_table_checkbox_key)

        nav = ttk.Frame(roi_box)
        nav.pack(fill="x", pady=(LAYOUT.space_xs // 2, 0))
        nav.columnconfigure(0, weight=1, uniform="roi_navigation")
        nav.columnconfigure(1, weight=1, uniform="roi_navigation")
        nav.columnconfigure(2, weight=1, uniform="roi_navigation")
        navigation_colors = {
            "fg_color": COLOR_PAIRS["primary_soft"],
            "hover_color": COLOR_PAIRS["selection"],
            "border_color": COLOR_PAIRS["primary"],
        }
        self.previous_roi_button = action_button(
            nav,
            self,
            "Previous",
            lambda: self._move_roi(-1),
            "previous",
            variant="secondary",
            icon_tint=COLOR_PAIRS["link"],
            **navigation_colors,
        )
        self.previous_roi_button.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=(0, LAYOUT.space_xs // 2),
        )
        self._roi_inclusion_icons = _load_roi_inclusion_icons(self)
        self.roi_exclusion_button = action_button(
            nav,
            self,
            "Exclude",
            lambda: self._toggle_roi_exclusion(self.current_roi_idx),
            None,
            tooltip="Include or exclude the selected ROI. Excluded measurements are left blank in Excel.",
            variant="exclude",
            image=self._roi_inclusion_icons["Exclude"],
            state="disabled",
        )
        self.roi_exclusion_button.grid(
            row=0,
            column=1,
            sticky="ew",
            padx=(LAYOUT.space_xs // 2, LAYOUT.space_xs // 2),
        )
        self.next_roi_button = action_button(
            nav,
            self,
            "Next",
            lambda: self._move_roi(1),
            "next",
            variant="secondary",
            compound="right",
            icon_tint=COLOR_PAIRS["link"],
            **navigation_colors,
        )
        self.next_roi_button.grid(
            row=0,
            column=2,
            sticky="ew",
            padx=(LAYOUT.space_xs // 2, 0),
        )
        # Keep the final action outside the scrolling cards.  Reserving a
        # footer in the sidebar shell prevents the button's lower edge from
        # being clipped at compact window heights or elevated display scales.
        self.sidebar_footer = ctk.CTkFrame(
            self.sidebar_shell,
            fg_color="transparent",
            corner_radius=0,
        )
        self.sidebar_footer.pack(
            side="bottom",
            fill="x",
            padx=(LAYOUT.space_sm, LAYOUT.space_xs),
            pady=(0, LAYOUT.space_sm),
            before=self.sidebar,
        )
        self.auto_detect_button_icon = load_ctk_image(
            self,
            "flat-color-icons--process.png",
            size=20,
        )
        self.auto_detect_button = AppButton(
            self.sidebar_footer,
            text="Auto-detect ROIs 1-20",
            variant="success",
            command=self._auto_detect_all_rois,
            state="disabled",
            image=self.auto_detect_button_icon,
            compound="left",
        )
        HoverToolTip(
            self.auto_detect_button,
            "Automatically detect the Start and End minima for ROIs 1-20; ROI 21 remains manual.",
        )
        self.auto_detect_button.pack(fill="x", pady=(0, 4))
        self.build_stacks_button_icon = load_ctk_image(
            self,
            "flat-color-icons--stack-of-photos.png",
            size=20,
        )
        self.build_stacks_button = AppButton(
            self.sidebar_footer,
            text="Build stack",
            variant="secondary",
            command=self._build_stack_outputs,
            state="disabled",
            image=self.build_stacks_button_icon,
            preserve_icon_colors=True,
            compound="left",
        )
        self._build_stack_tooltip = HoverToolTip(
            self.build_stacks_button,
            "Build output stacks for every ready tab. Each ROI must be confirmed or excluded; "
            "the counter shows tabs ready to build, excluding completed stacks.",
        )
        self.build_stacks_button.pack(fill="x")
        ttk.Separator(self.sidebar_footer, orient="horizontal").pack(
            fill="x", pady=(LAYOUT.space_xs, 6),
        )
        self.continue_to_step5_button_icon = load_ctk_image(
            self,
            "flat-color-icons--right.png",
            size=20,
        )
        self.continue_to_step5_button = AppButton(
            self.sidebar_footer,
            text="Go to Step 5",
            variant="success",
            command=self._continue_to_step5,
            state="disabled",
            image=self.continue_to_step5_button_icon,
            compound="left",
        )
        self.continue_to_step5_button.pack(fill="x", padx=2)
        # stats_section = self.add_sidebar_section("Stats", padding=3, pady=(0, 5))
        # stats = stats_section.body
        # ttk.Label(stats, textvariable=self.stats_var, wraplength=self.SIDEBAR_TEXT_WRAP, justify="left").pack(fill="x")

        self.plot_container = ttk.Frame(self.content)
        self.plot_container.pack(fill="both", expand=True)
        self.plot_holder = self.plot_container

        self.confirm_row = ttk.Frame(self.content)
        self.confirm_row.pack(fill="x", pady=(6, 0))
        self._update_confirm_button_state()
        self._update_build_stack_button_state()

        self._render_empty_canvas()

    def on_show(self) -> None:
        if self._revalidate_saved_stacks():
            self._update_continue_to_step5_button_state()
        if (not self.__dict__.get("_stack_building", False)
                and not _snapshot_is_current(self.__dict__.get("_source_snapshot"))):
            self._restart_current_file()
        folder = self._default_input_folder()
        if folder and not self._input_dir_user_selected:
            self.input_dir_var.set(folder)
        if folder and not self._output_dir_user_selected:
            self.output_dir_var.set(folder)

    def _continue_to_step5(self) -> None:
        """Open the dedicated compiler with the best available parent folder."""

        invalidated = self._revalidate_saved_stacks()
        has_session = bool(self.__dict__.get("batch_roi_tab_states") or self.__dict__.get("current_path"))
        if invalidated or (has_session and not self._completion_step5_handoff_ready()):
            self.status_var.set("Saved results were deleted or changed. Build the affected stacks again before continuing.")
            return
        callback = self.on_continue_to_step5
        if callback is None:
            messagebox.showerror("Step 5 unavailable", "Step 5 — Create Excel File is unavailable.")
            return
        paths = self.__dict__.get("batch_roi_paths", [])
        shared_root = None
        if paths and not self.batch_roi_root:
            try:
                shared_root = os.path.commonpath([str(Path(path).parent) for path in paths])
            except ValueError:
                # Step 5 can report that a manual input is needed when the
                # selected folders span drives and have no common root.
                callback(None)
                return
        folder = (
            self.batch_roi_root
            or shared_root
            or self.output_dir_var.get()
            or self.input_dir_var.get()
            or self._default_input_folder()
        )
        callback(folder)

    def _apply_aidas_theme(self) -> None:
        """Keep the scientific plots synchronized with the application mode."""

        super()._apply_aidas_theme()
        if getattr(self, "figure", None) is None:
            return
        if getattr(self, "image", None) is not None and self.ax_profile is not None:
            self._render_current_roi()
            return
        palette = _theme_matplotlib_figure(
            self.figure,
            getattr(self, "ax_roi_grid", None),
            getattr(self, "ax_profile", None),
        )
        if self.canvas is not None:
            try:
                self.canvas.get_tk_widget().configure(
                    background=palette["figure"],
                    highlightthickness=0,
                )
            except tk.TclError:
                pass
            self.canvas.draw_idle()

    def _default_input_folder(self) -> str:
        if self.source_step is not None:
            folder = getattr(self.source_step, "output_sdb_dir", None) or getattr(self.source_step, "current_sdb_dir", None)
            if folder:
                return str(folder)
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    def _hide_canvas_actions(self) -> None:
        row = getattr(self, "confirm_row", None)
        if row is not None and row.winfo_manager():
            row.pack_forget()

    def _show_canvas_actions(self) -> None:
        row = getattr(self, "confirm_row", None)
        if row is not None and not row.winfo_manager():
            row.pack(fill="x", pady=(6, 0))

    def _hide_grid_notice(self, holder=None) -> None:
        """Remove the notice layered over one plot grid, if present."""

        holder = holder or getattr(self, "plot_holder", None)
        if holder is None:
            return
        notice = getattr(holder, "_step4_grid_notice", None)
        if notice is None:
            return
        progress = getattr(notice, "_step4_progress", None)
        if progress is not None:
            try:
                progress.stop()
            except tk.TclError:
                pass
        try:
            notice.grab_release()
        except tk.TclError:
            pass
        try:
            notice.destroy()
        except tk.TclError:
            pass
        holder._step4_grid_notice = None

    def _show_grid_notice(
        self,
        title: str,
        message: str,
        *,
        output_dir: Path | None = None,
        busy: bool = False,
    ):
        """Layer a processing or completion card over the active plot grid."""

        self._stop_roi_review_pulse()
        holder = getattr(self, "plot_holder", None)
        if holder is None:
            return None
        self._hide_grid_notice(holder)
        notice = ctk.CTkFrame(
            holder,
            width=470,
            corner_radius=14,
            border_width=1,
            fg_color=COLOR_PAIRS["surface_elevated"],
            border_color=COLOR_PAIRS["border_strong"],
        )
        notice.place(relx=0.5, rely=0.32, anchor="center")
        holder._step4_grid_notice = notice

        ctk.CTkLabel(
            notice,
            text=title,
            text_color=COLOR_PAIRS["success"] if output_dir is not None else COLOR_PAIRS["text"],
            font=ctk.CTkFont(size=17, weight="bold"),
        ).pack(fill="x", padx=24, pady=(20, 6))
        ctk.CTkLabel(
            notice,
            text=message,
            justify="center",
            wraplength=420,
            text_color=COLOR_PAIRS["text"],
        ).pack(fill="x", padx=24, pady=(0, 14))

        if busy:
            progress = ctk.CTkProgressBar(
                notice,
                mode="determinate",
                width=300,
                height=8,
                indeterminate_speed=0.9,
                fg_color=COLOR_PAIRS["border_strong"],
                progress_color=COLOR_PAIRS["primary"],
            )
            progress.pack(padx=24, pady=(0, 20))
            progress.configure(mode="indeterminate")
            progress.start()
            notice._step4_progress = progress
            # Keep the file/tab state stable while a background worker uses
            # its snapshot. The local grab still lets Tk process animation and
            # polling callbacks, but blocks workflow clicks until completion.
            try:
                notice.grab_set()
            except tk.TclError:
                pass
        elif output_dir is not None:
            actions = ctk.CTkFrame(notice, fg_color="transparent")
            actions.pack(fill="x", padx=24, pady=(0, 20))
            actions.grid_columnconfigure((0, 1), weight=1, uniform="result_actions")
            AppButton(
                actions,
                text="Open results folder",
                variant="primary",
                command=lambda folder=Path(output_dir): self._open_results_directory(folder),
            ).grid(row=0, column=0, sticky="ew", padx=(0, 5))
            AppButton(
                actions,
                text="Restart plots..." if len(self.batch_roi_tab_states) > 1 else "Restart this file",
                variant="secondary",
                command=self._request_roi_restart,
            ).grid(row=0, column=1, sticky="ew", padx=(5, 0))
            button_text, button_command, button_enabled = (
                self._completion_notice_button_action()
            )
            continue_button = AppButton(
                actions,
                text=button_text,
                variant="success",
                command=button_command,
                state="normal" if button_enabled else "disabled",
            )
            continue_button.grid(
                row=1,
                column=0,
                columnspan=2,
                sticky="ew",
                pady=(8, 0),
            )
            notice._step4_continue_button = continue_button

        notice.lift()
        return notice

    def _show_stack_building_notice(self, outdir: Path) -> None:
        self._show_grid_notice(
            "Building stack and saving results",
            f"Please wait while AIDaS creates the final files in:\n{outdir}",
            busy=True,
        )

    def _show_processed_grid_notice(self, outdir: Path, *, detail: str | None = None) -> None:
        outdir = Path(outdir)
        message = detail or (
            "This file has been processed successfully. You can open its results "
            "folder or restart it to revise the ROI selections."
        )
        self._show_grid_notice(
            "File processed",
            f"{message}\n\nSaved results:\n{outdir}",
            output_dir=outdir,
        )

    def _auto_continue_to_step5(self) -> None:
        """Prepare Step 5 once after every stack in the current run is saved."""
        if (
            self.__dict__.get("_stack_building", False)
            or self.__dict__.get("_automatic_step5_handoff", False)
            or not callable(self.__dict__.get("on_continue_to_step5"))
            or not self._completion_step5_handoff_ready()
        ):
            return
        self._automatic_step5_handoff = True
        self._continue_to_step5()

    def _completion_step5_handoff_ready(self) -> bool:
        """Return whether a completion card may advance the whole Step 4 run."""

        self._revalidate_saved_stacks()
        if not callable(getattr(self, "on_continue_to_step5", None)):
            return False
        if self.batch_roi_notebook is not None:
            return bool(self.batch_roi_tab_states) and all(
                state.get("complete", False)
                for state in self.batch_roi_tab_states.values()
            )
        if self.batch_roi_paths:
            return (
                self.batch_roi_index >= len(self.batch_roi_paths) - 1
                and getattr(self, "_stack_build_complete", False)
            )
        return bool(getattr(self, "_stack_build_complete", False))

    def _revalidate_saved_stacks(self) -> bool:
        """Retire deleted results at workflow boundaries, without background writes."""
        changed = False
        active_changed = False
        for key, state in self.__dict__.get("batch_roi_tab_states", {}).items():
            if state.get("complete") and (
                not _snapshot_is_current(state.get("saved_stack_files"))
                or not _snapshot_is_current(state.get("source_snapshot"))
            ):
                state["complete"] = False
                state.pop("saved_stack_files", None)
                changed = True
                if key == self.__dict__.get("_active_batch_roi_tab"):
                    active_changed = True
        if self.__dict__.get("_stack_build_complete", False) and (
            active_changed
            or not _snapshot_is_current(self.__dict__.get("_saved_stack_files"))
            or not _snapshot_is_current(self.__dict__.get("_source_snapshot"))
        ):
            self._stack_build_complete = False
            self._saved_stack_files = None
            active_changed = changed = True
        if changed:
            self._on_saved_stack_invalidated(active_changed=active_changed)
        return changed

    def _on_saved_stack_invalidated(self, *, active_changed: bool) -> None:
        notify_workflow_invalidated(self, 4)
        self._automatic_step5_handoff = False
        self._step5_handoff_generation = self.__dict__.get("_step5_handoff_generation", 0) + 1
        if active_changed:
            self._hide_grid_notice()
        self._update_build_stack_button_state()
        self._update_continue_to_step5_button_state()

    @staticmethod
    def _saved_stack_snapshot(outdir):
        return _file_snapshot(Path(outdir) / name for name in (
            STEP4_RESULTS_FILENAME, "MAX_Stack.tif", "rr_MCPAR.xlsx",
        ))

    def _completion_progress_counts(self) -> tuple[int, int]:
        """Return completed and total files represented by the Step 4 run."""

        if self.batch_roi_notebook is not None and self.batch_roi_tab_states:
            states = tuple(self.batch_roi_tab_states.values())
            return sum(bool(state.get("complete", False)) for state in states), len(states)
        if self.batch_roi_paths:
            total = len(self.batch_roi_paths)
            completed = min(total, max(0, self.batch_roi_index + 1))
            return completed, total
        return (1, 1) if getattr(self, "_stack_build_complete", False) else (0, 1)

    def _completion_notice_button_action(self) -> tuple[str, object, bool]:
        """Return the navigation offered by a completed-file notice."""

        completed, total = self._completion_progress_counts()
        tab_states = getattr(self, "batch_roi_tab_states", {})
        if self.batch_roi_notebook is not None and tab_states and any(
            not state.get("complete", False) for state in tab_states.values()
        ):
            return (
                f"Go to next tab ({completed}/{total} completed)",
                self._go_to_next_batch_roi_tab,
                True,
            )
        return (
            f"Go to Step 5 ({completed}/{total} completed)",
            self._continue_to_step5,
            self._completion_step5_handoff_ready(),
        )

    def _go_to_next_batch_roi_tab(self) -> None:
        """Move from a completed file to the next file only when requested."""

        if not self._select_next_incomplete_batch_roi_tab():
            self._refresh_completion_notice_progress()

    def _next_roi_review_tab(self) -> str | None:
        """Find another tab that still needs review, preferring the matched temporal image."""
        notebook = self.__dict__.get("batch_roi_notebook")
        current = self.__dict__.get("_active_batch_roi_tab")
        states = self.__dict__.get("batch_roi_tab_states", {})
        if notebook is None or current not in states:
            return None
        tabs = [str(tab) for tab in notebook.tabs() if str(tab) in states]
        if current not in tabs:
            return None
        position = tabs.index(current)
        candidates = [
            key for key in tabs[position + 1:] + tabs[:position]
            if not states[key].get("complete") and not self._batch_tab_stack_ready(key, states[key])
        ]
        if not candidates:
            return None
        folder = states[current].get("folder")
        paired = self._paired_temporal_tab(Path(folder)) if folder is not None else None
        return paired if paired in candidates else candidates[0]

    def _paired_temporal_tab(self, folder: Path) -> str | None:
        states = self.__dict__.get("batch_roi_tab_states", {})
        siblings = {
            key: Path(state["folder"]).name.strip().casefold()
            for key, state in states.items()
            if state.get("folder") is not None and Path(state["folder"]).parent == folder.parent
        }
        # A lone non-temporal sibling may have a descriptive nasal folder name.
        if folder.name.strip().casefold() != "nasal" and len(siblings) != 2:
            return None
        temporal = [key for key, side in siblings.items() if side == "temporal"]
        if len(temporal) == 1 and not states[temporal[0]].get("complete", False):
            return temporal[0]
        return None

    def _queue_completed_roi_handoff(self) -> None:
        """Advance after the last ROI decision, once its editor has settled."""
        values = self.__dict__
        path = values.get("current_path")
        if (
            path is None or values.get("_roi_review_handoff_after_id") is not None
            or values.get("_stack_building", False) or values.get("_stack_build_complete", False)
            or values.get("_batch_roi_open_cancel") is not None
            or not self._all_rois_completed()
        ):
            return
        temporal = Path(path).parent.name.strip().casefold() == "temporal"

        def can_build():
            return (
                temporal and "fovea" in self.completed and "fovea" not in values.get("excluded_rois", ())
                and not self._has_pending_stack_reviews()
            )

        if self._next_roi_review_tab() is None and not can_build():
            return

        notebook = values.get("batch_roi_notebook")
        active_tab = values.get("_active_batch_roi_tab")
        generation = values.get("_roi_context_generation")

        def advance():
            self._roi_review_handoff_after_id = None
            if (values.get("_roi_context_generation") != generation
                    or values.get("current_path") != path
                    or values.get("batch_roi_notebook") is not notebook
                    or values.get("_active_batch_roi_tab") != active_tab
                    or values.get("_batch_roi_selection") is not None
                    or values.get("_step4_destroying", False) or values.get("_stack_building", False)
                    or values.get("_stack_build_complete", False)
                    or values.get("_batch_roi_open_cancel") is not None
                    or not self.winfo_viewable() or not self._all_rois_completed()):
                return
            if notebook is not None and str(notebook.select()) != active_tab:
                return
            if values.get("_auto_detecting", False) or values.get("_auto_saving_roi", False):
                self._roi_review_handoff_after_id = self.after(self.BACKGROUND_POLL_MS, advance)
                return

            dialog = values.get("_profile_zoom_dialog")
            if dialog is not None and self._is_roi_excluded(self.current_roi_idx):
                self._deferred_exclusion_handoff = dialog
                return
            target = self._next_roi_review_tab()
            if target is not None:
                self._close_profile_zoom()
                notebook.select(target)
            elif can_build():
                self._close_profile_zoom()
                self._build_stack_outputs()

        self._roi_review_handoff_after_id = self.after_idle(advance)

    def _refresh_completion_notice_progress(self) -> None:
        """Refresh a retained completed-tab card with current batch progress."""

        holder = getattr(self, "plot_holder", None)
        notice = getattr(holder, "_step4_grid_notice", None) if holder is not None else None
        if notice is None:
            return
        button = getattr(notice, "_step4_continue_button", None)
        if button is not None:
            button_text, button_command, button_enabled = (
                self._completion_notice_button_action()
            )
            button.configure(text=button_text, command=button_command)
            button.state(["!disabled"] if button_enabled else ["disabled"])

    def _open_results_directory(self, output_dir: str | os.PathLike | None = None) -> None:
        """Open the exact folder containing the active file's Step 4 outputs."""

        folder_value = output_dir or getattr(self, "_last_results_dir", None)
        if not folder_value:
            messagebox.showerror(
                "Open Results Folder",
                "The saved-results folder is not available.",
                parent=self,
            )
            return
        try:
            _open_directory(Path(folder_value))
        except Exception as exc:
            messagebox.showerror(
                "Open Results Folder",
                f"Could not open the saved-results folder.\n\n{exc}",
                parent=self,
            )

    def _invalidate_roi_work(self, *, redraw=True) -> None:
        """Detach pending work before changing or resetting the active file."""

        self._stop_roi_review_pulse(redraw=redraw and not self.__dict__.get("_step4_destroying", False))
        self.__dict__.pop("_deferred_exclusion_handoff", None)
        self._roi_context_generation = getattr(self, "_roi_context_generation", 0) + 1
        batch_building = getattr(self, "_batch_stack_cancel", None) is not None
        jobs = ["_auto_save_after_id", "_auto_detection_after_id", "_roi_review_handoff_after_id"]
        if not batch_building:
            jobs.append("_stack_build_after_id")
        for name in jobs:
            job = getattr(self, name, None)
            setattr(self, name, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
        self._auto_detection_events = None
        self._auto_detection_guard = None
        if not batch_building:
            cancelled = self.__dict__.get("_single_stack_cancel")
            if cancelled is not None:
                cancelled.set()
                self._single_stack_cancel = None
            self._stack_build_events = None
            self._stack_build_guard = None
        self._auto_detecting = False
        self._auto_saving_roi = False
        if not batch_building:
            self._stack_building = False

    @staticmethod
    def _dispose_roi_plot(canvas, figure) -> None:
        """Release a discarded plot and its pending Tk/Matplotlib callbacks."""

        if canvas is not None:
            _cancel_tk_plot_jobs(canvas)
            widget = canvas.get_tk_widget()
            if figure is not None:
                for callbacks in tuple(canvas.callbacks.callbacks.values()):
                    for callback_id in tuple(callbacks):
                        canvas.mpl_disconnect(callback_id)
            try:
                widget.destroy()
            except tk.TclError:
                pass
        if figure is not None and figure.canvas is not None:
            figure.clear()
            figure.set_canvas(None)

    def _clear_current_roi_state(self) -> None:
        """Drop every reference to the active file without changing saved files."""

        self._invalidate_roi_work()
        self._close_profile_zoom()
        self._hide_roi_grid_hint()
        self._hide_grid_notice()
        self._cancel_roi_update_animations(redraw=False)
        self._dispose_roi_plot(self.canvas, self.figure)
        self.volume = None
        self.image = None
        self.__dict__.pop("_roi_preview_cache", None)
        self.current_path = None
        self._source_snapshot = None
        self._saved_stack_files = None
        self._notify_image_path_changed()
        self.current_stem = "_flat_LIGHT"
        self.current_roi_idx = 0
        self.completed = {}
        self.excluded_rois = set()
        self.auto_detection_reviews = {}
        self.roi_clicks = {}
        self._roi_adjust_bounds = {}
        self.profile_clicks = []
        self.canvas = None
        self.figure = None
        self.ax_profile = None
        self.ax_roi_grid = None
        self._current_profile = None
        self._last_results_dir = None
        self._stack_build_complete = False
        self._automatic_profile_review_ready = False
        self._automatic_profile_review_opened = False
        if self.empty_placeholder is not None:
            try:
                self.empty_placeholder.destroy()
            except tk.TclError:
                pass
            self.empty_placeholder = None
        self.start_var.set("")
        self.end_var.set("")
        self.stats_var.set("")
        self.image_label_var.set("No image loaded")
        self.profile_status_var.set("Load a flattened OCT image to begin.")

    def _clear_batch_roi_session(self) -> None:
        """Release both active and inactive file caches when replacing a run."""

        self._cancel_batch_stack_build()
        self._cancel_batch_roi_open()
        self._cancel_batch_roi_selection()
        self._cancel_batch_roi_saved_scan()
        active_canvas = self.canvas
        self._clear_current_roi_state()
        for state in self.batch_roi_tab_states.values():
            if state.get("canvas") is not active_canvas:
                self._dispose_roi_plot(state.get("canvas"), state.get("figure"))
            state.clear()
        self.batch_roi_tab_states.clear()
        self._active_batch_roi_tab = None
        self.batch_roi_paths = []
        self.batch_roi_index = -1
        self.batch_roi_skipped = 0
        self.batch_roi_root = None
        if self.batch_roi_notebook is not None:
            self.batch_roi_notebook.destroy()
            self.batch_roi_notebook = None
        self.plot_holder = self.plot_container

    def _cancel_batch_roi_open(self) -> None:
        cancelled = self.__dict__.get("_batch_roi_open_cancel")
        if cancelled is not None:
            cancelled.set()
        self._batch_roi_open_cancel = None
        job = self.__dict__.get("_batch_roi_open_after_id")
        self._batch_roi_open_after_id = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        self._hide_batch_roi_loading_canvas()

    def _show_batch_roi_loading_canvas(self, total: int):
        """Replace the plot area with centered loading text and a progress bar."""

        self._hide_batch_roi_loading_canvas()
        if self.empty_placeholder is not None:
            self.empty_placeholder.destroy()
            self.empty_placeholder = None
        surface = ctk.CTkFrame(
            self.plot_container,
            corner_radius=0,
            border_width=0,
            fg_color=COLOR_PAIRS["surface"],
        )
        surface.place(x=0, y=0, relwidth=1, relheight=1)
        self._batch_roi_loading_surface = surface
        self._update_roi_exclusion_button_state()
        message = ctk.CTkLabel(
            surface,
            text="Please wait, files are getting ready…",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(size=15, weight="bold"),
            justify="center",
            wraplength=420,
        )
        message.place(relx=0.5, rely=0.5, anchor="center")
        progress = ctk.CTkProgressBar(
            surface,
            mode="determinate",
            width=320,
            height=10,
            indeterminate_speed=0.9,
            fg_color=COLOR_PAIRS["border_strong"],
            progress_color=COLOR_PAIRS["primary"],
        )
        progress.place(relx=0.5, rely=0.5, y=32, anchor="n")
        progress.set(0.0)
        progress.configure(mode="indeterminate")
        progress.start()
        count = ctk.CTkLabel(
            surface,
            text=f"0 of {total} files prepared",
            text_color=COLOR_PAIRS["muted_text"],
            wraplength=360,
            justify="center",
        )
        count.place(relx=0.5, rely=0.5, y=50, anchor="n")
        surface._step4_message_label = message
        surface._step4_progress = progress
        surface._step4_count_label = count
        surface.lift()
        try:
            surface.grab_set()
        except tk.TclError:
            pass
        return surface

    def _hide_batch_roi_loading_canvas(self) -> None:
        surface = self.__dict__.get("_batch_roi_loading_surface")
        self._batch_roi_loading_surface = None
        if surface is None:
            return
        try:
            surface._step4_progress.stop()
            surface.grab_release()
            surface.destroy()
        except tk.TclError:
            pass
        self._update_roi_exclusion_button_state()

    def destroy(self) -> None:
        if self.__dict__.get("_step4_destroying", False):
            return
        self._step4_destroying = True
        self._cancel_batch_stack_build()
        self._cancel_batch_roi_open()
        self._cancel_batch_roi_selection()
        self._cancel_batch_roi_saved_scan()
        self._batch_roi_selection_worker = None
        self._invalidate_roi_work()
        self._close_profile_zoom()
        if "_roi_update_animation_jobs" in self.__dict__:
            self.__dict__.setdefault("_flashing_updated_rois", set())
            self._cancel_roi_update_animations(redraw=False)

        # The active plot is also cached by its tab. Dispose each backend once
        # before Tk deletes the commands used by Matplotlib's pending timers.
        states = self.__dict__.get("batch_roi_tab_states", {})
        plots = [(self.__dict__.get("canvas"), self.__dict__.get("figure"))]
        plots.extend((state.get("canvas"), state.get("figure")) for state in states.values())
        disposed = set()
        for canvas, figure in plots:
            if canvas is None and figure is None:
                continue
            identity = id(canvas) if canvas is not None else id(figure)
            if identity not in disposed:
                disposed.add(identity)
                self._dispose_roi_plot(canvas, figure)
        for name in ("canvas", "figure", "ax_profile", "ax_roi_grid"):
            setattr(self, name, None)
            for state in states.values():
                state[name] = None
        super().destroy()

    def _request_roi_restart(self) -> None:
        """Let the user choose how many open files to restart."""
        if self._stack_building or self._batch_roi_selection is not None:
            return
        if len(self.batch_roi_tab_states) <= 1:
            self._restart_current_file()
            return

        generation = self._roi_context_generation
        choice = _choose_step4_action(
            self, "Restart plots", "Which files do you want to restart?",
            "ROI selections and review status will be cleared for the chosen files. "
            "Saved output files stay on disk until you build new stacks.",
            (
                ("current", "Restart this file", "secondary", 124),
                ("all", "Restart all files", "secondary", 124),
            ),
        )
        if choice in {"current", "all"} and generation == self._roi_context_generation:
            self._restart_current_file(all_files=choice == "all")

    def _restart_current_file(self, *, all_files: bool = False) -> None:
        """Reset ROI decisions and keep the open images and saved files."""
        source_changed = not _snapshot_is_current(self.__dict__.get("_source_snapshot"))
        active_tab = self.__dict__.get("_active_batch_roi_tab")
        self._invalidate_roi_work(redraw=False)
        self._hide_grid_notice()
        self._close_profile_zoom()
        self._cancel_roi_update_animations(redraw=False)
        if all_files:
            self._cancel_batch_roi_saved_scan()

        for key, state in self.batch_roi_tab_states.items():
            if key != active_tab and not all_files:
                continue
            state.pop("_roi_preview_cache", None)
            state.update(
                complete=False, completed={}, excluded_rois=set(), auto_detection_reviews={},
                roi_clicks={}, roi_adjust_bounds={}, current_roi_idx=0, profile_clicks=[],
                current_profile=None, last_results_dir=None, saved_stack_files=None,
                _automatic_profile_review_ready=False, _automatic_profile_review_opened=False,
            )
            if key != active_tab:
                state["_plot_completion_dirty"] = True
                self._hide_grid_notice(self.batch_roi_notebook.nametowidget(key))

        self._stack_build_complete = False
        self.__dict__.pop("_roi_preview_cache", None)
        self.completed.clear()
        self.excluded_rois = set()
        self.auto_detection_reviews.clear()
        self.roi_clicks.clear()
        self._roi_adjust_bounds = {}
        self.profile_clicks.clear()
        self._last_results_dir = None
        self._saved_stack_files = None
        self._current_profile = None
        self._automatic_profile_review_ready = False
        self._automatic_profile_review_opened = False
        self.stats_var.set("")
        self.current_roi_idx = 0
        self.start_var.set("")
        self.end_var.set("")

        if source_changed:
            self._on_saved_stack_invalidated(active_changed=False)
            if active_tab is not None:
                self._activate_batch_roi_tab(self.batch_roi_notebook.nametowidget(active_tab))
            elif self.current_path is not None:
                self._load_path(self.current_path)
            return

        self._refresh_roi_list()
        self._select_roi_in_list()
        if self.image is not None:
            self._render_current_roi()
        self._sync_active_batch_roi_state()
        self._update_confirm_button_state()
        self._on_saved_stack_invalidated(active_changed=False)
        filename = self.current_path.parent.name if self.current_path is not None else "the current file"
        scope = "all open files" if all_files else filename
        self.status_var.set(f"Restarted {scope}. Choose Auto-detect ROIs to begin again.")

    def _set_batch_folder_label(self, folder: Path | None) -> None:
        if folder is None:
            self.image_label_var.set("No image loaded")
            return
        self.image_label_var.set(f"Parent: {folder.parent.name}\nCurrent: {folder.name}")


    @staticmethod
    def _step4_outputs_complete(folder: str | os.PathLike) -> bool:
        return Step4Frame._step4_output_count(folder) == len(STEP4_OUTPUT_GROUPS)

    @staticmethod
    def _flat_light_path_for_folder(folder: Path) -> Path | None:
        img_path = folder / "_flat_LIGHT.img"
        hdr_path = folder / "_flat_LIGHT.hdr"
        if img_path.is_file():
            return hdr_path if hdr_path.is_file() else img_path
        if hdr_path.is_file():
            return hdr_path
        return None

    @staticmethod
    def _step4_output_count(folder: str | os.PathLike, *, cancel_event=None) -> int:
        folder = Path(folder)
        if cancel_event is not None and cancel_event.is_set():
            return 0
        count = int((folder / "MAX_Stack.tif").is_file())
        # A plain TIFF alone cannot supply the saved measurements to Step 5.
        # Older folders retain their original workbook as a read-only source.
        legacy_results = any((folder / name).is_file() for name in STEP4_LEGACY_RESULTS_FILENAMES)
        for name in STEP4_STACK_FILENAMES:
            if cancel_event is not None and cancel_event.is_set():
                return count
            if (folder / name).is_file() and (
                legacy_results or has_step4_measurements(folder / name)
            ):
                count += 1
                break
        return count

    def _scan_batch_roi_folders(
        self, root_dir: str | os.PathLike, *, cancel_event=None,
    ) -> tuple[list[dict], int, int, list]:
        root = Path(root_dir)
        candidate_dirs, scanned, access_errors = find_candidate_directories(
            root, (("_flat_LIGHT.img", "_flat_LIGHT.hdr"),), cancel_event=cancel_event,
        )

        rows: list[dict] = []
        skipped_without_flat_light = scanned - len(candidate_dirs)
        for folder in sorted(candidate_dirs, key=lambda path: str(path).lower()):
            if cancel_event is not None and cancel_event.is_set():
                return [], scanned, skipped_without_flat_light, access_errors
            try:
                flat_light = self._flat_light_path_for_folder(folder)
            except OSError as exc:
                access_errors.append((folder, str(exc)))
                continue
            if flat_light is None:
                skipped_without_flat_light += 1
                continue
            try:
                output_count = self._step4_output_count(folder, cancel_event=cancel_event)
                outputs_complete = output_count == len(STEP4_OUTPUT_GROUPS)
            except OSError as exc:
                access_errors.append((folder, str(exc)))
                continue
            if outputs_complete:
                rows.append(
                    {
                        "folder": folder,
                        "flat_light": flat_light,
                        "include": False,
                        "locked": True,
                        "status": "Already complete",
                        "outputs": f"{len(STEP4_OUTPUT_GROUPS)}/{len(STEP4_OUTPUT_GROUPS)}",
                    }
                )
                continue
            rows.append(
                {
                    "folder": folder,
                    "flat_light": flat_light,
                    "include": True,
                    "locked": False,
                    "status": "Ready",
                    "outputs": f"{output_count}/{len(STEP4_OUTPUT_GROUPS)}",
                }
            )
        if cancel_event is not None and cancel_event.is_set():
            rows = []
        return rows, scanned, skipped_without_flat_light, access_errors

    def _browse_batch_roi_root(self) -> None:
        folder = filedialog.askdirectory(
            title="Choose a parent folder for ROI analysis",
            initialdir=str(Path.home() / "Desktop"),
        )
        if not folder:
            return

        self._open_batch_roi_panel(Path(folder))

    @staticmethod
    def _step3_flat_light_paths(folders) -> list[Path]:
        """Resolve an exact Step 3 folder list to unique Analyze inputs."""

        paths: list[Path] = []
        seen: set[str] = set()
        for value in folders or ():
            if not value:
                continue
            source = Path(value).expanduser()
            folder = (
                source.parent
                if source.name.lower() in {"_flat_light.hdr", "_flat_light.img"}
                else source
            )
            try:
                folder = folder.resolve()
            except (OSError, RuntimeError):
                continue
            hdr_path = folder / "_flat_LIGHT.hdr"
            img_path = folder / "_flat_LIGHT.img"
            if not (hdr_path.is_file() and img_path.is_file()):
                continue
            key = os.path.normcase(str(hdr_path))
            if key in seen:
                continue
            seen.add(key)
            paths.append(hdr_path)
        return paths

    def open_batch_folders(self, folders) -> bool:
        """Open only the flattened folders transferred directly from Step 3."""

        paths = self._step3_flat_light_paths(folders)
        if not paths:
            messagebox.showwarning(
                "No Step 4 inputs",
                "None of the transferred folders contains both _flat_LIGHT.hdr and _flat_LIGHT.img.",
            )
            return False

        # Replace any older browse root when Step 3 transfers a new batch.
        try:
            self.batch_roi_root = Path(os.path.commonpath([str(path.parent) for path in paths]))
        except ValueError:
            self.batch_roi_root = None
        self._start_batch_roi_from_rows(
            [{"folder": path.parent, "flat_light": path} for path in paths]
        )
        return True

    def _open_batch_roi_panel(self, root_dir: Path) -> None:
        self._close_batch_roi_panel(restore_previous=False)
        self._clear_batch_roi_session()
        self._hide_canvas_actions()
        for child in self.plot_container.winfo_children():
            try:
                child.destroy()
            except tk.TclError:
                pass
        self._stack_build_complete = False
        self.plot_holder = self.plot_container
        self.figure = None
        self.ax_profile = None
        self._current_profile = None
        if self.empty_placeholder is not None:
            self.empty_placeholder.destroy()
            self.empty_placeholder = None

        self.batch_roi_root = Path(root_dir)
        self.input_dir_var.set(str(self.batch_roi_root))
        self._input_dir_user_selected = True
        self._set_batch_folder_label(self.batch_roi_root)
        self.batch_roi_panel = Step4BatchROISelectionPanel(self, self.plot_container, self.batch_roi_root)
        self.batch_roi_panel.pack(fill="both", expand=True)
        self._notify_image_path_changed()
        self._refresh_roi_list()
        self._update_confirm_button_state()
        self._update_continue_to_step5_button_state()
        self._warm_batch_roi_tools()

    def _close_batch_roi_panel(self, *, restore_previous: bool) -> None:
        panel = self.batch_roi_panel
        self.batch_roi_panel = None
        if panel is not None:
            try:
                panel.destroy()
            except tk.TclError:
                pass
        self._notify_image_path_changed()
        if restore_previous:
            self._show_canvas_actions()
            if self.image is not None:
                self._render_current_roi()
            else:
                self._render_empty_canvas()

    def _start_batch_roi_from_rows(self, rows: list[dict]) -> None:
        paths = [Path(row["flat_light"]) for row in rows if row.get("flat_light")]
        if not paths:
            messagebox.showwarning("Batch ROI", "Select at least one ready folder.")
            return
        self._close_batch_roi_panel(restore_previous=False)
        self.batch_roi_paths = paths
        self.batch_roi_index = -1
        self.batch_roi_skipped = 0
        self._open_batch_roi_tabs(paths, show_progress=True)

    def _open_batch_roi_tabs(self, paths: list[Path], *, show_progress: bool = False) -> None:
        """Open file tabs, yielding between tabs when showing loading progress."""

        paths = list(paths)
        root = self.batch_roi_root
        self._clear_batch_roi_session()
        self.batch_roi_root = root
        self.batch_roi_paths = list(paths)
        self._show_canvas_actions()
        for child in self.plot_container.winfo_children():
            try:
                child.destroy()
            except tk.TclError:
                pass
        self.canvas = None
        self.figure = None
        self.ax_profile = None
        self.ax_roi_grid = None
        self.empty_placeholder = None
        self._current_profile = None
        self._stack_build_complete = False
        self.batch_roi_tab_states = {}
        self._active_batch_roi_tab = None

        notebook = ClosableTabView(
            self.plot_container,
            command=lambda _view, tab: self._activate_batch_roi_tab(tab),
            close_command=self._close_batch_roi_tab,
        )
        notebook.pack(fill="both", expand=True)
        self.batch_roi_notebook = notebook

        def create_tabs():
            for idx, path in enumerate(paths, start=1):
                folder = path.parent
                state = {
                    "path": path,
                    "source_snapshot": None,
                    "folder": folder,
                    "base_label": f"{idx}. {folder.name}",
                    "loaded": False,
                    "completed": {},
                    "excluded_rois": set(),
                    "auto_detection_reviews": {},
                    "roi_clicks": {},
                    "roi_adjust_bounds": {},
                    "current_roi_idx": 0,
                    "profile_clicks": [],
                    "complete": False,
                }
                frame = notebook.add(
                    text=self._batch_roi_tab_text(state),
                    tooltip=os.path.abspath(path),
                )
                self.batch_roi_tab_states[str(frame)] = state
                yield idx

            first_tab = notebook.tabs()[0] if notebook.tabs() else None
            if first_tab and not show_progress:
                notebook.select(first_tab)

        tab_loader = create_tabs()
        if not show_progress:
            for _ in tab_loader:
                pass
            return

        loading_surface = self._show_batch_roi_loading_canvas(len(paths))
        loading_started = time.monotonic()
        cancelled = self._batch_roi_open_cancel = threading.Event()
        prepared = queue.SimpleQueue()
        opening_guard = None
        prepared_tab_key = None
        # Automatic ROI detection runs for every file while loading. The worker
        # fills these; the Tk thread merges them into tab states afterwards.
        auto_jobs: list[tuple[str, Path]] = []
        auto_rois: list[ISezROI] = []
        auto_parameters: dict[str, int | float] = {}
        auto_results: dict[str, tuple[np.ndarray, AutoDetectionRunResult]] = {}
        auto_loads = {}
        auto_failures: dict[str, str] = {}
        auto_roi_progress: dict[str, tuple[int, int]] = {}
        auto_progress = [0]
        auto_lock = threading.Lock()

        def finish_loading():
            self._batch_roi_open_after_id = None
            if not cancelled.is_set() and self.batch_roi_notebook is notebook:
                self._batch_roi_open_cancel = None
                loading_surface._step4_progress.set(1.0)
                self._hide_batch_roi_loading_canvas()
                self._open_automatic_profile_review()
                self._start_roi_review_pulse()

        def _detect_one_file(item):
            key, job_path = item
            if cancelled.is_set():
                return

            def report_roi_progress(done, total):
                with auto_lock:
                    auto_roi_progress[key] = (done, total)

            signature = None
            try:
                signature = _source_snapshot(job_path)
                kind, value = load_result = _read_roi_tab_source(job_path, signature)
                with auto_lock:
                    auto_loads[key] = (signature, load_result)
                if kind == "error":
                    raise value
                volume = value
                if cancelled.is_set():
                    return
                result = self._compute_auto_detection_run(
                    np.asarray(volume[0]), auto_rois, set(), auto_parameters,
                    report_roi_progress,
                )
                if not cancelled.is_set():
                    with auto_lock:
                        auto_results[key] = (volume, result)
            except Exception as exc:
                with auto_lock:
                    auto_loads.setdefault(key, (signature, ("error", exc.with_traceback(None))))
                    auto_failures[key] = str(exc)
            finally:
                volume = None
                with auto_lock:
                    auto_progress[0] += 1

        def detect_all_files():
            """Worker-thread only: open each file and run auto ROI on it.

            Pure numpy; never touches Tk. Volumes are retained per tab so
            switching tabs does not re-read from disk.
            """

            from concurrent.futures import ThreadPoolExecutor

            # Detection contains short Python-heavy operations. More workers
            # contend for the GIL without improving throughput, and compete
            # with Tk. Two still overlap disk reads on multicore machines.
            max_workers = min(len(auto_jobs) or 1, max(1, min(2, os.cpu_count() or 1)))
            if max_workers <= 1:
                for item in auto_jobs:
                    _detect_one_file(item)
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    list(pool.map(_detect_one_file, auto_jobs))

        last_progress_state = [None]
        last_progress_paint = [0.0]
        progress_determinate = [False]

        def update_auto_progress(*, force=False):
            now = time.monotonic()
            with auto_lock:
                done = auto_progress[0]
                loaded = sum(result[0] == "loaded" for _signature, result in auto_loads.values())
                failed = len(auto_failures)
                roi_done = sum(value[0] for value in auto_roi_progress.values())
                partial = sum(
                    (1 + value[0]) / (1 + max(1, value[1]))
                    for key, value in auto_roi_progress.items()
                    if key not in auto_results and key not in auto_failures
                )
                finished = len(auto_results) + failed
            elapsed = int(now - loading_started)
            snapshot = (done, loaded, failed, roi_done, elapsed)
            if not force and snapshot == last_progress_state[0]:
                return
            if not force and last_progress_state[0] is not None and now - last_progress_paint[0] < 0.05:
                return
            last_progress_state[0] = snapshot
            last_progress_paint[0] = now
            total_jobs = max(1, len(auto_jobs))
            try:
                if (done or roi_done) and not progress_determinate[0]:
                    loading_surface._step4_progress.stop()
                    loading_surface._step4_progress.configure(mode="determinate")
                    progress_determinate[0] = True
                # Keep the last 10% for the first preview, which is rendered
                # on Tk after all worker results have been collected.
                loading_surface._step4_progress.set(
                    min(0.9, 0.1 + 0.8 * ((finished + partial) / total_jobs))
                )
            except tk.TclError:
                pass
            try:
                loading_surface._step4_count_label.configure(
                    text=f"{done} of {len(auto_jobs)} files processed\n"
                    f"{loaded} opened | {elapsed} s"
                    + (f" | {failed} failed" if failed else "")
                )
                loading_surface._step4_message_label.configure(text=(
                    "Preparing the first preview…" if done == len(auto_jobs)
                    else "Running automatic ROI detection…" if roi_done
                    else "Opening images and preparing ROI tools…"
                ))
            except tk.TclError:
                pass

        def merge_auto_results():
            """Tk thread: apply worker detections to each tab's cached state."""

            flagged = 0
            for key, (signature, load_result) in auto_loads.items():
                state = self.batch_roi_tab_states.get(key)
                if state is not None:
                    # Cache failed reads too, so visiting that tab reports the
                    # worker's error without repeating the I/O on Tk.
                    state["source_snapshot"] = signature
                    state.setdefault("_prepared_load", load_result)
            for key, (volume, result) in auto_results.items():
                state = self.batch_roi_tab_states.get(key)
                if state is None:
                    continue
                if "_prepared_load" not in state:
                    state["_prepared_load"] = ("loaded", volume)
                completed = dict(state.get("completed") or {})
                roi_clicks = {
                    suffix: list(value)
                    for suffix, value in (state.get("roi_clicks") or {}).items()
                }
                # Never overwrite ROIs the user already confirmed or positioned.
                protected = set(completed) | set(roi_clicks)
                adjust = dict(state.get("roi_adjust_bounds") or {})
                for suffix in result.removed_clicks - protected:
                    roi_clicks.pop(suffix, None)
                for suffix, clicks in result.roi_clicks.items():
                    if suffix not in protected:
                        roi_clicks[suffix] = list(clicks)
                for suffix, roi_result in result.completed.items():
                    if suffix not in protected:
                        completed[suffix] = roi_result
                touched = set(result.roi_clicks) | result.removed_clicks | set(result.completed)
                for suffix in touched - protected:
                    adjust[suffix] = True
                reviews = dict(state.get("auto_detection_reviews") or {})
                reviews.update({
                    suffix: value for suffix, value in result.reviews.items()
                    if suffix not in protected
                })
                reviews = {suffix: value for suffix, value in reviews.items() if suffix not in completed}
                state["completed"] = completed
                state["auto_detection_reviews"] = reviews
                state["roi_clicks"] = roi_clicks
                state["roi_adjust_bounds"] = adjust
                state["_automatic_profile_review_ready"] = True
                if not protected and not state.get("profile_clicks"):
                    state["current_roi_idx"] = int(result.current_roi_idx)
                    state["profile_clicks"] = []
                manual_only_suffix = (
                    auto_rois[AUTO_MANUAL_ONLY_ROI_INDEX].suffix
                    if len(auto_rois) > AUTO_MANUAL_ONLY_ROI_INDEX else None
                )
                # ROI 21 is always manual, so only count other review flags.
                if any(suffix != manual_only_suffix for suffix in reviews):
                    flagged += 1
            return len(auto_results), flagged

        def prepare_first_file(path):
            # File reads and detection start without waiting for the plotting
            # imports. Optional preloading runs those imports independently.
            # This worker still verifies them before Tk creates the preview.
            try:
                detect_all_files()
            except Exception as exc:
                if not cancelled.is_set():
                    prepared.put((None, ("error", exc.with_traceback(None))))
                return
            signature, first_result = auto_loads.get(prepared_tab_key, (
                None, ("error", RuntimeError(f"Could not open {path}")),
            ))
            try:
                if cancelled.is_set():
                    return
                from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
                from matplotlib.figure import Figure
                from matplotlib.patches import Rectangle
            except Exception as exc:
                first_result = ("error", exc.with_traceback(None))
            if cancelled.is_set():
                return
            current_signature = _source_snapshot(path)
            if current_signature != signature:
                # Detection results belong to the original pixels. Open the
                # replacement for manual review without merging those results.
                with auto_lock:
                    auto_results.pop(prepared_tab_key, None)
                signature = current_signature
                # An unreadable first file may also have been replaced.
                first_result = _read_roi_tab_source(path, signature)
            prepared.put((signature, first_result))

        def show_first_file():
            self._batch_roi_open_after_id = None
            if cancelled.is_set() or self.batch_roi_notebook is not notebook:
                return
            try:
                signature, result = prepared.get_nowait()
            except queue.Empty:
                if opening_guard is not None and opening_guard.missing_result():
                    signature = None
                    result = ("error", RuntimeError("Opening the ROI files stopped without returning a result. Please reopen the folder."))
                else:
                    update_auto_progress()
                    self._batch_roi_open_after_id = self.after(16, show_first_file)
                    return
            first_tab = notebook.tabs()[0] if notebook.tabs() else None
            if first_tab is not None and str(first_tab) != prepared_tab_key:
                start_first_file()
                return
            if first_tab is not None:
                update_auto_progress(force=True)
                state = self.batch_roi_tab_states[str(first_tab)]
                auto_file_count, auto_flagged_count = merge_auto_results()
                state["source_snapshot"] = signature
                state["_prepared_load"] = result
                loading_surface._step4_progress.stop()
                loading_surface._step4_progress.configure(mode="determinate")
                loading_surface._step4_progress.set(0.95)
                loading_surface._step4_message_label.configure(text="Preparing the first preview…")
                loading_surface.update_idletasks()
                try:
                    notebook.select(first_tab)
                except Exception as exc:
                    self._clear_batch_roi_session()
                    self._render_empty_canvas()
                    messagebox.showerror("Batch ROI", f"Could not prepare files.\n{exc}", parent=self)
                    return
                if auto_flagged_count:
                    self.status_var.set(
                        f"Auto ROI ran on {auto_file_count}/{len(auto_jobs)} file(s). "
                        f"{auto_flagged_count} file(s) have plots that need review. "
                        "Double-click an amber tile to review it."
                    )
                else:
                    self.status_var.set(
                        f"Auto ROI ran on {auto_file_count}/{len(auto_jobs)} file(s). "
                        "Review each tab, then build the stack."
                    )
                if auto_failures:
                    self.status_var.set(
                        self.status_var.get() + f" {len(auto_failures)} file(s) could not be processed."
                    )
            # Tk owns all figure/widget creation. Hide the loading surface
            # after the first canvas has settled its geometry and drawing.
            self._batch_roi_open_after_id = self.after_idle(finish_loading)

        def start_first_file():
            nonlocal prepared_tab_key, opening_guard
            if cancelled.is_set() or self.batch_roi_notebook is not notebook:
                return
            first_tab = notebook.tabs()[0] if notebook.tabs() else None
            if first_tab is None:
                self._batch_roi_open_after_id = self.after_idle(finish_loading)
                return
            path = self.batch_roi_tab_states[str(first_tab)]["path"]
            prepared_tab_key = str(first_tab)
            auto_jobs[:] = [
                (str(tab), self.batch_roi_tab_states[str(tab)]["path"])
                for tab in notebook.tabs()
                if str(tab) in self.batch_roi_tab_states
            ]
            auto_rois[:] = list(self.rois)
            auto_parameters.clear()
            auto_parameters.update(self._auto_detection_parameters())
            auto_results.clear()
            auto_loads.clear()
            auto_failures.clear()
            auto_roi_progress.clear()
            auto_progress[0] = 0
            try:
                loading_surface._step4_message_label.configure(
                    text="Please wait, opening files and running auto ROI…"
                )
            except tk.TclError:
                pass
            update_auto_progress()
            opening_guard = None
            try:
                worker = self._start_background_worker(lambda: prepare_first_file(path))
            except Exception as exc:
                prepared.put((None, ("error", exc.with_traceback(None))))
            else:
                if worker is not None:
                    opening_guard = WorkerCompletionGuard(worker)
            self._batch_roi_open_after_id = self.after(16, show_first_file)

        def open_next_tab():
            self._batch_roi_open_after_id = None
            if self.batch_roi_notebook is not notebook or not notebook.winfo_exists():
                return
            try:
                slice_started = time.monotonic()
                completed = next(tab_loader)
                for _ in range(7):
                    if time.monotonic() - slice_started >= 0.008:
                        break
                    try:
                        completed = next(tab_loader)
                    except StopIteration:
                        break
                loading_surface._step4_progress.set(
                    0.1 * (completed / max(1, len(paths)))
                )
            except StopIteration:
                start_first_file()
                return
            except Exception as exc:
                self._clear_batch_roi_session()
                self._render_empty_canvas()
                messagebox.showerror("Batch ROI", f"Could not prepare files.\n{exc}", parent=self)
                return
            loading_surface._step4_count_label.configure(
                text=f"{completed} of {len(paths)} files prepared"
            )
            loading_surface.lift()
            self._batch_roi_open_after_id = self.after(1, open_next_tab)

        # A timer alone does not flush Tk's pending geometry and CTk painting.
        # Finish mapping and drawing the loading controls before file reading
        # and the first Matplotlib render can block the event loop.
        loading_surface.update_idletasks()
        self._warm_batch_roi_tools()
        self._batch_roi_open_after_id = self.after(10, open_next_tab)

    def _batch_roi_tab_text(self, state: dict) -> str:
        """Keep folder titles fixed; ROI progress is shown in the controls."""
        folder = state.get("folder")
        return str(state.get("base_label") or (folder.name if folder else "Folder"))

    @staticmethod
    def _plot_theme_signature() -> tuple[str, ...]:
        """Return the effective plot colors used to render cached tab canvases."""
        return tuple(str(value) for value in _plot_palette().values())

    def _sync_active_batch_roi_state(self) -> None:
        tab_key = self._active_batch_roi_tab
        if not tab_key:
            return
        state = self.batch_roi_tab_states.get(tab_key)
        if state is None:
            return
        state["completed"] = dict(self.completed)
        state["excluded_rois"] = set(self.__dict__.get("excluded_rois", ()))
        state["auto_detection_reviews"] = dict(getattr(self, "auto_detection_reviews", {}))
        state["roi_clicks"] = {key: list(value) for key, value in self.roi_clicks.items()}
        state["roi_adjust_bounds"] = dict(getattr(self, "_roi_adjust_bounds", {}))
        state["current_roi_idx"] = int(self.current_roi_idx)
        state["profile_clicks"] = list(self.profile_clicks[:2])
        state["volume"] = self.volume
        state["image"] = self.image
        state["current_path"] = self.current_path
        state["current_stem"] = self.current_stem
        state["output_dir"] = self.output_dir_var.get()
        state["canvas"] = self.canvas
        state["figure"] = self.figure
        state["ax_profile"] = self.ax_profile
        state["ax_roi_grid"] = self.ax_roi_grid
        state["empty_placeholder"] = self.empty_placeholder
        state["current_profile"] = self._current_profile
        state["last_results_dir"] = getattr(self, "_last_results_dir", None)
        state["source_snapshot"] = self.__dict__.get("_source_snapshot")
        state["saved_stack_files"] = self.__dict__.get("_saved_stack_files")
        state["plot_theme_signature"] = self._plot_theme_signature()

    def _activate_batch_roi_tab(self, tab) -> None:
        state = self.batch_roi_tab_states.get(str(tab))
        if state is None:
            return
        # Initial batch preparation verifies the first source on its worker.
        # An in-memory tab has no on-disk source to verify.
        if ("source_snapshot" not in state or
                (self.__dict__.get("_batch_roi_open_cancel") is not None and "_prepared_load" in state)):
            self._show_batch_roi_tab(tab, state, state.get("source_snapshot"), state.get("_prepared_load"))
            return

        requested = self.__dict__.get("_batch_roi_selection")
        if requested is not None and requested[0] is tab:
            return
        pending = self.__dict__.get("_batch_roi_selection_worker")
        if pending is not None:
            pending.cancelled.set()
        switching = str(tab) != self._active_batch_roi_tab
        if switching and self._active_batch_roi_tab is not None:
            self._leave_batch_roi_tab()
            self._active_batch_roi_tab = None
            self.volume = self.image = self.current_path = None
            self.canvas = self.figure = self.ax_profile = self.ax_roi_grid = None
            self.empty_placeholder = self._current_profile = None
            self._stack_build_complete = False
        self._batch_roi_selection = (tab, state)
        if switching and not state.get("loaded"):
            self._set_batch_folder_label(state.get("folder"))
            self.status_var.set(f"Opening {state['path']}…")
            self._update_confirm_button_state()
        elif switching:
            self._update_roi_exclusion_button_state()
        if self.__dict__.get("_batch_roi_selection_after_id") is None:
            self._poll_batch_roi_selection()

    def _cancel_batch_roi_selection(self) -> None:
        self._batch_roi_selection = None
        pending = self.__dict__.get("_batch_roi_selection_worker")
        if pending is not None:
            pending.cancelled.set()
        job = self.__dict__.get("_batch_roi_selection_after_id")
        self._batch_roi_selection_after_id = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        if pending is not None and not self.__dict__.get("_step4_destroying", False):
            self._batch_roi_selection_after_id = self.after(10, self._poll_batch_roi_selection)

    def _poll_batch_roi_selection(self) -> None:
        self._batch_roi_selection_after_id = None
        requested = self._batch_roi_selection
        pending = self._batch_roi_selection_worker
        if pending is not None:
            try:
                signature, prepared, stack_current = pending.results.get_nowait()
            except queue.Empty:
                if pending.guard is None or not pending.guard.missing_result():
                    self._batch_roi_selection_after_id = self.after(10, self._poll_batch_roi_selection)
                    return
                signature, prepared, stack_current = (
                    pending.selection[1].get("source_snapshot"),
                    ("error", RuntimeError("Opening the ROI image stopped. Select the tab again.")),
                    True,
                )
            self._batch_roi_selection_worker = None
            if pending.selection is requested:
                self._batch_roi_selection = None
                tab, state = requested
                if self.batch_roi_tab_states.get(str(tab)) is state:
                    self._show_batch_roi_tab(
                        tab, state, signature, prepared,
                        stack_current=stack_current or state.get("saved_stack_files") != pending.saved_stack,
                    )
                    self._verify_inactive_batch_stacks()
                return

        if requested is None:
            return
        _tab, state = requested
        path = state["path"]
        previous = state.get("source_snapshot")
        saved = state.get("saved_stack_files")
        complete = bool(state.get("complete"))
        cached_volume = state.get("volume") if state.get("loaded") else None
        prepared = state.get("_prepared_load")
        results = queue.SimpleQueue()
        cancelled = threading.Event()

        def prepare():
            try:
                signature = _source_snapshot(path)
                if cancelled.is_set():
                    results.put((signature, None, True))
                    return
                matches = signature == previous
                stack_current = not complete or (matches and _snapshot_is_current(saved))
                if matches and cached_volume is not None:
                    result = ("loaded", cached_volume)
                elif matches and prepared is not None:
                    result = prepared
                else:
                    result = _read_roi_tab_source(path, signature)
            except Exception as exc:
                results.put((previous, ("error", exc.with_traceback(None)), True))
            else:
                results.put((signature, result, stack_current))

        try:
            worker = self._start_background_worker(prepare)
        except Exception as exc:
            results.put((previous, ("error", exc.with_traceback(None)), True))
            worker = None
        guard = WorkerCompletionGuard(worker) if worker is not None else None
        self._batch_roi_selection_worker = _ROITabLoad(requested, results, guard, saved, cancelled)
        self._batch_roi_selection_after_id = self.after(1, self._poll_batch_roi_selection)

    def _cancel_batch_roi_saved_scan(self) -> None:
        cancelled = self.__dict__.get("_batch_roi_saved_scan_cancel")
        if cancelled is not None:
            cancelled.set()
        self._batch_roi_saved_scan_cancel = None
        self._batch_roi_saved_scan_again = False
        job = self.__dict__.get("_batch_roi_saved_scan_after_id")
        self._batch_roi_saved_scan_after_id = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass

    def _verify_inactive_batch_stacks(self) -> None:
        """Refresh saved badges independently of opening the selected image."""
        if self._batch_roi_saved_scan_cancel is not None:
            self._batch_roi_saved_scan_again = True
            return
        notebook = self.batch_roi_notebook
        active = self._active_batch_roi_tab
        states = [
            (key, state) for key, state in self.batch_roi_tab_states.items()
            if key != active and state.get("complete")
        ]
        if not states:
            return
        snapshots = [
            (state.get("source_snapshot"), state.get("saved_stack_files"))
            for _key, state in states
        ]
        results = queue.SimpleQueue()
        cancelled = self._batch_roi_saved_scan_cancel = threading.Event()

        def scan():
            missing = []
            for index, (source, saved) in enumerate(snapshots):
                if cancelled.is_set():
                    return
                if not _snapshot_is_current(source) or not _snapshot_is_current(saved):
                    missing.append(index)
            results.put(missing)

        def finish():
            self._batch_roi_saved_scan_after_id = None
            if cancelled.is_set() or self.batch_roi_notebook is not notebook:
                return
            try:
                missing = results.get_nowait()
            except queue.Empty:
                if guard is None or not guard.missing_result():
                    self._batch_roi_saved_scan_after_id = self.after(16, finish)
                    return
                missing = []
            self._batch_roi_saved_scan_cancel = None
            changed = active_changed = False
            for index in missing:
                key, state = states[index]
                if (self.batch_roi_tab_states.get(key) is not state or not state.get("complete")
                        or (state.get("source_snapshot"), state.get("saved_stack_files")) != snapshots[index]):
                    continue
                state["complete"] = False
                state.pop("saved_stack_files", None)
                state["_plot_completion_dirty"] = True
                self._hide_grid_notice(notebook.nametowidget(key))
                changed = True
                if key == self._active_batch_roi_tab:
                    self._stack_build_complete = False
                    self._saved_stack_files = None
                    active_changed = True
            if changed:
                self._on_saved_stack_invalidated(active_changed=False)
                if active_changed and self.image is not None:
                    self._refresh_roi_list()
                    self._render_current_roi()
            if self._batch_roi_saved_scan_again:
                self._batch_roi_saved_scan_again = False
                self._verify_inactive_batch_stacks()

        try:
            worker = self._start_background_worker(scan)
        except Exception:
            self._batch_roi_saved_scan_cancel = None
            return
        guard = WorkerCompletionGuard(worker) if worker is not None else None
        self._batch_roi_saved_scan_after_id = self.after(16, finish)

    def _leave_batch_roi_tab(self) -> None:
        if getattr(self, "_auto_detecting", False) or getattr(self, "_stack_building", False):
            self._hide_grid_notice()
        self._invalidate_roi_work(redraw=False)
        self._close_profile_zoom()
        self._hide_roi_grid_hint()
        self._cancel_roi_update_animations(redraw=True)
        self._sync_active_batch_roi_state()

    def _show_batch_roi_tab(self, tab, state, signature, prepared, *, stack_current=True) -> None:
        tab_key = str(tab)
        active = tab_key == self._active_batch_roi_tab
        if not stack_current:
            state["complete"] = False
            state.pop("saved_stack_files", None)
            if active:
                self._stack_build_complete = False
                self._saved_stack_files = None
            else:
                self._hide_grid_notice(tab)
            self._on_saved_stack_invalidated(active_changed=active)
        if state.get("source_snapshot") != signature:
            # Measurements and rendered pixels are bound to the source version.
            if active:
                self._clear_current_roi_state()
                self._active_batch_roi_tab = None
            else:
                self._dispose_roi_plot(state.get("canvas"), state.get("figure"))
            metadata = {key: state[key] for key in ("path", "folder", "base_label") if key in state}
            state.clear()
            state.update(metadata, loaded=False, complete=False, source_snapshot=signature)
        if (
            tab_key == self._active_batch_roi_tab
            and state.get("loaded")
            and state.get("canvas") is not None
            and state.get("canvas") is getattr(self, "canvas", None)
            and state.get("plot_theme_signature") == self._plot_theme_signature()
        ):
            try:
                if self.canvas.get_tk_widget().winfo_exists():
                    if not stack_current:
                        self._refresh_roi_list()
                        self._render_current_roi()
                    return
            except tk.TclError:
                pass
        if self._active_batch_roi_tab is not None:
            self._leave_batch_roi_tab()
        self.plot_holder = tab
        self._active_batch_roi_tab = tab_key
        self._stack_build_complete = bool(state.get("complete"))
        if state.get("loaded") and self._restore_batch_roi_tab_from_cache(state):
            if not stack_current:
                self._render_current_roi()
            return
        self._set_batch_folder_label(state.get("folder"))
        self.canvas = None
        self.figure = None
        self.ax_profile = None
        self.ax_roi_grid = None
        self.empty_placeholder = None
        self._current_profile = None
        if prepared is None:
            self._load_path(state["path"], restore_state=state)
        else:
            self._install_roi_source(state["path"], signature, prepared, restore_state=state)

    def _restore_batch_roi_tab_from_cache(self, state: dict) -> bool:
        canvas = state.get("canvas")
        figure = state.get("figure")
        if canvas is None or figure is None:
            return False
        try:
            widget = canvas.get_tk_widget()
            if not widget.winfo_exists():
                return False
        except tk.TclError:
            return False

        self.volume = state.get("volume")
        self.image = state.get("image")
        self.current_path = state.get("current_path") or Path(state["path"])
        self._source_snapshot = state.get("source_snapshot")
        self._saved_stack_files = state.get("saved_stack_files")
        self._notify_image_path_changed()
        self.current_stem = state.get("current_stem") or self.current_path.stem
        self.canvas = canvas
        self.figure = figure
        self.ax_profile = state.get("ax_profile")
        self.ax_roi_grid = state.get("ax_roi_grid")
        self.empty_placeholder = state.get("empty_placeholder")
        self._current_profile = state.get("current_profile")
        self._last_results_dir = state.get("last_results_dir")
        self.completed = dict(state.get("completed") or {})
        self.excluded_rois = set(state.get("excluded_rois") or ())
        self.auto_detection_reviews = dict(state.get("auto_detection_reviews") or {})
        self.roi_clicks = {key: list(value) for key, value in (state.get("roi_clicks") or {}).items()}
        self._roi_adjust_bounds = dict(state.get("roi_adjust_bounds") or {})
        self.current_roi_idx = int(state.get("current_roi_idx") or 0)
        self.current_roi_idx = max(0, min(len(self.rois) - 1, self.current_roi_idx))
        self.profile_clicks = list((state.get("profile_clicks") or [])[:2])
        self._stack_build_complete = bool(state.get("complete"))

        self.input_dir_var.set(str(self.current_path.parent))
        self.output_dir_var.set(state.get("output_dir") or str(self.current_path.parent))
        self._set_batch_folder_label(state.get("folder"))
        self._sync_entry_vars_from_clicks()
        self._refresh_roi_list()
        if (state.pop("_plot_completion_dirty", False)
                or state.get("plot_theme_signature") != self._plot_theme_signature()):
            # Hidden tabs retain their Matplotlib artists. Redraw only if the
            # application appearance changed while this tab was inactive.
            self._render_current_roi()
            state["plot_theme_signature"] = self._plot_theme_signature()
        else:
            if self._current_profile is not None:
                self._update_profile_status(self._current_profile)
            self._update_confirm_button_state()
        self.status_var.set(
            f"Loaded {self.current_path}. {self._line_positioning_hint()}"
        )
        self._refresh_completion_notice_progress()
        self._update_continue_to_step5_button_state()
        self._open_automatic_profile_review()
        self._start_roi_review_pulse(defer=True)
        return True

    def _close_batch_roi_tab(self, notebook, tab) -> None:
        tab_key = str(tab)
        state = self.batch_roi_tab_states.pop(tab_key, None)
        requested = self.__dict__.get("_batch_roi_selection")
        was_loading = requested is not None and requested[1] is state
        if was_loading:
            self._cancel_batch_roi_selection()
        was_active = tab_key == self._active_batch_roi_tab
        if was_active:
            self._clear_current_roi_state()
            self._active_batch_roi_tab = None
        elif state is not None:
            self._dispose_roi_plot(state.get("canvas"), state.get("figure"))
        if state is not None:
            closed_path = state.get("path")
            self.batch_roi_paths = [path for path in self.batch_roi_paths if path != closed_path]
            state.clear()
        try:
            notebook.forget(tab)
        except tk.TclError:
            return
        tabs = notebook.tabs()
        if not tabs:
            self._clear_batch_roi_session()
            self._refresh_roi_list()
            self._render_empty_canvas()
            self.status_var.set("Ready - load a flattened OCT image to begin.")
        elif was_active or was_loading:
            notebook.select(notebook.select() or tabs[0])
        self._update_continue_to_step5_button_state()

        self._update_build_stack_button_state()

    def _mark_active_batch_roi_complete(self) -> None:
        tab_key = self._active_batch_roi_tab
        if not tab_key:
            return
        state = self.batch_roi_tab_states.get(tab_key)
        if state is None:
            return
        state["complete"] = True
        self._sync_active_batch_roi_state()

    def _select_next_incomplete_batch_roi_tab(self) -> bool:
        notebook = self.batch_roi_notebook
        if notebook is None:
            return False
        tabs = list(notebook.tabs())
        if not tabs:
            return False
        try:
            current = notebook.select()
            start_index = tabs.index(current) if current in tabs else -1
        except (tk.TclError, ValueError):
            start_index = -1

        for offset in range(1, len(tabs) + 1):
            tab_id = tabs[(start_index + offset) % len(tabs)]
            state = self.batch_roi_tab_states.get(str(notebook.nametowidget(tab_id)))
            if state is not None and not state.get("complete"):
                notebook.select(tab_id)
                return True
        return False

    def _load_next_batch_roi(self) -> None:
        next_index = self.batch_roi_index + 1
        if next_index >= len(self.batch_roi_paths):
            self.status_var.set(
                f"Processing complete. Processed {len(self.batch_roi_paths)} folder(s); "
                f"skipped {self.batch_roi_skipped} already complete."
            )
            self._show_processing_complete(
                "Every selected Step 4 folder in this batch is complete.",
                output_dir=getattr(self, "_last_results_dir", None),
            )
            self._auto_continue_to_step5()
            return

        self.batch_roi_index = next_index
        path = self.batch_roi_paths[self.batch_roi_index]
        self.status_var.set(
            f"Batch ROI {self.batch_roi_index + 1}/{len(self.batch_roi_paths)}: {path.parent}"
        )
        self._load_path(path)

    def _load_path(self, path: str | os.PathLike, *, restore_state: dict | None = None) -> None:
        signature = (restore_state or {}).get("source_snapshot") or _source_snapshot(path)
        try:
            _require_current_source(signature)
        except RuntimeError as exc:
            prepared = ("error", exc.with_traceback(None))
        else:
            prepared = (restore_state or {}).get("_prepared_load")
            if prepared is None:
                prepared = _read_roi_tab_source(path, signature)
        self._install_roi_source(path, signature, prepared, restore_state=restore_state)

    def _install_roi_source(self, path, signature, prepared, *, restore_state=None) -> None:
        self._clear_current_roi_state()
        kind, value = prepared
        if kind == "error":
            if restore_state is not None:
                self._dispose_roi_plot(restore_state.get("canvas"), restore_state.get("figure"))
                metadata = {
                    key: restore_state[key]
                    for key in ("path", "folder", "base_label") if key in restore_state
                }
                restore_state.clear()
                restore_state.update(
                    metadata, loaded=False, complete=False,
                    source_snapshot=signature, _prepared_load=prepared,
                )
            self._refresh_roi_list()
            self._render_empty_canvas()
            self._update_continue_to_step5_button_state()
            messagebox.showerror("Open error", str(value))
            return

        volume = value
        if restore_state is not None:
            restore_state.pop("_prepared_load", None)
        self._stack_build_complete = bool((restore_state or {}).get("complete"))
        self._warm_auto_detection_tools()
        self.volume = volume
        self.current_path = Path(path)
        self._source_snapshot = signature
        self._saved_stack_files = (restore_state or {}).get("saved_stack_files")
        self._notify_image_path_changed()
        self.current_stem = self.current_path.stem
        self.input_dir_var.set(str(self.current_path.parent))
        self._input_dir_user_selected = True
        if restore_state is not None:
            self.output_dir_var.set(restore_state.get("output_dir") or str(self.current_path.parent))
        elif not self._output_dir_user_selected:
            self.output_dir_var.set(str(self.current_path.parent))

        if restore_state is None:
            self._set_slice_zero()
        else:
            self.image = np.asarray(volume[0])
            self.completed = dict(restore_state.get("completed") or {})
            self.excluded_rois = set(restore_state.get("excluded_rois") or ())
            self.auto_detection_reviews = dict(restore_state.get("auto_detection_reviews") or {})
            self.roi_clicks = {key: list(value) for key, value in (restore_state.get("roi_clicks") or {}).items()}
            self._roi_adjust_bounds = dict(restore_state.get("roi_adjust_bounds") or {})
            self.current_roi_idx = int(restore_state.get("current_roi_idx") or 0)
            self.current_roi_idx = max(0, min(len(self.rois) - 1, self.current_roi_idx))
            self._load_current_roi_clicks()
            saved_clicks = list((restore_state.get("profile_clicks") or [])[:2])
            suffix = self._current_roi_suffix()
            if saved_clicks and suffix not in self.roi_clicks and suffix not in self.completed:
                self.profile_clicks = saved_clicks
                self._sync_entry_vars_from_clicks()
            self._refresh_roi_list()
            self._render_current_roi()
            restore_state["loaded"] = True
            self._sync_active_batch_roi_state()

        if restore_state is not None or self.batch_roi_paths:
            self._set_batch_folder_label(self.current_path.parent)
        else:
            self.image_label_var.set(
                f"{self.current_path.name}\nusing slice 0 of {volume.shape[0]} slice(s), "
                f"{volume.shape[2]} x {volume.shape[1]}, {volume.dtype}"
            )
        self.status_var.set(
            f"Loaded {self.current_path}. {self._line_positioning_hint()}"
        )
        self._update_continue_to_step5_button_state()

        if restore_state is not None:
            self._open_automatic_profile_review()
            self._start_roi_review_pulse()

    def _set_slice_zero(self, *, render: bool = True) -> None:
        if self.volume is None:
            return
        self._close_profile_zoom()
        self.image = np.asarray(self.volume[0])
        self.profile_clicks.clear()
        self.roi_clicks.clear()
        self._roi_adjust_bounds = {}
        self.auto_detection_reviews.clear()
        self.start_var.set("")
        self.end_var.set("")
        self.completed.clear()
        self.excluded_rois = set()
        self._load_current_roi_clicks()
        self._refresh_roi_list()
        if render:
            self._render_current_roi()

    def _awaiting_roi_tab_validation(self) -> bool:
        return (self.__dict__.get("_batch_roi_selection") is not None
                and self._active_batch_roi_tab is None)

    def _on_roi_selected(self, _event=None) -> None:
        if self._updating_roi_selection or self._awaiting_roi_tab_validation():
            return
        if self.roi_table is None:
            return
        selection = self.roi_table.selection()
        if not selection:
            return
        try:
            selected_idx = int(selection[0])
        except (TypeError, ValueError):
            return
        if selected_idx == self.current_roi_idx:
            return
        self._close_profile_zoom()
        self._remember_current_roi_clicks()
        self.current_roi_idx = selected_idx
        self._load_current_roi_clicks()
        self._update_roi_table_selection_style()
        self._update_roi_exclusion_button_state()
        self._render_current_roi()

    def _on_roi_table_checkbox_click(self, event) -> str | None:
        table = self.roi_table
        if (table.identify_column(event.x) != "#0"
                or table.identify_region(event.x, event.y) not in {"tree", "cell"}):
            return None
        row = table.identify_row(event.y)
        if row:
            table.focus_set()
            self._toggle_roi_exclusion(int(row))
        return "break"

    def _on_roi_table_checkbox_key(self, _event) -> str:
        selection = self.roi_table.selection()
        if selection:
            self._toggle_roi_exclusion(int(selection[0]))
        return "break"

    def _move_roi(self, delta: int) -> None:
        if self._awaiting_roi_tab_validation():
            return
        self._close_profile_zoom()
        self._remember_current_roi_clicks()
        self.current_roi_idx = max(0, min(len(self.rois) - 1, self.current_roi_idx + delta))
        self._load_current_roi_clicks()
        self._select_roi_in_list()
        self._render_current_roi()

    def _current_roi_suffix(self) -> str:
        return self.rois[self.current_roi_idx].suffix

    def _should_adjust_roi_bounds(self, suffix: str) -> bool:
        modes = getattr(self, "_roi_adjust_bounds", {})
        if suffix in modes:
            return modes[suffix]
        result = getattr(self, "completed", {}).get(suffix)
        return getattr(result, "manual_bounds", False) is not True

    def _set_roi_adjustment(self, suffix: str, adjust_bounds: bool) -> None:
        if not hasattr(self, "_roi_adjust_bounds"):
            self._roi_adjust_bounds = {}
        self._roi_adjust_bounds[suffix] = bool(adjust_bounds)

    def _remember_current_roi_clicks(self) -> None:
        suffix = self._current_roi_suffix()
        if self.profile_clicks:
            self.roi_clicks[suffix] = list(self.profile_clicks[:2])
        else:
            self.roi_clicks.pop(suffix, None)

    def _load_current_roi_clicks(self) -> None:
        suffix = self._current_roi_suffix()
        if suffix in self.roi_clicks:
            self.profile_clicks = list(self.roi_clicks[suffix][:2])
        elif suffix in self.completed:
            result = self.completed[suffix]
            self.profile_clicks = [float(result.start), float(result.end)]
        else:
            self.profile_clicks = []
        self._sync_entry_vars_from_clicks()

    def _sync_entry_vars_from_clicks(self) -> None:
        if self.profile_clicks:
            self.start_var.set(str(_clamp_profile_index(self.profile_clicks[0], self._current_profile_size())))
        else:
            self.start_var.set("")
        if len(self.profile_clicks) >= 2:
            self.end_var.set(str(_clamp_profile_index(self.profile_clicks[1], self._current_profile_size())))
        else:
            self.end_var.set("")

    def _select_roi_in_list(self) -> None:
        if self.roi_table is None:
            return
        iid = str(self.current_roi_idx)
        if self.roi_table.selection() != (iid,):
            self._updating_roi_selection = True
            self.roi_table.selection_set(iid)
            self.roi_table.focus(iid)
            self.after_idle(lambda: setattr(self, "_updating_roi_selection", False))
        self.roi_table.see(iid)
        self._update_roi_table_selection_style()
        self._update_roi_exclusion_button_state()

    def _update_roi_table_selection_style(self) -> None:
        review = self._roi_needs_review(self.current_roi_idx) and not self.__dict__.get("_stack_build_complete", False)
        if review != self.__dict__.get("_roi_table_review_selected", False):
            self.roi_table.configure(style="Review.Step4ROI.Treeview" if review else "Step4ROI.Treeview")
            self._roi_table_review_selected = review

    @staticmethod
    def _result_metric_values(result: ISezResult | None) -> tuple[str, ...]:
        """Format ROI table measurements using worker-safe image and numeric operations."""

        if result is None:
            return tuple("" for _name in RESULTS_HEADERS[1:])
        try:
            # Measurements describe the rendered curve, independent of the
            # selected tab or UI theme. Keep them with the result, so closing
            # a tab releases its cache and replacing/editing a curve refreshes it.
            signature = (float(result.center), *(
                (array.shape, array.dtype.str, array.tobytes())
                for array in map(np.asarray, (
                    result.normalized_x, result.normalized_y,
                    result.baseline_x, result.baseline_y,
                ))
            ))
            cached = getattr(result, "_aidas_metric_values", None)
            if cached is not None and cached[0] == signature:
                return cached[1]
            with make_isez_plot_image(result) as image:
                measurements = imagej_shape_measurements_from_frame(image)
            values = tuple(f"{float(measurements.get(name, 0.0)):.2f}" for name in RESULTS_HEADERS[1:])
            result._aidas_metric_values = (signature, values)
        except Exception:
            return tuple("" for _name in RESULTS_HEADERS[1:])
        return values

    def _roi_metric_values(self, roi: ISezROI) -> tuple[str, ...]:
        if roi.suffix in self.__dict__.get("excluded_rois", ()):
            return tuple("" for _name in RESULTS_HEADERS[1:])
        return self._result_metric_values(self.completed.get(roi.suffix))

    def _refresh_roi_list(self) -> None:
        if self.roi_table is None:
            return
        existing = self.roi_table.get_children("")
        reuse_rows = tuple(existing) == tuple(str(index) for index in range(len(self.rois)))
        previous = self.__dict__.get("_roi_list_values", ())
        if not reuse_rows:
            self.roi_table.delete(*existing)
        updated = []
        review_open = not self.__dict__.get("_stack_build_complete", False)
        for index, roi in enumerate(self.rois):
            excluded = self._is_roi_excluded(index)
            icon = self._roi_checkbox_images["unchecked" if excluded else "checked"]
            roi_label = "21" if roi.suffix == "fovea" else roi.suffix
            metrics = self._roi_metric_values(roi)
            needs_review = review_open and self._roi_needs_review(index)
            if needs_review:
                if roi.suffix not in self.completed:
                    metrics = self._result_metric_values(self._roi_overview_result(index))
                metrics = tuple(value or "N/A" for value in metrics)
            tags = ("roi_review",) if needs_review else ()
            values = (roi_label, *metrics)
            row = (excluded, tags, values)
            updated.append(row)
            if reuse_rows:
                if index >= len(previous) or previous[index] != row:
                    self.roi_table.item(str(index), image=icon, values=values, tags=tags)
            else:
                self.roi_table.insert("", "end", iid=str(index), image=icon, values=values, tags=tags)
        self._roi_list_values = updated
        excluded_count = sum(excluded for excluded, _, _ in updated)
        if excluded_count == len(updated):
            header_state = "unchecked"
        elif excluded_count == 0:
            header_state = "checked"
        else:
            header_state = "mixed"
        if header_state != self.__dict__.get("_roi_header_checkbox_state"):
            self.roi_table.heading("#0", image=self._roi_checkbox_images[header_state])
            self._roi_header_checkbox_state = header_state
        self._select_roi_in_list()
        self._update_build_stack_button_state()

    def _render_empty_canvas(self) -> None:
        self._stop_roi_review_pulse(redraw=False)
        self._close_profile_zoom()
        self._hide_roi_grid_hint()
        self._hide_grid_notice()
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        self.figure = None
        self.ax_profile = None
        self.ax_roi_grid = None
        self._current_profile = None
        self._update_confirm_button_state()
        if self.empty_placeholder is not None:
            self.empty_placeholder.destroy()
            self.empty_placeholder = None

        self.empty_placeholder = ttk.Label(
            self.plot_holder,
            text="Load a flattened OCT image",
            anchor="center",
        )
        self.empty_placeholder.pack(fill="both", expand=True)

    def _ensure_plot_canvas(self) -> None:
        if self.empty_placeholder is not None:
            self.empty_placeholder.destroy()
            self.empty_placeholder = None
        if self.canvas is not None and self.figure is not None:
            return

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        palette = _plot_palette()
        self.figure = Figure(figsize=(8.5, 5.2), dpi=100, facecolor=palette["figure"])
        grid = self.figure.add_gridspec(2, 1, height_ratios=[1.35, 0.95])
        self.ax_roi_grid = self.figure.add_subplot(grid[0, 0])
        self.ax_profile = self.figure.add_subplot(grid[1, 0])
        self.figure.subplots_adjust(left=0.065, right=0.965, bottom=0.085, top=0.985, hspace=0.13)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_holder)
        self.canvas.mpl_connect("button_press_event", self._on_profile_click)
        self.canvas.mpl_connect("motion_notify_event", self._on_plot_motion)
        self.canvas.mpl_connect("axes_leave_event", self._on_plot_axes_leave)
        self.canvas.mpl_connect("figure_leave_event", self._hide_roi_grid_hint)
        self.canvas._aidas_roi_grid_axes = self.ax_roi_grid
        self.canvas.mpl_connect("draw_event", self._cache_roi_grid_background)
        widget = self.canvas.get_tk_widget()
        widget.bind("<Configure>", self._on_plot_canvas_configure, add="+")
        widget.bind("<Map>", self._on_roi_grid_visibility_changed, add="+")
        widget.bind("<Unmap>", self._on_roi_grid_visibility_changed, add="+")
        widget.configure(
            background=palette["figure"],
            highlightthickness=0,
        )
        widget._aidas_line_positioning_checkbox = ctk.CTkCheckBox(
            widget,
            text="Disable automatic line positioning",
            variable=self.disable_line_positioning_var,
            command=self._on_line_positioning_changed,
            height=24,
            checkbox_width=18,
            checkbox_height=18,
            bg_color=COLOR_PAIRS["surface"],
        )
        widget._aidas_line_positioning_tooltip = HoverToolTip(
            widget._aidas_line_positioning_checkbox,
            "Checked: keep Start and End where you place them. "
            "Unchecked: position them at nearby minima. "
            "On a flat minimum, Start uses the right edge and End the left edge. "
            "Applies to new placements and corrections on this plot.",
        )

    def _place_line_positioning_checkbox(self) -> None:
        """Keep the native control in the gap between the two plot axes."""
        if self.canvas is None or self.ax_roi_grid is None or self.ax_profile is None:
            return
        checkbox = self.canvas.get_tk_widget().__dict__.get("_aidas_line_positioning_checkbox")
        if checkbox is None:
            return
        grid_bounds = self.ax_roi_grid.get_position()
        profile_bounds = self.ax_profile.get_position()
        gap_middle = (grid_bounds.y0 + profile_bounds.y1) / 2.0
        checkbox.place(relx=profile_bounds.x0, rely=1.0 - gap_middle, anchor="w")

    def _line_positioning_disabled(self) -> bool:
        variable = self.__dict__.get("disable_line_positioning_var")
        return bool(variable.get()) if variable is not None else False

    def _line_positioning_hint(self) -> str:
        if self._line_positioning_disabled():
            return "Click the exact Start and End positions on the profile."
        return "Click near the Start and End minima on the profile."

    def _on_line_positioning_changed(self) -> None:
        """Change future placements without moving or resaving existing lines."""
        self.profile_status_var.set(self._line_positioning_hint())

    def _on_plot_motion(self, event) -> None:
        if self.canvas is None:
            return
        index = self._roi_grid_index_at_event(event) if event.inaxes is self.ax_roi_grid else None
        try:
            self.canvas.get_tk_widget().configure(cursor="hand2" if index is not None else "")
        except tk.TclError:
            pass
        hint = getattr(self.ax_roi_grid, "_aidas_hover_hint", None)
        if hint is None:
            return
        if index is None:
            if hint.get_visible():
                hint.set_visible(False)
                self._redraw_roi_grid_hint()
            return
        position = (index % 7 + 0.5, 2 - index // 7 + 0.08)
        text = (
            "Double-click to zoom"
            if index in self.ax_roi_grid._aidas_preview_cells else "Click to select"
        )
        if self._roi_needs_review(index):
            text = ("Omitted from saved results" if self.__dict__.get("_stack_build_complete", False)
                    else "Double-click to review")
            position = (position[0], position[1] + 0.13)
        if self._roi_exclusion_checkbox_hit(index, event):
            if not self._can_change_roi_exclusion():
                text = "Exclusions are locked for this image"
            elif self.rois[index].suffix in self.__dict__.get("excluded_rois", ()):
                text = "Check to include this ROI"
            else:
                text = "Uncheck to exclude this ROI from Excel"
        if hint.get_visible() and hint.get_position() == position and hint.get_text() == text:
            return
        hint.set_position(position)
        hint.set_text(text)
        hint.set_visible(True)
        self._redraw_roi_grid_hint()

    def _on_plot_axes_leave(self, event) -> None:
        if event.inaxes is not self.ax_roi_grid:
            return
        self._hide_roi_grid_hint()

    def _hide_roi_grid_hint(self, _event=None) -> None:
        hint = getattr(getattr(self, "ax_roi_grid", None), "_aidas_hover_hint", None)
        if hint is None:
            return
        if hint.get_visible():
            hint.set_visible(False)
            if self.canvas is not None:
                self._redraw_roi_grid_hint()
        if self.canvas is not None:
            try:
                self.canvas.get_tk_widget().configure(cursor="")
            except tk.TclError:
                pass

    @classmethod
    def _cache_roi_grid_background(cls, event) -> None:
        from matplotlib.transforms import Bbox

        canvas = event.canvas
        ax = getattr(canvas, "_aidas_roi_grid_axes", None)
        if ax is None or canvas.supports_blit is not True:
            return
        # Hints are not clipped to the axes; on a narrow/high-DPI viewport
        # their text can extend past the left/right grid edges.
        bounds = canvas.figure.bbox
        region = Bbox.from_extents(
            bounds.x0, max(bounds.y0, ax.bbox.y0 - canvas.figure.dpi * 0.24),
            bounds.x1, bounds.y1,
        )
        ax._aidas_hover_region = region
        ax._aidas_hover_background = canvas.copy_from_bbox(region)
        cls._draw_roi_grid_overlays(ax)

    @staticmethod
    def _draw_roi_grid_overlays(ax) -> None:
        for name in ("_aidas_review_outline", "_aidas_hover_hint"):
            artist = getattr(ax, name, None)
            if artist is not None and artist.get_animated() and artist.get_visible():
                ax.draw_artist(artist)

    def _redraw_roi_grid_hint(self) -> None:
        """Update transient grid overlays without rendering the plots."""
        ax = self.ax_roi_grid
        background = getattr(ax, "_aidas_hover_background", None)
        canvas = self.canvas
        if (background is not None and canvas.supports_blit is True
                and not canvas.figure.stale):
            canvas.restore_region(background)
            self._draw_roi_grid_overlays(ax)
            canvas.blit(ax._aidas_hover_region)
        else:
            canvas.draw_idle()

    def _on_plot_canvas_configure(self, event) -> None:
        # TkAgg already resizes the figure bound to the event's own widget.
        # A hidden tab's Configure must never resize the active tab's figure.
        if self.canvas is not None and event.widget is self.canvas.get_tk_widget():
            self._place_line_positioning_checkbox()
            if self._layout_roi_exclusion_checkboxes():
                self.canvas.draw_idle()

    def _layout_roi_exclusion_checkboxes(self) -> bool:
        """Keep tile checkboxes square when Tk resizes the figure."""
        ax = self.__dict__.get("ax_roi_grid")
        cells = getattr(ax, "_aidas_grid_cells", ())
        if not cells:
            return False
        pixels = min(self.figure.dpi * 0.13, ax.bbox.width / 42, ax.bbox.height / 12)
        width = pixels * 7 / max(ax.bbox.width, 1)
        height = pixels * 3 / max(ax.bbox.height, 1)
        for index, cell in enumerate(cells):
            x, y = index % 7 + 0.04, 2 - index // 7 + 0.94 - height
            cell["exclude_box"].set(xy=(x, y), width=width, height=height)
            cell["number"].set_position((x + width + 0.04, y + height))
            cell["exclude_tick"].set_data(
                [x + width * ratio for ratio in (0.18, 0.42, 0.84)],
                [y + height * ratio for ratio in (0.50, 0.22, 0.80)],
            )
        return True

    def _render_current_roi(self) -> None:
        if self.image is None:
            self._render_empty_canvas()
            return

        roi = self.rois[self.current_roi_idx]
        try:
            profile = intensity_profile(self.image, roi)
        except Exception as exc:
            self.status_var.set(str(exc))
            return
        self._current_profile = profile

        new_canvas = self.canvas is None
        self._ensure_plot_canvas()
        self._draw_roi_overview_grid()

        xs = np.arange(1, profile.size + 1, dtype=np.float64)
        ymin = float(np.nanmin(profile))
        palette = _theme_matplotlib_figure(self.figure, self.ax_roi_grid, self.ax_profile)
        artists = getattr(self.ax_profile, "_aidas_profile_artists", None)
        if artists is None or artists[0] not in self.ax_profile.lines:
            self.ax_profile.clear()
            line, = self.ax_profile.plot([], [], linewidth=1.2)
            title = self.ax_profile.text(
                0.01, 0.96, "", ha="left", va="top",
                transform=self.ax_profile.transAxes, fontsize=9,
                bbox={"facecolor": palette["axes"], "edgecolor": "none", "alpha": 0.82, "pad": 2},
            )
            start_line = self.ax_profile.axvline(0, linewidth=1.2)
            end_line = self.ax_profile.axvline(0, linewidth=1.2)
            artists = self.ax_profile._aidas_profile_artists = (line, title, start_line, end_line)
            _theme_matplotlib_figure(self.figure, self.ax_profile)
        line, title, *boundaries = artists
        line.set_data(xs, profile)
        line.set_color(palette["line"])
        if self.ax_profile.get_xlim() != (0, 140):
            self.ax_profile.set_xlim(0, 140)
        if self.ax_profile.get_ylim() != (ymin, ymin + 20):
            self.ax_profile.set_ylim(ymin, ymin + 20)
        self.ax_profile.set_position([0.12, 0.085, 0.78, 0.30])
        title.set(text=f"ROI {roi.suffix}", color=palette["text"])
        title.get_bbox_patch().set_facecolor(palette["axes"])
        bounds = self.profile_clicks[:2] or self._review_estimate_bounds(roi.suffix) or ()
        for idx, boundary in enumerate(boundaries):
            boundary.set_color(palette["primary"] if idx == 0 else palette["danger"])
            boundary.set_visible(idx < len(bounds))
            if idx < len(bounds):
                boundary.set_xdata([bounds[idx]] * 2)

        canvas_widget = self.canvas.get_tk_widget()
        if not canvas_widget.winfo_manager():
            canvas_widget.pack(fill="both", expand=True)
        if new_canvas or self.__dict__.get("_batch_roi_loading_surface") is not None:
            # Let packing/resize settle before painting the initial figure;
            # otherwise TkAgg immediately redraws the provisional size again.
            self.canvas.draw_idle()
        else:
            self.canvas.draw()
        self._place_line_positioning_checkbox()
        self._update_profile_status(profile)
        self._update_confirm_button_state()
        self._start_roi_review_pulse()

    def _review_estimate_bounds(self, suffix: str) -> tuple[float, float] | None:
        """Return unsaved boundaries for a vetted estimate awaiting confirmation."""
        if (suffix in self.completed or suffix in self.__dict__.get("excluded_rois", ())
                or self.__dict__.get("_stack_build_complete", False)):
            return None
        review = self.__dict__.get("auto_detection_reviews", {}).get(suffix)
        if isinstance(review, ProfileBoundaryDetection) and review.extended_end_search:
            return float(review.start), float(review.end)
        return None

    def _roi_overview_result(self, index: int) -> ISezResult | None:
        if self.image is None or index >= len(self.rois):
            return None
        roi = self.rois[index]
        if roi.suffix in self.__dict__.get("excluded_rois", ()):
            return None
        confirmed = self.completed.get(roi.suffix)
        if index == self.current_roi_idx:
            clicks = list(self.profile_clicks[:2])
            # A completed ROI can be edited.  Prefer the current two-point
            # selection so the overview previews the replacement result before
            # the idle auto-save updates ``self.completed`` and the table.
            if len(clicks) < 2 and confirmed is not None:
                return confirmed
        elif confirmed is not None:
            return confirmed
        else:
            clicks = list((self.roi_clicks.get(roi.suffix) or [])[:2])
        if not clicks:
            clicks = self._review_estimate_bounds(roi.suffix) or ()
        if len(clicks) < 2:
            return None

        adjust_bounds = self._should_adjust_roi_bounds(roi.suffix)
        preview_key = (roi, clicks[0], clicks[1], adjust_bounds)
        # The plot grid and the review row share the same provisional result.
        values = self.__dict__
        state = values.get("batch_roi_tab_states", {}).get(values.get("_active_batch_roi_tab"), values)
        source, previews = state.get("_roi_preview_cache", (None, None))
        if source is not self.image:
            previews = {}
            state["_roi_preview_cache"] = (self.image, previews)
        cached = previews.get(roi.suffix)
        if cached is not None and cached[0] == preview_key:
            return cached[1]
        try:
            result = analyze_and_save_roi(
                self.image, roi, start_click=clicks[0], end_click=clicks[1],
                adjust_bounds=adjust_bounds,
            )
        except Exception:
            return None
        previews[roi.suffix] = (preview_key, result)
        return result

    def _draw_roi_overview_grid(self) -> None:
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Rectangle

        ax = self.ax_roi_grid
        if ax is None:
            return

        cells = getattr(ax, "_aidas_grid_cells", None)
        reuse = bool(cells) and cells[0]["box"] in ax.patches
        if not reuse:
            ax.clear()
            cells = ax._aidas_grid_cells = []
        ax._aidas_hover_background = None
        palette = _theme_matplotlib_figure(self.figure, ax)
        ax.set_xlim(0, 7)
        ax.set_ylim(0, 3)
        ax.set_axis_off()
        ax.set_facecolor(palette["axes"])
        # Keep hover artists with their axes, including canvases cached per file.
        ax._aidas_preview_cells = set()
        enabled = self._can_change_roi_exclusion()
        review_outlines = []

        for index in range(21):
            col = index % 7
            row = 2 - (index // 7)
            active = index == self.current_roi_idx
            suffix = self.rois[index].suffix if index < len(self.rois) else ""
            excluded = suffix in self.__dict__.get("excluded_rois", ())
            updated = suffix in self._flashing_updated_rois
            needs_review = self._roi_needs_review(index)
            omitted = needs_review and self.__dict__.get("_stack_build_complete", False)
            if needs_review and not omitted:
                left, right = col + 0.03, col + 0.97
                bottom, top = row + 0.03, row + 0.97
                review_outlines.append(((left, bottom), (right, bottom), (right, top),
                                        (left, top), (left, bottom)))
            if excluded:
                face = palette["axes"]
            elif updated:
                face = palette["success_soft"]
            elif needs_review and not omitted:
                face = palette["warning_soft"]
            elif active:
                face = palette["primary_soft"]
            else:
                face = palette["axes"]
            edge = palette["primary"] if active else palette["grid"]
            width = 1.5 if active else 0.6
            if not reuse:
                box = Rectangle(
                    (col, row),
                    1,
                    1,
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=width,
                    zorder=2 if active else 1,
                    clip_on=False,
                )
                ax.add_patch(box)
                number = ax.text(
                    col + 0.20, row + 0.94, str(index + 1),
                    ha="left", va="top", fontsize=7,
                )
                exclude_box = Rectangle(
                    (0, 0), 0, 0,
                    linewidth=0.9, zorder=4,
                )
                ax.add_patch(exclude_box)
                exclude_tick, = ax.plot([], [], linewidth=1.25, solid_capstyle="round", zorder=5)
                status = ax.text(
                    col + 0.96, row + 0.94, "",
                    ha="right", va="top", fontsize=7, weight="bold",
                )
                curve, = ax.plot([], [], linewidth=0.75)
                baseline, = ax.plot([], [], linewidth=0.55)
                cells.append(dict(box=box, number=number, status=status,
                                  curve=curve, baseline=baseline,
                                  exclude_box=exclude_box, exclude_tick=exclude_tick))
            cell = cells[index]
            cell["box"].set(facecolor=face, edgecolor=edge, linewidth=width,
                            zorder=2 if active else 1)
            cell["number"].set(color=palette["text"], weight="bold" if active else "normal",
                               visible=index < len(self.rois))
            cell["exclude_box"].set(
                facecolor=palette["axes"] if excluded else palette["primary"],
                edgecolor=palette["muted"] if excluded else palette["primary"],
                alpha=1.0 if enabled else 0.5,
                visible=index < len(self.rois),
            )
            cell["exclude_tick"].set(
                color="white", alpha=1.0 if enabled else 0.5,
                visible=not excluded and index < len(self.rois),
            )
            cell["status"].set_visible(index < len(self.rois))
            cell["curve"].set(color=palette["line"], visible=False)
            cell["baseline"].set(color=palette["muted"], visible=False)

            if index >= len(self.rois):
                continue

            roi = self.rois[index]
            done = roi.suffix in self.completed
            if excluded or omitted:
                status_symbol = "Excluded" if excluded else "Omitted"
                status_color = palette["muted"]
            elif needs_review:
                status_symbol, status_color = "Needs review", palette["warning"]
            elif done:
                status_symbol, status_color = "\u2713", palette["success"]
            else:
                status_symbol, status_color = "x", palette["danger"]
            long_status = excluded or needs_review
            cell["status"].set(
                text=status_symbol, color=status_color,
                position=(col + 0.50, row + 0.05) if long_status else (col + 0.96, row + 0.94),
                ha="center" if long_status else "right",
                va="bottom" if long_status else "top",
            )

            result = self._roi_overview_result(index)
            if result is None:
                continue
            ax._aidas_preview_cells.add(index)

            center = float(result.center)
            x_min = center - MATLAB_ISEZ_X_HALF_WIDTH
            x_max = center + MATLAB_ISEZ_X_HALF_WIDTH
            y_min, y_max = MATLAB_ISEZ_Y_LIMITS

            def to_cell(xs, ys):
                xs = np.asarray(xs, dtype=np.float64)
                ys = np.asarray(ys, dtype=np.float64)
                x_scaled = col + 0.08 + ((xs - x_min) / (x_max - x_min)) * 0.84
                y_scaled = row + 0.10 + ((ys - y_min) / (y_max - y_min)) * 0.78
                mask = (
                    np.isfinite(x_scaled)
                    & np.isfinite(y_scaled)
                    & (x_scaled >= col + 0.04)
                    & (x_scaled <= col + 0.96)
                    & (y_scaled >= row + 0.04)
                    & (y_scaled <= row + 0.90)
                )
                return x_scaled[mask], y_scaled[mask]

            x_curve, y_curve = to_cell(result.normalized_x, result.normalized_y)
            cell["curve"].set_data(x_curve, y_curve)
            if x_curve.size >= 2:
                cell["curve"].set_visible(True)
            x_base, y_base = to_cell(result.baseline_x, result.baseline_y)
            cell["baseline"].set_data(x_base, y_base)
            if x_base.size >= 2:
                cell["baseline"].set_visible(True)

        self._layout_roi_exclusion_checkboxes()
        if not reuse:
            ax._aidas_review_outline = LineCollection(
                [], linewidths=1.6, alpha=0.82, visible=False, zorder=6,
            )
            ax.add_collection(ax._aidas_review_outline, autolim=False)
            ax._aidas_hover_hint = ax.text(
                0, 0, "", ha="center", va="bottom", fontsize=6,
                color=palette["muted"], visible=False, zorder=5,
                bbox={"facecolor": palette["axes"], "edgecolor": "none", "pad": 1.5},
            )
        animated = getattr(self.canvas, "supports_blit", False) is True
        outline = ax._aidas_review_outline
        outline.set(color=palette["warning"], animated=animated)
        outline.set_segments(review_outlines)
        if not review_outlines:
            self._stop_roi_review_pulse(redraw=False)
        hint = ax._aidas_hover_hint
        hint.set(color=palette["muted"], visible=False,
                 animated=animated)
        hint.get_bbox_patch().set_facecolor(palette["axes"])

    def _on_roi_grid_visibility_changed(self, event) -> None:
        canvas = self.canvas
        if canvas is not None and event.widget is canvas.get_tk_widget():
            if event.type == tk.EventType.Map:
                self._start_roi_review_pulse(defer=True)
            else:
                self._stop_roi_review_pulse(redraw=False)

    def _start_roi_review_pulse(self, *, defer=False) -> None:
        if self.__dict__.get("_roi_review_pulse_after_id") is not None:
            return
        outline = getattr(self.__dict__.get("ax_roi_grid"), "_aidas_review_outline", None)
        if outline is None or not outline.get_paths():
            return
        if defer:
            # Map callbacks can precede the selected page's final geometry.
            self._roi_review_pulse_after_id = self.after(16, self._pulse_roi_review)
        else:
            self._pulse_roi_review()

    def _pulse_roi_review(self) -> None:
        """Keep blinking while the active grid has visible review flags."""
        self._roi_review_pulse_after_id = None
        values = self.__dict__
        outline = getattr(values.get("ax_roi_grid"), "_aidas_review_outline", None)
        canvas = values.get("canvas")
        if (outline is None or not outline.get_paths()
                or canvas is None or not canvas.get_tk_widget().winfo_viewable()
                or values.get("_profile_zoom_dialog") is not None or values.get("_opening_profile_zoom", False)
                or values.get("_batch_roi_loading_surface") is not None
                or values.get("_stack_building", False) or values.get("_stack_build_complete", False)
                or values.get("_step4_destroying", False)):
            self._stop_roi_review_pulse(redraw=False)
            return

        outline.set_visible(not outline.get_visible())
        self._redraw_roi_grid_hint()
        self._roi_review_pulse_after_id = self.after(
            self.ROI_REVIEW_PULSE_INTERVAL_MS, self._pulse_roi_review,
        )

    def _stop_roi_review_pulse(self, *, redraw: bool = True) -> None:
        job = self.__dict__.get("_roi_review_pulse_after_id")
        self._roi_review_pulse_after_id = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        outline = getattr(self.__dict__.get("ax_roi_grid"), "_aidas_review_outline", None)
        if outline is not None and outline.get_visible():
            outline.set_visible(False)
            if redraw:
                self._redraw_roi_grid_hint()

    def _redraw_roi_update_flash(self) -> None:
        if self.ax_roi_grid is None:
            return
        self._draw_roi_overview_grid()
        if self.canvas is not None:
            self.canvas.draw_idle()

    def _cancel_roi_update_animation(self, suffix: str, *, redraw: bool) -> None:
        job = self._roi_update_animation_jobs.pop(suffix, None)
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        self._flashing_updated_rois.discard(suffix)
        if redraw:
            self._redraw_roi_update_flash()

    def _cancel_roi_update_animations(self, *, redraw: bool) -> None:
        jobs = list(self._roi_update_animation_jobs.values())
        self._roi_update_animation_jobs.clear()
        for job in jobs:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        had_flashing_rois = bool(self._flashing_updated_rois)
        self._flashing_updated_rois.clear()
        if redraw and had_flashing_rois:
            self._redraw_roi_update_flash()

    def _start_roi_update_animation(self, suffix: str) -> None:
        """Briefly pulse a saved ROI cell's background, then restore it."""
        self._cancel_roi_update_animation(suffix, redraw=False)
        flashes_remaining = 8

        def flash() -> None:
            nonlocal flashes_remaining
            if suffix not in self.completed:
                self._roi_update_animation_jobs.pop(suffix, None)
                self._flashing_updated_rois.discard(suffix)
                self._redraw_roi_update_flash()
                return

            if suffix in self._flashing_updated_rois:
                self._flashing_updated_rois.discard(suffix)
            else:
                self._flashing_updated_rois.add(suffix)
            self._redraw_roi_update_flash()
            flashes_remaining -= 1

            if flashes_remaining > 0:
                self._roi_update_animation_jobs[suffix] = self.after(140, flash)
            else:
                self._flashing_updated_rois.discard(suffix)
                self._roi_update_animation_jobs.pop(suffix, None)

        flash()

    def _preserve_main_profile_plateau_edges(self) -> None:
        """Keep snapped flat minima after the MATLAB endpoint adjustment.

        Apply the existing adjustment once, retaining its result for any
        non-plateau endpoint. Store the resulting pair as exact bounds so later
        previews and saves cannot move a selected plateau edge again.
        """
        values = self._current_profile
        if values.size < 4:
            return
        start, end = (int(sample) for sample in self.profile_clicks[:2])
        plateau_edges = []
        for sample, boundary in ((start, "start"), (end, "end")):
            value = values[sample - 1]
            on_plateau = np.isfinite(value) and (
                (sample > 1 and values[sample - 2] == value)
                or (sample < values.size and values[sample] == value)
            )
            edge = None
            if on_plateau:
                left = _nearest_local_minimum(values, sample, search_radius=0, boundary="end")[0]
                right = _nearest_local_minimum(values, sample, search_radius=0, boundary="start")[0]
                is_minimum = (
                    (left == 1 or values[left - 2] >= value)
                    and (right == values.size or values[right] >= value)
                )
                if is_minimum:
                    edge = right if boundary == "start" else left
            plateau_edges.append(edge)
        if all(edge is None for edge in plateau_edges):
            return
        adjusted_start, adjusted_end, _slope = adjust_isez_bounds(values, start, end)
        final_start = adjusted_start if plateau_edges[0] is None else plateau_edges[0]
        final_end = adjusted_end if plateau_edges[1] is None else plateau_edges[1]
        # A shared plateau cannot supply two inward-facing, ordered edges.
        # Preserve the valid selection rather than crossing its boundaries.
        if final_start >= final_end:
            return
        self.profile_clicks = [float(final_start), float(final_end)]
        self._set_roi_adjustment(self._current_roi_suffix(), False)

    def _on_profile_click(self, event) -> None:
        if event.inaxes is self.ax_roi_grid:
            self._select_roi_from_grid_click(event)
            return
        if (
            event.inaxes is not self.ax_profile
            or event.xdata is None
            or getattr(event, "button", 1) != 1
        ):
            return
        if self.image is None or self._current_profile is None:
            return
        if self._current_roi_suffix() in self.__dict__.get("excluded_rois", set()):
            return

        self._close_profile_zoom()
        self._mark_roi_manually_edited()
        manual_positioning = self._line_positioning_disabled()
        previous_bounds = tuple(self.profile_clicks[:2])
        previous_adjustment = self._should_adjust_roi_bounds(self._current_roi_suffix())
        if len(self.profile_clicks) >= 2:
            start, end = sorted(self.profile_clicks[:2])
            boundary = (
                "start"
                if abs(float(event.xdata) - start) <= abs(float(event.xdata) - end)
                else "end"
            )
        else:
            boundary = "start" if not self.profile_clicks else "end"
        if manual_positioning:
            click, intensity = _nearest_profile_sample(self._current_profile, event.xdata)
        else:
            click, intensity = _nearest_local_minimum(
                self._current_profile, event.xdata, boundary=boundary,
            )
        self._set_roi_adjustment(self._current_roi_suffix(), not manual_positioning)
        if len(self.profile_clicks) >= 2:
            start, end = _updated_profile_bounds(
                start,
                end,
                boundary=boundary,
                sample=click,
                n_points=self._current_profile.size,
            )
            self.profile_clicks = [float(start), float(end)]
            selection_action = f"{boundary.title()} corrected"
        else:
            reversed_selection = bool(self.profile_clicks and click < self.profile_clicks[0])
            self.profile_clicks.append(float(click))
            if len(self.profile_clicks) == 2:
                self.profile_clicks.sort()
                if reversed_selection and not manual_positioning:
                    # The main plot also accepts End before Start. Reassign
                    # plateau edges to the final roles without another search.
                    directed = [
                        float(_nearest_local_minimum(
                            self._current_profile, sample, search_radius=0, boundary=role,
                        )[0])
                        for sample, role in zip(self.profile_clicks, ("start", "end"))
                    ]
                    if directed[0] < directed[1]:
                        self.profile_clicks = directed
            selection_action = "Start selected" if len(self.profile_clicks) == 1 else "End selected"

        if not manual_positioning and len(self.profile_clicks) == 2:
            if tuple(self.profile_clicks) == previous_bounds and not previous_adjustment:
                # Repeating the same placement must not adjust an already
                # finalized opposite endpoint by another sample on each click.
                self._set_roi_adjustment(self._current_roi_suffix(), False)
            else:
                self._preserve_main_profile_plateau_edges()
        self._sync_entry_vars_from_clicks()
        self._remember_current_roi_clicks()
        if len(self.profile_clicks) == 1:
            self._render_current_roi()
            position_kind = "sample" if manual_positioning else "local minimum"
            end_hint = "Click the End position." if manual_positioning else "Click near the end minimum."
            self.profile_status_var.set(
                f"{selection_action}: {position_kind} {click} ({intensity:.4f}). {end_hint}"
            )
        else:
            # Keep the corrected profile visible while its measurement saves.
            self._render_current_roi()
            self._queue_roi_auto_save()

    def _roi_needs_review(self, index: int) -> bool:
        if not 0 <= index < len(self.rois):
            return False
        suffix = self.rois[index].suffix
        return (
            suffix in self.__dict__.get("auto_detection_reviews", {})
            and suffix not in self.__dict__.get("excluded_rois", ())
        )

    def _pending_review_indices(self) -> list[int]:
        return [index for index in range(len(self.rois)) if self._roi_needs_review(index)]

    def _review_next_plot(self) -> None:
        values = self.__dict__
        if (self.image is None or values.get("_step4_destroying", False)
                or values.get("_stack_building", False) or values.get("_stack_build_complete", False)
                or values.get("_batch_roi_loading_surface") is not None):
            return
        pending = self._pending_review_indices()
        if not pending:
            return
        index = pending[0]
        if index != self.current_roi_idx:
            self._close_profile_zoom()
            self._remember_current_roi_clicks()
            self.current_roi_idx = index
            self._load_current_roi_clicks()
            self._select_roi_in_list()
            self._render_current_roi()
        self._open_profile_zoom(index)

    def _profile_zoom_closed(self, dialog) -> None:
        if self._profile_zoom_dialog is not dialog:
            return
        self._profile_zoom_dialog = None
        self._resume_exclusion_handoff(dialog)
        if self.__dict__.get("_roi_review_handoff_after_id") is not None:
            return
        self._start_roi_review_pulse()

    def _close_profile_zoom(self) -> None:
        dialog = getattr(self, "_profile_zoom_dialog", None)
        self.__dict__.pop("_deferred_exclusion_handoff", None)
        if dialog is None:
            return
        self._profile_zoom_dialog = None
        try:
            dialog.close()
        except tk.TclError:
            pass

    def _open_profile_zoom(self, index: int) -> None:
        if self.image is None or index != self.current_roi_idx:
            return
        if getattr(self, "_opening_profile_zoom", False):
            return

        # Tk can process another click while the dialog is being initialized,
        # before its constructor returns and _profile_zoom_dialog is assigned.
        # A pending quick-save must not advance the ROI while its editor opens.
        pending_save = getattr(self, "_auto_save_after_id", None)
        if pending_save is not None:
            self.after_cancel(pending_save)
            self._auto_save_after_id = None
        self._opening_profile_zoom = True
        error = None
        try:
            existing = self._profile_zoom_dialog
            if existing is not None:
                try:
                    if existing.winfo_exists() and existing.roi_index == index:
                        existing._focus_window()
                        return
                except tk.TclError:
                    pass
                self._close_profile_zoom()

            options = self._profile_zoom_options(index)
            if options is None:
                return
            self._stop_roi_review_pulse()
            has_foveola = len(self.rois) > AUTO_MANUAL_ONLY_ROI_INDEX
            path = self.__dict__.get("current_path")
            self._profile_zoom_dialog = Step4ProfileZoomDialog(
                self, **options,
                source_folder=Path(path).parent.name.strip() if path is not None else "",
                navigation_indices=list(range(len(self.rois))),
                on_navigate=self._navigate_profile_zoom,
                on_preview=self._profile_zoom_measurements,
                on_apply=self._apply_profile_zoom_clicks,
                on_save=self._save_profile_zoom_clicks,
                on_close=self._profile_zoom_closed,
                on_set_excluded=self._set_profile_zoom_exclusion,
                on_foveola=self._continue_to_foveola if has_foveola else None,
                foveola_after_index=AUTO_MANUAL_ONLY_ROI_INDEX - 1 if has_foveola else None,
            )
        except Exception as exc:
            self._profile_zoom_dialog = None
            error = exc
        finally:
            self._opening_profile_zoom = False
        if error is not None:
            messagebox.showerror("Profile Detail", f"Could not open the detailed profile.\n{error}", parent=self)
            self._start_roi_review_pulse()

    def _open_automatic_profile_review(self) -> None:
        """Open the full profile sequence once after automatic detection."""
        values = self.__dict__
        if (values.get("image") is None or values.get("_step4_destroying", False)
                or values.get("_stack_building", False) or values.get("_stack_build_complete", False)
                or values.get("_batch_roi_open_cancel") is not None):
            return
        state = values
        if values.get("batch_roi_notebook") is not None:
            state = values.get("batch_roi_tab_states", {}).get(values.get("_active_batch_roi_tab"))
            if state is None or state.get("complete", False):
                return
        if (not state.get("_automatic_profile_review_ready", False)
                or state.get("_automatic_profile_review_opened", False)):
            return
        state["_automatic_profile_review_opened"] = True
        if values.get("_profile_zoom_dialog") is not None:
            return
        if not any(
            self.completed.get(roi.suffix) is not None
            and not (self._is_roi_excluded(index) or self._roi_needs_review(index))
            for index, roi in enumerate(self.rois[:AUTO_MANUAL_ONLY_ROI_INDEX])
        ):
            return
        if self.current_roi_idx != 0:
            self._remember_current_roi_clicks()
            self.current_roi_idx = 0
            self._load_current_roi_clicks()
            self._select_roi_in_list()
            self._render_current_roi()
        self._open_profile_zoom(0)
        if values.get("batch_roi_notebook") is not None:
            self._sync_active_batch_roi_state()

    def _continue_to_foveola(self) -> None:
        """Select the manual fovea after closing the peripheral profile review."""
        if (self.image is None or len(self.rois) <= AUTO_MANUAL_ONLY_ROI_INDEX
                or self.__dict__.get("_step4_destroying", False)):
            return
        self._close_profile_zoom()
        self._remember_current_roi_clicks()
        self.current_roi_idx = AUTO_MANUAL_ONLY_ROI_INDEX
        self._load_current_roi_clicks()
        self._select_roi_in_list()
        self._render_current_roi()
        self.status_var.set("Now select the start and end of the foveola profile (ROI 21).")
        if self.__dict__.get("batch_roi_notebook") is not None:
            self._sync_active_batch_roi_state()

    def _profile_zoom_options(self, index: int) -> dict | None:
        if self.image is None or not 0 <= index < len(self.rois):
            return None
        roi = self.rois[index]
        excluded = self._is_roi_excluded(index)
        review = self.__dict__.get("auto_detection_reviews", {}).get(roi.suffix)
        needs_review = review is not None
        confirmed = self.completed.get(roi.suffix)
        result = confirmed if excluded else (None if needs_review else self._roi_overview_result(index))
        if index == self.current_roi_idx:
            clicks = list(self.profile_clicks[:2])
        else:
            clicks = list(getattr(self, "roi_clicks", {}).get(roi.suffix, [])[:2])
        if len(clicks) < 2 and result is not None:
            clicks = [float(result.start), float(result.end)]
        if not clicks:
            clicks = self._review_estimate_bounds(roi.suffix) or ()
        return {
            "roi_index": index, "roi_suffix": "21" if roi.suffix == "fovea" else roi.suffix,
            "profile": intensity_profile(self.image, roi),
            "start": clicks[0] if clicks else None, "end": clicks[1] if len(clicks) == 2 else None,
            "saved_bounds": (confirmed.start, confirmed.end) if confirmed is not None else None,
            "adjust_bounds": self._should_adjust_roi_bounds(roi.suffix),
            "saved_adjust_bounds": (getattr(confirmed, "manual_bounds", False) is not True)
                                   if confirmed is not None else None,
            "requires_confirmation": confirmed is None or needs_review,
            "review_required": needs_review,
            "excluded": excluded,
            "can_change_exclusion": self._can_change_roi_exclusion(),
            "read_only": self.__dict__.get("_stack_build_complete", False) and (confirmed is None or needs_review),
        }

    def _set_profile_zoom_exclusion(self, index: int, excluded: bool) -> bool:
        if self.image is not None and index == self.current_roi_idx:
            return self._set_roi_exclusion(index, excluded, close_zoom=False)
        return 0 <= index < len(self.rois) and self._is_roi_excluded(index)

    def _resume_exclusion_handoff(self, dialog) -> None:
        if dialog is not None and self.__dict__.pop("_deferred_exclusion_handoff", None) is dialog:
            self._queue_completed_roi_handoff()

    def _navigate_profile_zoom(self, index: int) -> dict | None:
        """Select an available ROI without closing its editor or saving edits."""
        options = self._profile_zoom_options(index)
        if options is None:
            return None
        self._remember_current_roi_clicks()
        self.current_roi_idx = index
        self._current_profile = options["profile"]
        self._load_current_roi_clicks()
        self._select_roi_in_list()
        self._render_current_roi()
        self._resume_exclusion_handoff(self.__dict__.get("_profile_zoom_dialog"))
        return options

    def _profile_zoom_measurements(
        self, index: int, start: int, end: int, *, adjust_bounds: bool = True,
    ) -> dict[str, float]:
        if self.image is None or index != self.current_roi_idx:
            raise ValueError("The selected ROI is no longer active.")
        result = analyze_and_save_roi(
            self.image,
            self.rois[index],
            start_click=start,
            end_click=end,
            adjust_bounds=adjust_bounds,
        )
        return imagej_shape_measurements_from_frame(make_isez_plot_image(result))

    def _apply_profile_zoom_clicks(
        self, index: int, start: int, end: int, *, adjust_bounds: bool = False,
    ) -> bool:
        if self.image is None or index != self.current_roi_idx:
            messagebox.showwarning(
                "Profile Detail",
                "This ROI is no longer active. Reopen its preview before applying changes.",
                parent=self,
            )
            return False
        if self.rois[index].suffix in self.__dict__.get("excluded_rois", set()):
            return False
        self._mark_roi_manually_edited()
        self.profile_clicks = [float(start), float(end)]
        self._set_roi_adjustment(self.rois[index].suffix, adjust_bounds)
        self._sync_entry_vars_from_clicks()
        self._remember_current_roi_clicks()
        saved = self._save_current_roi(auto_advance=False, apply_entry_values=False)
        self._render_current_roi()
        return saved

    def _save_profile_zoom_clicks(
        self, index: int, start: int, end: int, *, adjust_bounds: bool = False,
    ) -> bool:
        return self._apply_profile_zoom_clicks(index, start, end, adjust_bounds=adjust_bounds)

    def _roi_grid_index_at_event(self, event) -> int | None:
        """Map the 7-by-3 overview to a real ROI, ignoring unused cells."""
        if event.xdata is None or event.ydata is None:
            return None
        x = float(event.xdata)
        y = float(event.ydata)
        if not (0.0 <= x < 7.0 and 0.0 <= y < 3.0):
            return None

        column = int(math.floor(x))
        row_from_bottom = int(math.floor(y))
        index = (2 - row_from_bottom) * 7 + column
        return index if 0 <= index < len(self.rois) else None

    def _roi_exclusion_checkbox_hit(self, index: int, event) -> bool:
        """Use the drawn checkbox bounds for accurate hits after resizing."""
        cells = getattr(self.__dict__.get("ax_roi_grid"), "_aidas_grid_cells", ())
        if not 0 <= index < min(len(cells), len(self.rois)):
            return False
        checkbox = cells[index]["exclude_box"]
        if not checkbox.get_visible():
            return False
        x, y = getattr(event, "x", None), getattr(event, "y", None)
        if x is None or y is None:
            if event.xdata is None or event.ydata is None:
                return False
            x, y = self.ax_roi_grid.transData.transform((event.xdata, event.ydata))
        bounds = checkbox.get_window_extent()
        padding = self.figure.dpi * 0.025
        return (
            bounds.x0 - padding <= x <= bounds.x1 + padding
            and bounds.y0 - padding <= y <= bounds.y1 + padding
        )

    def _select_roi_from_grid_click(self, event) -> None:
        """Select on a single click; open an available preview on a double click."""
        if getattr(event, "button", 1) != 1:
            return
        index = self._roi_grid_index_at_event(event)
        if index is None:
            return
        if self._roi_exclusion_checkbox_hit(index, event):
            # A double-click also emits its preceding single-click event.
            # Consume the second event so the checkbox changes only once.
            if not getattr(event, "dblclick", False):
                self._toggle_roi_exclusion(index)
            return

        has_drawn_preview = self._roi_needs_review(index) or self._roi_overview_result(index) is not None
        if self._profile_zoom_dialog is not None and (
            not has_drawn_preview or self._profile_zoom_dialog.roi_index != index
        ):
            self._close_profile_zoom()
        if index != self.current_roi_idx:
            self._remember_current_roi_clicks()
            self.current_roi_idx = index
            self._load_current_roi_clicks()
        self._select_roi_in_list()
        self._render_current_roi()
        if getattr(event, "dblclick", False) and has_drawn_preview:
            self._open_profile_zoom(index)

    def _current_profile_size(self) -> int:
        if self._current_profile is not None:
            return int(self._current_profile.size)
        if self.image is None:
            return 1
        try:
            return int(intensity_profile(self.image, self.rois[self.current_roi_idx]).size)
        except Exception:
            return 1

    def _entry_clicks_from_vars(self, *, show_errors: bool) -> list[float] | None:
        start_text = self.start_var.get().strip()
        end_text = self.end_var.get().strip()
        if not start_text and not end_text:
            return None
        if not start_text or not end_text:
            if show_errors:
                messagebox.showerror("Profile Selection", "Enter both start and end values.")
            return None

        try:
            start = float(start_text)
            end = float(end_text)
        except ValueError:
            if show_errors:
                messagebox.showerror("Profile Selection", "Enter numeric start and end values.")
            return None

        n_points = self._current_profile_size()
        return [
            float(_clamp_profile_index(start, n_points)),
            float(_clamp_profile_index(end, n_points)),
        ]

    def _apply_entry_clicks(
        self,
        _event=None,
        *,
        show_errors: bool = True,
        auto_save: bool = True,
        close_profile_zoom: bool = True,
    ) -> str | None:
        if self._current_roi_suffix() in self.__dict__.get("excluded_rois", set()):
            return None
        if close_profile_zoom:
            self._close_profile_zoom()
        clicks = self._entry_clicks_from_vars(show_errors=show_errors)
        if clicks is None:
            return None

        self._mark_roi_manually_edited()
        if clicks != self.profile_clicks:
            self._set_roi_adjustment(self._current_roi_suffix(), not self._line_positioning_disabled())
        self.profile_clicks = clicks
        self._sync_entry_vars_from_clicks()
        self._remember_current_roi_clicks()
        self._render_current_roi()
        if auto_save and len(self.profile_clicks) >= 2:
            self._queue_roi_auto_save()
        return "break"

    def _apply_entry_clicks_if_complete(self, _event=None) -> None:
        if self.start_var.get().strip() and self.end_var.get().strip():
            self._apply_entry_clicks(show_errors=False)

    def _update_confirm_button_state(self) -> None:
        self._update_roi_exclusion_button_state()
        self._update_auto_detect_button_state()
        for button in (getattr(self, "previous_roi_button", None), getattr(self, "next_roi_button", None)):
            if button is not None:
                button.state(["!disabled"] if self.image is not None else ["disabled"])

    def _has_current_roi_input(self) -> bool:
        """Require an open file, including its live tab when using a batch."""

        if getattr(self, "image", None) is None or getattr(self, "current_path", None) is None:
            return False
        if getattr(self, "batch_roi_notebook", None) is not None:
            return getattr(self, "_active_batch_roi_tab", None) in self.batch_roi_tab_states
        return True

    def _update_auto_detect_button_state(self) -> None:
        button = getattr(self, "auto_detect_button", None)
        if button is None:
            return
        enabled = (
            self._has_current_roi_input()
            and not getattr(self, "_stack_building", False)
            and not getattr(self, "_stack_build_complete", False)
            and not getattr(self, "_auto_detecting", False)
        )
        button.state(["!disabled"] if enabled else ["disabled"])

    def _update_roi_exclusion_button_state(self) -> None:
        button = self.__dict__.get("roi_exclusion_button")
        if button is None:
            return
        index = self.current_roi_idx
        valid = 0 <= index < len(self.rois)
        _update_roi_inclusion_button(
            button, self._roi_inclusion_icons,
            excluded=valid and self._is_roi_excluded(index),
            enabled=valid and self._can_change_roi_exclusion(),
        )

    def _can_change_roi_exclusion(self) -> bool:
        return (
            self._has_current_roi_input()
            and not self._awaiting_roi_tab_validation()
            and not self.__dict__.get("_stack_building", False)
            and not self.__dict__.get("_stack_build_complete", False)
            and self.__dict__.get("_batch_roi_loading_surface") is None
        )

    def _is_roi_excluded(self, index: int) -> bool:
        return self.rois[index].suffix in self.__dict__.get("excluded_rois", ())

    def _toggle_roi_exclusion(self, index: int) -> None:
        if 0 <= index < len(self.rois):
            self._set_roi_exclusion(index, not self._is_roi_excluded(index))

    def _toggle_all_roi_exclusions(self) -> None:
        if not self.rois or not self._can_change_roi_exclusion():
            return
        suffixes = {roi.suffix for roi in self.rois}
        excluded = suffixes.intersection(self.excluded_rois)
        if excluded:
            self._apply_roi_exclusions(excluded, False, "Included all ROIs in this file.")
        else:
            # Keep the file open so clearing all checkboxes can start a new selection.
            self._apply_roi_exclusions(suffixes, True, "Excluded all ROIs in this file. Their Excel cells will be blank.")

    def _set_roi_exclusion(self, index: int, excluded: bool, *, close_zoom: bool = True) -> bool:
        """Return the exclusion state while preserving saved edits and export slots."""
        if not 0 <= index < len(self.rois):
            return False
        was_excluded = self._is_roi_excluded(index)
        if excluded == was_excluded or not self._can_change_roi_exclusion():
            return was_excluded
        suffix = self.rois[index].suffix
        if excluded:
            message = f"Excluded ROI {suffix}. Its rrMCP/AR cell will be blank in Excel."
        else:
            message = f"Included ROI {suffix}. Review its boundaries before building the stack."
        self._apply_roi_exclusions({suffix}, excluded, message, close_zoom=close_zoom)
        if excluded and (suffix not in self.completed or suffix in self.__dict__.get("auto_detection_reviews", {})):
            self._queue_completed_roi_handoff()
        return excluded

    def _apply_roi_exclusions(
        self, suffixes: set[str], excluded: bool, message: str, *, close_zoom: bool = True,
    ) -> None:
        if close_zoom:
            self._close_profile_zoom()
        pending = self.__dict__.get("_auto_save_after_id")
        current = self.current_roi_idx
        if pending is not None and 0 <= current < len(self.rois) and self.rois[current].suffix in suffixes:
            self.after_cancel(pending)
            self._auto_save_after_id = None
        for suffix in suffixes:
            self._mark_roi_manually_edited(suffix)
        self._remember_current_roi_clicks()
        exclusions = self.__dict__.setdefault("excluded_rois", set())
        if excluded:
            exclusions.update(suffixes)
            for suffix in suffixes:
                self._cancel_roi_update_animation(suffix, redraw=False)
        else:
            exclusions.difference_update(suffixes)
        self.status_var.set(message)
        self._sync_active_batch_roi_state()
        self._refresh_roi_list()
        self._render_current_roi()
        self._update_continue_to_step5_button_state()

    def _stack_review_suffixes(self, key=None, state=None) -> frozenset[str]:
        """Match review flags to the ROIs in the current stack layout."""
        if state is None or key == self.__dict__.get("_active_batch_roi_tab"):
            reviews = self.__dict__.get("auto_detection_reviews", {})
            excluded = self.__dict__.get("excluded_rois", ())
        else:
            reviews = state.get("auto_detection_reviews") or {}
            excluded = state.get("excluded_rois") or ()
        if not reviews:
            return frozenset()
        return frozenset(
            roi.suffix for roi in self.rois
            if roi.suffix in reviews and roi.suffix not in excluded
        )

    def _all_rois_completed(self, *, skipped_reviews=()) -> bool:
        excluded = set(self.__dict__.get("excluded_rois", ())).union(skipped_reviews)
        return bool(self.rois) and self._stack_review_suffixes() <= excluded and all(
            roi.suffix in self.completed or roi.suffix in excluded for roi in self.rois
        )

    def _has_pending_stack_reviews(self) -> bool:
        states = self.__dict__.get("batch_roi_tab_states", {})
        if states:
            return any(
                not state.get("complete") and self._stack_review_suffixes(key, state)
                for key, state in states.items()
            )
        return not self.__dict__.get("_stack_build_complete", False) and bool(self._stack_review_suffixes())

    def _update_roi_action_emphasis(self, build_ready: bool) -> None:
        """Highlight the next useful ROI action without changing availability."""

        states = getattr(self, "batch_roi_tab_states", {})
        active = states.get(getattr(self, "_active_batch_roi_tab", None), {})
        continue_ready = not getattr(self, "_stack_building", False) and (
            (bool(states) and (active.get("complete", False) or all(
                state.get("complete", False) for state in states.values()
            )))
            or (not states and getattr(self, "_stack_build_complete", False))
        )
        auto_detect_button = getattr(self, "auto_detect_button", None)
        if auto_detect_button is not None:
            review_ready = bool(self._stack_review_suffixes())
            fresh_input = self._has_current_roi_input() and not continue_ready and not any(
                self.__dict__.get(name) for name in (
                    "completed", "roi_clicks", "profile_clicks", "excluded_rois", "auto_detection_reviews",
                )
            )
            detection_next = fresh_input or not (build_ready or continue_ready or review_ready)
            auto_detect_button.set_variant("success" if detection_next else "secondary")

        build_button = getattr(self, "build_stacks_button", None)
        if build_button is not None:
            build_button.set_variant("success" if build_ready else "secondary")

    def _update_build_stack_button_state(self) -> None:
        self._update_roi_exclusion_button_state()
        button = self.build_stacks_button
        if button is None:
            return
        tooltip = self.__dict__.get("_build_stack_tooltip")
        states = getattr(self, "batch_roi_tab_states", {})
        if states:
            total = len(states)
            ready_count = sum(self._batch_tab_stack_ready(key, state) for key, state in states.items())
        elif self._has_current_roi_input():
            total = 1
            unfinished = not getattr(self, "_stack_build_complete", False)
            ready_count = int(unfinished and self._all_rois_completed())
        else:
            button.configure(text="Build Stack — no image loaded")
            if tooltip is not None:
                tooltip.text = "Open a flattened image to build a stack."
            self._update_roi_action_emphasis(False)
            button.state(["disabled"])
            return
        needs_review = self._has_pending_stack_reviews()
        button.configure(text="Build Stack" if needs_review else f"Build Stack ({ready_count}/{total} ready to build)")
        building = self.__dict__.get("_stack_building", False)
        detecting = self.__dict__.get("_auto_detecting", False)
        build_ready = ready_count > 0 and not (needs_review or building or detecting)
        if building:
            detail = "Stack creation is running."
        elif detecting:
            detail = "Wait for automatic detection to finish."
        elif needs_review:
            detail = "Confirm or exclude every plot marked for review before building stacks."
        elif build_ready:
            detail = "Build output stacks for every ready file."
        else:
            detail = "Confirm or exclude all ROIs in an unfinished file to make it ready to build."
        if tooltip is not None:
            tooltip.text = detail
        self._update_roi_action_emphasis(build_ready)
        button.state(["!disabled"] if build_ready else ["disabled"])

    def _update_continue_to_step5_button_state(self, force_enable: bool = False) -> None:
        button = getattr(self, "continue_to_step5_button", None)
        if button is None:
            return

        states = getattr(self, "batch_roi_tab_states", {})
        batch_paths = getattr(self, "batch_roi_paths", [])
        if states:
            has_open_work = True
        elif batch_paths:
            # A closed tab leaves its batch path in the session history. Only
            # the legacy sequential batch flow has open work without tab state.
            has_open_work = (
                getattr(self, "batch_roi_index", -1) >= 0
                and getattr(self, "current_path", None) is not None
                and getattr(self, "image", None) is not None
            )
        else:
            has_open_work = (
                getattr(self, "current_path", None) is not None
                and getattr(self, "image", None) is not None
            )

        if not has_open_work:
            button.configure(text="Go to Step 5", command=self._continue_to_step5)
            button.set_variant("success")
            button.state(["disabled"])
            return

        completed, total = self._completion_progress_counts()
        active = states.get(getattr(self, "_active_batch_roi_tab", None), {})
        next_tab = (
            self.batch_roi_notebook is not None
            and active.get("complete", False)
            and completed < total
        )
        if next_tab:
            button.configure(
                text=f"Go to next tab ({completed}/{total} completed)",
                command=self._go_to_next_batch_roi_tab,
            )
        else:
            button.configure(
                text=f"Go to Step 5 ({completed}/{total} completed)",
                command=self._continue_to_step5,
            )

        enabled = False
        if not getattr(self, "_stack_building", False):
            if next_tab or force_enable:
                enabled = True
            elif self.batch_roi_notebook is not None:
                enabled = bool(states) and completed == total
            elif getattr(self, "_stack_build_complete", False):
                outdir = Path(self.output_dir_var.get() or ".")
                enabled = self._step4_outputs_complete(outdir)
        button.state(["!disabled"] if enabled else ["disabled"])

    def _auto_detection_parameters(self) -> dict[str, int | float]:
        """Return one validated snapshot of the saved auto-detection settings."""

        preferences = getattr(self, "preferences", None)
        raw_values = {
            key: (
                preferences.get(key, default)
                if preferences is not None
                else default
            )
            for key, default in STEP4_AUTO_DETECTION_DEFAULTS.items()
        }
        try:
            return validate_step4_auto_detection_preferences(raw_values)
        except ValueError:
            # A manually edited or older malformed preference file must not
            # prevent Step 4 from running. The Settings dialog only saves
            # validated values, so this fallback is for external corruption.
            return validate_step4_auto_detection_preferences(
                STEP4_AUTO_DETECTION_DEFAULTS
            )

    @staticmethod
    def _start_background_worker(worker) -> threading.Thread:
        """Run non-Tk work without blocking progress animation callbacks."""

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return thread

    def _warm_batch_roi_tools(self) -> None:
        """Prepare independent libraries while the folder chooser is visible."""

        self._warm_auto_detection_tools()
        backend = sys.modules.get("matplotlib.backends.backend_tkagg")
        if callable(getattr(backend, "FigureCanvasTkAgg", None)):
            return
        if self.__dict__.get("_batch_roi_plot_tools_preloading", False):
            return
        self._batch_roi_plot_tools_preloading = True

        def load_plot_tools():
            try:
                from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
                from matplotlib.figure import Figure
                from matplotlib.patches import Rectangle
            except Exception:
                # The loading worker checks imports again and reports failures.
                pass

        try:
            self._start_background_worker(load_plot_tools)
        except Exception:
            self._batch_roi_plot_tools_preloading = False

    def _warm_auto_detection_tools(self) -> None:
        """Load the smoother while a valid OCT opens, keeping Tk responsive."""
        signal = sys.modules.get("scipy.signal")
        if callable(getattr(signal, "savgol_filter", None)):
            return
        if self.__dict__.get("_auto_detection_tools_preloading", False):
            return
        self._auto_detection_tools_preloading = True

        def load_tools():
            try:
                from scipy.signal import savgol_filter  # noqa: F401
            except Exception:
                # This is optional preparation. The normal detection worker
                # still reports an import failure through its existing UI.
                pass

        try:
            self._start_background_worker(load_tools)
        except Exception:
            self._auto_detection_tools_preloading = False

    @staticmethod
    def _compute_auto_detection_run(
        image: np.ndarray,
        rois: list[ISezROI],
        completed_suffixes: set[str],
        parameters: dict[str, int | float],
        progress_callback=None,
        *,
        excluded_suffixes: set[str] | None = None,
    ) -> AutoDetectionRunResult:
        """Compute detections, optionally reporting ``(done, total)`` work units.

        The observer runs on the calling thread and must not touch Tk widgets.
        Each ROI contributes one detection and one measurement/review unit,
        including manual, already completed, and failed ROIs.
        """

        work_done = 0
        total_work = 2 * len(rois)
        excluded_suffixes = set(excluded_suffixes or ())

        def report_progress(done):
            if progress_callback is not None:
                try:
                    progress_callback(done, total_work)
                except Exception:
                    # Progress is an observer; it must not change measurements.
                    pass

        report_progress(work_done)

        detections_by_index: dict[int, ProfileBoundaryDetection] = {}
        detection_errors: dict[int, str] = {}
        profiles_by_index: dict[int, np.ndarray] = {}
        detection_options = dict(
            start_range=(parameters["step4_auto_start_min"], parameters["step4_auto_start_max"]),
            end_range=(parameters["step4_auto_end_min"], parameters["step4_auto_end_max"]),
            smoothing_window=parameters["step4_auto_savgol_window"],
            confidence_threshold=parameters["step4_auto_confidence_percent"] / 100.0,
            minimum_quadratic_r2=parameters["step4_auto_min_quadratic_r2"],
        )
        tolerance = parameters["step4_auto_consistency_tolerance"]
        for index, roi in enumerate(rois):
            try:
                if index == AUTO_MANUAL_ONLY_ROI_INDEX or roi.suffix in excluded_suffixes:
                    continue
                profile = intensity_profile(image, roi)
                profiles_by_index[index] = profile
                detections_by_index[index] = detect_profile_boundaries(profile, **detection_options)
            except Exception as exc:
                detection_errors[index] = str(exc)
            finally:
                work_done += 1
                report_progress(work_done)

        rejections = {
            index: _auto_boundary_rejection(profiles_by_index[index], detection)
            for index, detection in detections_by_index.items()
        }
        usable_indexes = [index for index, reason in rejections.items() if reason is None]
        consistent = apply_profile_detection_consistency(
            [detections_by_index[index] for index in usable_indexes],
            minimum_tolerance=tolerance,
        )
        detections_by_index.update(zip(usable_indexes, consistent))
        reference = [detection for detection in consistent if detection.accepted]

        completed: dict[str, ISezResult] = {}
        reviews: dict[str, ProfileBoundaryDetection | str] = {}
        roi_clicks: dict[str, list[float]] = {}
        removed_clicks: set[str] = set()
        review_count = 0
        for index, roi in enumerate(rois):
            try:
                if roi.suffix in completed_suffixes or roi.suffix in excluded_suffixes:
                    continue
                if index == AUTO_MANUAL_ONLY_ROI_INDEX:
                    reviews[roi.suffix] = (
                        "ROI 21 uses a different profile shape and must be selected manually"
                    )
                    review_count += 1
                    continue
                detection = detections_by_index.get(index)
                if detection is not None:
                    rejection = rejections[index]
                else:
                    rejection = detection_errors.get(index, "automatic detection failed")
                if rejection is not None:
                    removed_clicks.add(roi.suffix)
                    suggestion = None
                    if detection is not None:
                        suggestion = _extended_end_suggestion(
                            profiles_by_index[index], reference=reference,
                            minimum_tolerance=tolerance, **detection_options,
                        )
                    reviews[roi.suffix] = suggestion or rejection
                    review_count += 1
                    continue

                roi_clicks[roi.suffix] = [float(detection.start), float(detection.end)]
                if not detection.accepted:
                    reviews[roi.suffix] = detection
                    review_count += 1
                    continue

                try:
                    result = analyze_and_save_roi(
                        image,
                        roi,
                        start_click=detection.start,
                        end_click=detection.end,
                        profile=profiles_by_index[index],
                    )
                except Exception as exc:
                    reviews[roi.suffix] = replace(
                        detection,
                        accepted=False,
                        reason=f"measurement failed: {exc}",
                    )
                    review_count += 1
                    continue
                completed[roi.suffix] = result
                roi_clicks[roi.suffix] = [float(result.start), float(result.end)]
                try:
                    # The first visit to this tab can reuse its sidebar values
                    # instead of measuring every plot on Tk's event thread.
                    Step4Frame._result_metric_values(result)
                except Exception:
                    # Optional preparation must not alter accepted boundaries
                    # or turn an otherwise valid ROI into a review/error.
                    pass
            finally:
                work_done += 1
                report_progress(work_done)

        review_indexes = [
            index for index, roi in enumerate(rois) if roi.suffix in reviews
        ]
        current_roi_idx = review_indexes[0] if review_indexes else 0
        return AutoDetectionRunResult(
            completed=completed,
            reviews=reviews,
            roi_clicks=roi_clicks,
            removed_clicks=removed_clicks,
            review_count=review_count,
            current_roi_idx=current_roi_idx,
        )

    def _apply_auto_detection_run(self, result: AutoDetectionRunResult) -> None:
        """Apply worker results and redraw Step 4 on Tk's owning thread."""

        was_ready = self._all_rois_completed()
        edited = self.__dict__.get("_auto_detection_edited_suffixes", set())
        protected = edited | self.__dict__.get("excluded_rois", set())
        # A worker uses the snapshot captured at launch. User corrections made
        # afterward own their saved result, draft clicks, mode and review state.
        self.auto_detection_reviews = {
            suffix: review for suffix, review in self.auto_detection_reviews.items()
            if suffix in protected
        }
        self.auto_detection_reviews.update({
            suffix: review for suffix, review in result.reviews.items() if suffix not in protected
        })
        for suffix in result.removed_clicks - protected:
            self.roi_clicks.pop(suffix, None)
        self.roi_clicks.update({
            suffix: clicks for suffix, clicks in result.roi_clicks.items() if suffix not in protected
        })
        self.completed.update({
            suffix: saved for suffix, saved in result.completed.items() if suffix not in protected
        })
        changed = (set(result.roi_clicks) | result.removed_clicks | set(result.completed)) - protected
        for suffix in changed:
            self._set_roi_adjustment(suffix, True)
        preserve_selection = bool(edited) or self.current_roi_idx != self.__dict__.get(
            "_auto_detection_start_roi_idx", self.current_roi_idx,
        ) or self.__dict__.get("_profile_zoom_dialog") is not None
        if not preserve_selection:
            target = result.current_roi_idx
            if self.rois[target].suffix in protected:
                target = next((index for index, roi in enumerate(self.rois)
                               if roi.suffix not in protected), self.current_roi_idx)
            self.current_roi_idx = target
        self._load_current_roi_clicks()
        self._refresh_roi_list()
        self._select_roi_in_list()
        self._render_current_roi()
        if self.batch_roi_notebook is not None and self._active_batch_roi_tab:
            self._sync_active_batch_roi_state()

        excluded = self.__dict__.get("excluded_rois", set())
        completed_count = len(set(self.completed) - excluded)
        review_count = len(set(self.auto_detection_reviews) - excluded)
        summary = f"Automatic detection accepted {completed_count} of {len(self.rois)} plots. "
        if excluded:
            summary += f"Excluded plots: {len(excluded)}. "
        if review_count:
            self.status_var.set(summary + "Double-click an amber tile to review it.")
        else:
            self.status_var.set(summary + "Review the grid, then build the stack.")
        state = self.__dict__
        if self.batch_roi_notebook is not None:
            state = self.batch_roi_tab_states.get(self._active_batch_roi_tab, state)
        state["_automatic_profile_review_ready"] = True
        state["_automatic_profile_review_opened"] = preserve_selection
        if not was_ready:
            self._queue_completed_roi_handoff()
        if not preserve_selection and self.__dict__.get("_roi_review_handoff_after_id") is None:
            self._open_automatic_profile_review()
        self._start_roi_review_pulse()

    def _poll_auto_detection_events(self, events) -> None:
        """Finish an auto-detection worker while keeping Tk operations local."""

        if events is not getattr(self, "_auto_detection_events", None):
            return
        self._auto_detection_after_id = None
        try:
            kind, payload = events.get_nowait()
        except queue.Empty:
            guard = self.__dict__.get("_auto_detection_guard")
            if guard is not None and guard.missing_result():
                kind, payload = "error", RuntimeError("The ROI worker stopped without returning a result. Please try again.")
            else:
                try:
                    self._auto_detection_after_id = self.after(
                        self.BACKGROUND_POLL_MS,
                        lambda: self._poll_auto_detection_events(events),
                    )
                except tk.TclError:
                    pass
                return

        self._auto_detection_events = None
        self._auto_detection_guard = None
        try:
            if kind == "error":
                raise payload
            self._apply_auto_detection_run(payload)
        except Exception as exc:
            self.status_var.set("Automatic ROI detection could not be completed.")
            messagebox.showerror(
                "Automatic MCP/AR detection",
                f"Could not finish automatic ROI detection.\n\n{exc}",
                parent=self,
            )
        finally:
            self._auto_detecting = False
            self._update_auto_detect_button_state()
            self._update_build_stack_button_state()

    def _auto_detect_all_rois(self) -> None:
        """Detect and save high-confidence boundaries without blocking Tk."""

        if self._awaiting_roi_tab_validation():
            return
        if not self._has_current_roi_input():
            messagebox.showwarning("MCP/AR", "Load a flattened OCT image first.", parent=self)
            return
        if getattr(self, "_auto_detecting", False):
            return

        self._close_profile_zoom()
        self._cancel_roi_update_animations(redraw=False)
        self._auto_detecting = True
        self._auto_detection_edited_suffixes = set()
        self._auto_detection_start_roi_idx = self.current_roi_idx
        self._stack_build_complete = False
        self._update_auto_detect_button_state()
        self.status_var.set("Detecting ROI boundaries 1-20...")

        events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._auto_detection_events = events
        image = self.image
        rois = list(self.rois)
        completed_suffixes = set(self.completed) | self.__dict__.get("excluded_rois", set())
        excluded_suffixes = set(self.__dict__.get("excluded_rois", set()))
        parameters = self._auto_detection_parameters()

        def worker() -> None:
            try:
                result = self._compute_auto_detection_run(
                    image,
                    rois,
                    completed_suffixes,
                    parameters,
                    excluded_suffixes=excluded_suffixes,
                )
            except Exception as exc:
                events.put(("error", exc))
            else:
                events.put(("done", result))

        self._auto_detection_guard = None
        try:
            thread = self._start_background_worker(worker)
        except Exception as exc:
            events.put(("error", exc))
        else:
            if thread is not None:
                self._auto_detection_guard = WorkerCompletionGuard(thread)
        try:
            self._auto_detection_after_id = self.after(
                self.BACKGROUND_POLL_MS,
                lambda: self._poll_auto_detection_events(events),
            )
        except tk.TclError:
            pass

    def _mark_roi_manually_edited(self, suffix: str | None = None) -> None:
        """Protect edits from an automatic detection result still in flight."""
        if self.__dict__.get("_auto_detecting", False):
            self.__dict__.setdefault("_auto_detection_edited_suffixes", set()).add(
                self._current_roi_suffix() if suffix is None else suffix
            )

    def _queue_roi_auto_save(self) -> None:
        """Save only if the originating file and ROI are still active at idle."""

        previous = getattr(self, "_auto_save_after_id", None)
        if previous is not None:
            self.after_cancel(previous)
        generation = getattr(self, "_roi_context_generation", 0)
        image = self.image
        roi_index = self.current_roi_idx

        def save() -> None:
            if generation != getattr(self, "_roi_context_generation", 0):
                return
            self._auto_save_after_id = None
            if (
                self.image is image
                and self.current_roi_idx == roi_index
                and not getattr(self, "_opening_profile_zoom", False)
                and getattr(self, "_profile_zoom_dialog", None) is None
            ):
                self._auto_save_current_roi()

        self._auto_save_after_id = self.after_idle(save)

    def _auto_save_current_roi(self) -> None:
        if self._auto_saving_roi or self.image is None:
            return
        if len(self.profile_clicks) < 2:
            return
        self._auto_saving_roi = True
        try:
            # Newly confirmed review ROIs need the same opportunity to inspect
            # their corrected boundaries as previously completed ROIs.
            self._save_current_roi(
                auto_advance=False,
                apply_entry_values=False,
            )
        finally:
            self._auto_saving_roi = False

    def _update_profile_status(self, profile: np.ndarray) -> None:
        roi = self.rois[self.current_roi_idx]
        if roi.suffix in self.__dict__.get("excluded_rois", ()):
            self.profile_status_var.set(
                f"ROI {roi.suffix} is excluded. Its rrMCP/AR cell will be blank in Excel. "
                "Check its inclusion checkbox to edit it again."
            )
            self.stats_var.set("")
            return
        if len(self.profile_clicks) < 2:
            if not self.profile_clicks and self._review_estimate_bounds(roi.suffix) is not None:
                hint = "Suggested boundaries. Double-click the tile to confirm or adjust them."
            else:
                hint = self._line_positioning_hint()
            self.profile_status_var.set(f"ROI {roi.suffix}: {hint}")
            self.stats_var.set("")
            return

        start = _clamp_profile_index(self.profile_clicks[0], profile.size)
        end = _clamp_profile_index(self.profile_clicks[1], profile.size)
        if start > end:
            start, end = end, start
        try:
            adjust_bounds = self._should_adjust_roi_bounds(roi.suffix)
            data = _profile_selection_plot_data(
                profile, self.profile_clicks[0], self.profile_clicks[1], adjust_bounds=adjust_bounds,
            )
            adj_start, adj_end, slope = data["adjusted_start"], data["adjusted_end"], data["slope"]
        except Exception as exc:
            self.profile_status_var.set(str(exc))
            return

        review = getattr(self, "auto_detection_reviews", {}).get(roi.suffix)
        if review is not None:
            self.profile_status_var.set(f"ROI {roi.suffix} needs review. Double-click its tile to check and confirm the boundaries.")
        elif not adjust_bounds:
            self.profile_status_var.set(f"ROI {roi.suffix}: manual bounds {start}-{end}.")
        else:
            self.profile_status_var.set(
                f"ROI {roi.suffix}: local-minimum bounds {start}-{end}; adjusted {adj_start}-{adj_end}. "
                "Saving automatically; revise any incorrect line from its grid preview."
            )
        self.stats_var.set(
            f"center: {(start + end) / 2.0:.1f}\n"
            f"slope: {slope:.4f}\n"
            f"max index: {int(data['max_index'])}\n"
            f"scale min/max: {float(data['min_intensity']):.3f} / {float(data['max_intensity']):.3f}"
        )

    def _save_current_roi(
        self,
        *,
        auto_advance: bool,
        build_after: bool = False,
        apply_entry_values: bool = True,
    ) -> bool:
        if self.image is None:
            messagebox.showwarning("Step 4", "Load an OCT image first.")
            return False
        if apply_entry_values:
            self._apply_entry_clicks(
                show_errors=False,
                auto_save=False,
                close_profile_zoom=False,
            )
        if len(self.profile_clicks) < 2:
            messagebox.showwarning(
                "Step 4",
                "Click near both local minima (or enter both positions), then confirm the line.",
            )
            return False

        roi = self.rois[self.current_roi_idx]
        return self._save_current_roi_data(
            roi,
            auto_advance=auto_advance,
            build_after=build_after,
        )

    def _save_current_roi_data(
        self,
        roi: ISezROI,
        *,
        auto_advance: bool,
        build_after: bool,
    ) -> bool:
        if roi.suffix in self.__dict__.get("excluded_rois", set()):
            return False
        self._mark_roi_manually_edited(roi.suffix)
        replacing_completed_roi = roi.suffix in self.completed
        try:
            result = analyze_and_save_roi(
                self.image,
                roi,
                start_click=self.profile_clicks[0],
                end_click=self.profile_clicks[1],
                adjust_bounds=self._should_adjust_roi_bounds(roi.suffix),
            )
            self.completed[roi.suffix] = result
            self.roi_clicks[roi.suffix] = [float(result.start), float(result.end)]
            resolved_review = self.auto_detection_reviews.pop(roi.suffix, None) is not None
        except Exception as exc:
            messagebox.showerror(
                "Step 4",
                f"Could not save ROI {roi.suffix}.\n{exc}\n\n"
                "Click again near the appropriate local minimum and confirm the line.",
            )
            return False

        self._refresh_roi_list()
        action = "Updated" if replacing_completed_roi else "Confirmed"
        self.status_var.set(f"{action} ROI {roi.suffix}.")
        self._start_roi_update_animation(roi.suffix)
        if self.batch_roi_notebook is not None and self._active_batch_roi_tab:
            self._sync_active_batch_roi_state()

        if build_after and not self._has_pending_stack_reviews():
            self._select_roi_in_list()
            self._render_current_roi()
            self._build_stack_outputs()
            return True

        if auto_advance and self.current_roi_idx < len(self.rois) - 1:
            self.current_roi_idx += 1
            self._load_current_roi_clicks()
            self._select_roi_in_list()
            self._render_current_roi()
        else:
            self._select_roi_in_list()
            self._draw_roi_overview_grid()
            if self.canvas is not None:
                self.canvas.draw()
            self._update_build_stack_button_state()
        if not replacing_completed_roi or resolved_review:
            self._queue_completed_roi_handoff()
        return True

    @staticmethod
    def _write_stack_output_files(
        image: np.ndarray,
        ordered: list[ISezResult | None],
        outdir: Path,
        *,
        excluded_roi_indices=(),
        validate_source=None,
    ) -> None:
        """Create all Step 4 result files without touching Tk widgets."""

        excluded = frozenset(excluded_roi_indices)
        if not ordered or any(
            type(index) is not int or not 1 <= index <= len(ordered) for index in excluded
        ):
            raise ValueError("Stack outputs require valid ROI positions.")
        if any(result is None and index not in excluded for index, result in enumerate(ordered, 1)):
            raise ValueError("Every included ROI must have a confirmed result.")
        if validate_source is not None:
            validate_source()
        outdir.mkdir(parents=True, exist_ok=True)

        # ImageJ macro equivalent:
        # open *_ISez_*.png -> run("Images to Stack") ->
        # saveAs("Tiff", "ROI_to_move_stck.tif").
        # We render the plot frames in memory because this workflow does not
        # save the intermediate MATLAB PNG files.
        isez_images = []
        measurements = []
        for index, result in enumerate(ordered, 1):
            if index in excluded:
                frame = Image.new("RGB", IMAGEJ_ISEZ_CANVAS_SIZE, "white")
                ImageDraw.Draw(frame).text(
                    (30, 30), f"ROI {index:02d} - Excluded",
                    font=ImageFont.load_default(size=MATLAB_AXIS_TICK_FONT_SIZE), fill="black",
                )
                measurements.append(None)
            else:
                frame = make_isez_plot_image(result)
                measurements.append(imagej_shape_measurements_from_frame(frame))
            isez_images.append(frame)
        # Share the exact ImageJ-style values between the plot stack and
        # per-folder workbook, without measuring the curves twice.
        try:
            if validate_source is not None:
                validate_source()
            isez_images[0].save(
                outdir / STEP4_RESULTS_FILENAME,
                save_all=True,
                append_images=isez_images[1:],
                description=encode_step4_measurements(measurements, excluded_roi_indices=excluded),
            )
        finally:
            for frame in isez_images:
                frame.close()

        # MATLAB produced one ROI-overlay JPG per ROI, then the ImageJ macro
        # stacked the original image plus those JPGs and ran a max projection.
        max_projection = max_stack_projection_image(
            image,
            [result.roi for index, result in enumerate(ordered, 1) if index not in excluded],
        )
        if validate_source is not None:
            validate_source()
        Image.fromarray(max_projection).save(outdir / "MAX_Stack.tif")

        if isez_images:
            if not has_step4_measurements(outdir / STEP4_RESULTS_FILENAME):
                raise ValueError("The TIFF stack did not retain its Step 4 measurements.")
            if validate_source is not None:
                validate_source()
            write_step4_measurement_workbook(
                outdir / "rr_MCPAR.xlsx", measurements, excluded_roi_indices=excluded,
                create_parent=False, validate_source=validate_source,
            )

    def _poll_stack_build_events(self, events, outdir: Path) -> None:
        """Finish file creation on Tk's thread while animation stays active."""

        if events is not getattr(self, "_stack_build_events", None):
            return
        self._stack_build_after_id = None
        try:
            kind, payload = events.get_nowait()
        except queue.Empty:
            guard = self.__dict__.get("_stack_build_guard")
            if guard is not None and guard.missing_result():
                kind, payload = "error", RuntimeError("Stack creation stopped without returning a result. Please try again.")
            else:
                try:
                    self._stack_build_after_id = self.after(
                        self.BACKGROUND_POLL_MS,
                        lambda: self._poll_stack_build_events(events, outdir),
                    )
                except tk.TclError:
                    pass
                return

        self._stack_build_events = None
        self._stack_build_guard = None
        self._stack_building = False
        self._single_stack_cancel = None
        self._update_build_stack_button_state()
        self._update_auto_detect_button_state()
        self._update_continue_to_step5_button_state()
        if kind != "error" and payload is not None and (
            not _snapshot_is_current(payload[0]) or not _snapshot_is_current(payload[1])
        ):
            kind, payload = "error", RuntimeError("The input or saved results changed before stack creation finished. Reopen the image and try again.")
        if kind == "error":
            self._hide_grid_notice()
            self.status_var.set("Could not build stack outputs.")
            messagebox.showerror("Step 4", f"Could not build stack outputs.\n{payload}")
            self._start_roi_review_pulse()
            return
        self._finish_stack_build(outdir)

    def _choose_stack_review_action(
        self, count: int, *, can_save_without: bool, skipped_images: int = 0
    ) -> str | None:
        """Ask for explicit consent before omitting any flagged plots."""
        heading = "1 plot still needs review" if count == 1 else f"{count} plots still need review"
        detail = "Check the start and end boundaries before saving."
        review_label = "Review 1 plot" if count == 1 else f"Review {count} plots"
        actions = [("review", review_label, "warning", 115)]
        if can_save_without:
            detail = (
                "Saving now will omit this plot from the results."
                if count == 1 else "Saving now will omit these plots from the results."
            )
            if skipped_images == 1:
                detail += " Results for 1 incomplete image will stay unsaved."
            elif skipped_images > 1:
                detail += f" Results for {skipped_images} incomplete images will stay unsaved."
            save_label = "Save without this plot" if count == 1 else f"Save without these {count} plots"
            actions.append(("save", save_label, "success", 175))
        return _choose_step4_action(self, "Review before saving", heading, detail, actions, default="review")

    def _build_stack_outputs(self) -> None:
        if getattr(self, "_stack_building", False):
            self.status_var.set("Stack creation is already running. Please wait.")
            return
        if getattr(self, "_auto_detecting", False):
            self.status_var.set("Wait for automatic detection to finish before building the stack.")
            return
        self._revalidate_saved_stacks()
        if getattr(self, "batch_roi_tab_states", {}):
            self._build_ready_tab_stacks()
            return
        manual_exclusions = set(self.__dict__.get("excluded_rois", ()))
        pending_reviews = self._stack_review_suffixes()
        if pending_reviews:
            generation = self.__dict__.get("_roi_context_generation")
            can_save_without = (
                bool(set(self.completed) - pending_reviews or manual_exclusions)
                and self._all_rois_completed(skipped_reviews=pending_reviews)
            )
            choice = self._choose_stack_review_action(
                len(pending_reviews), can_save_without=can_save_without,
            )
            if choice == "review":
                self._review_next_plot()
            if choice != "save" or not can_save_without:
                return
            if (
                generation != self.__dict__.get("_roi_context_generation")
                or pending_reviews != self._stack_review_suffixes()
                or manual_exclusions != set(self.__dict__.get("excluded_rois", ()))
            ):
                self.status_var.set("Plot reviews changed. Choose Build Stack again.")
                return
            self._close_profile_zoom()
        if not self.completed and not manual_exclusions:
            messagebox.showwarning("Step 4", "Save at least one ROI before building stack outputs.")
            return
        omitted = manual_exclusions | pending_reviews
        if not self._all_rois_completed(skipped_reviews=pending_reviews):
            missing = [
                roi.suffix for roi in self.rois
                if roi.suffix not in self.completed and roi.suffix not in omitted
            ]
            messagebox.showwarning(
                "Step 4",
                "Build Stack is available after all ROIs are confirmed or excluded.\n"
                f"Missing: {', '.join(missing)}",
            )
            self._update_build_stack_button_state()
            return

        ordered = [self.completed.get(roi.suffix) for roi in self.rois]
        excluded = frozenset(
            index for index, roi in enumerate(self.rois, 1)
            if roi.suffix in omitted
        )
        outdir = Path(self.output_dir_var.get() or ".").expanduser().resolve()
        self._automatic_step5_handoff = False
        self._step5_handoff_generation = self.__dict__.get("_step5_handoff_generation", 0) + 1
        self._stack_building = True
        self._stack_build_complete = False
        self._update_build_stack_button_state()
        self._update_auto_detect_button_state()
        self._update_continue_to_step5_button_state()
        self.status_var.set("Building stack and saving final result files. Please wait...")
        self._show_stack_building_notice(outdir)

        events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._stack_build_events = events
        image = self.image
        source = self.__dict__.get("_source_snapshot")
        cancelled = self._single_stack_cancel = threading.Event()

        def validate_source():
            if cancelled.is_set():
                raise RuntimeError("Stack creation was cancelled.")
            _require_current_source(source)

        def worker() -> None:
            try:
                validate_source()
                options = {"excluded_roi_indices": excluded} if excluded else {}
                if source is not None:
                    options["validate_source"] = validate_source
                self._write_stack_output_files(image, ordered, outdir, **options)
                validate_source()
                saved = self._saved_stack_snapshot(outdir)
                if source is not None and saved is None:
                    raise RuntimeError("Saved results were removed before stack creation finished.")
            except Exception as exc:
                events.put(("error", exc))
            else:
                events.put(("done", (source, saved)))

        self._stack_build_guard = None
        try:
            thread = self._start_background_worker(worker)
        except Exception as exc:
            events.put(("error", exc))
        else:
            if thread is not None:
                self._stack_build_guard = WorkerCompletionGuard(thread)
        try:
            self._stack_build_after_id = self.after(
                self.BACKGROUND_POLL_MS,
                lambda: self._poll_stack_build_events(events, outdir),
            )
        except tk.TclError:
            pass

    def _batch_tab_stack_ready(self, key: str, state: dict, *, skipped_reviews=()) -> bool:
        completed = self.completed if key == getattr(self, "_active_batch_roi_tab", None) else (state.get("completed") or {})
        excluded = self.__dict__.get("excluded_rois", ()) if key == getattr(self, "_active_batch_roi_tab", None) else (state.get("excluded_rois") or ())
        if not self.rois or state.get("complete"):
            return False
        if skipped_reviews and not (set(completed).difference(skipped_reviews) or excluded):
            return False
        omitted = set(excluded).union(skipped_reviews)
        return self._stack_review_suffixes(key, state) <= omitted and all(
            roi.suffix in completed or roi.suffix in omitted for roi in self.rois
        )

    def _cancel_batch_stack_build(self) -> None:
        cancelled = getattr(self, "_batch_stack_cancel", None)
        if cancelled is not None:
            cancelled.set()
            self._batch_stack_cancel = None
            self._stack_build_events = None
            self._stack_build_guard = None
            self._stack_building = False
            job = getattr(self, "_stack_build_after_id", None)
            self._stack_build_after_id = None
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass

    def _build_ready_tab_stacks(self) -> None:
        """Snapshot all ready tabs; only the worker reads or writes files."""
        self._sync_active_batch_roi_state()
        unfinished = {
            key: state for key, state in self.batch_roi_tab_states.items() if not state.get("complete")
        }
        pending = {
            key: reviews for key, state in unfinished.items()
            if (reviews := self._stack_review_suffixes(key, state))
        }
        if pending:
            generation = self.__dict__.get("_roi_context_generation")
            ready_after_omitting = sum(
                self._batch_tab_stack_ready(key, state, skipped_reviews=pending.get(key, ()))
                for key, state in unfinished.items()
            )
            choice = self._choose_stack_review_action(
                sum(map(len, pending.values())),
                can_save_without=ready_after_omitting > 0,
                skipped_images=len(unfinished) - ready_after_omitting,
            )
            if choice == "review":
                if self._active_batch_roi_tab not in pending:
                    self.batch_roi_notebook.select(next(iter(pending)))
                self._review_next_plot()
            if choice != "save" or not ready_after_omitting:
                return
            if generation != self.__dict__.get("_roi_context_generation"):
                self.status_var.set("Plot reviews changed. Choose Build Stack again.")
                return
            self._sync_active_batch_roi_state()

        jobs = []
        destinations = set()
        for key, state in self.batch_roi_tab_states.items():
            if state.get("complete"):
                continue
            skipped_reviews = pending.get(key, frozenset())
            if pending and skipped_reviews != self._stack_review_suffixes(key, state):
                self.status_var.set("Plot reviews changed. Choose Build Stack again.")
                return
            if not self._batch_tab_stack_ready(key, state, skipped_reviews=skipped_reviews):
                continue
            path = Path(state["path"])
            output = self.output_dir_var.get() if key == self._active_batch_roi_tab else state.get("output_dir")
            outdir = Path(output or path.parent).expanduser().resolve()
            if outdir in destinations:
                messagebox.showwarning(
                    "Step 4", "Ready tabs share an output folder. Choose a different output folder "
                    "for each tab before building stacks.",
                )
                return
            destinations.add(outdir)
            image = state.get("image")
            prepared = state.get("_prepared_load")
            if image is None and prepared is not None and prepared[0] == "loaded":
                image = np.asarray(prepared[1][0])
            ordered = [state["completed"].get(roi.suffix) for roi in self.rois]
            excluded = frozenset(state.get("excluded_rois") or ())
            jobs.append((key, state, path, image, ordered, excluded, skipped_reviews, state.get("source_snapshot"), outdir))
        if not jobs:
            messagebox.showwarning("Step 4", "No tabs are ready. Confirm or exclude every ROI in a tab before building its stack.")
            self._update_build_stack_button_state()
            return
        if pending:
            self._close_profile_zoom()

        cancelled = self._batch_stack_cancel = threading.Event()
        events = self._stack_build_events = queue.Queue()
        self._automatic_step5_handoff = False
        self._step5_handoff_generation = self.__dict__.get("_step5_handoff_generation", 0) + 1
        self._stack_building = True
        self._update_build_stack_button_state()
        self._update_auto_detect_button_state()
        self._update_continue_to_step5_button_state()
        self.status_var.set(f"Building stacks for {len(jobs)} ready tab(s). Please wait...")
        self._show_stack_building_notice(jobs[0][-1])
        failures = []

        def worker():
            for key, state, path, image, ordered, excluded, skipped_reviews, source, outdir in jobs:
                if cancelled.is_set():
                    return
                try:
                    def validate_source():
                        if cancelled.is_set():
                            raise RuntimeError("Stack creation was cancelled.")
                        _require_current_source(source)
                    validate_source()
                    if image is None:
                        image = np.asarray(load_oct_volume(path)[0])
                    omitted = excluded | skipped_reviews
                    excluded_indices = frozenset(
                        index for index, roi in enumerate(self.rois, 1) if roi.suffix in omitted
                    )
                    options = {"excluded_roi_indices": excluded_indices} if excluded_indices else {}
                    if source is not None:
                        options["validate_source"] = validate_source
                    self._write_stack_output_files(image, ordered, outdir, **options)
                    validate_source()
                    saved = self._saved_stack_snapshot(outdir)
                    if source is not None and saved is None:
                        raise RuntimeError("Saved results were removed before stack creation finished.")
                except Exception as exc:
                    events.put(("error", (key, state, ordered, excluded, skipped_reviews, outdir, str(exc), source, None)))
                else:
                    events.put(("built", (key, state, ordered, excluded, skipped_reviews, outdir, None, source, saved)))
            events.put(("done", None))

        def finish():
            self._batch_stack_cancel = None
            self._stack_build_events = None
            self._stack_build_guard = None
            self._stack_building = False
            self._hide_grid_notice()
            self._update_build_stack_button_state()
            self._update_auto_detect_button_state()
            self._update_continue_to_step5_button_state()
            if getattr(self, "_stack_build_complete", False):
                self._show_processed_grid_notice(self._last_results_dir)
            completed, total = self._completion_progress_counts()
            self.status_var.set(f"Stack building finished. {completed}/{total} tabs completed.")
            if failures:
                messagebox.showerror("Step 4", "Some stacks could not be built:\n" + "\n".join(failures))
            else:
                self._auto_continue_to_step5()
            self._start_roi_review_pulse()

        def poll():
            if cancelled.is_set() or events is not getattr(self, "_stack_build_events", None):
                return
            self._stack_build_after_id = None
            queue_empty = False
            for _ in range(min(events.qsize() + 1, self.MAX_BACKGROUND_EVENTS_PER_POLL)):
                try:
                    kind, payload = events.get_nowait()
                except queue.Empty:
                    queue_empty = True
                    break
                if kind == "done":
                    finish()
                    return
                key, state, ordered, excluded, skipped_reviews, outdir, error, source, saved = payload
                if self.batch_roi_tab_states.get(key) is not state:
                    continue
                if error is not None:
                    failures.append(f"{state['path']}: {error}")
                    continue
                if not _snapshot_is_current(source) or not _snapshot_is_current(saved):
                    failures.append(f"{state['path']}: Input or saved results were deleted or changed. Reopen this image.")
                    continue
                # A reset, edit, or closed tab must not be marked complete by
                # a worker using an earlier snapshot of its ROI measurements.
                if (
                    set(state.get("excluded_rois") or ()) != excluded
                    or self._stack_review_suffixes(key, state) != skipped_reviews
                    or not all(
                        state.get("completed", {}).get(roi.suffix) is result
                        for roi, result in zip(self.rois, ordered)
                    )
                ):
                    continue
                state["complete"] = True
                state["last_results_dir"] = outdir
                state["saved_stack_files"] = saved
                if skipped_reviews:
                    state["plot_theme_signature"] = None
                if key == self._active_batch_roi_tab:
                    self._stack_build_complete = True
                    self._last_results_dir = outdir
                    self._saved_stack_files = saved
                    if skipped_reviews:
                        self._refresh_roi_list()
                        self._render_current_roi()
                self._update_build_stack_button_state()
                self._update_continue_to_step5_button_state()
            guard = self.__dict__.get("_stack_build_guard")
            if queue_empty and guard is not None and guard.missing_result():
                failures.append("Stack creation stopped without returning a result. Please try again.")
                finish()
                return
            self._stack_build_after_id = self.after(self.BACKGROUND_POLL_MS, poll)

        self._stack_build_guard = None
        try:
            thread = self._start_background_worker(worker)
        except Exception as exc:
            failures.append(str(exc))
            events.put(("done", None))
        else:
            if thread is not None:
                self._stack_build_guard = WorkerCompletionGuard(thread)
        self._stack_build_after_id = self.after(self.BACKGROUND_POLL_MS, poll)

    def _show_processing_complete(
        self,
        detail: str,
        *,
        output_dir: str | os.PathLike | None = None,
    ) -> None:
        """Show terminal status and actions inside the active plot grid."""

        folder_value = output_dir or getattr(self, "_last_results_dir", None)
        if folder_value is not None:
            self._show_processed_grid_notice(Path(folder_value), detail=detail)

    def _finish_stack_build(self, outdir: Path) -> None:
        """Advance a batch or notify once when Step 4 is fully complete."""

        outdir = Path(outdir).expanduser().resolve()
        self._last_results_dir = outdir
        self._saved_stack_files = self._saved_stack_snapshot(outdir)
        self._stack_build_complete = True
        if self._stack_review_suffixes():
            self._refresh_roi_list()
            self._render_current_roi()
        self.status_var.set(f"Built stack outputs in {outdir}.")
        self._update_build_stack_button_state()
        self._update_auto_detect_button_state()
        if self.batch_roi_notebook is not None and self._active_batch_roi_tab:
            self._mark_active_batch_roi_complete()
            self._update_continue_to_step5_button_state()
            self._show_processed_grid_notice(outdir)
            tab_states = getattr(self, "batch_roi_tab_states", {})
            if tab_states and all(
                state.get("complete", False) for state in tab_states.values()
            ):
                self.status_var.set("Processing complete. All selected Step 4 folders are done.")
            else:
                self.status_var.set(
                    "File processed. Use Go to next tab when you are ready to continue."
                )
            self._update_continue_to_step5_button_state()
            self._auto_continue_to_step5()
            return
        if self.batch_roi_paths and self.batch_roi_index >= 0:
            self._show_processed_grid_notice(outdir)
            self._load_next_batch_roi()
            return

        self._show_processing_complete(
            f"Created MAX_Stack.tif, {STEP4_RESULTS_FILENAME}, and rr_MCPAR.xlsx "
            f"with saved ROI measurements in:\n{outdir}",
            output_dir=self._last_results_dir,
        )
        self._update_continue_to_step5_button_state()
        self._auto_continue_to_step5()


def main() -> None:
    root = tk.Tk()
    root.title("AIDaS Step 4 - MCP/AR")
    root.geometry("1200x800")
    frame = Step4Frame(root)
    frame.pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()
