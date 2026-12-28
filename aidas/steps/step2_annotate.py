"""Step 2 — OCT boundary annotation with AI-assisted and manual drawing.

This module implements the Step 2 GUI panel for annotating retinal boundary
lines over OCT images. It supports manual ImageJ-style polyline drawing,
AI_ForAIDAS batch segmentation import, and saving boundary coordinates.
Boundary editing is disabled by default and can be enabled in Settings;
foveal center placement remains available in either mode.

Core Functionality:
  • Manual Annotation: Click-to-place polyline drawing for 6 preset retinal
    boundaries (RPE, ELM, ONL-OPL, INL-IPL, GCL-RNFL, RNFL-Vitreous) with
    vertex undo and visual feedback.
  • AI Segmentation: Run AI_ForAIDAS batch predictions and import boundary
    traces for review.
    Predictions are automatically imported as boundary traces.
  • Boundary Workflow: Tracks annotation progress with separate incomplete/
    completed boundary lists; double-click finishes the current boundary.
  • Foveal Center Line: Draggable vertical marker for the foveal center.
  • Export: CSV export of all boundary row coordinates (one row per boundary).
  • MARKED Images: Generate Light_MARKED Analyze volumes
    (8-bit) with boundary pixels marked at specific intensity values per
    ImageJ macro conventions. Auto-scales boundaries if output size differs
    from input.

"""

import csv
import datetime
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from aidas.ai.client import AIWorkerClient
from aidas.canvas.image_canvas import ImageCanvas, RESAMPLE_NEAREST
from aidas.ui.annotation_guide import AnnotationGuide
from aidas.ui.batch_selection import BatchFolderScanMixin, BatchSelectionMixin
from aidas.ui.batch_empty_state import NoValidFilesNotice
from aidas.ui.boundary_legend import BoundaryLegend
from aidas.ui.components import AppButton, AppRunButton
from aidas.ui.guidance_arrow import GuidanceArrow
from aidas.ui.prompt_cue import PromptCue
from aidas.ui.scrolling_text import ScrollingText
from aidas.ui.segmentation_session import SegmentationSessionPrompt
from aidas.ui.tabs import ClosableTabView
from aidas.ui.theme import COLOR_PAIRS, COLORS, SHAPES, TYPOGRAPHY
from aidas.utils.batch_summary import format_batch_summary
from aidas.utils.filesystem import DirectoryScanLimitExceeded, existing_directory, find_candidate_directories, skipped_directories_warning
from aidas.utils.worker_polling import WorkerCompletionGuard
from aidas.utils.crop_metadata import MISMATCH_MESSAGE, require_current_light
from aidas.utils.io_utils import read_analyze, read_tiff, write_analyze, scale_image
from aidas.utils.log_paths import app_log_dir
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


BOUNDARY_PRESETS = [
    ("RNFL-Vitreous", "#8338ec"),
    ("GCL-RNFL", "#fb8500"),
    ("INL-IPL", "#8ac926"),
    ("ONL-OPL", "#ef476f"),
    ("ELM", "#00b4d8"),
    ("RPE", "#ffb703"),
]
BOUNDARY_NAMES = [name for name, _ in BOUNDARY_PRESETS]
BOUNDARY_COLORS = {name: color for name, color in BOUNDARY_PRESETS}
TRACE_EXPORT_SUFFIX = "_step2_boundaries.csv"
FOVEA_BOUNDARY_NAME = "Fovea-Center"
FOVEA_GUIDE_DELAY_MS = 700
FOVEA_GUIDE_DURATION_MS = 3000
MARKED_BACKGROUND_MAX = 230
COMMON_MARK_VALUES = {
    "RPE": 255,
    FOVEA_BOUNDARY_NAME: 243,
}
ADDITIONAL_MARK_VALUES = {
    "ELM": 254,
    "ONL-OPL": 253,
    "INL-IPL": 252,
    "GCL-RNFL": 250,
    "RNFL-Vitreous": 249,
}
# Line widths per boundary to match ImageJ macro: RPE and ELM use width 5, all others use width 1
MARKED_BOUNDARY_WIDTHS = {
    "RPE": 5,
    "ELM": 5,
    "ONL-OPL": 1,
    "INL-IPL": 1,
    "GCL-RNFL": 1,
    "RNFL-Vitreous": 1,
    "Fovea-Center": 1,
}
LIGHT_MARKED_BASENAME = "Light_MARKED"
LIGHT_SOURCE_BASENAME = "Light"
UNVERIFIED_LIGHT_STATUS = "Unverified Light files · Select to include"
# Keep the historical identifiers used by per-image result state. The side
# prompt labels the LEFT edge; Step 3 analyzes to the RIGHT of the fovea, so
# the unchanged image belongs to the opposite anatomical output folder.
SAVE_ORIENTATION_TEMPORAL_TO_NASAL = "temporal_to_nasal"
SAVE_ORIENTATION_NASAL_TO_TEMPORAL = "nasal_to_temporal"
DEFAULT_SAVE_ORIENTATION = SAVE_ORIENTATION_TEMPORAL_TO_NASAL
IMAGE_SIDE_TEMPORAL = "temporal"
IMAGE_SIDE_NASAL = "nasal"
IMG_DEFAULT_DIR = os.path.expanduser("~/Desktop")
SUPPORTED_IMAGE_FILETYPES = [
    ("Analyze image", "*.img"),
    ("All files", "*.*"),
]

# Standard output dimensions (test1 format: 2 slices, original height, 2133 width)
STANDARD_OUTPUT_SLICES = 2
STANDARD_OUTPUT_HEIGHT = 177
STANDARD_OUTPUT_WIDTH = 2133


def _bresenham_line(start, end):
    """Return integer pixel coordinates for a line using Bresenham's algo.

    start, end -- (x, y) pairs (may be floats); returns list of (x, y) ints
    covering the discrete line between the points.
    """
    x0, y0 = (int(start[0]), int(start[1]))
    x1, y1 = (int(end[0]), int(end[1]))

    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        twice_err = 2 * err
        if twice_err > -dy:
            err -= dy
            x0 += sx
        if twice_err < dx:
            err += dx
            y0 += sy

    return points


def _polyline_pixels(points):
    """Convert a polyline (sequence of vertices) into pixel coordinates.

    Uses Bresenham per segment and avoids duplicating shared endpoints.
    Returns a list of (x, y) integer pixel coordinates.
    """
    points = [tuple(map(int, point)) for point in points]
    if not points:
        return []
    if len(points) == 1:
        return [points[0]]

    pixel_points = []
    for start, end in zip(points, points[1:]):
        segment = _bresenham_line(start, end)
        if pixel_points and segment and pixel_points[-1] == segment[0]:
            segment = segment[1:]
        pixel_points.extend(segment)

    return pixel_points or [points[0]]


def _polyline_pixel_count(points):
    """Count Bresenham samples without allocating the rasterized polyline."""
    vertices = (tuple(map(int, point)) for point in points)
    previous = next(vertices, None)
    if previous is None:
        return 0
    count = 1
    for point in vertices:
        # Each segment includes both endpoints. Its first sample is shared
        # with the previous segment, including zero-length segments.
        count += max(abs(point[0] - previous[0]), abs(point[1] - previous[1]))
        previous = point
    return count


def _resize_to_standard_format(volume_3d):
    """Resize a 3-D volume (slices, height, width) to standard output format.

    Standard format: (2 slices, original height, 2133 width)
    Uses pixel replication scaling (no interpolation) to match ImageJ behavior.

    Args:
        volume_3d: numpy array of shape (n_slices, height, width).

    Returns:
        Resized array of shape (STANDARD_OUTPUT_SLICES, original height, STANDARD_OUTPUT_WIDTH).
    """
    if volume_3d.ndim != 3:
        raise ValueError(f"Expected 3-D volume, got shape {volume_3d.shape}")
    
    current_slices, current_height, current_width = volume_3d.shape
    target_slices = STANDARD_OUTPUT_SLICES
    target_height = current_height
    target_width = STANDARD_OUTPUT_WIDTH
    
    # If already at target size, return as-is
    if (current_slices == target_slices and current_height == target_height 
        and current_width == target_width):
        return volume_3d.copy()
    
    # Resize each slice independently using nearest-neighbor indexing so the
    # original dtype is preserved for 16-bit LIGHT volumes.
    y_idx = np.arange(current_height, dtype=np.int64)
    x_idx = np.floor(np.arange(target_width) * current_width / target_width).astype(np.int64)
    y_idx = np.clip(y_idx, 0, current_height - 1)
    x_idx = np.clip(x_idx, 0, current_width - 1)

    resized_slices = []
    for s in range(min(current_slices, target_slices)):
        slice_data = volume_3d[s]
        resized_arr = np.ascontiguousarray(slice_data[np.ix_(y_idx, x_idx)])
        resized_slices.append(resized_arr)

    # If we need more slices (shouldn't happen), pad with zeros
    while len(resized_slices) < target_slices:
        resized_slices.append(np.zeros((target_height, target_width), dtype=volume_3d.dtype))

    return np.stack(resized_slices[:target_slices], axis=0)


def _resize_volume_to_shape(volume_3d, target_shape):
    """Resize a 3-D volume to an exact (slices, height, width) shape."""
    if volume_3d.ndim != 3:
        raise ValueError(f"Expected 3-D volume, got shape {volume_3d.shape}")

    target_slices, target_height, target_width = (int(v) for v in target_shape)
    current_slices, current_height, current_width = volume_3d.shape
    if (
        current_slices == target_slices
        and current_height == target_height
        and current_width == target_width
    ):
        return volume_3d.copy()

    y_idx = np.floor(np.arange(target_height) * current_height / target_height).astype(np.int64)
    x_idx = np.floor(np.arange(target_width) * current_width / target_width).astype(np.int64)
    y_idx = np.clip(y_idx, 0, current_height - 1)
    x_idx = np.clip(x_idx, 0, current_width - 1)

    resized_slices = []
    for s in range(min(current_slices, target_slices)):
        slice_data = volume_3d[s]
        resized_slices.append(np.ascontiguousarray(slice_data[np.ix_(y_idx, x_idx)]))

    while len(resized_slices) < target_slices:
        resized_slices.append(np.zeros((target_height, target_width), dtype=volume_3d.dtype))

    return np.stack(resized_slices[:target_slices], axis=0)


class Step2BatchSegmentationTable(BatchSelectionMixin, ttk.Frame):
    """Fast folder table for Step 2 batch segmentation selection."""

    COLUMNS = ("folder", "status", "images")

    def __init__(self, parent, *, on_selection_changed=None):
        super().__init__(parent)
        self.rows = []
        self._on_selection_changed = on_selection_changed
        self._row_by_iid = {}
        self._hide_processed = False
        self._placeholder_iid = "no_visible_folders"
        self._checkbox_images = self._make_checkbox_images()
        self._tree_font = tkfont.nametofont("TkDefaultFont")
        self._heading_font = self._tree_font.copy()
        self._heading_font.configure(weight="bold")

        self._tree_style = "Step2Batch.Treeview"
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

        self.tree.heading(
            "#0",
            text="",
            image=self._checkbox_images["unchecked"],
            anchor="center",
            command=self._toggle_all_ready,
        )
        self.tree.heading("folder", text="Folder")
        self.tree.heading("status", text="Status", anchor="center")
        self.tree.heading("images", text="Images")

        self.tree.column("#0", width=40, minwidth=40, stretch=False, anchor="center")
        self.tree.column("folder", width=520, minwidth=220, stretch=False, anchor="w")
        self.tree.column("status", width=360, minwidth=120, stretch=False, anchor="center")
        self.tree.column("images", width=72, minwidth=60, stretch=False, anchor="center")

        self.tree.tag_configure("locked", foreground="#6b7280")
        self.tree.tag_configure("unavailable", foreground=COLORS.danger)
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.yscroll.grid(row=0, column=1, sticky="ns")
        self.xscroll.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.tree.bind("<Button-1>", self._on_click, add="+")
        self.tree.bind("<Configure>", self._on_tree_configure, add="+")

    def _make_checkbox_images(self):
        # A disabled check marks completed segmentation without selecting it
        # for another run. Locked rows keep their independent include=False.
        return super()._make_checkbox_images(locked_check=True)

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
        self._filter_processed_rows(self._placeholder_iid, "No folders with Light.img were found.")

    def _values_for_row(self, row):
        values = row.get("values") or {}
        return (
            values.get("folder", ""),
            values.get("status", ""),
            values.get("images", ""),
        )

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
            "images": self._measure_text("Images", heading=True),
        }
        for row in self.rows:
            folder, status, images = self._values_for_row(row)
            widths["folder"] = max(widths["folder"], self._measure_text(folder))
            widths["status"] = max(widths["status"], self._measure_text(status))
            widths["images"] = max(widths["images"], self._measure_text(images))

        self.tree.column("folder", width=max(220, widths["folder"]))
        self.tree.column("status", width=max(120, widths["status"]))
        self.tree.column("images", width=max(60, widths["images"]))
        self._expand_folder_to_view()

    def _on_tree_configure(self, _event=None):
        self._expand_folder_to_view()

    def _expand_folder_to_view(self):
        if not self.rows:
            return
        try:
            view_width = max(1, int(self.tree.winfo_width()))
            checkbox_width = int(self.tree.column("#0", "width"))
            folder_width = int(self.tree.column("folder", "width"))
            status_width = int(self.tree.column("status", "width"))
            images_width = int(self.tree.column("images", "width"))
        except tk.TclError:
            return

        non_folder_width = checkbox_width + status_width + images_width
        desired_folder_width = max(220, view_width - non_folder_width - 2)
        if desired_folder_width > folder_width:
            try:
                self.tree.column("folder", width=desired_folder_width)
            except tk.TclError:
                pass

    def _notify_selection_changed(self):
        callback = getattr(self, "_on_selection_changed", None)
        if callback is not None:
            callback(len(self.selected_rows()))


def _ask_segmentation_folder(parent, preferences, *, title, fallback_dir):
    """Remember the folder confirmed in either Step 2 folder picker."""
    key = "step2_last_segmentation_folder"
    saved = preferences.get(key) if preferences is not None else None
    initial_dir = existing_directory(saved) or existing_directory(fallback_dir)
    folder = filedialog.askdirectory(
        parent=parent, title=title, initialdir=str(initial_dir) if initial_dir is not None else None,
    )
    if folder and preferences is not None and folder != saved:
        preferences.set(key, folder)
    return folder


class Step2BatchSegmentationSelectionPanel(BatchFolderScanMixin, ttk.Frame):
    """Embedded panel for selecting folders to run through Step 2 AI segmentation."""

    def __init__(self, step_frame, parent, root_dir, *, initial_rows=None):
        super().__init__(parent)
        self.step_frame = step_frame
        self.root_dir = os.path.abspath(root_dir)
        self.rows = []
        self.table = None
        self.processed_notice = None
        self.empty_notice = None
        self._scan_events = queue.Queue()
        self._scan_cancel = threading.Event()
        self._scan_poll_after_id = None
        self._scan_closed = False
        self._scan_ready = False

        self._build_ui()
        if initial_rows is None:
            self._start_scan()
        else:
            rows = list(initial_rows)
            self._scan_done(rows, len(rows), 0, [])
            if self.processed_notice is None and self.empty_notice is None:
                self.step_frame.status_var.set(
                    "Confirm the Step 1 folders for AI segmentation."
                )

    def _build_ui(self):
        wrapper = ttk.Frame(self, padding=12)
        wrapper.pack(fill="both", expand=True)

        self.filter_row = ttk.Frame(wrapper)
        self.filter_row.pack(side="top", fill="x", pady=(0, 8))
        ttk.Label(
            self.filter_row,
            text="Batch Segmentation",
            font=("", 12, "bold"),
        ).pack(side="left")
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
            self.summary_row,
            text="",
            style="AIDaS.Link.TLabel",
            cursor="hand2",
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
        self.summary_label.bind("<Configure>", self._on_summary_label_configure, add="+")
        action_row = ttk.Frame(run_box)
        action_row.pack(side="bottom", fill="x")
        self.next_button = AppRunButton(
            action_row,
            command=self._run_selected,
        )
        HoverToolTip(self.next_button, "Run segmentation for the selected folders.")
        self.next_button.pack(side="right")
        self.next_button.state(["disabled"])
        action_button(
            action_row,
            self,
            "Cancel",
            self._cancel,
            "cancel",
        ).pack(side="left")

        # Pack the flexible table after the fixed footer. When vertical space
        # becomes constrained, the table shrinks first and the actions remain
        # visible at the bottom of the panel.
        self.table_host = ttk.Frame(wrapper)
        self.table_host.pack(side="top", fill="both", expand=True)
        self.scan_label = ttk.Label(
            self.table_host,
            text="Scanning folders...",
            anchor="center",
            justify="center",
        )
        self.scan_label.pack(fill="both", expand=True)

    def _on_summary_label_configure(self, event):
        wraplength = max(1, event.width - 4)
        if int(self.summary_label.cget("wraplength")) != wraplength:
            self.summary_label.configure(wraplength=wraplength)

    def _start_scan(self):
        self.step_frame.status_var.set(f"Scanning subfolders under {self.root_dir}...")
        self._start_folder_scan(self.root_dir)

    def _scan_worker(self, root_dir=None, cancelled=None, events=None):
        root_dir = self.root_dir if root_dir is None else root_dir
        cancelled = self._scan_cancel if cancelled is None else cancelled
        events = self._scan_events if events is None else events
        try:
            result = self.step_frame._scan_step2_batch_segmentation_folders(root_dir, cancel_event=cancelled)
        except Exception as exc:
            if not cancelled.is_set():
                events.put(("error", exc))
        else:
            if not cancelled.is_set():
                events.put(("done", result))

    def destroy(self):
        self._scan_closed = True
        self._stop_scan()
        super().destroy()

    def _scan_failed(self, exc):
        if not self.winfo_exists():
            return
        self._scan_ready = False
        self.rows = []
        self.table = None
        limited = isinstance(exc, DirectoryScanLimitExceeded)
        title = "Folder limit exceeded." if limited else "Scan failed."
        self.summary_var.set(title)
        self.more_label.configure(text="More")
        self.more_tooltip.text = f"Could not scan folders.\n{exc}"
        self.step_frame.status_var.set(str(exc) if limited else f"Batch segmentation scan failed: {exc}")
        for child in self.table_host.winfo_children():
            child.destroy()
        notice = ttk.Frame(self.table_host, padding=16)
        notice.pack(fill="both", expand=True)
        ttk.Label(notice, text=title, font=("", 12, "bold")).pack(pady=(8, 12))
        label = ttk.Label(notice, text=str(exc), wraplength=480, justify="center")
        label.pack(fill="x")
        notice.bind("<Configure>", lambda event: label.configure(wraplength=max(1, event.width-32)))
        AppButton(notice, text="Select another folder", command=self._select_another_folder).pack(pady=16)
        self.empty_notice = notice
        try:
            self.next_button.state(["disabled"])
        except tk.TclError:
            pass

    def _show_results_table(self, rows):
        for child in self.table_host.winfo_children():
            try:
                child.destroy()
            except tk.TclError:
                pass
        self.processed_notice = None
        self.empty_notice = None
        self.hide_processed_check.pack(side="right", padx=(12, 0))
        self.hide_processed_check.state(["!disabled"])
        self.next_button.pack(side="right")

        table = Step2BatchSegmentationTable(
            self.table_host, on_selection_changed=self._on_selection_changed,
        )
        table.set_rows(rows)
        table.set_hide_processed(self.hide_processed_var.get())
        table.pack(fill="both", expand=True)
        self.table = table

    def _on_hide_processed_changed(self):
        if self.processed_notice is not None or self.empty_notice is not None:
            return
        if self.table is not None:
            self.table.set_hide_processed(self.hide_processed_var.get())

    def _show_empty_notice(self):
        self.table.pack_forget()
        self.next_button.pack_forget()
        self.hide_processed_check.state(["disabled"])
        self.empty_notice = NoValidFilesNotice(
            self.table_host,
            description="No valid Step 2 files were found in this folder or its subfolders.\n\n"
                        "Select a folder containing Light.hdr and Light.img files.",
            on_select_folder=self._select_another_folder,
        )
        self.empty_notice.pack(fill="both", expand=True)

    def _select_another_folder(self):
        folder = _ask_segmentation_folder(
            self, getattr(self.step_frame, "preferences", None),
            title="Choose a folder for segmentation", fallback_dir=self.root_dir,
        )
        if not folder:
            return
        self.step_frame._step1_session_key = None
        self.root_dir = os.path.abspath(folder)
        self.rows = []
        self._show_results_table([])
        self.table.pack_forget()
        self.hide_processed_check.state(["disabled"])
        self.next_button.state(["disabled"])
        self.summary_var.set("Scanning folders...")
        self.more_label.configure(text="")
        self.more_tooltip.text = ""
        self.scan_label = ttk.Label(self.table_host, text="Scanning folders...", anchor="center")
        self.scan_label.pack(fill="both", expand=True)
        self._start_scan()

    def _show_processed_notice(self):
        self.table.pack_forget()
        self.next_button.pack_forget()
        self.hide_processed_check.state(["disabled"])
        self.hide_processed_check.pack_forget()
        notice = ttk.Frame(self.table_host, padding=24)
        notice.pack(fill="both", expand=True)
        notice.columnconfigure(0, weight=1)
        notice.rowconfigure(0, weight=1)
        notice.rowconfigure(2, weight=1)
        content = ttk.Frame(notice)
        content.grid(row=1, column=0)
        ttk.Label(
            content, text="All images are already segmented",
            font=(TYPOGRAPHY.family, TYPOGRAPHY.subtitle_size, "bold"),
        ).pack(pady=(0, 10))
        description = ttk.Label(
            content,
            text="The selected folder already contains segmented images. "
                 "No images require segmentation.\n\n"
                 "Continue to Step 3, or choose Override to segment these images again.",
            justify="center", anchor="center", wraplength=500,
        )
        description.pack(fill="x")
        notice.bind("<Configure>", lambda event: description.configure(
            wraplength=max(180, min(500, event.width - 64))), add="+")
        actions = ttk.Frame(content)
        actions.pack(pady=(18, 0))
        self.override_button = AppButton(
            actions, text="Override", variant="danger", command=self._override_segmentations,
        )
        self.override_button.pack(side="left", padx=(0, 10))
        HoverToolTip(self.override_button, "Select images to segment again. Existing results remain until new results are saved.")
        self.go_to_step3_button = AppButton(
            actions, text="Go to Step 3", variant="success",
            command=self._continue_with_segmented_images,
        )
        self.go_to_step3_button.pack(side="left")
        if not callable(getattr(self.step_frame, "on_continue_to_step3", None)):
            self.go_to_step3_button.configure(state="disabled")
        self.processed_notice = notice

    def _continue_with_segmented_images(self):
        callback = getattr(self.step_frame, "on_continue_to_step3", None)
        if not callable(callback):
            return
        folders = []
        seen = set()
        for row in self.rows:
            for folder in row.get("step3_folders", [row["folder"]]):
                key = os.path.normcase(os.path.abspath(folder))
                if key not in seen:
                    seen.add(key)
                    folders.append(folder)
        self.step_frame._close_step2_batch_segmentation_panel(restore_previous=True)
        callback(folders)

    def _override_segmentations(self):
        rows = self.step_frame._step2_override_rows(self.rows)
        if not rows:
            messagebox.showwarning("Batch Step 2", "No source images are available to segment again.", parent=self)
            return
        self.rows = rows
        self._scan_summary_counts.update(ready=len(rows), processed=0)
        self._show_results_table(rows)
        self._on_selection_changed(len(self.table.selected_rows()))
        self.step_frame.status_var.set("Override enabled. Select Run to segment the selected images again.")

    def _on_selection_changed(self, selected):
        counts = getattr(self, "_scan_summary_counts", None)
        if counts is not None:
            self.summary_var.set(format_batch_summary(**counts, selected=selected))
        try:
            self.next_button.state(["!disabled"] if selected else ["disabled"])
        except tk.TclError:
            pass

    def _scan_done(self, rows, scanned, skipped, access_errors):
        if not self.winfo_exists():
            return
        self.rows = rows
        # A manually opened set of the very same verified crops needs no
        # replacement prompt when the user returns via Step 1.
        if rows and all(row.get("crop_key") for row in rows):
            self.step_frame._step1_session_key = frozenset(row["crop_key"] for row in rows)
        self._scan_ready = True
        for row in rows:
            try:
                folder_text = os.path.relpath(row["folder"], self.root_dir)
                if folder_text == ".":
                    folder_text = self.root_dir
            except ValueError:
                folder_text = row["folder"]
            row["values"] = {
                "folder": folder_text,
                "status": row.get("status", ""),
                "images": str(len(row.get("image_paths") or [])),
            }
        ready = sum(1 for row in rows if not row["locked"])
        invalid = sum(1 for row in rows if row.get("unavailable"))
        already_segmented = len(rows) - ready - invalid
        self._scan_summary_counts = {
            "scanned": scanned,
            "ready": ready,
            "processed": already_segmented,
            "skipped": skipped,
            "unavailable": len(access_errors) + invalid,
        }
        self._show_results_table(rows)
        self._on_selection_changed(len(self.table.selected_rows()))
        self.more_label.configure(text="More" if access_errors else "")
        self.more_tooltip.text = skipped_directories_warning(access_errors) if access_errors else ""
        self.step_frame.status_var.set("Batch segmentation scan complete. Confirm folders to process.")
        if invalid:
            self.step_frame.status_var.set(
                f"Saved crop mismatch in {invalid} folder(s). Use Crop & Scale in Step 1 to replace the crop."
            )
        elif (rows and ready == 0 and already_segmented
                and all(row.get("step3_folders") for row in rows)):
            self._show_processed_notice()
            self.step_frame.status_var.set("All images are already segmented. Continue to Step 3 or choose Override.")
        elif not rows:
            self._show_empty_notice()
            self.step_frame.status_var.set("No valid Step 2 files found. Select another folder.")

    def _run_selected(self):
        if not self.__dict__.get("_scan_ready", True):
            return
        if self.table is None:
            return
        rows = self.table.selected_rows()
        if not rows:
            messagebox.showwarning("Batch Step 2", "Select at least one ready folder.", parent=self)
            return
        self.step_frame._start_step2_batch_segmentation_from_rows(
            rows,
            self.root_dir,
        )

    def _cancel(self):
        notify_workflow_cancelled(self, 2)
        self.step_frame._close_step2_batch_segmentation_panel(restore_previous=True)


class Step2Frame(SidebarStepFrame):
    """GUI panel for tracing boundary lines and exporting pixel coordinates.

    This frame manages the complete Step 2 workflow:
      1. Load or receive OCT image data
      2. Manual trace or AI-assisted boundary annotation for 6 retinal layers
      3. Place foveal center vertical line (X coordinate)
      4. Export boundary rows as CSV or generate MARKED Analyze volumes

    The UI is split into:
      - Left panel: scrollable controls (load, segmentation, fovea, export)
      - Right panel: image canvas with line-drawing and editing guidance

    Key data structures:
      - boundary_traces: {name -> {points, pixels, color}} for saved boundaries
      - boundary_completion_vars: {name -> BooleanVar} for progress tracking
      - image_data: current numpy array being annotated
    """

    def __init__(
        self,
        parent,
        preferences=None,
        source_step=None,
        on_output_folder_changed=None,
        on_continue_to_step3=None,
        is_step3_folder_active=None,
        get_step3_core_usage=None,
    ):
        """Initialize the Step 2 annotation panel.

        Args:
            parent: Tkinter parent widget.
            preferences: User preferences dict (optional).
            source_step: Reference to Step 1 panel for linked image loading (optional).
            on_continue_to_step3: Callback receiving saved Step 3 input folders.
            is_step3_folder_active: Callback used to prevent Step 2 from
                overwriting a folder that a live Step 3 R process is reading.
            get_step3_core_usage: Callback returning the core budget currently
                reserved by a live Step 3 batch.
        """
        super().__init__(parent)
        self.preferences = preferences
        self.source_step = source_step
        self._step1_session_key = None
        self._last_offered_step1_batch = None
        self._session_prompt = None
        self._fovea_choice = None
        self._pending_step1_replacement = None
        self._deferred_step1_check = False
        self.on_output_folder_changed = on_output_folder_changed
        self.on_continue_to_step3 = on_continue_to_step3
        self.is_step3_folder_active = is_step3_folder_active
        self.get_step3_core_usage = get_step3_core_usage
        self._active_ai_core_limit = 0
        self._active_ai_using_gpu = False
        self._ai_device_probe_started = False
        self._ai_gpu_compatible = None
        self._ai_runtime_using_gpu = None

        # ─ Image data state ─
        self.current_file = None  # Path to currently loaded image
        self.image_data = None  # Current numpy array displayed on canvas
        self._source_was_8bit = False  # True when an opened 8-bit source was promoted for saving
        # Step 1 can produce a new crop while this notebook page is hidden.
        # Retain only the latest prepared image and defer the expensive widget
        # reset until the user actually opens Step 2.
        self._pending_external_image = None
        
        # ─ Boundary tracing state ─
        self._manual_segmentation_enabled = bool(
            preferences.get("step2_manual_segmentation_enabled", False)
        ) if preferences is not None else False
        self.active_boundary = None  # Name of boundary currently being traced
        self.boundary_traces = {}  # Dict mapping boundary name -> {points, pixels, color}
        self.boundary_order = []  # List of boundary names in order they were completed
        
        # ─ Foveal center line state ─
        self.fovea_x = None  # Current X-coordinate of foveal center line (or None if not set)
        
        # ─ UI state flags ─
        self._segmenter_running = False  # True while AI segmentation is executing
        self._batch_fovea_picker_active = False
        self._segmenter_progress_target = 0.0
        self._segmenter_progress_maximum = len(BOUNDARY_NAMES)
        self._drawing_locked = False  # True if foveal center is locked (prevents other drawing)
        self._updating_fovea_entry = False  # Flag to avoid feedback loop when updating entry widget
        self._syncing_boundary_selection = False  # Flag to avoid feedback loop when selecting boundaries
        self._annotation_tutorial_dismissed = False
        self._annotation_tutorial_ready = False
        self._annotation_tutorial_after_id = None
        self._annotation_tutorial_canvas = None
        self._annotation_tutorial_canvas_bind_id = None
        self._annotation_tutorial_canvas_map_bind_id = None
        self.annotation_tutorial = None
        
        # ─ Fovea nudge repeat (keyboard acceleration) ─
        self._fovea_repeat_job = None  # After() job ID for fovea nudge repeat
        self._fovea_repeat_dir = 0  # Direction for nudge repeat (+1, -1, or 0 for stopped)
        self._fovea_repeat_ticks = 0  # Counter for acceleration of repeated nudges
        
        # ─ Progress animation during segmentation ─
        self._progress_animation_job = None  # After() job ID for progress bar animation
        
        # ─ Analyze template ─
        self._input_analyze_template = None  # Cached input Analyze header for MARKED output
        
        # Initialize completion tracking for all 6 preset boundaries
        self.boundary_completion_vars = {name: tk.BooleanVar(value=False) for name in BOUNDARY_NAMES}

        app_root = self._app_root()
        self.ai_for_aidas_root = os.path.join(app_root, "OCT Segmenter", "AI_ForAIDAS")
        self.ai_for_aidas_default_model = os.path.join(self.ai_for_aidas_root, "model_img.onnx")

        self.status_var = tk.StringVar(
            value="Ready - select folders to segment and review the predicted boundaries."
        )
        self.ai_device_status_var = tk.StringVar(
            value="AI device: Checking GPU compatibility..."
        )
        self.build_standard_layout()
        right = self.content

        self.image_info_var = tk.StringVar(value="No image loaded")
        # self.image_info_frame = self.add_content_header(self.image_info_var, parent=right)

        self.canvas_area = ttk.Frame(right)
        self.canvas_area.pack(fill="both", expand=True)
        self.canvas_area.bind("<Map>", self._queue_annotation_tutorial, add="+")
        self.canvas_area.bind("<Configure>", self._queue_annotation_tutorial, add="+")
        self.batch_results_notebook = None
        self.batch_segmentation_panel = None
        self._batch_result_canvases = []
        self._batch_result_paint_after_id = None
        self._batch_result_tab_canvases = {}
        self._batch_result_states = {}
        self._active_batch_result_tab = None
        self._single_editor_state = None
        self._last_status_mouse_sample = None
        # Saving still needs an internal direction so the unchanged and mirrored
        # volumes land in the correct folders.  The user no longer edits that
        # implementation detail directly; it is derived from the required
        # Temporal/Nasal choice in the pre-segmentation prompt.
        self._current_save_orientation = DEFAULT_SAVE_ORIENTATION

        self.image_canvas = ImageCanvas(
            self.canvas_area,
            on_mouse_move=self._on_mouse_moved,
            on_line_change=self._on_active_line_changed,
            on_line_finish=self._finish_boundary,
            on_line_edit=self._on_saved_line_edited,
            on_vertical_line_change=self._on_vertical_line_changed,
            on_zoom_change=self._on_canvas_zoom_changed,
        )
        self.single_image_canvas = self.image_canvas
        self.image_canvas.enable_line(False)
        self.image_canvas.enable_roi(False)
        self.image_canvas.enable_vertical_line(False)
        self.image_canvas.pack(fill="both", expand=True)

        self._build_segmentation_progress()
        self._build_controls()
        self._ai_device_probe_after_id = self.after(100, self._start_ai_device_probe)

    # ═══════════════════════════════════════════════════════════════════════
    #  UI construction
    # ═══════════════════════════════════════════════════════════════════════
    def _build_segmentation_progress(self):
        """Create fixed progress UI on a blank layer above the image editor."""
        self.segmenter_progress_var = tk.StringVar(value="Preparing segmentation...")
        self.segmenter_progress_percent_var = tk.StringVar(value="0%")
        self.segmentation_progress_surface = ctk.CTkFrame(
            self.canvas_area,
            corner_radius=0,
            border_width=0,
            fg_color=COLOR_PAIRS["canvas"],
        )
        card = ctk.CTkFrame(
            self.segmentation_progress_surface,
            width=420,
            height=140,
            corner_radius=SHAPES.corner_radius_lg,
            border_width=SHAPES.border_width,
            border_color=COLOR_PAIRS["border"],
            fg_color=COLOR_PAIRS["surface_elevated"],
            bg_color=COLOR_PAIRS["canvas"],
        )
        self.segmentation_progress_card = card
        self.segmentation_progress_title = ctk.CTkLabel(
            card,
            text="Segmenting boundaries",
            anchor="w",
            width=300,
            height=28,
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.subtitle_size,
                weight=TYPOGRAPHY.semibold_weight,
            ),
        )
        self.segmentation_progress_title.place(x=20, y=14)
        self.segmentation_progress_title.grid_propagate(False)
        ctk.CTkLabel(
            card,
            textvariable=self.segmenter_progress_percent_var,
            width=60,
            height=28,
            anchor="e",
            text_color=COLOR_PAIRS["primary"],
            font=ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.subtitle_size,
                weight=TYPOGRAPHY.semibold_weight,
            ),
        ).place(x=340, y=14)
        self.segmenter_progress = ctk.CTkProgressBar(
            card,
            width=380,
            height=10,
            corner_radius=SHAPES.corner_radius_sm,
            fg_color=COLOR_PAIRS["primary_soft"],
            progress_color=COLOR_PAIRS["primary"],
            mode="determinate",
        )
        self.segmenter_progress.set(0)
        self.segmenter_progress.place(x=20, y=54)
        self.segmentation_progress_status = ctk.CTkLabel(
            card,
            textvariable=self.segmenter_progress_var,
            anchor="w",
            justify="left",
            width=380,
            height=44,
            wraplength=380,
            text_color=COLOR_PAIRS["muted_text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.body_size),
        )
        self.segmentation_progress_status.place(x=20, y=76)
        self.segmentation_progress_status.grid_propagate(False)

    def _position_segmentation_progress(self, _event=None):
        """Show the blank progress layer once, independent of image redraws."""
        surface = getattr(self, "segmentation_progress_surface", None)
        if surface is None or not getattr(self, "_segmenter_running", False):
            return
        if not surface.winfo_manager():
            surface.place(x=0, y=0, relwidth=1, relheight=1)
        card = self.segmentation_progress_card
        if not card.winfo_manager():
            card.place(relx=0.5, rely=0.5, anchor="center")
        surface.lift()

    def _hide_segmentation_progress_overlay(self):
        """Unmap the overlay without changing the image workspace layout."""
        self._cancel_progress_animation()
        card = getattr(self, "segmentation_progress_card", None)
        if card is not None:
            card.place_forget()
        surface = getattr(self, "segmentation_progress_surface", None)
        if surface is not None:
            surface.place_forget()

    def _set_segmentation_status(self, message):
        """Keep the progress stage independent of mouse/zoom status updates."""
        self.status_var.set(message)
        progress_status = getattr(self, "segmenter_progress_var", None)
        if progress_status is not None:
            progress_status.set(message)

    def _build_annotation_tutorial(self):
        """Build the help banner inside the active drawing viewport."""
        card = AnnotationGuide(
            self.image_canvas.canvas, dismiss=self._dismiss_annotation_tutorial,
            bg_color=self.image_canvas.canvas.cget("background"),
        )
        card.bind("<Configure>", self._queue_annotation_tutorial, add="+")
        self.annotation_tutorial = card
        self.annotation_tutorial_header = card.header
        self.annotation_tutorial_info_icon = card.info_icon
        self.annotation_tutorial_title = card.title
        self.annotation_tutorial_actions = card.actions
        self.annotation_tutorial_opt_out_btn = card.opt_out_button
        self.annotation_tutorial_ok_btn = card.ok_button
        self.annotation_tutorial_instruction_grid = card.instruction_grid
        self.annotation_tutorial_labels = card.labels
        self.annotation_tutorial_heading_labels = card.heading_labels

    def _queue_annotation_tutorial(self, _event=None):
        """Wait for canvas layout before deciding whether to show the guide."""
        if not hasattr(self, "canvas_area") or getattr(self, "_annotation_tutorial_dismissed", False):
            return
        if getattr(self, "_annotation_tutorial_after_id", None) is not None:
            return
        try:
            self._annotation_tutorial_after_id = self.after_idle(self._show_annotation_tutorial)
        except tk.TclError:
            pass

    def _annotation_tutorial_viewport_bounds(self):
        """Return the native canvas's drawable bounds in physical screen pixels."""
        canvas = self.image_canvas.canvas
        border = sum(canvas.winfo_pixels(str(canvas.cget(option)))
                     for option in ("borderwidth", "highlightthickness"))
        return (
            canvas.winfo_rootx() + border,
            canvas.winfo_rooty() + border,
            max(0, canvas.winfo_width() - border * 2),
            max(0, canvas.winfo_height() - border * 2),
        )

    def _watch_annotation_tutorial_canvas(self, canvas):
        """Track the drawing viewport's visibility and size independently."""
        previous = getattr(self, "_annotation_tutorial_canvas", None)
        if previous is canvas:
            return
        for event, attribute in (
            ("<Configure>", "_annotation_tutorial_canvas_bind_id"),
            ("<Map>", "_annotation_tutorial_canvas_map_bind_id"),
        ):
            binding = getattr(self, attribute, None)
            if previous is not None and binding is not None:
                try:
                    previous.unbind(event, binding)
                except tk.TclError:
                    pass
        self._annotation_tutorial_canvas = canvas
        self._annotation_tutorial_canvas_bind_id = (
            canvas.bind("<Configure>", self._queue_annotation_tutorial, add="+")
            if canvas is not None else None
        )
        self._annotation_tutorial_canvas_map_bind_id = (
            canvas.bind("<Map>", self._queue_annotation_tutorial, add="+")
            if canvas is not None else None
        )

    def _show_annotation_tutorial(self):
        self._annotation_tutorial_after_id = None
        preferences = getattr(self, "preferences", None)
        if (
            not self.is_manual_segmentation_enabled()
            or getattr(self, "_annotation_tutorial_dismissed", False)
            or not getattr(self, "_annotation_tutorial_ready", False)
            or getattr(self, "_segmenter_running", False)
            or (preferences is not None and not preferences.get("show_step2_annotation_tutorial", True))
            or getattr(self, "image_data", None) is None
            or getattr(self, "batch_segmentation_panel", None) is not None
            or getattr(self, "_batch_fovea_picker_active", False)
        ):
            self._hide_annotation_tutorial()
            return
        try:
            canvas = self.image_canvas.canvas
            area = self.canvas_area
            self._watch_annotation_tutorial_canvas(canvas)
            if (not canvas.winfo_viewable() or canvas.winfo_width() <= 1
                    or canvas.winfo_height() <= 1 or area.winfo_width() <= 1):
                self._hide_annotation_tutorial()
                return
            card = self.annotation_tutorial
            if card is None or not card.winfo_exists() or card.master is not canvas:
                if card is not None:
                    try:
                        card.destroy()
                    except tk.TclError:
                        pass
                self._build_annotation_tutorial()
                card = self.annotation_tutorial
            scale = self._get_widget_scaling()
            card.redraw_illustrations()
            width = canvas.winfo_width()
            viewport_height = canvas.winfo_height()
            card.configure_layout(width / scale)
            # Let text wrapping settle at the full viewport width before
            # checking whether a short canvas can contain the banner.
            layout_ready = (
                abs(card.winfo_width() - width) <= 1
                and abs(card.winfo_height() - card.winfo_reqheight()) <= 1
                and all(abs(label.winfo_height() - label.winfo_reqheight()) <= 1
                        for label in self.annotation_tutorial_labels.values())
            )
            if layout_ready and card.winfo_height() > viewport_height:
                self._hide_annotation_tutorial()
                return
            card.place(x=0, y=0, anchor="nw", relwidth=1.0)
            card.lift()
        except tk.TclError:
            pass

    def _hide_annotation_tutorial(self):
        job = getattr(self, "_annotation_tutorial_after_id", None)
        self._annotation_tutorial_after_id = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        card = getattr(self, "annotation_tutorial", None)
        if card is not None:
            try:
                card.place_forget()
            except tk.TclError:
                pass

    def _dismiss_annotation_tutorial(self, *, do_not_show_again=False):
        self._annotation_tutorial_dismissed = True
        if do_not_show_again:
            preferences = getattr(self, "preferences", None)
            if callable(getattr(preferences, "set", None)):
                preferences.set("show_step2_annotation_tutorial", False)
            elif isinstance(preferences, dict):
                preferences["show_step2_annotation_tutorial"] = False
        self._hide_annotation_tutorial()

    def set_annotation_tutorial_enabled(self, enabled):
        """Apply the guide preference and allow a dismissed guide to reopen."""
        enabled = bool(enabled)
        preferences = getattr(self, "preferences", None)
        if preferences is not None and bool(preferences.get("show_step2_annotation_tutorial", True)) != enabled:
            if callable(getattr(preferences, "set", None)):
                preferences.set("show_step2_annotation_tutorial", enabled)
            elif isinstance(preferences, dict):
                preferences["show_step2_annotation_tutorial"] = enabled
        self._annotation_tutorial_dismissed = not enabled
        self._hide_annotation_tutorial()
        if enabled:
            self._queue_annotation_tutorial()

    def destroy(self):
        self._closing = True
        self._stop_fovea_repeat()
        cancelled = self.__dict__.get("_ai_cancel_event")
        if cancelled is not None:
            cancelled.set()
        self._stop_worker_dispatch()
        probe_job = self.__dict__.get("_ai_device_probe_after_id")
        self._ai_device_probe_after_id = None
        if probe_job is not None:
            self.after_cancel(probe_job)
        self._cancel_batch_result_paint()
        self._cancel_progress_animation()
        self._watch_annotation_tutorial_canvas(None)
        self._hide_annotation_tutorial()
        super().destroy()

    def is_manual_segmentation_enabled(self) -> bool:
        """Return whether Step 2 permits ImageJ-style boundary editing."""
        return bool(getattr(self, "_manual_segmentation_enabled", False))

    def _apply_manual_segmentation_view(self) -> None:
        workflow = getattr(self, "_boundary_workflow_frame", None)
        legend = getattr(self, "_boundary_legend", None)
        if workflow is None or legend is None:
            return
        workflow.pack_forget()
        legend.pack_forget()
        visible = workflow if self.is_manual_segmentation_enabled() else legend
        visible.pack(fill="x", pady=(4, 0))

    def set_manual_segmentation_enabled(self, enabled: bool) -> None:
        """Apply the preference live without altering saved boundary traces."""
        self._manual_segmentation_enabled = bool(enabled)
        self._apply_manual_segmentation_view()
        if not enabled:
            self.active_boundary = None
            canvases = [getattr(self, "image_canvas", None),
                        getattr(self, "single_image_canvas", None)]
            canvases.extend(getattr(self, "_batch_result_canvases", []))
            canvases.extend(getattr(self, "_batch_result_tab_canvases", {}).values())
            for canvas in {id(canvas): canvas for canvas in canvases if canvas is not None}.values():
                canvas.enable_line(False)
                canvas.set_editable_line(None)
            # Cancel any unfinished drag on retained tabs and restore their
            # overlays from committed annotations rather than transient points.
            for key, state in getattr(self, "_batch_result_states", {}).items():
                canvas = state.get("canvas") or getattr(self, "_batch_result_tab_canvases", {}).get(key)
                if canvas is not None and canvas is not self.image_canvas:
                    self._set_canvas_boundary_overlays(canvas, state.get("traces", {}), state.get("order", []))
            single_state = getattr(self, "_single_editor_state", None)
            single_canvas = getattr(self, "single_image_canvas", None)
            if single_state and single_canvas is not None and single_canvas is not self.image_canvas:
                self._set_canvas_boundary_overlays(single_canvas, single_state.get("traces", {}), single_state.get("order", []))
            self._rebuild_saved_overlays()
            self.active_trace_var.set("No active boundary")
            self._hide_annotation_tutorial()
        self._refresh_boundary_lists(auto_select=False)
        self._update_boundary_action_buttons()
        self._sync_boundary_canvas_state()
        if enabled:
            self._queue_annotation_tutorial()

    def _build_controls(self):
        """Construct and lay out all left-side control widgets.

        The left panel contains segmentation review controls, foveal center
        placement, and save/export actions.
        """
        self.aidas_model_path = self.ai_for_aidas_default_model

        self.segmentation_section = self.add_sidebar_section("Segmentation", pady=2)
        self.segmentation_frame = self.segmentation_section.body
        segmentation = self.segmentation_frame

        ai_folder_buttons = ttk.Frame(segmentation)
        ai_folder_buttons.pack(fill="x", pady=(6, 0))
        self.batch_ai_button = action_button(
            ai_folder_buttons,
            self,
            "Select folders to segment…",
            self._open_batch_segmentation_scanner,
            "folder",
            tooltip="Choose a parent folder. AIDaS will find eligible image folders inside it.",
        )
        self.batch_ai_button.pack(fill="x")
        workflow = ttk.LabelFrame(segmentation, text="Boundary Progress", padding=3)
        self._boundary_workflow_frame = workflow
        self._boundary_legend = BoundaryLegend(
            segmentation, BOUNDARY_PRESETS,
            fovea_color=getattr(self.image_canvas, "_vertical_line_color", "#ffd500"),
        )
        self._apply_manual_segmentation_view()

        workflow_lists = ttk.Frame(workflow)
        workflow_lists.pack(fill="x")
        workflow_lists.columnconfigure(0, weight=1, uniform="boundary_lists")
        workflow_lists.columnconfigure(2, weight=1, uniform="boundary_lists")

        incomplete_box = ttk.Frame(workflow_lists)
        incomplete_box.grid(row=0, column=0, sticky="nsew")
        workflow_buttons = ttk.Frame(workflow_lists)
        workflow_buttons.grid(row=0, column=1, padx=6)
        completed_box = ttk.Frame(workflow_lists)
        completed_box.grid(row=0, column=2, sticky="nsew")

        ttk.Label(incomplete_box, text="Incomplete").pack(anchor="w")
        ttk.Label(completed_box, text="Completed").pack(anchor="w")

        self.boundary_incomplete_listbox = tk.Listbox(
            incomplete_box,
            height=6,
            width=1,
            selectmode="browse",
            exportselection=False,
        )
        self.boundary_incomplete_listbox.pack(fill="both", expand=True)
        self.boundary_incomplete_listbox.bind("<<ListboxSelect>>", self._on_boundary_incomplete_selected)

        self.boundary_completed_listbox = tk.Listbox(
            completed_box,
            height=6,
            width=1,
            selectmode="browse",
            exportselection=False,
        )
        self.boundary_completed_listbox.pack(fill="both", expand=True)
        self.boundary_completed_listbox.bind("<<ListboxSelect>>", self._on_boundary_completed_selected)

        for attribute, symbol, command, tooltip in (
            ("revert_line_btn", "<", self._delete_selected_boundary,
             "Revert line: return the selected completed boundary to Incomplete for redrawing."),
            ("revert_all_lines_btn", "<<", self._clear_all_traces,
             "Revert all lines: return every boundary to Incomplete. Keep the foveal marker."),
            ("ai_line_btn", ">", self._segment_selected_boundary,
             "AI line: generate the selected incomplete boundary for this image."),
            ("ai_all_lines_btn", ">>", self._segment_current_image,
             "AI all lines: generate all six boundaries for this image."),
        ):
            button = AppButton(workflow_buttons, text=symbol, width=36, height=28, command=command)
            button.pack(fill="x", pady=2)
            HoverToolTip(button, tooltip)
            setattr(self, attribute, button)
        self.active_trace_var = tk.StringVar(value="No active boundary")
        self.boundary_workflow_status_var = tk.StringVar(value="Select a boundary to make it active.")

        # Keep fovea state for the canvas marker and batch confirmation prompts.
        self.fovea_line_var = tk.StringVar(value="Fovea line: not set")
        self.fovea_x_entry_var = tk.StringVar(value="")
        self.fovea_x_entry_var.trace_add("write", self._on_fovea_x_entry_changed)

        # Reserve the final workflow actions in the non-scrolling sidebar
        # shell.  The Segmentation card is taller than the compact Modern
        # viewport, so keeping these actions in that card can put every save
        # and handoff button below the visible area.
        self.step_actions_footer = ttk.Frame(
            self.sidebar_shell,
            style="AIDaS.Sidebar.TFrame",
        )
        self.step_actions_footer.pack(
            side="bottom",
            fill="x",
            padx=(LAYOUT.space_sm, LAYOUT.space_xs),
            pady=(0, LAYOUT.space_sm),
            before=self.sidebar,
        )
        saved_buttons = ttk.Frame(
            self.step_actions_footer,
            style="AIDaS.Sidebar.TFrame",
        )
        saved_buttons.pack(fill="x", padx=2)
        saved_buttons.grid_columnconfigure(0, weight=1, uniform="save_actions")
        saved_buttons.grid_columnconfigure(1, weight=1, uniform="save_actions")
        self.saved_buttons_frame = saved_buttons  # Store reference for later state management
        # ttk.Button(saved_buttons, text="Export CSV", command=self._export_csv).pack(
        #     side="left",
        #     expand=True,
        #     fill="x",
        #     padx=(0, 2),
        # )
        self.saved_button = action_button(
            saved_buttons,
            self,
            "Save",
            self._save_current_marked_image_button,
            "save",
            state="disabled",
            tooltip="Save the current annotated image.",
        )
        self.saved_button.grid(row=0, column=0, sticky="ew", padx=(0, 2))
        self.save_all_button = action_button(
            saved_buttons,
            self,
            "Save all",
            self._save_all_batch_result_tabs_button,
            "save_all",
            state="disabled",
            tooltip="Save every completed batch result.",
        )
        self.save_all_button.grid(row=0, column=1, sticky="ew", padx=(2, 0))
        ttk.Separator(saved_buttons, orient="horizontal").grid(
            row=1, column=0, columnspan=2, sticky="ew",
            pady=(LAYOUT.space_xs, 6),
        )
        self.continue_to_step3_button_icon = load_ctk_image(
            self, "flat-color-icons--right.png", size=20
        )
        self.continue_to_step3_button = AppButton(
            saved_buttons,
            text="Go to Step 3",
            variant="success",
            command=self._save_all_and_continue_to_step3_button,
            state="disabled",
            image=self.continue_to_step3_button_icon,
            compound="left",
        )
        HoverToolTip(
            self.continue_to_step3_button,
            "Save all results and continue to flattening.",
        )
        self.continue_to_step3_button.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
        )

        # help_section = self.add_sidebar_section("How to Trace", padding=3, pady=(2, 6))
        # help_box = help_section.body
        # ttk.Label(
        #     help_box,
        #     text=(
        #         "1. Open a directory and choose an .img image.\n"
        #         "2. Pick a boundary name.\n"
        #         "3. Left-click points along the boundary.\n"
        #         "4. Press Finish Boundary to save all pixels on the line.\n"
        #         "5. Drag the vertical foveal center line to adjust it."
        #     ),
        #     justify="left",
        # ).pack(anchor="w")

        self._refresh_boundary_lists(auto_select=False)
        self._set_segmentation_frame_enabled(False)
        self._update_batch_ai_button_state()
        self._update_continue_to_step3_button_state()

    # ═══════════════════════════════════════════════════════════════════════
    #  Image loading
    # ═══════════════════════════════════════════════════════════════════════
    @staticmethod
    def _image_pair_key(path):
        ext = os.path.splitext(path)[1].lower()
        key_path = os.path.splitext(path)[0] if ext in {".hdr", ".img"} else path
        return os.path.normcase(os.path.abspath(key_path))

    @staticmethod
    def _preferred_analyze_pair_path(path):
        base, ext = os.path.splitext(path)
        if ext.lower() in {".hdr", ".img"}:
            img_path = base + ".img"
            hdr_path = base + ".hdr"
            if os.path.isfile(img_path):
                return img_path
            if os.path.isfile(hdr_path):
                return hdr_path
        return path

    @staticmethod
    def _source_file_snapshot(path):
        """Identify the on-disk image behind an editor, including both Analyze files."""
        if not path or path == "Step 1 output":
            return None
        source = Path(path)
        paths = [source.with_suffix(suffix) for suffix in (".hdr", ".img")] if source.suffix.lower() in {".hdr", ".img"} else [source]
        snapshot = []
        try:
            for item in paths:
                if not item.is_file():
                    return None
                stat = item.stat()
                snapshot.append((os.path.normcase(str(item.absolute())), stat.st_dev,
                                 stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except OSError:
            return None
        return tuple(snapshot)

    def _ensure_current_source_unchanged(self):
        """Prevent a retained editor from restoring deleted or replaced inputs."""
        path = self.current_file
        if not path or path == "Step 1 output":
            return
        snapshot = self._source_file_snapshot(path)
        original = self.__dict__.get("_current_source_snapshot")
        if snapshot is None or (original is not None and snapshot != original):
            notify_workflow_invalidated(self, 2)
            raise RuntimeError(
                "The source image was removed or changed after it was opened. "
                "Reopen the current image in Step 2, or crop the .sdb again in Step 1, "
                "before saving annotations.\n" + str(path)
            )
        require_current_light(path)

    def _refresh_saved_source_snapshot(self):
        """Accept our own successful source rewrite in matching retained editors."""
        snapshot = self._source_file_snapshot(self.current_file)
        self._current_source_snapshot = snapshot
        states = list(self.__dict__.get("_batch_result_states", {}).values())
        states.append(self.__dict__.get("_single_editor_state"))
        for state in states:
            if (state and state.get("input") == self.current_file
                    and state.get("image") is self.image_data):
                state["source_snapshot"] = snapshot

    def _default_batch_initial_dir(self):
        if self.current_file and self.current_file != "Step 1 output":
            folder = os.path.dirname(self.current_file)
            if os.path.isdir(folder):
                return folder
        if os.path.isdir(IMG_DEFAULT_DIR):
            return IMG_DEFAULT_DIR
        return self._app_root()

    def _open_batch_segmentation_scanner(self):
        """Open an embedded folder scanner before running Step 2 batch segmentation."""
        if self._segmenter_running:
            messagebox.showinfo("Please wait", "Segmentation is already running.")
            return
        model_path = self.aidas_model_path
        if not os.path.isfile(model_path):
            messagebox.showerror("Missing model", f"AI_ForAIDAS boundary model not found:\n{model_path}")
            return

        folder = _ask_segmentation_folder(
            self, self.preferences, title="Choose a parent folder for segmentation",
            fallback_dir=self._default_batch_initial_dir(),
        )
        if not folder:
            return

        self._open_step2_batch_segmentation_panel(folder)

    def _prepare_for_new_batch_session(self):
        """Confirm and discard an open Step 2 batch before replacing it."""
        if getattr(self, "_batch_fovea_picker_active", False):
            messagebox.showinfo(
                "Batch session in progress",
                "Finish or Exit the current fovea selection before starting another batch.",
                parent=self,
            )
            return False
        if getattr(self, "_segmenter_running", False):
            messagebox.showinfo(
                "Please wait",
                "Segmentation is already running.",
                parent=self,
            )
            return False

        panel = getattr(self, "batch_segmentation_panel", None)
        notebook = getattr(self, "batch_results_notebook", None)
        has_results = notebook is not None or bool(
            getattr(self, "_batch_result_states", {})
        )
        if panel is None and not has_results:
            return True

        replace = messagebox.askyesno(
            "Start a new batch?",
            "A Step 2 batch session is already open.\n\n"
            "Opening a new batch will close the previous session and discard "
            "its folder selection, all open segmentation results, and any "
            "unsaved edits.\n\n"
            "Close the previous session and continue?",
            icon="warning",
            default="no",
            parent=self,
        )
        if not replace:
            return False

        self._discard_batch_session()
        return True

    def _discard_batch_session(self):
        """Close only after the user has opted to replace the current session."""
        if getattr(self, "batch_segmentation_panel", None) is not None:
            self._close_step2_batch_segmentation_panel(restore_previous=False)
        notebook = getattr(self, "batch_results_notebook", None)
        if notebook is not None or getattr(self, "_batch_result_states", {}):
            self._finish_batch_results_session(
                notebook,
                "Previous Step 2 batch session discarded.",
            )

    def _open_step2_batch_segmentation_panel(self, root_dir, *, initial_rows=None):
        if not self._prepare_for_new_batch_session():
            return False
        self._step1_session_key = None
        self._hide_annotation_tutorial()

        try:
            self.single_image_canvas.pack_forget()
        except tk.TclError:
            pass
        notebook = getattr(self, "batch_results_notebook", None)
        if notebook is not None:
            notebook.pack_forget()
        info_frame = getattr(self, "image_info_frame", None)
        if info_frame is not None:
            try:
                info_frame.pack_forget()
            except tk.TclError:
                pass

        self.batch_segmentation_panel = Step2BatchSegmentationSelectionPanel(
            self,
            self.canvas_area,
            root_dir,
            initial_rows=initial_rows,
        )
        self.batch_segmentation_panel.pack(fill="both", expand=True)
        self._notify_image_path_changed()
        if initial_rows is None:
            self.status_var.set(f"Scanning batch segmentation root: {os.path.abspath(root_dir)}")
        self._update_batch_ai_button_state()
        return True

    def _close_step2_batch_segmentation_panel(self, restore_previous=True):
        panel = getattr(self, "batch_segmentation_panel", None)
        self.batch_segmentation_panel = None
        self._notify_image_path_changed()
        if panel is not None:
            try:
                panel.destroy()
            except tk.TclError:
                pass

        if restore_previous:
            info_frame = getattr(self, "image_info_frame", None)
            if info_frame is not None and info_frame.winfo_manager() != "pack":
                try:
                    info_frame.pack(fill="x", pady=(0, 8), before=self.canvas_area)
                except tk.TclError:
                    pass
            notebook = getattr(self, "batch_results_notebook", None)
            if getattr(self, "_active_batch_result_tab", None) and notebook is not None:
                self._show_batch_results_canvas()
            else:
                self._show_single_image_canvas()
            self.status_var.set("Batch segmentation selection closed.")
        self._update_batch_ai_button_state()

    def _step2_batch_segmentation_row(self, folder):
        """Recognize saved segmentation beside Light or in its side folders."""
        folder = os.path.abspath(folder)
        with os.scandir(folder) as entries:
            lower_files = {}
            side_folders = {}
            for entry in entries:
                if entry.is_file():
                    lower_files[entry.name.lower()] = entry.name
                elif entry.name.lower() in {"nasal", "temporal"} and entry.is_dir():
                    side_folders[entry.name.lower()] = entry.path

        source_name = lower_files.get("light.img")
        if source_name is None or "light.hdr" not in lower_files:
            return None
        try:
            record = require_current_light(os.path.join(folder, source_name))
        except ValueError:
            # Never make a stale row selectable through Override or Step 3.
            return {
                "folder": folder, "unavailable": True, "source_image_path": None,
                "include": False, "locked": True, "status": "Saved crop mismatch · Crop again in Step 1",
                "image_paths": [], "step3_folders": [], "pending": [], "completed": [], "segmented_sides": [],
            }

        segmented_sides = []
        for side in ("nasal", "temporal"):
            side_folder = side_folders.get(side)
            if side_folder is None:
                continue
            with os.scandir(side_folder) as entries:
                side_files = {entry.name.lower() for entry in entries if entry.is_file()}
                if {"light_marked.img", "light_marked.hdr", "light.img", "light.hdr"} <= side_files:
                    segmented_sides.append(side)

        directly_segmented = {"light_marked.img", "light_marked.hdr"} <= lower_files.keys()
        current_side = os.path.basename(folder).lower()
        if directly_segmented and not segmented_sides and current_side in {"nasal", "temporal"}:
            segmented_sides.append(current_side)

        locked = directly_segmented or len(segmented_sides) == 2
        if len(segmented_sides) == 2:
            status = "Already segmented: nasal and temporal"
        elif segmented_sides:
            prefix = "Already segmented" if locked else "Ready; segmented"
            status = f"{prefix}: {segmented_sides[0]} only"
        elif directly_segmented:
            status = "Already segmented"
        else:
            status = "Ready"

        # A standalone Analyze pair may be left over from a deleted SDB.
        # It stays available to a user who deliberately selects it.
        if record is None and not locked:
            status = UNVERIFIED_LIGHT_STATUS
            if segmented_sides:
                status += f" ({segmented_sides[0]} saved)"
        return {
            "folder": folder,
            "crop_key": record.crop_key(folder) if record else None,
            "source_sdb": record.source if record else None,
            "source_image_path": self._preferred_analyze_pair_path(os.path.join(folder, source_name)),
            "step3_folders": ([folder] if directly_segmented else []) + [
                side_folders[side] for side in segmented_sides if side in side_folders
            ],
            "include": record is not None and not locked,
            "locked": locked,
            "status": status,
            "image_paths": [] if locked else [
                self._preferred_analyze_pair_path(os.path.join(folder, source_name))
            ],
            "pending": [] if locked else ["Light"],
            "completed": ["Light"] if locked else [],
            "segmented_sides": segmented_sides,
        }

    def _step2_override_rows(self, rows):
        """Requeue original sources without also reprocessing their saved side copies."""
        side_copies = {
            os.path.normcase(os.path.abspath(folder))
            for row in rows
            for folder in row.get("step3_folders", [])
            if os.path.normcase(os.path.abspath(folder)) != os.path.normcase(os.path.abspath(row["folder"]))
        }
        prepared = []
        for row in rows:
            if os.path.normcase(os.path.abspath(row["folder"])) in side_copies:
                continue
            path = row.get("source_image_path")
            if not path or not os.path.isfile(path):
                continue
            updated = dict(row)
            verified = bool(row.get("crop_key"))
            updated.update(
                include=verified, locked=False,
                status="Ready: override existing segmentation" if verified else UNVERIFIED_LIGHT_STATUS,
                image_paths=[path], pending=["Light"], completed=[],
            )
            updated["values"] = {
                "folder": row.get("values", {}).get("folder", row["folder"]),
                "status": updated["status"], "images": "1",
            }
            prepared.append(updated)
        return prepared

    def _scan_step2_batch_segmentation_folders(self, root_dir, *, cancel_event=None):
        """Return folder rows showing ready and already-segmented Light inputs."""
        root_dir = os.path.abspath(root_dir)
        rows = []
        folders, scanned, access_errors = find_candidate_directories(root_dir, (("light.img",),), cancel_event=cancel_event)
        skipped = scanned - len(folders)
        for folder_path in folders:
            if cancel_event is not None and cancel_event.is_set():
                return [], scanned, skipped, access_errors
            try:
                row = self._step2_batch_segmentation_row(folder_path)
            except OSError as exc:
                access_errors.append((folder_path, str(exc)))
                continue
            if row is None:
                skipped += 1
                continue
            rows.append(row)

        rows.sort(key=lambda row: os.path.relpath(row["folder"], root_dir).lower())
        return rows, scanned, skipped, access_errors

    def _start_step2_batch_segmentation_from_rows(self, rows, root_dir, core_limit=None):
        image_paths = []
        expected_crops = {}
        seen = set()
        for row in rows:
            for path in row.get("image_paths") or []:
                key = self._image_pair_key(path)
                if key in seen:
                    continue
                if row.get("crop_key"):
                    try:
                        require_current_light(path, expected_key=row["crop_key"])
                    except (OSError, ValueError):
                        messagebox.showwarning("Crop changed", MISMATCH_MESSAGE, parent=self)
                        return
                    expected_crops[path] = row["crop_key"]
                seen.add(key)
                image_paths.append(path)

        if not image_paths:
            messagebox.showwarning("Batch Step 2", "No unsegmented Light.img files were selected.")
            return

        self._close_step2_batch_segmentation_panel(restore_previous=True)
        self.status_var.set(f"Found {len(image_paths)} target image(s) for AI batch segmentation.")

        self._show_single_image_canvas()
        manual_fovea_by_path = self._collect_folder_fovea_lines(image_paths, expected_crops=expected_crops)
        if manual_fovea_by_path is None:
            replacement = self._pending_step1_replacement
            if replacement is not None:
                self._pending_step1_replacement = None
                self._open_verified_batch(*replacement)
                return
            notify_workflow_cancelled(self, 2)
            self.status_var.set("AI batch segmentation cancelled before running.")
            return

        self._run_aidas_batch_segmentation(
            image_paths=image_paths,
            manual_fovea_by_path=manual_fovea_by_path,
            image_side_by_path=getattr(self, "_collected_image_side_by_path", None),
            core_limit=self._normalized_shared_core_limit(core_limit),
            expected_crops=expected_crops,
        )

    @staticmethod
    def _available_core_count():
        """Return the logical cores available to the current process."""

        process_count = getattr(os, "process_cpu_count", None)
        if callable(process_count):
            try:
                count = process_count()
                if count:
                    return max(1, int(count))
            except (OSError, TypeError, ValueError):
                pass
        if hasattr(os, "sched_getaffinity"):
            try:
                count = len(os.sched_getaffinity(0))
                if count:
                    return max(1, int(count))
            except (OSError, TypeError, ValueError):
                pass
        return max(1, int(os.cpu_count() or 1))

    @classmethod
    def _normalized_core_limit(cls, value):
        maximum = cls._available_core_count()
        try:
            selected = int(value)
        except (TypeError, ValueError):
            selected = maximum
        return max(1, min(selected, maximum))

    def _step3_core_allocation(self):
        callback = getattr(self, "get_step3_core_usage", None)
        if not callable(callback):
            return 0
        try:
            used = int(callback())
        except (TypeError, ValueError, tk.TclError):
            return 0
        return max(0, min(used, self._available_core_count()))

    def _shared_core_budget(self):
        """Return the Step 2 budget after reserving one core for the app."""

        total = self._available_core_count()
        step3_used = self._step3_core_allocation()
        return total, step3_used, max(0, total - 1 - step3_used)

    def _normalized_shared_core_limit(self, value=None):
        """Always use the automatic CPU fallback budget, with at least one core."""

        _total, _step3_used, free = self._shared_core_budget()
        return max(1, free)

    def _confirm_shared_core_contention(self, total_cores, step3_used):
        """Warn before Step 2 shares a core when Step 3 occupies all of them."""

        if int(step3_used) < int(total_cores):
            return True
        unit = "core" if int(total_cores) == 1 else "cores"
        return bool(
            messagebox.askyesno(
                "All cores are in use",
                f"Step 3 is using all {total_cores} {unit}.\n\n"
                "Step 2 can share one core, but running both steps may slow down AIDaS.\n\n"
                "Run Step 2 anyway?",
                parent=self,
            )
        )

    def active_core_allocation(self):
        """Return cores reserved for an active Step 2 fallback session."""

        if not getattr(self, "_segmenter_running", False):
            return 0
        if getattr(self, "_active_ai_using_gpu", False):
            return 0
        return self._normalized_core_limit(
            getattr(self, "_active_ai_core_limit", 0) or 1
        )

    def _gpu_execution_available(self):
        """Return whether Step 2 has confirmed usable GPU execution."""

        runtime_using_gpu = getattr(self, "_ai_runtime_using_gpu", None)
        if runtime_using_gpu is not None:
            return bool(runtime_using_gpu)
        return getattr(self, "_ai_gpu_compatible", None) is True

    def _has_segmentation_session(self):
        return any((
            getattr(self, "_batch_fovea_picker_active", False),
            getattr(self, "batch_segmentation_panel", None) is not None,
            getattr(self, "batch_results_notebook", None) is not None,
            bool(getattr(self, "_batch_result_states", {})),
            getattr(self, "image_data", None) is not None,
        ))

    def offer_step1_batch(self):
        """On tab entry, only interrupt an existing session for a different ready batch."""
        if self._session_prompt is not None or self.source_step is None:
            return
        batch = self.source_step.ready_crop_batch()
        if not batch or batch == self._last_offered_step1_batch or batch == self._step1_session_key:
            return
        if self._segmenter_running:
            self._deferred_step1_check = True
            return
        if self._has_segmentation_session():
            folders = self.source_step.verified_step2_folders()
            if folders:
                self.start_batch_segmentation_for_folders(folders)

    def _describe_session(self):
        panel = self.batch_segmentation_panel
        if panel is not None:
            return os.path.basename(panel.root_dir) or panel.root_dir
        if self.current_file:
            return os.path.join(os.path.basename(os.path.dirname(self.current_file)),
                                os.path.basename(self.current_file))
        return "Segmentation results"

    def _offer_session_choice(self, rows, batch):
        def close_prompt():
            prompt = self._session_prompt
            self._session_prompt = None
            prompt.destroy()

        def load_new():
            close_prompt()
            # The user may have left the prompt open while files were replaced.
            self.start_batch_segmentation_for_folders([row["folder"] for row in rows], replace_key=batch)

        first = rows[0]
        label = os.path.join(os.path.basename(first["folder"]), first["source_sdb"])
        if len(batch) > 1:
            label += f"  (+{len(batch) - 1} more)"
        self._session_prompt = SegmentationSessionPrompt(
            self.canvas_area, current=self._describe_session(), incoming=label,
            on_continue=close_prompt, on_load=load_new,
        )
        self._last_offered_step1_batch = batch

    def start_batch_segmentation_for_folders(self, folders, *, replace_key=None):
        """Accept exactly the verified Step 1 queue, never a scan of its parent."""
        if getattr(self, "_session_prompt", None) is not None:
            return
        if self._segmenter_running:
            self._deferred_step1_check = True
            self.status_var.set("Segmentation is running. New Step 1 images will be checked when it finishes.")
            return
        if not os.path.isfile(self.aidas_model_path):
            messagebox.showerror(
                "Missing model",
                f"AI_ForAIDAS boundary model not found:\n{self.aidas_model_path}",
            )
            return

        rows = []
        seen = set()
        normalized_folders = []
        for folder in folders or ():
            folder = os.path.abspath(str(folder))
            key = os.path.normcase(folder)
            if key in seen:
                continue
            seen.add(key)
            normalized_folders.append(folder)
            try:
                row = self._step2_batch_segmentation_row(folder)
            except OSError:
                row = None
            if not row or not row.get("crop_key"):
                messagebox.showwarning("Crop unavailable", MISMATCH_MESSAGE, parent=self)
                return
            rows.append(row)

        batch = frozenset(row["crop_key"] for row in rows)
        source = getattr(self, "source_step", None)
        if (not batch or len(batch) != len(rows)
                or (source is not None and batch != source.ready_crop_batch())
                or (replace_key is not None and batch != replace_key)):
            messagebox.showwarning(
                "Step 1 batch changed",
                "Return to Step 1 and check the current crops before continuing.", parent=self,
            )
            return
        if self._has_segmentation_session():
            if batch == self._step1_session_key:
                return
            if replace_key is None:
                self._offer_session_choice(rows, batch)
                return

        try:
            root_dir = os.path.commonpath(normalized_folders)
        except ValueError:
            root_dir = os.path.dirname(rows[0]["folder"])
        if getattr(self, "_batch_fovea_picker_active", False):
            # Let the fovea/side wait unwind and remove its controls before
            # mounting another panel. This is a switch, not a workflow exit.
            self._pending_step1_replacement = (root_dir, rows, batch)
            self._fovea_choice.set("cancel")
            return
        self._open_verified_batch(root_dir, rows, batch)

    def _open_verified_batch(self, root_dir, rows, batch):
        if self._has_segmentation_session():
            self._discard_batch_session()
            if self.image_data is not None:
                self._clear_image_display()
        if self._open_step2_batch_segmentation_panel(root_dir, initial_rows=rows):
            self._step1_session_key = self._last_offered_step1_batch = batch
            self.status_var.set(
                f"Received {len(rows)} cropped folder(s) from Step 1 for batch segmentation."
            )

    def _collect_folder_fovea_lines(self, image_paths, *, expected_crops=None):
        """Collect the two required inputs for every image, in order.

        Each image must have its fovea confirmed before the Temporal/Nasal
        choice is shown.  There is deliberately no skip or preselected side,
        so neither input can be accepted accidentally.
        """
        fovea_by_path = {}
        image_side_by_path = {}
        self._collected_image_side_by_path = image_side_by_path
        total = len(image_paths)

        next_var = tk.StringVar(value="")
        
        # Disable batch controls to prevent duplicate triggers.
        if hasattr(self, "batch_ai_button"):
            self._set_control_enabled(self.batch_ai_button, False)

        # Create a temporary top toolbar to manage interactive fovea selection
        temp_frame = ctk.CTkFrame(
            self.canvas_area,
            fg_color=COLOR_PAIRS["surface_subtle"],
            bg_color=COLOR_PAIRS["surface"],
            corner_radius=SHAPES.corner_radius_sm,
            border_width=1,
            border_color=COLOR_PAIRS["border_strong"],
        )
        temp_frame.pack(
            side="top", fill="x", padx=6, pady=(0, 6), before=self.image_canvas,
        )
        cue = PromptCue(temp_frame)
        fovea_label_cue = PromptCue(temp_frame)
        stage = "fovea"
        
        prompt_label_var = tk.StringVar(value="")
        # Reserve the action cluster before laying out the flexible prompt.
        # Packing the full path first lets its requested width consume the
        # toolbar and can push the required actions outside the viewport.
        actions_frame = ctk.CTkFrame(temp_frame, fg_color="transparent", corner_radius=0)
        actions_frame.pack(side="right", fill="y", padx=8, pady=6)
        # A fixed slot reserves room for the brief sideways cue. Neither the
        # button nor its rectangular background can cover the toolbar border.
        set_slot = ctk.CTkFrame(
            actions_frame, width=132, height=42, fg_color="transparent", corner_radius=0,
        )
        prompt_label = ScrollingText(
            temp_frame,
            textvariable=prompt_label_var,
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=13, weight="bold"),
            padding=4,
            height=36,
            fg_color=COLOR_PAIRS["surface_subtle"],
        )
        
        def on_confirm_fovea():
            if stage != "fovea":
                return
            try:
                x_val = int(float(self.fovea_x_entry_var.get()))
            except (TypeError, ValueError):
                messagebox.showwarning(
                    "Fovea required",
                    "Specify the fovea before continuing.",
                )
                return
            if self.image_data is None or not 0 <= x_val < self.image_data.shape[1]:
                messagebox.showwarning(
                    "Fovea required",
                    "Place the fovea line within the image before continuing.",
                )
                return
            self._ensure_fovea_line(x_val)
            next_var.set("fovea")

        def on_choose_side(side):
            if stage != "side" or side not in {IMAGE_SIDE_TEMPORAL, IMAGE_SIDE_NASAL}:
                return
            next_var.set(side)
            
        def on_cancel():
            next_var.set("cancel")
            
        btn_cancel = AppButton(
            actions_frame,
            text="Exit",
            variant="danger",
            width=72,
            command=on_cancel,
        )
        HoverToolTip(btn_cancel, "Exit batch segmentation.")
        btn_cancel.pack(side="right", padx=(8, 0))
        set_slot.pack(side="right")

        confirm_icon = load_ctk_image(
            self,
            "flat-color-icons--checkmark.png",
            size=20,
            tint=COLOR_PAIRS["on_primary"],
        )
        btn_set = AppButton(
            set_slot,
            text="Set Fovea",
            variant="success",
            width=120,
            command=on_confirm_fovea,
            image=confirm_icon,
            compound="left",
        )
        HoverToolTip(btn_set, "Set the foveal center for this image.")
        btn_set.place(relx=0.5, rely=0.5, anchor="center")

        canvas = self.image_canvas.canvas
        guidance_arrow = GuidanceArrow(canvas)
        overlay_frame = ctk.CTkFrame(
            canvas,
            fg_color=COLOR_PAIRS["surface_elevated"],
            bg_color=canvas.cget("background"),
            corner_radius=SHAPES.corner_radius_md,
            border_width=2,
            border_color=COLOR_PAIRS["border_strong"],
        )
        overlay_label = ctk.CTkLabel(
            overlay_frame,
            text="3. Is the LEFT side of the image Nasal or Temporal?",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=14, weight="bold"),
        )
        overlay_label.pack(side="top", padx=16, pady=(14, 8))

        btn_box = ctk.CTkFrame(overlay_frame, fg_color="transparent", corner_radius=0)
        btn_box.pack(side="top", padx=16, pady=(0, 14))
        
        btn_nasal_overlay = AppButton(
            btn_box,
            text="Nasal",
            variant="success",
            command=lambda: on_choose_side(IMAGE_SIDE_NASAL),
        )
        HoverToolTip(btn_nasal_overlay, "Identify the left side as nasal.")
        btn_nasal_overlay.pack(side="left", padx=(0, 10))

        btn_temporal_overlay = AppButton(
            btn_box,
            text="Temporal",
            variant="success",
            command=lambda: on_choose_side(IMAGE_SIDE_TEMPORAL),
        )
        HoverToolTip(btn_temporal_overlay, "Identify the left side as temporal.")
        btn_temporal_overlay.pack(side="left")

        overlay_position = [0.0, 0.0]
        overlay_offset = 0
        arrow_id = None
        arrow_points = None
        layout_job = None
        fovea_guide_job = None
        fovea_guide_hide_job = None
        fovea_guide_visible = False

        def _render_fovea_guide(origin):
            if (
                origin is None or stage != "fovea" or not fovea_guide_visible
                or not btn_set.winfo_viewable()
            ):
                guidance_arrow.hide()
                return
            button_target = (
                btn_set.winfo_rootx() + btn_set.winfo_width() / 2,
                btn_set.winfo_rooty() + btn_set.winfo_height() + 4 * btn_set._get_widget_scaling(),
            )
            guidance_arrow.show(
                origin, button_target,
                color=getattr(self.image_canvas, "_vertical_line_color", "#ffd500"),
            )

        def _update_fovea_guide(event=None):
            if (
                stage == "fovea"
                and fovea_guide_visible
                and btn_set.winfo_viewable()
            ):
                target_x = btn_set.winfo_rootx() + btn_set.winfo_width() / 2 - canvas.winfo_rootx()
                self.image_canvas.set_fovea_guidance_target(target_x, renderer=_render_fovea_guide)

        # Position changes arrive after Tk places the animated button. Reading
        # its bounds here keeps the arrowhead centered below it during the cue.
        tk.Misc.bind(btn_set, "<Configure>", _update_fovea_guide, add="+")

        def _hide_fovea_guide():
            nonlocal fovea_guide_hide_job, fovea_guide_visible
            fovea_guide_hide_job = None
            fovea_guide_visible = False
            self.image_canvas.set_fovea_guidance_target(None)
            guidance_arrow.hide()

        def _stop_fovea_guidance():
            nonlocal fovea_guide_job, fovea_guide_hide_job
            fovea_label_cue.stop()
            for job in (fovea_guide_job, fovea_guide_hide_job):
                if job is not None:
                    temp_frame.after_cancel(job)
            fovea_guide_job = fovea_guide_hide_job = None
            _hide_fovea_guide()

        def _move_set_button(offset):
            btn_set.place(relx=0.5, rely=0.5, anchor="center", x=offset)

        def _show_fovea_guide():
            nonlocal fovea_guide_job, fovea_guide_hide_job, fovea_guide_visible
            fovea_guide_job = None
            if stage != "fovea" or not self._batch_fovea_picker_active:
                return
            fovea_label_cue.stop()
            fovea_guide_visible = True
            _update_fovea_guide()
            cue.start(_move_set_button)
            fovea_guide_hide_job = temp_frame.after(FOVEA_GUIDE_DURATION_MS, _hide_fovea_guide)

        def _start_fovea_guidance():
            nonlocal fovea_guide_job
            # First show that the yellow label belongs to an adjustable marker.
            # Only the label moves; the selected image coordinate stays fixed.
            fovea_label_cue.start(
                lambda offset: self.image_canvas.set_fovea_label_offset(
                    offset * temp_frame._get_widget_scaling()
                ),
            )
            fovea_guide_job = temp_frame.after(FOVEA_GUIDE_DELAY_MS, _show_fovea_guide)

        def _move_side_prompt(offset):
            nonlocal overlay_offset
            overlay_offset = offset
            if stage != "side" or not overlay_frame.winfo_exists():
                return
            scale = overlay_frame._get_widget_scaling()
            # place() uses logical pixels; the canvas and winfo use physical
            # pixels. Keep this panel in the viewport even when it is scrolled.
            overlay_frame.place(
                x=overlay_position[0] / scale + offset,
                y=overlay_position[1] / scale,
                anchor="nw",
            )
            overlay_frame.lift()
            if arrow_id is not None and arrow_points is not None:
                x1, y1, x2, y2 = arrow_points
                canvas.coords(arrow_id, x1, y1, x2 + offset * scale, y2)

        def _update_overlay_position():
            nonlocal arrow_id, arrow_points
            if (
                not getattr(self, "_batch_fovea_picker_active", False)
                or stage != "side"
                or not overlay_frame.winfo_exists()
            ):
                return

            scale = overlay_frame._get_widget_scaling()
            canvas_w, canvas_h = canvas.winfo_width(), canvas.winfo_height()
            margin = 12 * scale  # Includes the four-pixel animation travel.
            available = max(140, (canvas_w - 2 * margin) / scale)
            overlay_label.configure(wraplength=max(100, int(available - 32)))
            button_width = min(140, max(50, int((available - 42) / 2)))
            btn_nasal_overlay.configure(width=button_width)
            btn_temporal_overlay.configure(width=button_width)
            overlay_frame.update_idletasks()
            popup_w, popup_h = overlay_frame.winfo_reqwidth(), overlay_frame.winfo_reqheight()

            view_x, view_y = canvas.canvasx(0), canvas.canvasy(0)
            lx, ly = view_x, view_y + canvas_h / 2
            top_y, bottom_y = view_y, view_y + canvas_h
            if self.image_data is not None:
                h = self.image_data.shape[0]
                lx, ly = self.image_canvas._i2c(0, h / 2)
                top_y = self.image_canvas._i2c(0, 0)[1]
                bottom_y = self.image_canvas._i2c(0, h)[1]

            popup_x = max(margin, min(lx - view_x + 20 * scale, canvas_w - popup_w - margin))
            if top_y - view_y >= popup_h + 2 * margin:
                popup_y = top_y - view_y - popup_h - margin
                arrow_end_y = popup_y + popup_h
            elif view_y + canvas_h - bottom_y >= popup_h + 2 * margin:
                popup_y = bottom_y - view_y + margin
                arrow_end_y = popup_y
            else:
                popup_y = margin
                arrow_end_y = popup_y + popup_h
            popup_y = max(margin, min(popup_y, canvas_h - popup_h - margin))
            overlay_position[:] = popup_x, popup_y

            canvas.delete("side_indicator")
            radius = 6 * scale
            canvas.create_oval(
                lx - radius, ly - radius, lx + radius, ly + radius,
                fill=COLORS.danger, outline="white", width=2,
                tags=("side_indicator",),
            )
            arrow_points = (lx, ly, view_x + popup_x + 24 * scale, view_y + arrow_end_y)
            arrow_id = canvas.create_line(
                *arrow_points, fill=COLORS.danger, width=2, arrow="last",
                arrowshape=(10, 12, 4), tags=("side_indicator",),
            )
            _move_side_prompt(overlay_offset)

        def _queue_overlay_position(event=None):
            nonlocal layout_job
            if layout_job is not None:
                temp_frame.after_cancel(layout_job)
            layout_job = temp_frame.after_idle(_run_overlay_layout)

        def _run_overlay_layout():
            nonlocal layout_job
            layout_job = None
            _update_overlay_position()
            _update_fovea_guide()

        original_zoom_cb = self.image_canvas._cb_zoom
        def _hooked_zoom_cb(zoom):
            if original_zoom_cb:
                original_zoom_cb(zoom)
            _queue_overlay_position()
        self.image_canvas._cb_zoom = _hooked_zoom_cb

        bind_id = canvas.bind("<Configure>", _queue_overlay_position, add="+")

        def show_fovea_stage(index, path):
            nonlocal stage
            _stop_fovea_guidance()
            cue.stop()
            stage = "fovea"
            overlay_frame.place_forget()
            canvas.delete("side_indicator")
            set_slot.pack(side="right")
            msg = f"1. Adjust the yellow Fovea line. 2. Click Set Fovea ({index}/{total}): {path}"
            prompt_label_var.set(msg)
            self.status_var.set(msg)

        def show_side_stage(index, path):
            nonlocal stage
            _stop_fovea_guidance()
            cue.stop()
            stage = "side"
            set_slot.pack_forget()
            _update_overlay_position()
            cue.start(_move_side_prompt)

            msg = (
                f"3. Select Nasal or Temporal "
                f"({index}/{total}): {path}"
            )
            prompt_label_var.set(msg)
            self.status_var.set(msg)

        # Pack the flexible label after every action has claimed its space.
        prompt_label.pack(side="left", fill="x", expand=True, padx=(8, 0), pady=8)

        self._batch_fovea_picker_active = True
        self._fovea_choice = next_var
        self._hide_annotation_tutorial()

        try:
            for index, path in enumerate(image_paths, start=1):
                show_fovea_stage(index, path)
                self.update_idletasks()
                
                try:
                    image_data = self._load_image_from_path(path, expected_key=(expected_crops or {}).get(path))
                except (OSError, ValueError, RuntimeError) as exc:
                    messagebox.showerror(
                        "Image could not be prepared",
                        f"Could not open this image for segmentation:\n{path}\n\n{exc}",
                    )
                    self._clear_image_display("Segmentation cancelled. No image is loaded.")
                    image_side_by_path.clear()
                    return None

                # The fovea picker is an intermediate batch view. Step 3 only
                # needs to hear about folders after Step 2 saves its outputs.
                self._show_image(image_data, path, notify_output_folder=False)
                _start_fovea_guidance()

                next_var.set("")
                self.wait_variable(next_var)
                action = next_var.get()
                if action == "cancel":
                    image_side_by_path.clear()
                    self._clear_image_display("Segmentation cancelled. No image is loaded.")
                    return None

                # The callback validates and normalizes the fovea before it can
                # release this wait. Lock it while the side is being chosen.
                x_val = int(self.fovea_x)
                self._set_drawing_locked(True)
                show_side_stage(index, path)
                self.update_idletasks()

                next_var.set("")
                self.wait_variable(next_var)
                side = next_var.get()
                if side == "cancel":
                    image_side_by_path.clear()
                    self._clear_image_display("Segmentation cancelled. No image is loaded.")
                    return None
                if side not in {IMAGE_SIDE_TEMPORAL, IMAGE_SIDE_NASAL}:
                    messagebox.showerror(
                        "Image side required",
                        "Choose Temporal or Nasal before continuing.",
                    )
                    image_side_by_path.clear()
                    return None

                fovea_by_path[path] = x_val
                image_side_by_path[path] = side
                
        finally:
            _stop_fovea_guidance()
            cue.stop()
            if layout_job is not None:
                temp_frame.after_cancel(layout_job)
            self._batch_fovea_picker_active = False
            self._fovea_choice = None
            guidance_arrow.destroy()
            temp_frame.destroy()
            if overlay_frame.winfo_exists():
                overlay_frame.destroy()
            if hasattr(self, "image_canvas") and getattr(self.image_canvas, "canvas", None):
                self.image_canvas.canvas.delete("side_indicator")
                self.image_canvas._cb_zoom = original_zoom_cb
                try:
                    self.image_canvas.canvas.unbind("<Configure>", bind_id)
                except Exception:
                    pass
            self._update_boundary_action_buttons()
            self._update_batch_ai_button_state()
            self._queue_annotation_tutorial()


        return fovea_by_path

    def load_external_image(self, image, source_path=None, *, defer_render=False):
        """Load an externally supplied image into Step 2.

        Used by Step 1 auto-sync after crop so the latest .img-like result is
        available in this panel. When ``defer_render`` is true, conversion is
        performed immediately but the current editor and its widgets are left
        untouched until :meth:`render_pending_external_image` is called.
        """
        if image is None:
            return
        display_path = source_path or "Step 1 output"
        img, source_was_8bit = self._coerce_image_for_annotation(image)
        prepared = (img, display_path, source_was_8bit, self._source_file_snapshot(source_path))
        if defer_render:
            # A newer Step 1 crop supersedes an older crop that has not yet
            # been displayed. Do not disturb the currently rendered editor.
            self._pending_external_image = prepared
            return

        self._render_external_image(prepared)

    def render_pending_external_image(self):
        """Render the latest deferred Step 1 image, if one is waiting.

        Returns:
            bool: ``True`` when an image was rendered, otherwise ``False``.
        """
        prepared = getattr(self, "_pending_external_image", None)
        if prepared is None:
            return False
        return bool(self._render_external_image(prepared))

    def _render_external_image(self, prepared):
        """Apply prepared external-image state and rebuild the editor once."""

        if getattr(self, "batch_segmentation_panel", None) is not None:
            # Notebook selection and Step 1 handoff events are both delivered
            # through Tk's event queue.  If the batch chooser has already won
            # that race, retain the crop instead of painting it below the
            # chooser or replacing a hidden result editor's state.
            self._pending_external_image = prepared
            return False
        img, display_path, source_was_8bit = prepared[:3]
        source_snapshot = prepared[3] if len(prepared) > 3 else None
        if source_snapshot is not None and self._source_file_snapshot(display_path) != source_snapshot:
            self._pending_external_image = None
            self.status_var.set("The pending Step 1 image was removed or changed. Crop or reopen it again.")
            return False
        self._pending_external_image = None
        self._input_analyze_template = None
        self._source_was_8bit = source_was_8bit
        self._show_image(img, display_path)
        return True

    def _load_image_from_path(self, path, *, expected_key=None):
        """Read an image file from disk and return a 2-D numpy array.

        Supports Analyze (.hdr/.img), TIFF stacks, and standard images
        (PNG/JPEG). For multi-frame inputs a single slice is returned
        (the first frame). 16-bit sources are preserved for annotation.
        """
        image, template, source_was_8bit = self._read_image_for_annotation(path, expected_key=expected_key)
        self._input_analyze_template = template
        self._source_was_8bit = source_was_8bit
        return image

    @classmethod
    def _read_image_for_annotation(cls, path, *, expected_key=None):
        """Read an image file without mutating Step 2 UI state."""
        ext = os.path.splitext(path)[1].lower()
        template = None
        if ext in {".hdr", ".img"}:
            # Recheck when opening the fovea picker and again when the worker
            # reads the image. The files may have changed since folder discovery.
            require_current_light(path, expected_key=expected_key)
            data = read_analyze(path)
            template = cls._analyze_template_from_data(data)
        elif ext in {".tif", ".tiff"}:
            data = read_tiff(path)
        else:
            data = np.array(Image.open(path).convert("L"))

        if data.ndim == 3:
            data = data[0]
        if data.ndim != 2:
            raise ValueError("Step 2 expects a 2-D grayscale image or a 2-D slice from a stack.")
        image, source_was_8bit = cls._coerce_image_for_annotation(data)
        return image, template, source_was_8bit

    @staticmethod
    def _analyze_template_from_data(data):
        template_data = np.array(data, copy=False)
        if template_data.ndim == 2:
            slices = 1
            height, width = template_data.shape
        elif template_data.ndim == 3:
            slices, height, width = template_data.shape
        else:
            raise ValueError("Analyze image must be 2-D or 3-D.")
        return {
            "slices": int(slices),
            "height": int(height),
            "width": int(width),
            "dtype": np.dtype(template_data.dtype),
        }

    def _show_single_image_canvas(self):
        # The batch folder chooser and the editor share ``canvas_area``.  A
        # deferred Step 1 image can finish rendering after the chooser opens;
        # do not let that callback pack the cropped-image canvas beside (and
        # sometimes over) the chooser's table and action buttons.  Preserve
        # the hidden editor identity as well so closing the chooser can restore
        # an existing result session unchanged.
        if getattr(self, "batch_segmentation_panel", None) is not None:
            try:
                self.single_image_canvas.pack_forget()
            except tk.TclError:
                pass
            return False
        notebook = getattr(self, "batch_results_notebook", None)
        if notebook is not None:
            notebook.pack_forget()
        self.image_canvas = self.single_image_canvas
        self._active_batch_result_tab = None
        if self.single_image_canvas.winfo_manager() != "pack":
            self.single_image_canvas.pack(fill="both", expand=True)
        self._queue_annotation_tutorial()
        self._position_segmentation_progress()
        return True

    def _show_batch_results_canvas(self):
        self.single_image_canvas.pack_forget()
        notebook = getattr(self, "batch_results_notebook", None)
        if notebook is not None and notebook.winfo_manager() != "pack":
            notebook.pack(fill="both", expand=True)
        self._queue_annotation_tutorial()

    def _show_image(self, image, path, *, notify_output_folder=True):
        """Load a new image and reset the annotation UI.

        Displays the image on the canvas and clears all tracing state:
          - Clears all saved and active boundary traces
          - Resets boundary completion status
          - Resets foveal center line
          - Updates info display and UI controls
          - Re-enables all controls for fresh annotation

        Args:
            image: numpy array to display and annotate. Source bit depth is preserved;
                the canvas normalizes a preview for display only.
            path: Path or description string for the image source.
            notify_output_folder: Propagate direct image-folder changes to Step 3.
                Batch picker previews disable this until Step 2 outputs are saved.
        """
        if not self._show_single_image_canvas():
            return False
        # Any explicitly rendered image supersedes a crop that was queued
        # while this page was hidden.
        self._pending_external_image = None
        self._annotation_tutorial_ready = False
        self.current_file = path
        self._current_source_snapshot = self._source_file_snapshot(path)
        self._notify_image_path_changed()
        self.image_data = image
        self._last_status_mouse_sample = None
        self.active_boundary = None
        self.boundary_traces = {}
        self.boundary_order = []
        self.fovea_x = None

        self.image_canvas.set_image(image)
        self.image_canvas.enable_roi(False)

        filename = os.path.basename(path) if path and path != "Step 1 output" else "Step 1 output"
        self.image_info_var.set(
            f"{filename} | Size: {image.shape[1]} × {image.shape[0]} px | Type: {image.dtype}"
        )
        self.active_trace_var.set("No active boundary")
        self._reset_boundary_completion()
        self._set_drawing_locked(False)
        self._refresh_trace_list()
        self._sync_boundary_canvas_state()
        self._set_segmentation_frame_enabled(True)
        self._update_ai_button_states()
        self.status_var.set(
            "Image loaded. Drag the foveal center line to adjust its position."
            if not self.is_manual_segmentation_enabled() else
            "Image loaded. Drag the foveal center line or select an incomplete boundary to trace."
        )
        if notify_output_folder:
            self._notify_output_folder_changed()
        self._queue_annotation_tutorial()
        return True

    def _clear_image_display(self, status_message=None, *, keep_batch_page=False):
        """Clear the editor canvas and reset image-specific annotation state."""
        self._hide_annotation_tutorial()
        if not keep_batch_page:
            self._pending_external_image = None
            self._show_single_image_canvas()
        self.current_file = None
        self._current_source_snapshot = None
        self._notify_image_path_changed()
        self.image_data = None
        self._annotation_tutorial_ready = False
        self._last_status_mouse_sample = None
        self.active_boundary = None
        self.boundary_traces = {}
        self.boundary_order = []
        self.fovea_x = None
        self._input_analyze_template = None
        self._source_was_8bit = False

        self.image_canvas.set_image(None)
        self.image_canvas.enable_roi(False)
        self.image_canvas.enable_line(False)
        self.image_canvas.enable_vertical_line(False)

        self.image_info_var.set("No image loaded")
        self.active_trace_var.set("No active boundary")
        self.fovea_line_var.set("Fovea line: not set")
        self._updating_fovea_entry = True
        try:
            self.fovea_x_entry_var.set("")
        finally:
            self._updating_fovea_entry = False

        self._reset_boundary_completion()
        self._refresh_trace_list()
        self._set_fovea_controls_enabled(False)
        self._set_segmentation_frame_enabled(False)
        self._update_boundary_action_buttons()
        self._sync_boundary_canvas_state()
        self._update_ai_button_states()
        if status_message:
            self.status_var.set(status_message)
        self._queue_annotation_tutorial()
        self._position_segmentation_progress()

    def _notify_output_folder_changed(self):
        if not self.current_file or self.current_file == "Step 1 output":
            return
        folder = os.path.dirname(self.current_file)
        if folder:
            if self.on_output_folder_changed is not None:
                self.on_output_folder_changed(folder)

    @staticmethod
    def _copy_trace_dict(traces):
        copied = {}
        for name, trace in (traces or {}).items():
            copied[name] = {
                "points": list(trace.get("points", [])),
                "pixels": list(trace.get("pixels", [])),
                "color": trace.get("color", ""),
            }
            if trace.get("handle_indices") is not None:
                copied[name]["handle_indices"] = list(trace["handle_indices"])
            if trace.get("user_modified"):
                copied[name]["user_modified"] = True
        return copied

    @staticmethod
    def _vertical_line_trace(x, height):
        x = int(x)
        max_y = max(0, int(height) - 1)
        points = [(x, 0), (x, max_y)]
        return {
            "points": points,
            "pixels": [(x, y) for y in range(max_y + 1)],
            "color": BOUNDARY_COLORS.get(FOVEA_BOUNDARY_NAME, "#ffd500"),
        }

    def _ensure_fovea_line(self, x=None):
        if self.image_data is None:
            self.image_canvas.clear_vertical_line()
            self._set_fovea_controls_enabled(False)
            return None
        width = int(self.image_data.shape[1])
        height = int(self.image_data.shape[0])
        if x is None:
            x = self.fovea_x if self.fovea_x is not None else width // 2
        fovea_x = int(np.clip(int(x), 0, max(0, width - 1)))

        self.fovea_x = fovea_x
        self.boundary_traces[FOVEA_BOUNDARY_NAME] = self._vertical_line_trace(fovea_x, height)
        if FOVEA_BOUNDARY_NAME not in self.boundary_order:
            self.boundary_order.append(FOVEA_BOUNDARY_NAME)

        self._updating_fovea_entry = True
        try:
            self.fovea_x_entry_var.set(str(fovea_x))
        finally:
            self._updating_fovea_entry = False
        self.fovea_line_var.set(f"Fovea line: x={fovea_x}")
        if self.image_canvas.get_vertical_line_x() != fovea_x:
            self.image_canvas.set_vertical_line_x(fovea_x)
        self._set_fovea_controls_enabled(True)
        return fovea_x

    def _set_fovea_from_prediction(self, x):
        if self._ensure_fovea_line(x) is None:
            return
        self._rebuild_saved_overlays()
        self._refresh_trace_list()
        self._select_trace_by_name(FOVEA_BOUNDARY_NAME)
        self._sync_boundary_canvas_state()

    def _has_saved_fovea_trace(self):
        return FOVEA_BOUNDARY_NAME in self.boundary_traces

    def _capture_current_editor_state(self):
        return {
            "input": self.current_file,
            "source_snapshot": self.__dict__.get("_current_source_snapshot"),
            "image": self.image_data,
            "annotation_tutorial_ready": getattr(self, "_annotation_tutorial_ready", False),
            **self._annotation_snapshot(),
            "template": self._input_analyze_template,
            "source_was_8bit": getattr(self, "_source_was_8bit", False),
            "save_orientation": self._selected_save_orientation(),
        }

    def _annotation_snapshot(self):
        """Copy annotations independently of the editable per-image state."""
        return {
            "traces": self._copy_trace_dict(self.boundary_traces),
            "order": list(self.boundary_order),
            "fovea_x": self.fovea_x,
        }

    def _set_completion_from_traces(self):
        for name in BOUNDARY_NAMES:
            variable = self.boundary_completion_vars.get(name)
            complete = name in self.boundary_traces
            if variable is not None and variable.get() != complete:
                variable.set(complete)

    def _load_editor_state(self, state, canvas, status_message=None, *, fit_view=True,
                           retain_overlays=False, settle_fit=True):
        if not state or canvas is None:
            return

        self.image_canvas = canvas
        self.current_file = state.get("input")
        self._current_source_snapshot = state.get("source_snapshot")
        self._notify_image_path_changed()
        self.image_data = state.get("image")
        self._last_status_mouse_sample = None
        self.boundary_traces = state.setdefault("traces", {})
        self._annotation_tutorial_ready = bool(state.get(
            "annotation_tutorial_ready", any(name in self.boundary_traces for name in BOUNDARY_NAMES),
        ))
        state["annotation_tutorial_ready"] = self._annotation_tutorial_ready
        self.boundary_order = state.setdefault("order", [])
        self.fovea_x = state.get("fovea_x")
        if self.fovea_x is None and FOVEA_BOUNDARY_NAME in self.boundary_traces:
            points = self.boundary_traces.get(FOVEA_BOUNDARY_NAME, {}).get("points", [])
            if points:
                self.fovea_x = int(points[0][0])
                state["fovea_x"] = self.fovea_x
        self._input_analyze_template = state.get("template")
        self._source_was_8bit = bool(state.get("source_was_8bit", False))
        orientation = self._selected_save_orientation(state.get("save_orientation"))
        state["save_orientation"] = orientation
        self._current_save_orientation = orientation
        self.active_boundary = None

        self.image_canvas.enable_roi(False)
        self.image_canvas.clear_active_line()
        if not retain_overlays or canvas.has_pending_line_edit():
            self._rebuild_saved_overlays()
        self._set_completion_from_traces()

        self._ensure_fovea_line(self.fovea_x)
        state["fovea_x"] = self.fovea_x

        filename = (
            os.path.basename(self.current_file)
            if self.current_file and self.current_file != "Step 1 output"
            else "Step 1 output"
        )
        if self.image_data is not None:
            self.image_info_var.set(
                f"{filename} | Size: {self.image_data.shape[1]} x {self.image_data.shape[0]} px | "
                f"Type: {self.image_data.dtype}"
            )

        self.active_trace_var.set("No active boundary")
        self._refresh_trace_list()
        selected_trace = None
        if self.fovea_x is not None and FOVEA_BOUNDARY_NAME in self.boundary_traces:
            selected_trace = FOVEA_BOUNDARY_NAME
        elif self.boundary_order:
            selected_trace = self.boundary_order[0]
        if selected_trace is not None:
            self._select_trace_by_name(selected_trace)
        self._refresh_boundary_lists(auto_select=False)
        self._set_drawing_locked(False)
        self._set_segmentation_frame_enabled(True)
        if fit_view:
            self.image_canvas.fit_to_window(settle_layout=settle_fit)
        if status_message:
            self.status_var.set(status_message)
        self._queue_annotation_tutorial()
        self._position_segmentation_progress()

    # ═══════════════════════════════════════════════════════════════════════
    #  Boundary tracing actions
    # ═══════════════════════════════════════════════════════════════════════
    def _get_listbox_selection(self, listbox, name_list):
        """Get the currently selected name from a listbox.

        Safe helper that handles None listbox, empty selection, and bounds checking.

        Args:
            listbox: tk.Listbox widget (or None).
            name_list: List of strings to index into.

        Returns:
            Selected string name, or None if no valid selection.
        """
        if listbox is None:
            return None
        selection = listbox.curselection()
        if selection:
            index = int(selection[0])
            if 0 <= index < len(name_list):
                return name_list[index]
        return None

    def _selected_boundary_name(self):
        """Get currently selected boundary, with fallback to active or next incomplete."""
        incomplete_names = self._incomplete_boundary_names()
        selected = self._get_listbox_selection(getattr(self, "boundary_incomplete_listbox", None), incomplete_names)
        if selected:
            return selected
        if self.active_boundary in BOUNDARY_NAMES:
            return self.active_boundary
        return self._next_incomplete_boundary() or BOUNDARY_NAMES[0]

    def _completed_boundary_names(self):
        """Return list of completed boundary names.

        A boundary is complete when its BooleanVar in boundary_completion_vars is True.
        """
        return [name for name in BOUNDARY_NAMES if self.boundary_completion_vars.get(name) and self.boundary_completion_vars[name].get()]

    def _incomplete_boundary_names(self):
        """Return list of incomplete (not yet finished) boundary names.

        Inverse of completed boundaries; used to populate the incomplete listbox.
        """
        completed = set(self._completed_boundary_names())
        return [name for name in BOUNDARY_NAMES if name not in completed]

    def _start_boundary_for_name(self, name, auto_advance=False):
        """Begin drawing a new boundary trace.

        Switches to the given boundary name and prepares for point-by-point drawing.
        If a trace already exists for this boundary, prompts user to overwrite.
        Keeps the foveal center marker visible and clears any active unfinished trace.

        Args:
            name: Boundary name from BOUNDARY_NAMES.
            auto_advance: If True, skip overwrite prompts (used after completing a boundary).

        Updates:
          - active_boundary to the given name
          - canvas to line-drawing mode
          - status bar with instructions
        """
        if not self.is_manual_segmentation_enabled():
            return
        if self.image_data is None:
            messagebox.showwarning("No image", "Load an image before tracing boundaries.")
            return

        if name not in BOUNDARY_NAMES:
            return

        if self.image_canvas.get_active_line() and not auto_advance:
            if not messagebox.askyesno(
                "Discard current trace?",
                "Replace the current unfinished trace and start a new boundary?",
            ):
                return

        if name in self.boundary_traces and not auto_advance:
            if not messagebox.askyesno(
                "Overwrite boundary?",
                f"Boundary '{name}' already exists. Overwrite it with a new trace?",
            ):
                return
            self.boundary_traces.pop(name, None)
            if name in self.boundary_order:
                self.boundary_order.remove(name)
            self._rebuild_saved_overlays()

        self.active_boundary = name
        self.image_canvas.clear_active_line()
        self.boundary_workflow_status_var.set(f"Tracing {name}. Click a boundary name to switch targets.")
        if name in self._completed_boundary_names():
            self.status_var.set(f"Selected '{name}'. Drag a vertex to edit, or use < to redraw.")
        else:
            self.status_var.set(
                f"Tracing {name}. Click to add points; double-click the final point to finish."
            )
        self._update_active_trace_summary()
        self._update_boundary_action_buttons()
        self._sync_boundary_canvas_state()

    def _set_active_boundary_target(self, name):
        if not self.is_manual_segmentation_enabled():
            return
        if name not in BOUNDARY_NAMES or self.image_data is None:
            return

        self.active_boundary = name
        self.image_canvas.clear_active_line()

        if name in self._completed_boundary_names():
            self._refresh_boundary_lists(select_completed_name=name)
        else:
            self._refresh_boundary_lists(select_incomplete_name=name)

        self.boundary_workflow_status_var.set(f"Active boundary: {name}")
        if name in self._completed_boundary_names():
            self.status_var.set(f"Selected '{name}'. Drag a vertex to edit, or use < to redraw.")
        else:
            self.status_var.set(
                f"Tracing {name}. Click to add points; double-click the final point to finish."
            )
        self._update_active_trace_summary()
        self._update_boundary_action_buttons()
        self._sync_boundary_canvas_state()

    def _selected_active_boundary_name(self):
        """Get the active boundary or selected from lists (incomplete preferred)."""
        if self.active_boundary in BOUNDARY_NAMES:
            return self.active_boundary
        incomplete = self._incomplete_boundary_names()
        selected = self._get_listbox_selection(getattr(self, "boundary_incomplete_listbox", None), incomplete)
        if selected:
            return selected
        completed = self._completed_boundary_names()
        return self._get_listbox_selection(getattr(self, "boundary_completed_listbox", None), completed)

    def _has_clearable_boundary_markers(self):
        has_saved_boundary = any(name != FOVEA_BOUNDARY_NAME for name in self.boundary_traces)
        has_active_boundary = bool(self.image_canvas.get_active_line())
        return has_saved_boundary or has_active_boundary

    def _update_boundary_action_buttons(self):
        active_name = self.active_boundary if self.active_boundary in BOUNDARY_NAMES else None
        is_completed = active_name in self._completed_boundary_names()
        has_clearable_markers = self._has_clearable_boundary_markers()
        editable = self.is_manual_segmentation_enabled() and not (
            getattr(self, "_segmenter_running", False)
            or getattr(self, "_batch_fovea_picker_active", False)
        )

        self._set_control_enabled(
            getattr(self, "revert_line_btn", None), editable and is_completed,
        )
        self._set_control_enabled(
            getattr(self, "revert_all_lines_btn", None), editable and has_clearable_markers
        )
        self._set_control_enabled(
            getattr(self, "ai_line_btn", None),
            editable and getattr(self, "image_data", None) is not None
            and self._selected_incomplete_boundary() is not None,
        )
        self._set_control_enabled(
            getattr(self, "ai_all_lines_btn", None),
            editable and getattr(self, "image_data", None) is not None
            and not self._all_required_boundaries_complete(),
        )
        self._set_control_enabled(
            getattr(self, "saved_button", None),
            self._all_required_boundaries_complete()
            and not getattr(self, "_segmenter_running", False),
        )
        self._set_control_enabled(
            getattr(self, "save_all_button", None),
            bool(getattr(self, "_batch_result_states", {}))
            and not getattr(self, "_segmenter_running", False),
        )

        self._update_continue_to_step3_button_state()

    def _update_continue_to_step3_button_state(self):
        """Require complete boundaries in every image before allowing handoff."""
        button = getattr(self, "continue_to_step3_button", None)
        if button is None:
            return
        self._set_control_enabled(
            button, self._all_batch_boundaries_complete()
            and not getattr(self, "_segmenter_running", False)
        )

    def _all_batch_boundaries_complete(self):
        states = getattr(self, "_batch_result_states", {})
        if not states:
            return False
        active = getattr(self, "_active_batch_result_tab", None)
        return all(
            self._batch_state_complete({"traces": self.boundary_traces})
            if key == active else self._batch_state_complete(state)
            for key, state in states.items()
        )

    def _boundary_color(self, name):
        if name in BOUNDARY_COLORS:
            return BOUNDARY_COLORS[name]
        palette = ["#ffb703", "#00b4d8", "#ef476f", "#8ac926", "#fb8500", "#8338ec", "#2ec4b6", "#f15bb5"]
        index = sum(ord(ch) for ch in name) % len(palette)
        return palette[index]

    def _sync_boundary_canvas_state(self):
        """Draw incomplete lines and expose handles on the selected completed line.

        Drawing, vertex editing, and foveal dragging are disabled during AI runs
        or the image-side confirmation. The foveal marker remains visible.
        """
        active_name = self.active_boundary if self.active_boundary in BOUNDARY_NAMES else None
        # Only allow drawing on incomplete boundaries
        is_incomplete = active_name in self._incomplete_boundary_names()
        manual_enabled = self.is_manual_segmentation_enabled()
        drawing_enabled = (
            manual_enabled and self.image_data is not None
            and active_name is not None
            and is_incomplete
            and not self._drawing_locked
            and not self._segmenter_running
        )
        if self.image_data is not None and self.image_canvas.get_vertical_line_x() is None:
            self._ensure_fovea_line()
        self.image_canvas.enable_line(drawing_enabled)
        self.image_canvas.set_editable_line(
            active_name if manual_enabled and active_name in self.boundary_traces
            and not self._segmenter_running and not self._drawing_locked else None
        )
        self.image_canvas.enable_vertical_line(
            self.image_data is not None and not self._segmenter_running and not self._drawing_locked
        )

    def _start_boundary(self):
        """Begin drawing the currently selected boundary from the incomplete list.

        Convenience method that resolves the selected incomplete boundary name and
        delegates to _start_boundary_for_name(). Used by the "Start" button.
        """
        if not self.is_manual_segmentation_enabled():
            return
        if self.image_data is None:
            return

        name = self._selected_boundary_name()
        self._start_boundary_for_name(name)

    def _undo_point(self):
        """Remove the last vertex from the active boundary trace.

        Delegates to ImageCanvas.undo_active_line_vertex(). User can call this
        multiple times to step back through all points in the current trace.
        """
        if not self.is_manual_segmentation_enabled():
            return
        self.image_canvas.undo_active_line_vertex()

    def _clear_active_trace(self):
        """Discard the current unfinished boundary trace and start fresh.

        Clears the active line on the canvas and updates status. Does not affect
        any completed boundaries.
        """
        if not self.is_manual_segmentation_enabled():
            return
        self.image_canvas.clear_active_line()
        self._update_active_trace_summary()
        self._update_boundary_action_buttons()
        self.status_var.set("Current unfinished trace cleared.")

    def _finish_boundary(self):
        """Complete tracing the current active boundary and save it.

        Steps:
          1. Validate an incomplete boundary is selected
          2. Extract points from canvas active line
          3. Check minimum 2-point requirement
          4. Convert points to pixel coordinates using Bresenham's algorithm
          5. Save boundary to boundary_traces dict and mark as complete
          6. Refresh UI lists and stop drawing

        Auto-saves MARKED images if all 6 boundaries are complete (unless disabled).
        Clears active line and prepares UI for next boundary.
        """
        if not self.is_manual_segmentation_enabled():
            return
        if self._segmenter_running:
            return
        if self.image_data is None:
            messagebox.showwarning("No image", "Load an image first.")
            return

        name = self._selected_active_boundary_name()
        if name is None or name not in self._incomplete_boundary_names():
            messagebox.showinfo("Select a boundary", "Choose an incomplete boundary first.")
            return
        points = self.image_canvas.get_active_line()
        if len(points) < 2:
            messagebox.showwarning("Incomplete trace", "Trace at least two points before finishing the boundary.")
            return

        pixels = _polyline_pixels(points)
        color = self._boundary_color(name)
        self.boundary_traces[name] = {
            "points": list(points),
            "pixels": pixels,
            "color": color,
            "user_modified": True,
        }
        if name not in self.boundary_order:
            self.boundary_order.append(name)

        self.image_canvas.commit_active_line(color=color, label=name)
        self.active_boundary = name
        next_name = self._mark_boundary_complete(name)
        self._refresh_trace_list()
        self._select_trace_by_name(name)
        self.active_trace_var.set(f"Completed: {name}")
        self._update_boundary_action_buttons()
        self._sync_boundary_canvas_state()
        if next_name is not None:
            self.status_var.set(f"Completed '{name}'. Select another boundary to draw a new line.")
        else:
            self.boundary_workflow_status_var.set("All preset boundaries are complete.")
            if getattr(self, "_active_batch_result_tab", None):
                self.status_var.set(
                    f"Saved '{name}'. All preset boundaries are complete. Use Save current MARKED Image when ready."
                )
                return
            try:
                self._save_marked_images(require_complete=True)
            except (OSError, RuntimeError) as exc:
                messagebox.showerror("Save error", f"Could not save Light_MARKED Analyze image:\n{exc}")
                self.status_var.set(
                    f"Saved boundary '{name}', but the MARKED Analyze files were not saved."
                )

    def _delete_selected_boundary(self):
        """Delete the selected completed line or its unfinished drawing."""
        if not self.is_manual_segmentation_enabled():
            return
        if self._segmenter_running:
            return
        name = self._selected_active_boundary_name()
        if name not in BOUNDARY_NAMES:
            return
        self._cache_reverted_boundary(name)
        self.boundary_traces.pop(name, None)
        if name in self.boundary_order:
            self.boundary_order.remove(name)
        if name in self.boundary_completion_vars:
            self.boundary_completion_vars[name].set(False)
        self.active_boundary = name
        self.image_canvas.clear_active_line()
        self._refresh_boundary_lists(select_incomplete_name=name)
        self._rebuild_saved_overlays()
        self._refresh_trace_list()
        self._sync_boundary_canvas_state()
        self._update_active_trace_summary()
        self._update_boundary_action_buttons()
        self.status_var.set(f"Reverted '{name}' to Incomplete. Click to redraw; double-click to finish.")

    def _clear_all_traces(self):
        """Remove all saved boundaries and the active trace at once.

        Asks for confirmation before clearing to prevent accidental data loss.
        Resets boundary completion status and clears canvas overlays.
        """
        if not self.is_manual_segmentation_enabled():
            return
        if self._segmenter_running:
            return
        has_boundary_traces = any(name != FOVEA_BOUNDARY_NAME for name in self.boundary_traces)
        if not has_boundary_traces and not self.image_canvas.get_active_line():
            return
        if not messagebox.askyesno(
            "Revert all lines?",
            "Return all boundary lines to Incomplete for redrawing? The foveal marker will be kept.",
        ):
            return
        fovea_x = self.fovea_x
        for name in BOUNDARY_NAMES:
            self._cache_reverted_boundary(name)
        self.boundary_traces.clear()
        self.boundary_order.clear()
        self._reset_boundary_completion()
        self._ensure_fovea_line(fovea_x)
        self.active_boundary = None
        self.image_canvas.clear_line_overlays()
        self.image_canvas.clear_active_line()
        self._refresh_boundary_lists()
        self._refresh_trace_list()
        self.active_trace_var.set("No active boundary")
        self._sync_boundary_canvas_state()
        self._update_boundary_action_buttons()
        self.status_var.set("All boundary lines reverted to Incomplete. Foveal marker kept.")

    def _rebuild_saved_overlays(self):
        """Redraw all saved boundary overlays on the canvas from boundary_traces.

        Called after any modification to boundary_traces or boundary_order.
        Maintains order and colors when re-rendering the canvas display.
        The fovea line is drawn only by the interactive vertical marker.
        """
        self._set_canvas_boundary_overlays(self.image_canvas, self.boundary_traces, self.boundary_order)

    def _set_canvas_boundary_overlays(self, canvas, traces, order):
        overlays = []
        for name in dict.fromkeys(order):
            if name == FOVEA_BOUNDARY_NAME:
                continue
            trace = traces.get(name)
            if trace:
                overlays.append({
                    "points": trace["points"],
                    "color": trace.get("color") or self._boundary_color(name),
                    "label": name,
                    "handle_indices": trace.get("handle_indices"),
                })
        canvas.set_line_overlays(overlays)

    def _reset_boundary_completion(self):
        """Reset all boundaries to incomplete status and update UI.

        Used when clearing all traces or loading a new image.
        Resets all BooleanVar completion flags and refreshes listboxes.
        """
        for var in self.boundary_completion_vars.values():
            var.set(False)
        self._refresh_boundary_lists(auto_select=False)
        self._update_boundary_progress_bar()

    def _mark_boundary_complete(self, name):
        """Mark a boundary as complete while keeping the finished line selected.

        Updates boundary_completion_vars and refreshes UI lists.
        Returns the next incomplete boundary name for auto-advancing, or None if complete.

        Args:
            name: Boundary name to mark as complete.

        Returns:
            Next incomplete boundary name, or None if all boundaries are complete.
        """
        if name in self.boundary_completion_vars:
            self.boundary_completion_vars[name].set(True)

        next_name = self._next_incomplete_boundary(name)
        self._refresh_boundary_lists(select_completed_name=name)
        self._update_boundary_progress_bar()
        return next_name

    def _update_boundary_progress_bar(self):
        """Reset idle progress without overwriting an active AI batch."""
        if getattr(self, "_segmenter_running", False):
            return
        completed_count = len(self._completed_boundary_names())
        if hasattr(self, "segmenter_progress"):
            self.segmenter_progress.set(completed_count / len(BOUNDARY_NAMES))

    def _next_incomplete_boundary(self, current_name=None):
        """Get the next incomplete boundary in priority order.

        Starts from the boundary after current_name (or from the first boundary).
        Cycles through BOUNDARY_NAMES to find the next one with BooleanVar.get() = False.

        Args:
            current_name: Current boundary name to start search after (optional).

        Returns:
            Next incomplete boundary name, or None if all boundaries are complete.
        """
        if current_name in BOUNDARY_NAMES:
            start_index = BOUNDARY_NAMES.index(current_name) + 1
        else:
            start_index = 0

        for name in BOUNDARY_NAMES[start_index:]:
            var = self.boundary_completion_vars.get(name)
            if var is not None and not var.get():
                return name
        for name in BOUNDARY_NAMES[:start_index]:
            var = self.boundary_completion_vars.get(name)
            if var is not None and not var.get():
                return name
        return None

    def _populate_boundary_listbox(self, listbox, names, selected_name):
        """Populate a boundary listbox with names, marking the selected one."""
        labels = tuple(f"{'▶' if name == selected_name else ' '} {name}" for name in names)
        if listbox.get(0, "end") == labels:
            return
        listbox.delete(0, "end")
        if labels:
            listbox.insert("end", *labels)

    def _refresh_boundary_lists(self, select_incomplete_name=None, select_completed_name=None, auto_select=True):
        """Update the incomplete/completed boundary listboxes and sync selection.

        Rebuilds both listboxes from current boundary completion state and optionally
        selects a specific boundary. Auto-selects the first incomplete boundary if
        auto_select=True and no explicit selection provided.

        This method is called after boundary state changes (marking complete, reverting,
        clearing) to keep the UI synchronized with the internal boundary_completion_vars dict.

        Args:
            select_incomplete_name: Boundary name to select in incomplete list (if it exists).
            select_completed_name: Boundary name to select in completed list (if it exists).
            auto_select: If True, auto-select first incomplete if no explicit selection.
        """
        if getattr(self, "boundary_incomplete_listbox", None) is None:
            return

        incomplete_names = self._incomplete_boundary_names()
        completed_names = self._completed_boundary_names()
        selected_name = select_incomplete_name if select_incomplete_name is not None else select_completed_name

        self._syncing_boundary_selection = True
        self.boundary_incomplete_listbox.selection_clear(0, "end")
        self.boundary_completed_listbox.selection_clear(0, "end")
        
        self._populate_boundary_listbox(self.boundary_incomplete_listbox, incomplete_names, selected_name)
        self._populate_boundary_listbox(self.boundary_completed_listbox, completed_names, selected_name)

        current = selected_name
        if current is None:
            current = self.active_boundary if self.active_boundary in incomplete_names else None
        if current is None and auto_select:
            current = self._next_incomplete_boundary()

        if current in incomplete_names:
            index = incomplete_names.index(current)
            self.boundary_incomplete_listbox.selection_clear(0, "end")
            self.boundary_incomplete_listbox.selection_set(index)
            self.boundary_incomplete_listbox.see(index)

        if select_completed_name in completed_names:
            index = completed_names.index(select_completed_name)
            self.boundary_completed_listbox.selection_clear(0, "end")
            self.boundary_completed_listbox.selection_set(index)
            self.boundary_completed_listbox.see(index)
        self._syncing_boundary_selection = False

        fovea_status = " | Fovea center: done" if self._has_saved_fovea_trace() else ""
        self.boundary_workflow_status_var.set(
            f"Completed: {len(completed_names)}/{len(BOUNDARY_NAMES)}"
            f"{fovea_status}"
        )
        self._update_boundary_action_buttons()
        self._sync_boundary_canvas_state()

    def _on_boundary_selected(self, _event, list_type):
        """Handle selection from incomplete or completed boundary listbox."""
        if not self.is_manual_segmentation_enabled():
            return
        if self._syncing_boundary_selection:
            return
        if list_type == "incomplete":
            names = self._incomplete_boundary_names()
            listbox = getattr(self, "boundary_incomplete_listbox", None)
            other_listbox = getattr(self, "boundary_completed_listbox", None)
        else:
            names = self._completed_boundary_names()
            listbox = getattr(self, "boundary_completed_listbox", None)
            other_listbox = getattr(self, "boundary_incomplete_listbox", None)
        
        name = self._get_listbox_selection(listbox, names)
        if name:
            if other_listbox:
                other_listbox.selection_clear(0, "end")
            self._set_active_boundary_target(name)

    def _on_boundary_incomplete_selected(self, _event):
        self._on_boundary_selected(_event, "incomplete")

    def _on_boundary_completed_selected(self, _event):
        self._on_boundary_selected(_event, "completed")

    def _center_vertical_line(self):
        if self.image_data is None:
            messagebox.showinfo("No image", "Load an image first.")
            return
        width = int(self.image_data.shape[1])
        center_x = width // 2
        self._set_fovea_from_prediction(center_x)

    def _set_drawing_locked(self, locked):
        self._drawing_locked = bool(locked)
        self._stop_fovea_repeat()

        self._set_fovea_controls_enabled(self.image_data is not None and not self._drawing_locked)
        if self._drawing_locked:
            self.image_canvas.enable_line(False)
        self._sync_boundary_canvas_state()

    def _set_fovea_controls_enabled(self, enabled):
        """Enable/disable fovea-specific controls based on mode and lock state."""
        controls_enabled = enabled and not self._drawing_locked and not self._segmenter_running
        for widget in (
            getattr(self, "fovea_stepper", None),
            getattr(self, "fovea_reset_btn", None),
        ):
            self._set_control_enabled(widget, controls_enabled)

    def _set_segmentation_frame_enabled(self, enabled):
        """Enable/disable segmentation controls, keeping the batch AI button available."""
        enabled = bool(enabled)
        controls_changed = (
            getattr(self, "_segmentation_frame_controls_enabled", None) != enabled
        )
        # Recursively disable/enable all children in the segmentation frame
        def set_state(widget):
            if widget is getattr(self, "_boundary_legend", None):
                return
            if widget in (
                getattr(self, "revert_line_btn", None),
                getattr(self, "revert_all_lines_btn", None),
                getattr(self, "ai_line_btn", None),
                getattr(self, "ai_all_lines_btn", None),
                getattr(self, "batch_ai_button", None),
                getattr(self, "save_btn", None),
                getattr(self, "saved_button", None),
                getattr(self, "continue_to_step3_button", None),
            ):
                return
            self._set_control_enabled(widget, enabled)
            for child in widget.winfo_children():
                set_state(child)
        
        if controls_changed and hasattr(self, "segmentation_frame"):
            set_state(self.segmentation_frame)
            self._segmentation_frame_controls_enabled = enabled
        self._update_batch_ai_button_state()
        self._update_boundary_action_buttons()


    def _on_fovea_x_entry_changed(self, *_):
        """Apply Center X edits immediately when they are valid integers in range."""
        if self._updating_fovea_entry or self.image_data is None:
            return
        raw_value = self.fovea_x_entry_var.get().strip()
        if not raw_value:
            return
        try:
            x = int(raw_value)
        except ValueError:
            return
        max_x = int(self.image_data.shape[1]) - 1
        x = max(0, min(x, max_x))
        if str(x) != raw_value:
            self._updating_fovea_entry = True
            self.fovea_x_entry_var.set(str(x))
            self._updating_fovea_entry = False
        self._ensure_fovea_line(x)
        self._refresh_trace_list()

    def _nudge_fovea_x(self, delta):
        if self.image_data is None:
            messagebox.showinfo("No image", "Load an image first.")
            return
        width = int(self.image_data.shape[1])
        max_x = width - 1
        current = self.fovea_x
        if current is None:
            try:
                current = int(self.fovea_x_entry_var.get().strip())
            except ValueError:
                current = width // 2
        next_x = max(0, min(int(current) + int(delta), max_x))
        self._updating_fovea_entry = True
        self.fovea_x_entry_var.set(str(next_x))
        self._updating_fovea_entry = False
        self._ensure_fovea_line(next_x)
        self._refresh_trace_list()

    def _bind_fovea_nudge_button(self, button, delta):
        button.bind("<ButtonPress-1>", lambda _event, d=delta: self._start_fovea_repeat(d))
        button.bind("<ButtonRelease-1>", lambda _event: self._stop_fovea_repeat())
        button.bind("<Leave>", lambda _event: self._stop_fovea_repeat())

    def _start_fovea_repeat(self, delta):
        if self.image_data is None:
            messagebox.showinfo("No image", "Load an image first.")
            return
        self._stop_fovea_repeat()
        self._fovea_repeat_dir = 1 if delta > 0 else -1
        self._fovea_repeat_ticks = 0

        # Apply one immediate step on initial click.
        self._nudge_fovea_x(self._fovea_repeat_dir)

        # Brief initial delay, then repeat with acceleration.
        self._fovea_repeat_job = self.after(180, self._run_fovea_repeat)

    def _run_fovea_repeat(self):
        if self._fovea_repeat_dir == 0 or self.image_data is None:
            self._stop_fovea_repeat()
            return

        self._fovea_repeat_ticks += 1

        step = 1
        interval = 90
        if self._fovea_repeat_ticks >= 5:
            step = 3
            interval = 55
        if self._fovea_repeat_ticks >= 14:
            step = 6
            interval = 35

        self._nudge_fovea_x(self._fovea_repeat_dir * step)
        self._fovea_repeat_job = self.after(interval, self._run_fovea_repeat)

    def _stop_fovea_repeat(self):
        job = self.__dict__.get("_fovea_repeat_job")
        self._fovea_repeat_job = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        self._fovea_repeat_dir = 0
        self._fovea_repeat_ticks = 0

    def _on_vertical_line_changed(self, x):
        self.fovea_x = x
        fovea_line_var = getattr(self, "fovea_line_var", None)
        fovea_x_entry_var = getattr(self, "fovea_x_entry_var", None)

        if x is None:
            if fovea_line_var is not None:
                fovea_line_var.set("Fovea line: not set")
            self._updating_fovea_entry = True
            if fovea_x_entry_var is not None:
                fovea_x_entry_var.set("")
            self._updating_fovea_entry = False
            self._refresh_live_image_status()
            return
        if self.image_data is not None and FOVEA_BOUNDARY_NAME in self.boundary_traces:
            self.boundary_traces[FOVEA_BOUNDARY_NAME] = self._vertical_line_trace(
                int(x),
                int(self.image_data.shape[0]),
            )
        if fovea_line_var is not None:
            fovea_line_var.set(f"Fovea line: x={x}")
        self._updating_fovea_entry = True
        if fovea_x_entry_var is not None:
            fovea_x_entry_var.set(str(x))
        self._updating_fovea_entry = False
        self._refresh_live_image_status()
        # Moving the fovea changes no boundary completion or action state.
        # Avoid rescanning every result tab on each drag event.

    # ═══════════════════════════════════════════════════════════════════════
    #  Live updates and selection handling
    # ═══════════════════════════════════════════════════════════════════════
    def _on_saved_line_edited(self, name, points):
        if not self.is_manual_segmentation_enabled():
            return
        if self._segmenter_running or name not in self.boundary_traces or name not in BOUNDARY_NAMES:
            return
        handles = self.image_canvas.get_line_handle_indices(name)
        if (list(points) == self.boundary_traces[name].get("points")
                and handles == self.boundary_traces[name].get("handle_indices")):
            return
        color = self.boundary_traces[name].get("color") or self._boundary_color(name)
        self.boundary_traces[name] = {
            "points": list(points),
            "pixels": _polyline_pixels(points),
            "color": color,
            "user_modified": True,
        }
        if handles is not None:
            self.boundary_traces[name]["handle_indices"] = handles
        self._sync_active_batch_result_state()
        self._rebuild_saved_overlays()
        self._update_boundary_action_buttons()
        self.active_trace_var.set(f"Selected: {name} | {len(points)} vertices")
        self.status_var.set(f"Updated '{name}'. Drag vertices to adjust; Shift-click adds and Alt-click removes.")

    def _on_active_line_changed(self, points):
        if not self.is_manual_segmentation_enabled():
            return
        if self.image_data is None:
            return
        if not points:
            self._update_active_trace_summary()
            self._update_boundary_action_buttons()
            return

        pixel_count = _polyline_pixel_count(points)
        name = self.active_boundary or self._selected_boundary_name()
        self._boundary_restore_cache().pop(name, None)
        self.active_trace_var.set(
            f"Active: {name} | {len(points)} vertices | {pixel_count} pixel(s) on line"
        )
        self._update_boundary_action_buttons()

    def _refresh_live_image_status(self, *, zoom=None):
        """Refresh image, zoom, and fovea fields after any canvas action."""
        if self.image_data is None:
            return
        ih, iw = self.image_data.shape[:2]
        if zoom is None:
            zoom = self.image_canvas.get_zoom()
        fovea_value = self.fovea_x if self.fovea_x is not None else "not set"
        sample = getattr(self, "_last_status_mouse_sample", None)
        sample_text = ""
        if sample is not None:
            ix, iy, val = sample
            sample_text = f"({ix}, {iy})  val={val}  |  "
        self.status_var.set(
            f"{sample_text}Image: {iw}×{ih} {self.image_data.dtype}  |  "
            f"Zoom: {float(zoom) * 100:.0f}%  |  Fovea x: {fovea_value}"
        )

    def _on_canvas_zoom_changed(self, zoom):
        """Refresh Step 2 status as soon as canvas zoom changes."""
        self._refresh_live_image_status(zoom=zoom)

    def _on_mouse_moved(self, ix, iy, val):
        self._last_status_mouse_sample = (ix, iy, val)
        self._refresh_live_image_status()

    def _refresh_trace_list(self):
        trace_listbox = getattr(self, "trace_listbox", None)
        if trace_listbox is None:
            return
        trace_listbox.delete(0, "end")
        for name in self.boundary_order:
            trace = self.boundary_traces.get(name)
            if not trace:
                continue
            if name == FOVEA_BOUNDARY_NAME:
                points = trace.get("points", [])
                x_value = int(points[0][0]) if points else self.fovea_x
                trace_listbox.insert("end", f"{name} - done, x={x_value}")
                continue
            trace_listbox.insert(
                "end",
                f"{name} — {len(trace['points'])} vertices, {len(trace['pixels'])} pixels",
            )

    def _select_trace_by_name(self, name):
        trace_listbox = getattr(self, "trace_listbox", None)
        if trace_listbox is None:
            return
        if name not in self.boundary_order:
            return
        index = self.boundary_order.index(name)
        trace_listbox.selection_clear(0, "end")
        trace_listbox.selection_set(index)
        trace_listbox.see(index)

    def _on_saved_boundary_selected(self, _event):
        trace_listbox = getattr(self, "trace_listbox", None)
        if trace_listbox is None:
            return
        selection = trace_listbox.curselection()
        if not selection:
            return
        name = self.boundary_order[selection[0]]

    def _update_active_trace_summary(self):
        if self.active_boundary is None:
            self.active_trace_var.set("No active boundary")
            return
        points = self.image_canvas.get_active_line()
        if not points:
            self.active_trace_var.set(f"Active: {self.active_boundary} | no vertices placed yet")
            return
        pixel_count = _polyline_pixel_count(points)
        self.active_trace_var.set(
            f"Active: {self.active_boundary} | {len(points)} vertices | {pixel_count} pixel(s) on line"
        )


    def _all_required_boundaries_complete(self):
        """Check if all 6 preset boundaries have been traced and completed.

        Returns:
            Boolean: True if all BOUNDARY_NAMES are present in boundary_traces.
        """
        return all(name in self.boundary_traces for name in BOUNDARY_NAMES)

    def _marked_output_basepath(self, basename):
        if self.current_file and self.current_file != "Step 1 output":
            out_dir = os.path.dirname(self.current_file)
        else:
            out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        return os.path.join(out_dir, basename)

    def _source_output_basepath(self, basename):
        return self._marked_output_basepath(basename)

    def _source_output_basepaths(self):
        return [self._source_output_basepath(LIGHT_SOURCE_BASENAME)]

    @staticmethod
    def _normalized_save_orientation(orientation):
        if orientation in {
            SAVE_ORIENTATION_TEMPORAL_TO_NASAL,
            SAVE_ORIENTATION_NASAL_TO_TEMPORAL,
        }:
            return orientation
        return DEFAULT_SAVE_ORIENTATION

    def _selected_save_orientation(self, orientation=None):
        """Return the internal save direction derived from the image side."""
        if orientation is None:
            orientation = getattr(
                self,
                "_current_save_orientation",
                DEFAULT_SAVE_ORIENTATION,
            )
        return self._normalized_save_orientation(orientation)

    @staticmethod
    def _save_orientation_for_image_side(side):
        """Encode the left-side answer using the retained per-image identifiers."""
        if side == IMAGE_SIDE_TEMPORAL:
            return SAVE_ORIENTATION_NASAL_TO_TEMPORAL
        if side == IMAGE_SIDE_NASAL:
            return SAVE_ORIENTATION_TEMPORAL_TO_NASAL
        raise ValueError(f"Unknown image side: {side!r}")

    def _image_side_for_save_orientation(self, orientation=None):
        """Decode the anatomical side on the LEFT edge of the displayed image."""
        if self._selected_save_orientation(orientation) == SAVE_ORIENTATION_NASAL_TO_TEMPORAL:
            return IMAGE_SIDE_TEMPORAL
        return IMAGE_SIDE_NASAL

    def _save_orientation_label(self, orientation=None):
        return self._image_side_for_save_orientation(orientation).title()

    def _orient_volume_for_single_save(self, volume, orientation=None):
        """Align single exports with the nasal member of a paired export."""
        if self._image_side_for_save_orientation(orientation) == IMAGE_SIDE_NASAL:
            return np.ascontiguousarray(np.flip(volume, axis=-1))
        return volume

    def _orient_volumes_for_pair_save(self, volume, source_volume, orientation=None):
        """Return ``(nasal, temporal)`` volumes for the selected orientation.

        The chosen side describes the image's left edge. Downstream analysis
        uses increasing x to the right of the fovea, so the unchanged image
        goes to the opposite-side folder. Mirror source and MARKED volumes
        together to keep boundary pixels and the foveal marker aligned.
        """
        mirrored_volume = np.ascontiguousarray(np.flip(volume, axis=-1))
        mirrored_source = np.ascontiguousarray(np.flip(source_volume, axis=-1))
        if self._image_side_for_save_orientation(orientation) == IMAGE_SIDE_NASAL:
            return mirrored_volume, volume, mirrored_source, source_volume
        return volume, mirrored_volume, source_volume, mirrored_source

    def _reference_marked_volume_spec(self):
        """Get the target dimensions and dtype for MARKED output volumes.

        Returns standard output format (test1 format):
          - Slices: 2
          - Height: current image height
          - Width: 2133
          - Dtype: uint8

        This ensures all MARKED images are saved in a consistent, normalized format
        while preserving the input image height.

        Returns:
            Tuple (slices, height, width, dtype): Standard dimensions for output Analyze volumes.
        """
        if self.image_data is None:
            target_height = STANDARD_OUTPUT_HEIGHT
        else:
            target_height = int(self.image_data.shape[0])
        return (STANDARD_OUTPUT_SLICES, target_height, STANDARD_OUTPUT_WIDTH, np.dtype(np.uint8))

    def _build_marked_image(self):
        """Create the base marked image with background set to MARKED_BACKGROUND_MAX.

        Starts with a copy of the current image (scaled to 8-bit if needed) and clamps
        all values to MARKED_BACKGROUND_MAX (230) so that boundary mark values (243, 254, etc.)
        stand out clearly against the background.

        Returns:
            8-bit uint8 numpy array with background clamped to 230.
        """
        marked = self._image_uint8(self.image_data).copy()
        marked = np.minimum(marked, np.uint8(MARKED_BACKGROUND_MAX))
        return marked

    @staticmethod
    def _render_trace_mask(trace, width, height, boundary_name=None):
        """Rasterize a boundary trace into a binary mask for marking.

        Converts polyline vertices to pixel coordinates, applies anti-aliasing via
        Bresenham's algorithm, and thickens the line by the specified boundary width.
        The mask marks pixels at 1.0 (white) where the boundary should be marked.

        Args:
            trace: Boundary dict with 'points' or 'pixels' key (list of (x, y) tuples).
            width: Target mask width (pixels).
            height: Target mask height (pixels).
            boundary_name: Boundary name to look up line width (optional).

        Returns:
            Boolean numpy array (height, width), or None if no pixels to mark.
        """
        points = trace.get("points") or trace.get("pixels") or []
        if not points:
            return None

        # Determine line width based on boundary type
        line_width = MARKED_BOUNDARY_WIDTHS.get(boundary_name, 1)

        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        line_points = [(int(x), int(y)) for x, y in points]

        if len(line_points) == 1:
            x, y = line_points[0]
            radius = max(1, line_width // 2)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=1)
        else:
            draw.line(line_points, fill=1, width=line_width)

        return np.asarray(mask, dtype=np.uint8) > 0

    @staticmethod
    def _apply_mark_values_to_image(target_image, traces, mark_values):
        height, width = target_image.shape[:2]
        for name, mark_value in mark_values.items():
            trace = traces.get(name)
            if not trace:
                continue
            trace_mask = Step2Frame._render_trace_mask(trace, width, height, boundary_name=name)
            if trace_mask is None:
                continue
            target_image[trace_mask] = np.uint8(mark_value)

    def _apply_mark_values(self, target_image, mark_values):
        self._apply_mark_values_to_image(target_image, self.boundary_traces, mark_values)

    def _build_marked_volume(self):
        """Generate a Light_MARKED 8-bit Analyze volume from traced boundaries.

        The volume contains all six traced boundaries and the fovea marker on
        the capped source-image background.

        All output volumes are automatically resized to standard format (current annotation height × 2133 width, 2 slices).

        Returns:
            A 3-D uint8 numpy array in standard format.
        """
        target_slices, target_h, target_w, _target_dtype = self._reference_marked_volume_spec()
        base_marked = self._build_marked_image()
        
        # Get original dimensions before any resize
        orig_h, orig_w = base_marked.shape[:2]
        
        # Resize image to target standard width if needed. Height is preserved.
        if (orig_h, orig_w) != (target_h, target_w):
            base_marked = np.array(
                Image.fromarray(base_marked).resize((target_w, target_h), RESAMPLE_NEAREST),
                dtype=np.uint8,
            )
            # Calculate scaling factors for boundary coordinates
            scale_x = target_w / orig_w
            scale_y = 1.0
            
            # Scale dense AI traces in one array operation per coordinate list.
            scaled_traces = {}
            for name, trace in self.boundary_traces.items():
                scaled_traces[name] = {
                    "points": self._scale_trace_coordinates(
                        trace.get("points", []), scale_x, scale_y, target_w, target_h,
                    ),
                    "pixels": self._scale_trace_coordinates(
                        trace.get("pixels", []), scale_x, scale_y, target_w, target_h,
                    ),
                    "color": trace.get("color", ""),
                }
        else:
            scaled_traces = self.boundary_traces

        # Standard MARKED format: 8-bit with base intensities capped at 230.
        light_slice = np.array(base_marked, copy=True)
        self._apply_mark_values_to_image(light_slice, scaled_traces, COMMON_MARK_VALUES)
        self._apply_mark_values_to_image(light_slice, scaled_traces, ADDITIONAL_MARK_VALUES)

        # Create volume with standard number of slices (always 2 in standard format)
        nslices = max(1, int(target_slices))
        light_volume = np.stack([light_slice] * nslices, axis=0).astype(np.uint8, copy=False)

        # Ensure output volumes are in standard format
        light_volume = _resize_to_standard_format(light_volume)

        return light_volume

    def _source_image_for_original_save(self):
        """Return the 16-bit source image that corresponds to current annotations."""
        return self.image_data

    def _ensure_step3_is_not_using_output_folders(self, folders):
        """Reject only saves that would overwrite inputs of a live Step 3 run.

        Model inference remains fully available while R is running.  The guard
        is intentionally applied at save time so disjoint Step 2 and Step 3
        batches can continue concurrently without risking a partial Analyze
        file read in Step 3.
        """
        callback = getattr(self, "is_step3_folder_active", None)
        if callback is None:
            return

        active = []
        seen = set()
        for folder in folders or ():
            resolved = os.path.abspath(os.fspath(folder))
            key = os.path.normcase(resolved)
            if key in seen:
                continue
            seen.add(key)
            if callback(resolved):
                active.append(resolved)

        if active:
            preview = "\n".join(active[:4])
            if len(active) > 4:
                preview += f"\n...and {len(active) - 4} more"
            raise RuntimeError(
                "Step 3 is currently reading this output folder. "
                "Step 2 segmentation can continue, but wait for the active R "
                "batch to finish before saving here:\n" + preview
            )

    def _save_light_image(self, reference_shape=None):
        """Export an unmarked LIGHT Analyze volume from the current image.

        This output uses the 16-bit image that corresponds to the current
        annotation coordinates, resized to the saved MARKED volume shape.

        Returns:
            List of saved file basepaths (without .img/.hdr extension).
        """
        source_image = self._source_image_for_original_save()
        if source_image is None:
            return []
        self._ensure_current_source_unchanged()

        image = self._image_int16_for_original_save(source_image)
        if image.ndim != 2:
            raise ValueError("Current Step 2 image must be 2-D.")

        # Create a 16-bit 3D stack with 2 identical slices
        stack = np.stack([image, image], axis=0)

        # Match the annotation/MARKED output shape exactly.
        if reference_shape is not None:
            stack = _resize_volume_to_shape(stack, reference_shape)
        else:
            stack = _resize_to_standard_format(stack)

        stack = self._orient_volume_for_single_save(stack)
        base_paths = self._source_output_basepaths()
        self._ensure_step3_is_not_using_output_folders(
            os.path.dirname(base_path) for base_path in base_paths
        )
        saved_paths = []
        for base_path in base_paths:
            write_analyze(base_path, stack)
            saved_paths.append(base_path)
        self._refresh_saved_source_snapshot()
        return saved_paths

    def _save_marked_images(self, require_complete=False, prompt_on_incomplete=False):
        """Generate and save a Light_MARKED Analyze volume.

        The MARKED volumes are 8-bit Analyze files with boundary pixels marked at
        specific intensity values per ImageJ macro conventions. Boundaries are
        rasterized at their specified line widths and mark values.

        Args:
            require_complete: If True, only save if all 6 preset boundaries complete.
            prompt_on_incomplete: If True and incomplete, ask user for confirmation.

        Returns:
            Boolean: True if save succeeded, False if cancelled or no traces.
        """
        if self.image_data is None:
            return False
        if not self.boundary_traces:
            return False

        complete = self._all_required_boundaries_complete()
        if require_complete and not complete:
            return False
        if prompt_on_incomplete and not complete:
            proceed = messagebox.askyesno(
                "Boundaries incomplete",
                "Not all six preset boundaries are complete. Save MARKED images with current traces anyway?",
            )
            if not proceed:
                return False

        light_base_path = self._marked_output_basepath(LIGHT_MARKED_BASENAME)
        source_base_paths = self._source_output_basepaths()
        self._ensure_step3_is_not_using_output_folders(
            [os.path.dirname(light_base_path)]
            + [os.path.dirname(base_path) for base_path in source_base_paths]
        )

        light_marked = self._build_marked_volume()
        self._ensure_current_source_unchanged()
        saved_paths = []
        write_analyze(light_base_path, self._orient_volume_for_single_save(light_marked))
        saved_paths.append(light_base_path)
        if self.current_file and self._image_pair_key(light_base_path) == self._image_pair_key(self.current_file):
            self._refresh_saved_source_snapshot()

        saved_paths.extend(self._save_light_image(reference_shape=light_marked.shape))

        self.status_var.set(
            "Saved marked images -> "
            + ", ".join(f"{path}.img" for path in saved_paths)
        )
        return True

    def _current_marked_output_basepath(self):
        if self.current_file and self.current_file != "Step 1 output":
            return os.path.splitext(self.current_file)[0] + "_MARKED"
        return self._marked_output_basepath("Current_MARKED")

    def _build_current_marked_volume(self):
        if self.image_data is None:
            raise ValueError("No image is loaded.")

        target_slices, target_h, target_w, _target_dtype = self._reference_marked_volume_spec()
        base_marked = self._build_marked_image()
        orig_h, orig_w = base_marked.shape[:2]
        traces = self._copy_trace_dict(self.boundary_traces)

        if (orig_h, orig_w) != (target_h, target_w):
            base_marked = np.array(
                Image.fromarray(base_marked).resize((target_w, target_h), RESAMPLE_NEAREST),
                dtype=np.uint8,
            )
            traces = self._scale_traces_to_shape(traces, (orig_h, orig_w), (target_h, target_w))

        marked_slice = np.array(base_marked, copy=True)
        self._apply_mark_values_to_image(marked_slice, traces, COMMON_MARK_VALUES)
        self._apply_mark_values_to_image(marked_slice, traces, ADDITIONAL_MARK_VALUES)

        nslices = max(1, int(target_slices))
        volume = np.stack([marked_slice] * nslices, axis=0).astype(np.uint8, copy=False)
        return _resize_to_standard_format(volume)

    def _save_current_marked_image(
        self,
        prompt_on_incomplete=False,
        sync_active=True,
        orientation=None,
    ):
        if self.image_data is None or not self.boundary_traces:
            return None

        if sync_active:
            self._sync_active_batch_result_state()
        complete = self._all_required_boundaries_complete()
        if prompt_on_incomplete and not complete:
            proceed = messagebox.askyesno(
                "Boundaries incomplete",
                "Not all six preset boundaries are complete. Save the current MARKED image with current traces anyway?",
            )
            if not proceed:
                return None

        out_base = self._current_marked_output_basepath()
        self._ensure_step3_is_not_using_output_folders([os.path.dirname(out_base)])
        marked_volume = self._build_current_marked_volume()
        self._ensure_current_source_unchanged()
        write_analyze(
            out_base,
            self._orient_volume_for_single_save(marked_volume, orientation),
        )
        self.status_var.set(f"Saved current MARKED image -> {out_base}.img")
        return out_base

    def _batch_state_complete(self, state):
        traces = state.get("traces") if state else None
        return bool(traces) and all(name in traces for name in BOUNDARY_NAMES)

    def _save_batch_result_state(self, tab_key, save_orientation_pair=False):
        state = self._batch_result_states.get(tab_key)
        if not state:
            return None

        if tab_key == getattr(self, "_active_batch_result_tab", None):
            self._sync_active_batch_result_state()
            if save_orientation_pair:
                return self._save_current_marked_orientation_pair()
            return self._save_current_marked_image(sync_active=False)

        self._prepare_batch_result_state(state)
        saved_context = {
            "current_file": self.current_file,
            "source_snapshot": self.__dict__.get("_current_source_snapshot"),
            "image_data": self.image_data,
            "boundary_traces": self.boundary_traces,
            "boundary_order": self.boundary_order,
            "fovea_x": self.fovea_x,
            "template": self._input_analyze_template,
            "source_was_8bit": getattr(self, "_source_was_8bit", False),
            "completion": {
                name: var.get()
                for name, var in self.boundary_completion_vars.items()
            },
        }
        try:
            self.current_file = state.get("input")
            self._current_source_snapshot = state.get("source_snapshot")
            self.image_data = state.get("image")
            self.boundary_traces = state.get("traces") or {}
            self.boundary_order = state.get("order") or []
            self.fovea_x = state.get("fovea_x")
            self._input_analyze_template = state.get("template")
            self._source_was_8bit = bool(state.get("source_was_8bit", False))
            self._set_completion_from_traces()
            if save_orientation_pair:
                return self._save_current_marked_orientation_pair(
                    orientation=state.get("save_orientation")
                )
            return self._save_current_marked_image(
                sync_active=False,
                orientation=state.get("save_orientation"),
            )
        finally:
            self.current_file = saved_context["current_file"]
            self._current_source_snapshot = saved_context["source_snapshot"]
            self.image_data = saved_context["image_data"]
            self.boundary_traces = saved_context["boundary_traces"]
            self.boundary_order = saved_context["boundary_order"]
            self.fovea_x = saved_context["fovea_x"]
            self._input_analyze_template = saved_context["template"]
            self._source_was_8bit = saved_context["source_was_8bit"]
            for name, value in saved_context["completion"].items():
                if name in self.boundary_completion_vars:
                    self.boundary_completion_vars[name].set(value)

    def _save_current_marked_orientation_pair(self, orientation=None):
        """Save original and MARKED Light volumes using the selected orientation."""
        if self.image_data is None or not self.boundary_traces:
            return None
        if not self.current_file or self.current_file == "Step 1 output":
            raise ValueError("The batch image does not have a source file path.")

        source_base = os.path.splitext(os.path.basename(self.current_file))[0] + "_MARKED"
        parent = os.path.dirname(os.path.abspath(self.current_file))
        nasal_base = os.path.join(parent, "nasal", source_base)
        temporal_base = os.path.join(parent, "temporal", source_base)
        nasal_light_base = os.path.join(parent, "nasal", LIGHT_SOURCE_BASENAME)
        temporal_light_base = os.path.join(parent, "temporal", LIGHT_SOURCE_BASENAME)
        self._ensure_step3_is_not_using_output_folders(
            [os.path.dirname(nasal_base), os.path.dirname(temporal_base)]
        )
        volume = self._build_current_marked_volume()
        source_image = self._image_int16_for_original_save(self.image_data)
        source_volume = np.stack([source_image, source_image], axis=0)
        source_volume = _resize_volume_to_shape(source_volume, volume.shape)
        nasal_volume, temporal_volume, nasal_source, temporal_source = self._orient_volumes_for_pair_save(
            volume,
            source_volume,
            orientation,
        )
        self._ensure_current_source_unchanged()
        os.makedirs(os.path.dirname(nasal_base), exist_ok=True)
        os.makedirs(os.path.dirname(temporal_base), exist_ok=True)
        write_analyze(nasal_base, nasal_volume)
        write_analyze(nasal_light_base, nasal_source)
        write_analyze(temporal_base, temporal_volume)
        write_analyze(temporal_light_base, temporal_source)
        return nasal_base, temporal_base

    def _save_all_batch_result_tabs(self):
        self._sync_active_batch_result_state()
        tab_keys = [
            tab
            for tab in (self.batch_results_notebook.tabs() if self.batch_results_notebook is not None else [])
            if tab in self._batch_result_states
        ]
        if not tab_keys:
            return []

        incomplete = [
            os.path.basename(self._batch_result_states[key].get("input") or "")
            for key in tab_keys
            if not self._batch_state_complete(self._batch_result_states[key])
        ]
        if incomplete:
            preview = "\n".join(incomplete[:6])
            if len(incomplete) > 6:
                preview += f"\n...and {len(incomplete) - 6} more"
            proceed = messagebox.askyesno(
                "Boundaries incomplete",
                "Some open tabs do not have all six preset boundaries complete.\n\n"
                f"{preview}\n\nSave all open tabs anyway?",
            )
            if not proceed:
                return []

        saved = []
        saved_tab_keys = []
        failures = []
        for tab_key in tab_keys:
            state = self._batch_result_states.get(tab_key)
            try:
                output_pair = self._save_batch_result_state(tab_key, save_orientation_pair=True)
                if output_pair:
                    saved.append(output_pair)
                    saved_tab_keys.append(tab_key)
            except (OSError, ValueError, RuntimeError) as exc:
                name = os.path.basename((state or {}).get("input") or tab_key)
                failures.append(f"{name}: {exc}")

        self._close_saved_batch_result_tabs(saved_tab_keys)
        if failures:
            messagebox.showerror("Save error", "Could not save some open tabs:\n" + "\n".join(failures[:8]))
        if saved:
            self.status_var.set(
                f"Saved original and MARKED Light volumes and closed {len(saved)} batch tab(s)."
            )
        return saved

    def _close_saved_batch_result_tabs(self, tab_keys):
        """Close already-saved batch tabs without showing per-tab save prompts."""
        notebook = getattr(self, "batch_results_notebook", None)
        if notebook is None:
            return

        for tab_key in tab_keys:
            canvas = self._batch_result_tab_canvases.pop(tab_key, None)
            self._batch_result_states.pop(tab_key, None)
            if canvas in self._batch_result_canvases:
                self._batch_result_canvases.remove(canvas)
            try:
                tab = notebook.nametowidget(tab_key)
                notebook.forget(tab)
            except tk.TclError:
                pass

        if notebook.tabs():
            selected = notebook.select()
            if selected:
                self._activate_batch_result_tab(notebook.nametowidget(selected))
            self.image_info_var.set(f"AI batch results | {len(notebook.tabs())} image(s)")
            return

        self._finish_batch_results_session(
            notebook,
            "All batch result images were saved and closed.",
        )

    def _save_all_batch_result_tabs_button(self):
        if getattr(self, "batch_results_notebook", None) is None or not self._batch_result_states:
            messagebox.showinfo("No open tabs", "There are no open batch result tabs to save.")
            return

        saved = self._save_all_batch_result_tabs()
        if saved:
            messagebox.showinfo(
                "Saved All",
                f"Saved and closed {len(saved)} image(s).\n\n"
                "Each nasal and temporal folder contains Light and Light_MARKED.\n"
                "Output orientation follows the selected left-side anatomy.",
            )

    @staticmethod
    def _step3_folders_from_saved_pairs(saved_pairs):
        """Return unique folders containing the saved nasal/temporal outputs."""
        folders = []
        seen = set()
        for output_pair in saved_pairs or ():
            for base_path in output_pair or ():
                folder = Path(base_path).resolve().parent
                key = os.path.normcase(str(folder))
                if key in seen:
                    continue
                seen.add(key)
                folders.append(str(folder))
        return folders

    def _save_all_and_continue_to_step3_button(self):
        """Save every segmented batch image and open those folders in Step 3."""
        if not getattr(self, "_batch_result_states", None):
            messagebox.showinfo("No segmented images", "There are no segmented images to send to Step 3.")
            self._update_continue_to_step3_button_state()
            return

        if getattr(self, "_segmenter_running", False) or not self._all_batch_boundaries_complete():
            self._update_continue_to_step3_button_state()
            messagebox.showwarning(
                "Incomplete boundaries",
                "Complete all six layer boundaries in every image before going to Step 3.",
            )
            return

        # Preflight the whole handoff before writing anything.  Otherwise a
        # mixed batch could save/close disjoint tabs, leave an active-folder
        # tab behind, and then omit the already-closed folders on retry.
        output_folders = []
        for state in self._batch_result_states.values():
            input_path = (state or {}).get("input")
            if not input_path:
                continue
            parent = os.path.dirname(os.path.abspath(input_path))
            output_folders.extend(
                (os.path.join(parent, "nasal"), os.path.join(parent, "temporal"))
            )
        try:
            self._ensure_step3_is_not_using_output_folders(output_folders)
        except RuntimeError as exc:
            messagebox.showwarning("Step 3 is using an output folder", str(exc))
            self.status_var.set(
                "Step 2 results are ready, but saving is waiting for the active Step 3 R batch."
            )
            return

        saved = self._save_all_batch_result_tabs()
        if not saved or getattr(self, "_batch_result_states", None):
            return

        folders = self._step3_folders_from_saved_pairs(saved)
        callback = self.on_continue_to_step3
        if callback is None:
            messagebox.showinfo(
                "Saved All",
                f"Saved {len(saved)} image(s) for Step 3 in {len(folders)} folder(s).",
            )
            return
        callback(folders)

    def _save_current_marked_image_button(self):
        if self.image_data is None:
            messagebox.showwarning("No image", "Load or select an image before saving a MARKED output.")
            return
        if not self.boundary_traces:
            messagebox.showinfo("Nothing to save", "Trace or load boundaries before saving a MARKED output.")
            return

        active_tab = getattr(self, "_active_batch_result_tab", None)
        try:
            if active_tab and active_tab in self._batch_result_states:
                if not self._all_required_boundaries_complete():
                    proceed = messagebox.askyesno(
                        "Boundaries incomplete",
                        "Not all six preset boundaries are complete. Save this image anyway?",
                    )
                    if not proceed:
                        return
                output_pair = self._save_batch_result_state(
                    active_tab,
                    save_orientation_pair=True,
                )
                if output_pair:
                    self.status_var.set(
                        "Saved Light and Light_MARKED in the nasal and temporal folders."
                    )
                    messagebox.showinfo(
                        "Saved",
                        "Saved original and MARKED Light volumes in:\n"
                        f"{os.path.dirname(output_pair[0])}\n"
                        f"{os.path.dirname(output_pair[1])}",
                    )
                return
            out_base = self._save_current_marked_image(prompt_on_incomplete=True)
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("Save error", f"Could not save current MARKED image:\n{exc}")
            return

        if out_base:
            messagebox.showinfo("Saved", f"Saved current MARKED image:\n{out_base}.img")

    def _save_marked_images_button(self):
        """Button callback to manually save MARKED Analyze volumes.

        Provides user-facing save functionality with confirmation if boundaries
        are incomplete. Handles errors gracefully and shows save location.
        """
        if getattr(self, "batch_results_notebook", None) is not None and self._batch_result_states:
            saved = self._save_all_batch_result_tabs()
            if saved:
                message_lines = ["Saved open batch tabs:"]
                message_lines.extend(pair[0] + ".img" for pair in saved[:12])
                if len(saved) > 12:
                    message_lines.append(f"...and {len(saved) - 12} more.")
                messagebox.showinfo("Saved", "\n".join(message_lines))
            return

        if self.image_data is None:
            messagebox.showwarning("No image", "Load an image before saving MARKED outputs.")
            return
        if not self.boundary_traces:
            messagebox.showinfo("Nothing to save", "Trace boundaries first, then save MARKED outputs.")
            return

        try:
            saved = self._save_marked_images(prompt_on_incomplete=True)
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("Save error", f"Could not save MARKED Analyze images:\n{exc}")
            return

        if not saved:
            return

        light_path = self._marked_output_basepath(LIGHT_MARKED_BASENAME) + ".img"
        message_lines = ["Saved MARKED image:", light_path]
        message_lines.extend([path + ".img" for path in self._source_output_basepaths()])
        messagebox.showinfo("Saved", "\n".join(message_lines))

    # ═══════════════════════════════════════════════════════════════════════
    #  Neural segmentation
    # ═══════════════════════════════════════════════════════════════════════
    @staticmethod
    def _scale_trace_coordinates(
        points, scale_x, scale_y, target_width, target_height, *, coerce_float=False,
    ):
        """Scale coordinates with the existing rounding and clipping rules.

        Ordinary annotation coordinates fit in float64. Keep a scalar fallback
        for unusual numeric objects and invalid values so their conversion and
        error behavior stays the same as the original per-point implementation.
        """
        coordinates = np.asarray(points)
        if coordinates.size == 0:
            return []
        if (
            coordinates.ndim == 2
            and coordinates.shape[1] == 2
            and coordinates.dtype.kind in "iuf"
            and coordinates.dtype.itemsize <= 8
        ):
            scaled = coordinates.astype(np.float64, copy=False) * (scale_x, scale_y)
            np.rint(scaled, out=scaled)
            if np.isfinite(scaled).all():
                np.clip(
                    scaled, 0,
                    (max(0, target_width - 1), max(0, target_height - 1)),
                    out=scaled,
                )
                return [tuple(point) for point in scaled.astype(np.int64).tolist()]

        scaled_points = []
        for x, y in points:
            if coerce_float:
                x, y = float(x), float(y)
            sx = int(np.round(x * scale_x))
            sy = int(np.round(y * scale_y))
            scaled_points.append((
                max(0, min(sx, target_width - 1)),
                max(0, min(sy, target_height - 1)),
            ))
        return scaled_points

    @staticmethod
    def _scale_traces_to_shape(traces, source_shape, target_shape):
        source_h, source_w = int(source_shape[0]), int(source_shape[1])
        target_h, target_w = int(target_shape[0]), int(target_shape[1])
        if source_h <= 0 or source_w <= 0:
            return {}
        if (source_h, source_w) == (target_h, target_w):
            return {
                name: {
                    "points": list(trace.get("points", [])),
                    "pixels": list(trace.get("pixels", [])),
                    "color": trace.get("color", ""),
                }
                for name, trace in traces.items()
            }

        scale_x = target_w / source_w
        scale_y = target_h / source_h
        scaled = {}
        for name, trace in traces.items():
            scaled_points = Step2Frame._scale_trace_coordinates(
                trace.get("points", []), scale_x, scale_y, target_w, target_h,
                coerce_float=True,
            )
            scaled[name] = {
                "points": scaled_points,
                "pixels": _polyline_pixels(scaled_points),
                "color": trace.get("color", ""),
            }
        return scaled

    def _segmenter_subprocess_env(self):
        """Return an environment suitable for launching Windows CLI tools."""
        env = os.environ.copy()
        if os.name != "nt":
            return env

        system_root = env.get("SystemRoot") or env.get("WINDIR") or r"C:\Windows"

        def set_default_env(name, value):
            if not value:
                return
            for key in env:
                if key.lower() == name.lower():
                    return
            env[name] = value

        set_default_env("SystemRoot", system_root)
        set_default_env("WINDIR", system_root)

        system32 = os.path.join(system_root, "System32")
        cmd_exe = os.path.join(system32, "cmd.exe")
        if os.path.exists(cmd_exe):
            set_default_env("ComSpec", cmd_exe)

        path_key = next((key for key in env if key.lower() == "path"), "PATH")
        existing_path = env.get(path_key, "")
        existing_parts = [part for part in existing_path.split(os.pathsep) if part]
        existing_norms = {
            os.path.normcase(os.path.normpath(part))
            for part in existing_parts
        }
        windows_dirs = [
            system32,
            system_root,
            os.path.join(system32, "Wbem"),
            os.path.join(system32, "WindowsPowerShell", "v1.0"),
        ]
        appdata = env.get("APPDATA")
        if not appdata:
            userprofile = env.get("USERPROFILE")
            if userprofile:
                appdata = os.path.join(userprofile, "AppData", "Roaming")
        user_python_root = os.path.join(appdata, "Python") if appdata else None
        if user_python_root and os.path.isdir(user_python_root):
            for name in sorted(os.listdir(user_python_root), reverse=True):
                scripts_dir = os.path.join(user_python_root, name, "Scripts")
                if os.path.isdir(scripts_dir):
                    windows_dirs.append(scripts_dir)

        prepend_parts = []
        for path in windows_dirs:
            if not os.path.isdir(path):
                continue
            norm_path = os.path.normcase(os.path.normpath(path))
            if norm_path not in existing_norms:
                prepend_parts.append(path)
                existing_norms.add(norm_path)

        if prepend_parts:
            env[path_key] = os.pathsep.join(prepend_parts + existing_parts)

        return env

    def _aidas_worker_command(self):
        """Return the isolated AI_ForAIDAS worker command."""
        if getattr(sys, "frozen", False):
            return [sys.executable, "--aidas-ai-worker"]
        return [sys.executable, "-m", "aidas.ai.worker"]

    def _probe_ai_device_capability(self):
        """Probe ONNX providers in the same isolated runtime used for AI."""

        command = [*self._aidas_worker_command(), "--probe-device"]
        result = subprocess.run(
            command,
            env=self._aidas_worker_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            **self._hidden_subprocess_kwargs(),
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "provider probe failed").strip()
            raise RuntimeError(detail)
        for line in reversed((result.stdout or "").splitlines()):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and "compatible_gpu" in payload:
                return payload
        raise RuntimeError("AI provider probe returned no compatibility record")

    def _start_ai_device_probe(self):
        self._ai_device_probe_after_id = None
        if self.__dict__.get("_closing", False):
            return
        if getattr(self, "_ai_device_probe_started", False):
            return
        self._ai_device_probe_started = True
        self._ai_device_probe_results = queue.SimpleQueue()

        def worker():
            try:
                result = self._probe_ai_device_capability()
            except Exception:
                result = {"compatible_gpu": None, "providers": ()}
            self._ai_device_probe_results.put(result)

        thread = threading.Thread(target=worker, daemon=True)
        self._ai_probe_completion = WorkerCompletionGuard(thread)
        try:
            thread.start()
        except Exception:
            self._ai_device_probe_results.put({"compatible_gpu": None, "providers": ()})
        self._ai_device_probe_after_id = self.after(50, self._poll_ai_device_probe)

    def _poll_ai_device_probe(self):
        """Apply a background probe result only from Tk's owner thread."""

        self._ai_device_probe_after_id = None
        if self.__dict__.get("_closing", False):
            return
        results = getattr(self, "_ai_device_probe_results", None)
        if results is None:
            return
        try:
            result = results.get_nowait()
        except queue.Empty:
            guard = self.__dict__.get("_ai_probe_completion")
            if guard is not None and guard.missing_result():
                result = {"compatible_gpu": None, "providers": ()}
            else:
                try:
                    if self.winfo_exists():
                        self._ai_device_probe_after_id = self.after(50, self._poll_ai_device_probe)
                except tk.TclError:
                    pass
                return
        compatible = result.get("compatible_gpu")
        self._ai_gpu_compatible = None if compatible is None else bool(compatible)
        if self._ai_gpu_compatible is True:
            text = (
                "AI device: Compatible DirectML GPU detected; "
                "GPU will be preferred."
            )
        elif self._ai_gpu_compatible is False:
            text = (
                "AI device: No compatible DirectML GPU detected; "
                "core processing will be used."
            )
        else:
            text = (
                "AI device: GPU compatibility could not be verified; "
                "core fallback remains available."
            )
        try:
            self.ai_device_status_var.set(text)
        except tk.TclError:
            pass

    def _set_runtime_ai_device_status(
        self,
        device=None,
        execution_provider=None,
        fallback_reason=None,
    ):
        """Show the provider that the live AI worker actually selected."""

        provider = str(execution_provider or "")
        device_text = str(device or "")
        using_gpu = "DmlExecutionProvider" in provider or "GPU" in device_text
        self._active_ai_using_gpu = using_gpu
        self._ai_runtime_using_gpu = using_gpu
        if using_gpu:
            text = f"AI device: Using compatible GPU ({device_text or 'DirectML'})."
        elif self._ai_gpu_compatible is True:
            text = (
                "AI device: Using core processing; the compatible GPU "
                "was unavailable for this model."
            )
        else:
            text = "AI device: Using core processing (GPU unavailable or unsupported)."
        if fallback_reason:
            text += " GPU fallback was activated."
        try:
            self.ai_device_status_var.set(text)
        except tk.TclError:
            pass

    def _aidas_worker_env(self):
        """Return an environment for AI_ForAIDAS worker subprocesses."""
        env = self._segmenter_subprocess_env()
        if not getattr(sys, "frozen", False):
            root = self._app_root()
            path_key = next((key for key in env if key.lower() == "pythonpath"), "PYTHONPATH")
            existing = env.get(path_key, "")
            parts = [part for part in existing.split(os.pathsep) if part]
            root_norm = os.path.normcase(os.path.abspath(root))
            if root_norm not in {os.path.normcase(os.path.abspath(part)) for part in parts}:
                env[path_key] = os.pathsep.join([root] + parts)
        return env

    @staticmethod
    def _hidden_subprocess_kwargs():
        """Hide worker console windows on Windows."""
        kwargs = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        if os.name == "nt":
            try:
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = subprocess.SW_HIDE
                kwargs["startupinfo"] = si
            except Exception:
                pass
        return kwargs

    def _app_root(self):
        bundled_root = getattr(sys, "_MEIPASS", None)
        if bundled_root:
            return os.path.abspath(bundled_root)
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    def _image_uint8(self, image):
        """Convert image to 8-bit (0-255) range with auto-scaling.

        If already 8-bit uint8, returns a copy. Otherwise, rescales to [0, 255]
        using min-max normalization:
          - Subtract minimum value
          - Divide by range (max - min)
          - Scale by 255
          - Clip to [0, 255] and convert to uint8

        Args:
            image: numpy array of any numeric dtype.

        Returns:
            8-bit uint8 numpy array.
        """
        return self._image_uint8_for_save(
            image,
            source_was_8bit=getattr(self, "_source_was_8bit", False),
        )

    @staticmethod
    def _image_uint8_for_save(image, source_was_8bit=False):
        if image.dtype == np.uint8:
            return np.array(image, copy=False)
        if source_was_8bit and image.dtype == np.uint16:
            return np.clip(
                np.rint(image.astype(np.float64) * (255.0 / 65535.0)),
                0,
                255,
            ).astype(np.uint8)
        arr = image.astype(np.float64)
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255.0
        return np.clip(arr, 0, 255).astype(np.uint8)

    def _image_int16_for_original_save(self, image):
        """Convert unmarked LIGHT save data to signed 16-bit for Analyze.

        Step 1/Analyze data may already be signed int16. Preserve those values
        exactly; clipping negatives to zero can turn valid OCT signal black.
        8-bit sources promoted by Step 2 are scaled into the positive signed
        range before writing.
        """
        arr = np.asarray(image)
        if arr.dtype.byteorder not in ("=", "|"):
            arr = arr.astype(arr.dtype.newbyteorder("="), copy=False)

        if arr.dtype == np.int16:
            return np.ascontiguousarray(arr)

        if getattr(self, "_source_was_8bit", False) and arr.dtype == np.uint16:
            arr_int = np.rint(arr.astype(np.float64) * (32767.0 / 65535.0)).astype(np.int64)
            return np.ascontiguousarray(np.clip(arr_int, 0, 32767).astype(np.int16))

        if arr.dtype == np.uint16:
            return np.ascontiguousarray(arr.astype(np.int16, copy=False))

        if np.issubdtype(arr.dtype, np.integer):
            arr_int = arr.astype(np.int64)
            if int(np.min(arr_int)) >= 0 and int(np.max(arr_int)) <= 255:
                arr_int = np.rint(arr_int * (32767.0 / 255.0)).astype(np.int64)
            return np.ascontiguousarray(np.clip(arr_int, -32768, 32767).astype(np.int16))

        arr_float = arr.astype(np.float64)
        lo = float(np.nanmin(arr_float))
        hi = float(np.nanmax(arr_float))
        if hi > lo:
            arr_float = (arr_float - lo) / (hi - lo) * 32767.0
        else:
            arr_float = np.zeros_like(arr_float)
        return np.ascontiguousarray(np.clip(arr_float, 0, 32767).astype(np.int16))

    def _image_for_annotation(self, image):
        """Return a 2-D image array for Step 2 annotation and saving.

        SDB data arrives from Step 1 already opened as 16-bit; keep that data
        as-is. If a user opens an 8-bit image directly, promote it to a real
        16-bit working copy so LIGHT saves never become 8-bit originals.
        """
        arr, source_was_8bit = self._coerce_image_for_annotation(image)
        self._source_was_8bit = source_was_8bit
        return arr

    @staticmethod
    def _coerce_image_for_annotation(image):
        arr = np.asarray(image)
        if arr.ndim != 2:
            raise ValueError("Step 2 expects a 2-D grayscale image.")
        if arr.dtype.byteorder not in ("=", "|"):
            arr = arr.astype(arr.dtype.newbyteorder("="), copy=False)
        source_was_8bit = arr.dtype == np.uint8
        if source_was_8bit:
            # 65535 / 255 is exactly 257; integer promotion preserves every
            # possible 8-bit value without allocating float64 intermediates.
            arr = arr.astype(np.uint16) * np.uint16(257)
        return np.ascontiguousarray(arr), source_was_8bit

    def _write_segmenter_log_file(self, content):
        log_dir = app_log_dir()
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = log_dir / f"step2_segmentation_{ts}.log"
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write(content)
        return str(log_path)

    def _append_segmenter_log(self, text):
        """Append a short entry to the in-memory and (if present) UI segmenter log."""
        if not hasattr(self, "_segmenter_log_lines"):
            self._segmenter_log_lines = []
        ts = datetime.datetime.now().isoformat(sep=" ", timespec="seconds")
        entry = f"{ts} - {text}"
        self._segmenter_log_lines.append(entry)
        try:
            with (app_log_dir() / "step2_activity.log").open("a", encoding="utf-8") as fh:
                fh.write(entry + "\n")
        except OSError:
            pass
        # If there's a text widget for logs, append there; otherwise print to stdout.
        try:
            widget = getattr(self, "segmenter_log_text", None)
            if widget is not None:
                try:
                    widget.insert("end", entry + "\n")
                    widget.see("end")
                except Exception:
                    print(entry)
            else:
                print(entry)
        except Exception:
            print(entry)

    @staticmethod
    def _boundary_traces_from_rows(data, image_shape, source_label="predicted boundaries"):
        """Convert model boundary rows into Step 2 trace dictionaries."""
        data = np.asarray(data, dtype=float)
        data = np.atleast_2d(data)
        if data.shape[0] < len(BOUNDARY_PRESETS):
            raise RuntimeError(
                f"{source_label} has {data.shape[0]} rows; expected at least {len(BOUNDARY_PRESETS)} rows."
            )

        height = int(image_shape[0])
        width = int(image_shape[1])
        max_x = min(width, data.shape[1])

        traces = {}
        order = []
        for row_idx, (name, _) in enumerate(BOUNDARY_PRESETS):
            y_row = np.rint(data[row_idx, :max_x]).astype(int)
            y_row = np.clip(y_row, 0, height - 1)
            points = [(x, int(y_row[x])) for x in range(max_x)]
            if len(points) < 2:
                continue
            pixels = _polyline_pixels(points)
            traces[name] = {
                "points": points,
                "pixels": pixels,
                "color": BOUNDARY_COLORS.get(name, "#ffb703"),
            }
            order.append(name)
        return traces, order

    def _batch_ai_button_enabled(self):
        if getattr(self, "batch_segmentation_panel", None) is not None:
            return False
        return not (
            self._segmenter_running
            or getattr(self, "_batch_fovea_picker_active", False)
        )

    def _update_batch_ai_button_state(self):
        if not hasattr(self, "batch_ai_button"):
            return
        self._set_control_enabled(
            self.batch_ai_button, self._batch_ai_button_enabled()
        )

    def _update_ai_button_states(self):
        """Update AI-related button states."""
        self._update_batch_ai_button_state()

    def _set_segmentation_running(
        self,
        running,
        status_message=None,
        *,
        progress_max=None,
        animate_progress=True,
        restore_boundary_progress=True,
    ):
        """Lock/unlock UI controls while AI segmentation is running.

        During segmentation (running=True):
          - Disables all AI buttons
          - Disables boundary listboxes to prevent selection changes
          - Disables fovea controls while keeping the marker visible
          - Starts animated progress bar showing activity
          - Disables line drawing

        After segmentation (running=False):
          - Re-enables controls
          - Stops progress animation
          - Updates AI button states
          - Re-enables line drawing if appropriate

        Args:
            running: Boolean indicating if segmentation is in progress.
            status_message: Optional status text to display to user.
        """
        self._segmenter_running = bool(running)
        if self._segmenter_running:
            self._hide_annotation_tutorial()
        else:
            self._queue_annotation_tutorial()
        if not self._segmenter_running:
            self._active_ai_core_limit = 0
            self._active_ai_using_gpu = False
            if getattr(self, "_deferred_step1_check", False):
                self._deferred_step1_check = False
                self.after_idle(lambda: self.offer_step1_batch() if self.winfo_ismapped() else None)
        if running:
            if hasattr(self, "batch_ai_button"):
                self._set_control_enabled(self.batch_ai_button, False)
        else:
            self._update_batch_ai_button_state()
        
        # Disable/enable boundary listboxes during segmentation
        listbox_state = "disabled" if running else "normal"
        if hasattr(self, "boundary_incomplete_listbox"):
            self.boundary_incomplete_listbox.configure(state=listbox_state)
        if hasattr(self, "boundary_completed_listbox"):
            self.boundary_completed_listbox.configure(state=listbox_state)
        
        # Disable/enable entire fovea frame during segmentation
        if running:
            if hasattr(self, "fovea_frame"):
                # Recursively disable all controls in the fovea frame
                def disable_widget(widget):
                    try:
                        widget.configure(state="disabled")
                    except Exception:
                        pass
                    for child in widget.winfo_children():
                        disable_widget(child)
                disable_widget(self.fovea_frame)
            # Also disable save/export buttons frame
            if hasattr(self, "saved_buttons_frame"):
                def disable_widget(widget):
                    try:
                        widget.configure(state="disabled")
                    except Exception:
                        pass
                    for child in widget.winfo_children():
                        disable_widget(child)
                disable_widget(self.saved_buttons_frame)
        else:
            if hasattr(self, "fovea_frame"):
                # Recursively enable all controls in the fovea frame
                def enable_widget(widget):
                    # Skip the LabelFrame itself, just enable children
                    for child in widget.winfo_children():
                        try:
                            child.configure(state="normal")
                        except Exception:
                            pass
                        enable_widget(child)
                enable_widget(self.fovea_frame)
                # Then properly update fovea controls state based on image availability.
                self._set_fovea_controls_enabled(self.image_data is not None)
            # Also re-enable save/export buttons
            if hasattr(self, "saved_buttons_frame"):
                def enable_widget(widget):
                    for child in widget.winfo_children():
                        try:
                            child.configure(state="normal")
                        except Exception:
                            pass
                        enable_widget(child)
                enable_widget(self.saved_buttons_frame)

        # Re-apply semantic action states after the recursive frame toggle.
        # The fixed footer is outside ``segmentation_frame``, and Save/Save
        # all must still reflect boundary completion and open batch results.
        self._update_boundary_action_buttons()
        
        if running:
            if hasattr(self, "segmenter_progress"):
                self._cancel_progress_animation()
                maximum = progress_max if progress_max is not None else len(BOUNDARY_NAMES)
                self._segmenter_progress_maximum = max(1, int(maximum))
                self.segmenter_progress.configure(mode="determinate")
                self.segmenter_progress.set(0)
                self.segmenter_progress_percent_var.set("0%")
                self.segmenter_progress_var.set(status_message or "Preparing segmentation...")
                self._segmenter_progress_target = 0.0
                self._position_segmentation_progress()
                if animate_progress:
                    self._animate_progress_bar()
        else:
            # Stop animation and show actual boundary count
            self._hide_segmentation_progress_overlay()
            if hasattr(self, "segmenter_progress") and restore_boundary_progress:
                self._update_boundary_progress_bar()
            # Update button states after segmentation finishes
            self._update_ai_button_states()
            if self.image_data is None:
                self._set_segmentation_frame_enabled(False)

        # Update canvas state to disable/enable drawing based on segmentation status
        self._sync_boundary_canvas_state()

        if status_message:
            self._set_segmentation_status(status_message)

    def _cancel_progress_animation(self):
        progress = getattr(self, "segmenter_progress", None)
        if progress is not None:
            progress.stop()
        job = getattr(self, "_progress_animation_job", None)
        if job is None:
            return
        try:
            self.after_cancel(job)
        except tk.TclError:
            pass
        self._progress_animation_job = None

    def _set_segmenter_progress_value(self, value, maximum=None, smooth=True):
        if not hasattr(self, "segmenter_progress"):
            return
        if maximum is not None:
            self._segmenter_progress_maximum = max(1, int(maximum))
        max_value = float(self._segmenter_progress_maximum)
        target = max(0.0, min(float(value), max_value))
        if self._segmenter_running:
            # Worker startup and per-image events can repeat an earlier stage.
            # Keep visible progress from moving backwards within a run.
            target = max(target, self._segmenter_progress_target)
        self._segmenter_progress_target = target
        if smooth and self._segmenter_running:
            if getattr(self, "_progress_animation_job", None) is None:
                self._animate_progress_bar()
            return
        self._render_segmenter_progress(target)

    def _render_segmenter_progress(self, value):
        """Render actual worker progress as a rounded bar and percentage."""
        fraction = max(0.0, min(float(value) / self._segmenter_progress_maximum, 1.0))
        self.segmenter_progress.set(fraction)
        percent = 100 if fraction >= 1 else min(99, int(fraction * 100))
        percentage = f"{percent}%"
        if self.segmenter_progress_percent_var.get() != percentage:
            self.segmenter_progress_percent_var.set(percentage)

    def _animate_progress_bar(self):
        """Gradually fill progress bar during segmentation to show activity."""
        if not self._segmenter_running or not hasattr(self, "segmenter_progress"):
            self._progress_animation_job = None
            return
        
        maximum = float(self._segmenter_progress_maximum)
        current = float(self.segmenter_progress.get()) * maximum
        target = max(0.0, min(float(getattr(self, "_segmenter_progress_target", current)), maximum))

        if current < target:
            step = max(0.01, (target - current) * 0.18)
            self._render_segmenter_progress(min(current + step, target))

        self._progress_animation_job = self.after(80, self._animate_progress_bar)

    def _selected_incomplete_boundary(self):
        incomplete = self._incomplete_boundary_names()
        if self.active_boundary in incomplete:
            return self.active_boundary
        return self._get_listbox_selection(getattr(self, "boundary_incomplete_listbox", None), incomplete)

    def _segment_selected_boundary(self):
        if not self.is_manual_segmentation_enabled():
            return
        name = self._selected_incomplete_boundary()
        if name is not None:
            self._segment_current_image(boundary_names=[name])

    def _boundary_restore_cache(self):
        """Keep removed, unchanged lines with their own image canvas/tab."""
        canvas = self.image_canvas
        entry = vars(canvas).get("_step2_boundary_restore_cache")
        if entry is None or entry[0] is not self.image_data:
            entry = (self.image_data, {})
            canvas._step2_boundary_restore_cache = entry
        return entry[1]

    def _cache_reverted_boundary(self, name):
        trace = self.boundary_traces.get(name)
        if trace is None:
            return  # Repeated << presses must keep already hidden lines.
        cache = self._boundary_restore_cache()
        cache.pop(name, None)
        if not trace.get("user_modified"):
            cache.update(self._copy_trace_dict({name: trace}))

    def _restore_cached_boundaries(self, requested):
        cache = self._boundary_restore_cache()
        # An unfinished manual drawing takes precedence over a hidden AI line.
        drawing = self.active_boundary if self.image_canvas.get_active_line() else None
        restored = [name for name in requested if name in cache and name != drawing]
        if not restored:
            return requested
        self.boundary_traces.update(self._copy_trace_dict({name: cache[name] for name in restored}))
        self.boundary_order[:] = list(dict.fromkeys(self.boundary_order + restored))
        self._set_completion_from_traces()
        self._rebuild_saved_overlays()
        self._refresh_trace_list()
        self._refresh_boundary_lists(select_completed_name=restored[-1], auto_select=False)
        self.active_boundary = drawing or restored[-1]
        self._sync_boundary_canvas_state()
        self._update_boundary_action_buttons()
        self._sync_active_batch_result_state()
        self.status_var.set("Restored cached boundary lines.")
        return [name for name in requested if name not in restored]

    def _segment_current_image(self, *, boundary_names=None):
        """Run the existing AI worker for this image without replacing other tabs."""
        if not self.is_manual_segmentation_enabled():
            return
        if (
            self.image_data is None
            or self._segmenter_running
            or getattr(self, "_batch_fovea_picker_active", False)
            or (boundary_names is None and self._all_required_boundaries_complete())
        ):
            return
        requested = list(self._incomplete_boundary_names() if boundary_names is None else boundary_names)
        if not requested or any(name not in BOUNDARY_NAMES for name in requested):
            return
        requested = self._restore_cached_boundaries(requested)
        if not requested:
            return
        model_path = self.aidas_model_path
        if not os.path.isfile(model_path):
            messagebox.showerror("Missing model", f"AI boundary model not found:\n{model_path}")
            return
        total_cores, step3_used, _free_cores = self._shared_core_budget()
        if not self._confirm_shared_core_contention(total_cores, step3_used):
            return
        core_limit = self._normalized_shared_core_limit(None)
        self._ensure_fovea_line(self.fovea_x)
        state = self._capture_current_editor_state()
        state["image"] = np.array(self.image_data, copy=True)
        state["source_image"] = self.image_data
        state["source_file"] = self.current_file
        state["tab_key"] = getattr(self, "_active_batch_result_tab", None)
        state["boundary_names"] = requested
        state["active_boundary"] = self.active_boundary
        state["unfinished_line"] = self.image_canvas.get_active_line()
        path = self.current_file or "Step 1 output"
        state["input"] = path
        key = self._image_pair_key(path)
        self._active_ai_core_limit = core_limit
        self._active_ai_using_gpu = False
        self._set_segmentation_running(
            True,
            status_message="Segmenting the current image with AI…",
            progress_max=1,
        )
        worker = threading.Thread(
            target=self._run_aidas_batch_segmenter_worker,
            args=([path], model_path, "auto", 0, core_limit,
                  {key: state["fovea_x"]}, {key: state["save_orientation"]}),
            kwargs={"current_image_state": state},
            daemon=True,
        )
        self._ai_cancel_event = threading.Event()
        self._start_worker_dispatch(worker, lambda: self._on_current_image_segmentation_done(
            {"results": [], "exception": "The AI worker stopped without reporting a result."}, state,
        ))
        try:
            worker.start()
        except Exception as exc:
            self._stop_worker_dispatch()
            self._set_segmentation_running(False)
            self._restore_unfinished_ai_trace(state)
            messagebox.showerror("AI segmentation failed", str(exc))


    def _start_worker_dispatch(self, worker, on_missing):
        self._stop_worker_dispatch()
        self._worker_ui_events = queue.Queue()
        self._worker_ui_completion = WorkerCompletionGuard(worker)
        self._worker_ui_missing = on_missing
        self._worker_ui_completed = False
        self._worker_ui_dispatch = (worker, self._worker_ui_events)
        self._worker_ui_poll_after_id = self.after(50, self._poll_worker_dispatch)

    def _post_worker_ui(self, callback, *, terminal=False):
        if self.__dict__.get("_closing", False):
            return
        # Direct calls from the owning thread remain useful for synchronous
        # handlers. Background workers only publish plain Python queue entries.
        if threading.current_thread() is threading.main_thread():
            callback()
            return
        dispatch = self.__dict__.get("_worker_ui_dispatch")
        if dispatch is not None and dispatch[0] is threading.current_thread():
            dispatch[1].put((callback, terminal))

    def _poll_worker_dispatch(self):
        self._worker_ui_poll_after_id = None
        if self.__dict__.get("_closing", False):
            return
        generation = self.__dict__.get("_worker_ui_generation", 0)
        events = self.__dict__.get("_worker_ui_events")
        if events is None:
            return
        empty = False
        try:
            for _ in range(200):
                try:
                    callback, terminal = events.get_nowait()
                except queue.Empty:
                    empty = True
                    break
                if terminal:
                    if self._worker_ui_completed:
                        continue
                    self._worker_ui_completed = True
                callback()
                if generation != self._worker_ui_generation:
                    return
        finally:
            if (not self.__dict__.get("_closing", False)
                    and generation == self._worker_ui_generation):
                if (empty and not self._worker_ui_completed
                        and self._worker_ui_completion.missing_result()):
                    self._worker_ui_completed = True
                    self._worker_ui_missing()
                if (generation == self._worker_ui_generation
                        and (not self._worker_ui_completed or not events.empty())):
                    self._worker_ui_poll_after_id = self.after(50, self._poll_worker_dispatch)

    def _stop_worker_dispatch(self):
        self._worker_ui_generation = self.__dict__.get("_worker_ui_generation", 0) + 1
        pending = self.__dict__.get("_worker_ui_poll_after_id")
        self._worker_ui_poll_after_id = None
        if pending is not None:
            self.after_cancel(pending)
        # Detach in constant time: a live producer must not prolong closing.
        self._worker_ui_dispatch = None
        self._worker_ui_events = None

    def _restore_unfinished_ai_trace(self, state):
        if not self.is_manual_segmentation_enabled():
            return
        if (
            state.get("unfinished_line")
            and state.get("tab_key") == getattr(self, "_active_batch_result_tab", None)
            and self.image_data is state.get("source_image")
        ):
            self._set_active_boundary_target(state["active_boundary"])
            self.image_canvas.set_active_line(state["unfinished_line"])

    def _on_current_image_segmentation_done(self, result, original_state):
        self._set_segmentation_running(False)
        if result.get("log_path"):
            self._append_segmenter_log(f"Saved AI run log: {result['log_path']}")
        items = result.get("results") or []
        if not items:
            failures = result.get("failures") or []
            error = result.get("exception") or (
                failures[0].get("error") if failures else "No boundaries were returned."
            )
            self.status_var.set("AI segmentation failed. Current annotations were kept.")
            self._restore_unfinished_ai_trace(original_state)
            messagebox.showerror("AI segmentation failed", str(error))
            return
        self._set_runtime_ai_device_status(
            result.get("device") or "unknown",
            result.get("execution_provider"),
            result.get("fallback_reason"),
        )
        tab_key = original_state.get("tab_key")
        if tab_key:
            state = self._batch_result_states.get(tab_key)
            if state is None or state.get("image") is not original_state.get("source_image", state.get("image")):
                return  # The target image was closed while inference was running.
            canvas = state.get("canvas") or self._batch_result_tab_canvases.get(tab_key)
        else:
            state = dict(original_state)
            state["image"] = original_state.get("source_image", self.image_data)
            canvas = self.single_image_canvas
            if getattr(self, "_active_batch_result_tab", None):
                state = self._single_editor_state
            elif (
                self.current_file != original_state.get("source_file", original_state.get("input"))
                or self.image_data is not original_state.get("source_image", self.image_data)
            ):
                return
        if state is None or canvas is None:
            return
        if "source_image" in original_state and state.get("image") is not original_state["source_image"]:
            return
        requested = original_state.get("boundary_names", BOUNDARY_NAMES)
        predicted = items[0]["traces"]
        if any(name not in predicted for name in requested):
            self._restore_unfinished_ai_trace(original_state)
            messagebox.showerror("AI segmentation failed", "AI did not return the requested boundary lines.")
            return
        traces = self._copy_trace_dict(state.get("traces", original_state.get("traces", {})))
        traces.update(self._copy_trace_dict({name: predicted[name] for name in requested}))
        fovea_x = state.get("fovea_x", original_state["fovea_x"])
        if FOVEA_BOUNDARY_NAME not in traces:
            traces[FOVEA_BOUNDARY_NAME] = self._vertical_line_trace(fovea_x, original_state["image"].shape[0])
        state["traces"] = traces
        state["annotation_tutorial_ready"] = True
        state["order"] = list(dict.fromkeys(
            [name for name in state.get("order", []) if name in traces]
            + [name for name in BOUNDARY_NAMES if name in traces] + [FOVEA_BOUNDARY_NAME]
        ))
        state["fovea_x"] = fovea_x
        if tab_key == getattr(self, "_active_batch_result_tab", None):
            # Refresh overlays in the existing viewport; select a completed line
            # explicitly to show its editing handles.
            self._load_editor_state(
                state, canvas,
                status_message="AI segmentation complete. Review the boundary lines.",
                fit_view=False,
            )
        else:
            self._set_canvas_boundary_overlays(canvas, traces, state["order"])
            self.status_var.set("AI segmentation complete for the selected image.")

    def _run_aidas_batch_segmentation(
        self,
        image_paths=None,
        manual_fovea_by_path=None,
        image_side_by_path=None,
        core_limit=None,
        expected_crops=None,
    ):
        """Run AI_ForAIDAS predictions for multiple images and preview them in tabs."""
        if self._segmenter_running:
            messagebox.showinfo("Please wait", "Segmentation is already running.")
            return

        model_path = self.aidas_model_path
        if not os.path.isfile(model_path):
            messagebox.showerror("Missing model", f"AI_ForAIDAS boundary model not found:\n{model_path}")
            return

        paths = image_paths
        if paths is None:
            paths = filedialog.askopenfilenames(
                title="Select OCT images for AI_ForAIDAS batch segmentation",
                filetypes=SUPPORTED_IMAGE_FILETYPES,
            )
        if not paths:
            return

        image_paths = []
        seen = set()
        for path in paths:
            ext = os.path.splitext(path)[1].lower()
            dedupe_path = os.path.splitext(path)[0] if ext in {".hdr", ".img"} else path
            if os.path.basename(dedupe_path).lower() != LIGHT_SOURCE_BASENAME.lower():
                continue
            norm = os.path.normcase(os.path.abspath(dedupe_path))
            if norm in seen:
                continue
            seen.add(norm)
            image_paths.append(path)

        if not image_paths:
            messagebox.showwarning("Batch Step 2", "Select one or more Light.img files.")
            return

        manual_fovea_by_key = None
        if manual_fovea_by_path is not None:
            manual_fovea_by_key = {
                self._image_pair_key(path): (None if x is None else int(x))
                for path, x in manual_fovea_by_path.items()
            }
        missing_fovea_paths = [
            path
            for path in image_paths
            if manual_fovea_by_key is None
            or manual_fovea_by_key.get(self._image_pair_key(path)) is None
        ]
        if missing_fovea_paths:
            messagebox.showerror(
                "Fovea required",
                "The fovea must be specified for every image before segmentation.",
            )
            return

        orientation_by_key = {
            self._image_pair_key(path): self._save_orientation_for_image_side(side)
            for path, side in (image_side_by_path or {}).items()
        }
        missing_side_paths = [
            path for path in image_paths if self._image_pair_key(path) not in orientation_by_key
        ]
        if missing_side_paths:
            messagebox.showerror(
                "Image side required",
                "Every image must be identified as Temporal or Nasal before segmentation.",
            )
            return

        provider_name = "auto"
        device_id = 0
        total_cores, step3_used, free_cores = self._shared_core_budget()
        core_limit = self._normalized_shared_core_limit(core_limit)
        if not self._confirm_shared_core_contention(total_cores, step3_used):
            self.status_var.set(
                "Step 2 AI was not started because Step 3 is using all cores."
            )
            return
        self._active_ai_core_limit = core_limit
        self._active_ai_using_gpu = False
        self._append_segmenter_log(
            f"Starting AI_ForAIDAS batch for {len(image_paths)} image(s); "
            f"model={model_path}; provider={provider_name}; DirectML adapter={device_id}; "
            f"software fallback core limit={core_limit}; "
            f"Step 3 core allocation={step3_used}; free shared cores={free_cores}"
        )
        self._set_segmentation_running(
            True,
            status_message=f"Running AI_ForAIDAS batch on {len(image_paths)} image(s)...",
            progress_max=len(image_paths),
            animate_progress=True,
        )

        worker = threading.Thread(
            target=self._run_aidas_batch_segmenter_worker,
            args=(
                image_paths,
                model_path,
                provider_name,
                device_id,
                core_limit,
                manual_fovea_by_key,
                orientation_by_key,
            ),
            kwargs={"expected_crops": expected_crops},
            daemon=True,
        )
        self._ai_cancel_event = threading.Event()
        self._start_worker_dispatch(worker, lambda: self._on_aidas_batch_segmenter_worker_done({
            "results": [], "failures": [], "total": len(image_paths),
            "exception": "The AI worker stopped without reporting a result.",
        }))
        try:
            worker.start()
        except Exception as exc:
            self._stop_worker_dispatch()
            self._set_segmentation_running(False)
            self.status_var.set(f"Could not start AI segmentation: {exc}")

    def _run_aidas_batch_segmenter_worker(
        self,
        image_paths,
        model_path,
        provider_name,
        device_id,
        core_limit,
        manual_fovea_by_key=None,
        orientation_by_key=None,
        *,
        current_image_state=None,
        expected_crops=None,
    ):
        results = []
        failures = []
        log_lines = [
            "AIDaS Step 2 AI_ForAIDAS Batch Segmentation",
            f"Boundary model: {model_path}",
            f"Manual fovea lines: {'yes' if manual_fovea_by_key is not None else 'no'}",
            "Temporal/Nasal image side: explicitly confirmed per image",
            f"Requested provider: {provider_name}",
            f"DirectML adapter: {device_id}",
            f"Software fallback core limit: {core_limit}",
            f"Images: {len(image_paths)}",
            "",
        ]
        device = None
        execution_provider = None
        fallback_reason = None
        batch_exception = None

        def report_status(index, path):
            total = len(image_paths)
            name = os.path.basename(path)
            self._post_worker_ui(lambda i=index, t=total: self._set_segmenter_progress_value(i - 1, t))
            label = "AI segmentation" if current_image_state is not None else f"AI_ForAIDAS batch {index}/{total}"
            self._post_worker_ui(lambda: self._set_segmentation_status(f"{label}: {name}"))
            self._post_worker_ui(lambda: self._append_segmenter_log(f"Batch {index}/{total}: {path}"))

        def report_model_progress(index, total, path, fraction, stage):
            progress_value = (index - 1) + max(0.0, min(float(fraction), 1.0))
            label = str(stage or "running").replace("_", " ")
            name = os.path.basename(path)
            prefix = "AI segmentation" if current_image_state is not None else f"AI_ForAIDAS batch {index}/{total}"
            self._post_worker_ui(lambda v=progress_value, t=total: self._set_segmenter_progress_value(v, t))
            self._post_worker_ui(lambda: self._set_segmentation_status(f"{prefix}: {name} - {label}"))

        try:
            worker_client = AIWorkerClient(
                self._aidas_worker_command(),
                model_path=model_path,
                provider_name=provider_name,
                device_id=device_id,
                core_limit=core_limit,
                cancel_event=self.__dict__.get("_ai_cancel_event"),
                env=self._aidas_worker_env(),
                popen_kwargs=self._hidden_subprocess_kwargs(),
                startup_progress_callback=lambda fraction, stage: report_model_progress(
                    1,
                    len(image_paths),
                    image_paths[0],
                    fraction,
                    stage,
                ),
            )
            with worker_client:
                startup = worker_client.startup_result or {}
                device = startup.get("device") or device
                execution_provider = (
                    startup.get("execution_provider") or execution_provider
                )
                fallback_reason = startup.get("fallback_reason") or fallback_reason
                self._post_worker_ui(lambda d=device, p=execution_provider, f=fallback_reason: (
                        self._set_runtime_ai_device_status(d, p, f)
                    ))
                log_lines.append(f"Worker: {worker_client.command_line}")
                log_lines.append(
                    f"Execution provider: {startup.get('execution_provider') or 'unknown'}"
                )
                if startup.get("fallback_reason"):
                    log_lines.append(
                        f"Core-processing fallback: {startup['fallback_reason']}"
                    )
                log_lines.append("")

                for index, path in enumerate(image_paths, start=1):
                    cancelled = self.__dict__.get("_ai_cancel_event")
                    if cancelled is not None and cancelled.is_set():
                        break
                    report_status(index, path)
                    try:
                        source_snapshot = (
                            self._source_file_snapshot(path) if current_image_state is None
                            else current_image_state.get("source_snapshot")
                        )
                        if current_image_state is None:
                            image, template, _source_was_8bit = self._read_image_for_annotation(
                                path, expected_key=(expected_crops or {}).get(path),
                            )
                        else:
                            require_current_light(path)
                            image = current_image_state["image"]
                            template = current_image_state.get("template")
                        model_input_uses_stored_y = template is not None
                        image_for_ai = np.array(image, copy=True)
                        if model_input_uses_stored_y:
                            image_for_ai = np.ascontiguousarray(np.flipud(image_for_ai))

                        prediction = worker_client.predict(
                            image_for_ai,
                            progress_callback=lambda fraction, stage, i=index, t=len(image_paths), p=path: (
                                report_model_progress(i, t, p, fraction, stage)
                            ),
                        )
                        if prediction.get("device"):
                            device = prediction["device"]
                        if prediction.get("execution_provider"):
                            execution_provider = prediction["execution_provider"]
                        if prediction.get("fallback_reason"):
                            fallback_reason = prediction["fallback_reason"]
                            log_lines.append(
                                "  Core-processing fallback: "
                                f"{prediction['fallback_reason']}"
                            )
                        self._post_worker_ui(lambda d=device, p=execution_provider, f=fallback_reason: (
                                self._set_runtime_ai_device_status(d, p, f)
                            ))
                        fovea_x = None
                        if manual_fovea_by_key is not None:
                            fovea_x = manual_fovea_by_key.get(self._image_pair_key(path))
                        if fovea_x is not None:
                            fovea_x = int(np.clip(int(fovea_x), 0, max(0, image.shape[1] - 1)))
                        orientation = self._normalized_save_orientation(
                            (orientation_by_key or {}).get(self._image_pair_key(path))
                        )
                        boundaries = self._aidas_boundaries_from_model_to_display(
                            prediction["boundaries"],
                            image_for_ai.shape[0],
                            model_input_uses_stored_y,
                        )
                        traces, _order = self._boundary_traces_from_rows(
                            boundaries,
                            image.shape,
                            source_label=f"AI_ForAIDAS prediction for {os.path.basename(path)}",
                        )
                        if source_snapshot is not None and self._source_file_snapshot(path) != source_snapshot:
                            raise RuntimeError("The source image was removed or changed during segmentation. Reopen it and run again.")
                        result_item = {
                            "input": path,
                            "source_snapshot": source_snapshot,
                            "boundaries": np.asarray(boundaries, dtype=np.float32),
                            "traces": traces,
                            "fovea_x": fovea_x,
                            "save_orientation": orientation,
                        }
                        if current_image_state is None:
                            result_item.update(image=image, template=template, source_was_8bit=_source_was_8bit)
                        results.append(result_item)
                        log_lines.append(f"OK: {path}")
                        log_lines.append("  Preview generated in Step 2; no image or CSV was saved.")
                        if fovea_x is not None:
                            log_lines.append(f"  Fovea x (manual): {int(fovea_x)}")
                        log_lines.append(
                            f"  Left side: {self._save_orientation_label(orientation)}"
                        )
                    except Exception as exc:
                        failures.append({"input": path, "error": str(exc)})
                        log_lines.append(f"FAILED: {path}")
                        log_lines.append(f"  Error: {exc}")
                    finally:
                        self._post_worker_ui(lambda i=index, t=len(image_paths): self._set_segmenter_progress_value(i, t))
        except Exception as exc:
            batch_exception = str(exc)
            log_lines.append(f"FATAL: {batch_exception}")

        log_lines.append("")
        log_lines.append(f"Completed: {len(results)}")
        log_lines.append(f"Failed: {len(failures)}")
        if device:
            log_lines.append(f"Device: {device}")

        try:
            log_path = self._write_segmenter_log_file("\n".join(log_lines) + "\n")
        except Exception:
            log_path = None

        result = {
            "results": results,
            "failures": failures,
            "exception": batch_exception,
            "device": device,
            "execution_provider": execution_provider,
            "fallback_reason": fallback_reason,
            "log_path": log_path,
            "total": len(image_paths),
        }
        if current_image_state is None:
            self._post_worker_ui(lambda: self._on_aidas_batch_segmenter_worker_done(result), terminal=True)
        else:
            self._post_worker_ui(lambda: self._on_current_image_segmentation_done(result, current_image_state), terminal=True)

    def _on_aidas_batch_segmenter_worker_done(self, result):
        running_cleared = False
        try:
            log_path = result.get("log_path")
            if log_path:
                self._append_segmenter_log(f"Saved batch run log: {log_path}")

            completed = len(result.get("results") or [])
            failed = len(result.get("failures") or [])
            total = int(result.get("total") or (completed + failed) or 1)
            self._set_segmenter_progress_value(completed + failed, total, smooth=False)
            self._set_segmentation_running(False, restore_boundary_progress=False)
            running_cleared = True

            if result.get("exception") and completed == 0:
                message = result["exception"]
                if log_path:
                    message += f"\n\nLog saved to:\n{log_path}"
                messagebox.showerror("Batch segmentation failed", message)
                self.status_var.set("AI_ForAIDAS batch segmentation failed.")
                return

            device = result.get("device") or "unknown"
            self._set_runtime_ai_device_status(
                device,
                result.get("execution_provider"),
                result.get("fallback_reason"),
            )
            self.status_var.set(
                f"AI_ForAIDAS batch complete on {device}: {completed} processed, {failed} failed."
            )
            self._append_segmenter_log(
                f"AI_ForAIDAS batch complete: {completed} processed, {failed} failed."
            )

            if completed:
                self._open_aidas_batch_results_viewer(result.get("results") or [])

            message_lines = [f"Processed {completed} image(s)."]
            shown_results = (result.get("results") or [])[:6]
            if shown_results:
                message_lines.append("")
                message_lines.append("Processed:")
                message_lines.extend(os.path.basename(item["input"]) for item in shown_results)
                if completed > len(shown_results):
                    message_lines.append(f"...and {completed - len(shown_results)} more.")
            if failed:
                message_lines.append("")
                message_lines.append(f"Failed: {failed}")
                for failure in (result.get("failures") or [])[:3]:
                    message_lines.append(f"{os.path.basename(failure['input'])}: {failure['error']}")
            if log_path:
                message_lines.append("")
                message_lines.append(f"Log saved to:\n{log_path}")

            if failed:
                messagebox.showwarning("Batch segmentation complete with errors", "\n".join(message_lines))
            # else:
            #     messagebox.showinfo("Batch segmentation complete", "\n".join(message_lines))
        finally:
            if not running_cleared:
                self._set_segmentation_running(False)

    def _open_aidas_batch_results_viewer(self, results):
        viewable_results = [
            item for item in results
            if item.get("input") and (item.get("traces") or item.get("boundaries") is not None)
        ]
        if not viewable_results:
            return

        if self._active_batch_result_tab is None:
            self._single_editor_state = self._capture_current_editor_state()

        previous_notebook = getattr(self, "batch_results_notebook", None)
        self._cancel_batch_result_paint()
        if previous_notebook is not None:
            previous_notebook.destroy()

        notebook = ClosableTabView(
            self.canvas_area,
            command=lambda _view, tab: self._activate_batch_result_tab(tab),
            close_command=self._close_batch_result_tab,
        )
        self.batch_results_notebook = notebook
        self._batch_result_canvases = []
        self._batch_result_tab_canvases = {}
        self._batch_result_states = {}
        self._active_batch_result_tab = None
        for index, item in enumerate(viewable_results, start=1):
            input_path = item["input"]
            input_name = self._batch_result_input_title(input_path)
            tab_text = self._batch_result_tab_text(input_name or f"Result {index}")
            frame = notebook.add(
                text=tab_text,
                tooltip=os.path.abspath(os.fspath(input_path)),
            )

            self._batch_result_states[str(frame)] = {
                **item,
                "save_orientation": self._selected_save_orientation(item.get("save_orientation")),
            }

        self._show_batch_results_canvas()
        if notebook.tabs():
            notebook.select(notebook.tabs()[0])
        self.status_var.set(f"AI batch results opened: {len(viewable_results)} image(s). Select a tab to edit its boundaries.")

    def _prepare_batch_result_state(self, state):
        """Populate the editable data for a first visit or an unvisited save."""
        if "order" in state:
            return
        path = state["input"]
        snapshot = self._source_file_snapshot(path)
        original_snapshot = state.get("source_snapshot")
        if original_snapshot is not None and snapshot != original_snapshot:
            raise RuntimeError("The source image was removed or changed after segmentation. Reopen it and run again.")

        image = state.get("image")
        template = state.get("template")
        source_was_8bit = state.get("source_was_8bit", False)
        if image is None:
            image, template, source_was_8bit = self._read_image_for_annotation(path)
            if self._source_file_snapshot(path) != snapshot:
                raise RuntimeError("The source image changed while it was being opened. Reopen it and run again.")
        traces = state.get("traces")
        if traces is None:
            traces, _ = self._boundary_traces_from_rows(
                state["boundaries"], image.shape,
                source_label=f"AI_ForAIDAS prediction for {os.path.basename(path)}",
            )
        traces = self._copy_trace_dict(traces)
        order = [name for name in BOUNDARY_NAMES if name in traces]
        fovea_x = state.get("fovea_x")
        if fovea_x is not None:
            fovea_x = int(fovea_x)
            traces[FOVEA_BOUNDARY_NAME] = self._vertical_line_trace(fovea_x, image.shape[0])
            order.append(FOVEA_BOUNDARY_NAME)
        state.update(
            image=image, source_snapshot=snapshot, traces=traces, order=order,
            fovea_x=fovea_x, template=template, source_was_8bit=source_was_8bit,
            annotation_tutorial_ready=True,
        )

    def _create_batch_result_canvas(self, tab):
        canvas = ImageCanvas(
            tab,
            on_mouse_move=self._on_mouse_moved,
            on_line_change=self._on_active_line_changed,
            on_line_finish=self._finish_boundary,
            on_line_edit=self._on_saved_line_edited,
            on_vertical_line_change=self._on_vertical_line_changed,
            on_zoom_change=self._on_canvas_zoom_changed,
        )
        canvas.enable_roi(False)
        canvas.enable_line(False)
        canvas.enable_vertical_line(False)
        canvas.pack(fill="both", expand=True)
        canvas.canvas.bind("<Map>", lambda _event: self._queue_batch_result_paint(canvas), add="+")
        self._batch_result_canvases.append(canvas)
        self._batch_result_tab_canvases[str(tab)] = canvas
        return canvas

    @staticmethod
    def _batch_result_tab_text(title):
        return str(title)[:24]

    @staticmethod
    def _batch_result_input_title(input_path):
        """Use the parent folder for the repeated Light.img batch filename."""
        input_name = os.path.splitext(os.path.basename(input_path))[0]
        if input_name.lower() == LIGHT_SOURCE_BASENAME.lower():
            return os.path.basename(os.path.dirname(input_path)) or input_name
        return input_name

    def _sync_active_batch_result_state(self):
        tab_key = getattr(self, "_active_batch_result_tab", None)
        if not tab_key:
            return
        state = self._batch_result_states.get(tab_key)
        if not state:
            return
        state["input"] = self.current_file
        state["source_snapshot"] = self.__dict__.get("_current_source_snapshot")
        state["image"] = self.image_data
        if (
            self.fovea_x is not None
            and self.image_data is not None
            and FOVEA_BOUNDARY_NAME in self.boundary_traces
        ):
            self.boundary_traces[FOVEA_BOUNDARY_NAME] = self._vertical_line_trace(
                int(self.fovea_x),
                self.image_data.shape[0],
            )
            if FOVEA_BOUNDARY_NAME not in self.boundary_order:
                self.boundary_order.append(FOVEA_BOUNDARY_NAME)
        state["traces"] = self.boundary_traces
        state["order"] = self.boundary_order
        state["fovea_x"] = self.fovea_x if FOVEA_BOUNDARY_NAME in self.boundary_traces else None
        state["save_orientation"] = self._selected_save_orientation()

    def _activate_batch_result_tab(self, tab):
        if tab is None:
            return
        tab_key = str(tab)
        state = self._batch_result_states.get(tab_key)
        canvas = (state or {}).get("canvas") or self._batch_result_tab_canvases.get(tab_key)
        if state is None and canvas is None:
            return
        if (tab_key == self._active_batch_result_tab
                and canvas is self.image_canvas):
            return
        self._sync_active_batch_result_state()
        self._active_batch_result_tab = tab_key
        retain_overlays = canvas is not None
        if canvas is None:
            canvas = self._create_batch_result_canvas(tab)
            try:
                self._prepare_batch_result_state(state)
                canvas.set_image(state["image"], defer_render=True)
            except (OSError, ValueError, RuntimeError) as exc:
                self._batch_result_states.pop(tab_key)
                ctk.CTkLabel(
                    tab, text=f"Could not load {state['input']}: {exc}",
                    text_color=COLOR_PAIRS["danger"], anchor="w", justify="left",
                    wraplength=360,
                ).pack(fill="x", padx=8, pady=4, before=canvas)
                state = None
            else:
                state["canvas"] = canvas
                state["painted"] = False
        if state is None:
            self.image_canvas = canvas
            self._clear_image_display("Could not open this batch result.", keep_batch_page=True)
            return
        # A hidden page keeps its last size until Tk lays it out again. Its
        # visible host can already tell us whether a new layout is required.
        viewport = canvas.master.master
        viewport_size = (viewport.winfo_width(), viewport.winfo_height())
        painted = state.get("painted", retain_overlays)
        self._load_editor_state(
            state,
            canvas,
            status_message=f"Editing batch result: {os.path.basename(state.get('input') or '')}",
            fit_view=painted,
            retain_overlays=retain_overlays,
            settle_fit=state.get("fit_viewport_size") != viewport_size,
        )
        if painted:
            state["fit_viewport_size"] = (viewport.winfo_width(), viewport.winfo_height())
        else:
            self._queue_batch_result_paint(canvas)

    def _queue_batch_result_paint(self, canvas):
        state = self._batch_result_states.get(self._active_batch_result_tab)
        if (state is not None and state.get("canvas") is canvas
                and state.get("painted") is False and self._batch_result_paint_after_id is None):
            self._batch_result_paint_after_id = self.after_idle(self._paint_selected_batch_result)

    def _paint_selected_batch_result(self):
        self._batch_result_paint_after_id = None
        state = self._batch_result_states.get(self._active_batch_result_tab)
        if state is None or state.get("painted") is not False:
            return
        canvas = state["canvas"]
        if canvas is not self.image_canvas or not canvas.canvas.winfo_viewable():
            return  # The Map binding will retry after the page becomes visible.
        canvas.fit_to_window(settle_layout=False)
        viewport = canvas.master.master
        state["fit_viewport_size"] = (viewport.winfo_width(), viewport.winfo_height())
        state["painted"] = True

    def _cancel_batch_result_paint(self):
        job = self.__dict__.get("_batch_result_paint_after_id")
        if job is not None:
            self._batch_result_paint_after_id = None
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass

    def _close_batch_result_tab(self, notebook, tab, canvas=None):
        if tab is None:
            return
        tab_key = str(tab)
        if canvas is None:
            canvas = self._batch_result_tab_canvases.get(tab_key)
        closing_active = tab_key == getattr(self, "_active_batch_result_tab", None)
        if closing_active:
            self._sync_active_batch_result_state()

        if not self._confirm_close_batch_result_tab(tab_key):
            return

        self._batch_result_tab_canvases.pop(tab_key, None)
        self._batch_result_states.pop(tab_key, None)
        try:
            if canvas in self._batch_result_canvases:
                self._batch_result_canvases.remove(canvas)
        except ValueError:
            pass

        try:
            notebook.forget(tab)
        except tk.TclError:
            pass

        remaining_tabs = len(notebook.tabs())
        if remaining_tabs:
            self.image_info_var.set(f"AI batch results | {remaining_tabs} image(s)")
            if closing_active:
                try:
                    selected = notebook.select()
                    if selected:
                        self._activate_batch_result_tab(notebook.nametowidget(selected))
                except tk.TclError:
                    pass
            return

        if not remaining_tabs:
            self._finish_batch_results_session(
                notebook,
                "All batch result images saved or removed. No image is loaded.",
            )

    def _finish_batch_results_session(self, notebook, status_message):
        """Return Step 2 to its reusable empty state after its last result closes."""
        self._cancel_batch_result_paint()
        if notebook is not None:
            try:
                notebook.destroy()
            except tk.TclError:
                pass
        if getattr(self, "batch_results_notebook", None) is notebook:
            self.batch_results_notebook = None
        self._batch_result_canvases = []
        self._batch_result_tab_canvases = {}
        self._batch_result_states = {}
        self._active_batch_result_tab = None
        self._single_editor_state = None
        self._clear_image_display(status_message)
        # Clearing the editor intentionally disables annotation/save actions,
        # but starting another batch must remain possible without restarting.
        self._update_batch_ai_button_state()

    def _confirm_close_batch_result_tab(self, tab_key):
        state = self._batch_result_states.get(tab_key)
        if not state:
            return True

        name = os.path.basename(state.get("input") or "this tab")
        answer = messagebox.askyesnocancel(
            "Close result tab",
            f"Save MARKED image for {name} before closing this tab?",
        )
        if answer is None:
            return False
        if not answer:
            return True

        try:
            out_base = self._save_batch_result_state(tab_key, save_orientation_pair=True)
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("Save error", f"Could not save {name}:\n{exc}")
            return False

        if out_base:
            self.status_var.set("Saved Light and Light_MARKED in nasal and temporal folders.")
        return True

    def _aidas_should_use_stored_analyze_y(self):
        """Return True when AI_ForAIDAS should mimic app.py's Analyze input orientation."""
        if self.image_data is None:
            return False
        if self._input_analyze_template is not None:
            return True
        current_file = str(self.current_file or "")
        return os.path.splitext(current_file)[1].lower() in {".hdr", ".img"}

    @staticmethod
    def _aidas_boundaries_from_model_to_display(boundaries, image_height, model_input_uses_stored_y):
        boundaries = np.asarray(boundaries, dtype=np.float32)
        if not model_input_uses_stored_y:
            return boundaries

        height = int(image_height)
        if height <= 0:
            return boundaries

        # AIDaS read_analyze() flips Analyze slices for display, while the
        # standalone AI_ForAIDAS app runs on the stored .img rows directly.
        # Flip rows back into Step 2 display coordinates and reverse boundary
        # order so the imported traces remain top-to-bottom on the displayed image.
        converted = (height - 1) - boundaries[::-1]
        return np.clip(converted, 0, height - 1).astype(np.float32, copy=False)

    # ═══════════════════════════════════════════════════════════════════════
    #  Export boundary rows as CSV
    # ═══════════════════════════════════════════════════════════════════════
    def _boundary_row_for_export(self, trace, image_width):
        """Convert a boundary polyline into a single row of Y-coordinates.

        Exports one row per image column (X=0 to X=image_width-1), with each value
        being the Y-coordinate where the boundary crosses that column. Uses linear
        interpolation to fill in columns not explicitly sampled.

        Args:
            trace: Boundary dict with 'pixels' key (list of (x, y) tuples).
            image_width: Width of image (number of columns).

        Returns:
            List of Y-values (ints, or empty strings if no pixels), indexed by X.
        """
        pixels = trace.get("pixels") or []
        if not pixels or image_width <= 0:
            return [""] * image_width

        ordered_samples = {}
        for x, y in pixels:
            x_int = int(x)
            if x_int not in ordered_samples:
                ordered_samples[x_int] = int(y)

        xs = np.array(sorted(ordered_samples.keys()), dtype=np.float64)
        ys = np.array([ordered_samples[int(x)] for x in xs], dtype=np.float64)

        if xs.size == 1:
            return [int(ys[0])] * image_width

        x_grid = np.arange(image_width, dtype=np.float64)
        row = np.interp(x_grid, xs, ys, left=ys[0], right=ys[-1])
        return np.rint(row).astype(int).tolist()

    def _export_csv(self):
        """Export all boundary traces as a single CSV file.

        CSV format:
          - Header row: boundary names
          - Data rows: one per image column (X), with Y-coordinate values
          - Y values are interpolated from the polyline trace

        The export includes all boundaries in boundary_order, with empty columns
        for boundaries that have no pixels at that X coordinate.

        File is saved next to the current image with suffix _step2_boundaries.csv.
        """
        if not self.boundary_traces:
            messagebox.showinfo("Nothing to export", "Trace at least one boundary first.")
            return

        if self.image_data is None:
            messagebox.showwarning("No image", "Load an image before exporting boundary rows.")
            return

        default_name = self._default_export_name()
        path = filedialog.asksaveasfilename(
            title="Export boundary coordinates",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return

        try:
            image_width = int(self.image_data.shape[1])
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                for name in BOUNDARY_NAMES:
                    trace = self.boundary_traces.get(name)
                    if not trace:
                        writer.writerow([name] + [""] * image_width)
                        continue
                    writer.writerow([name] + self._boundary_row_for_export(trace, image_width))
        except OSError as exc:
            messagebox.showerror("Export error", str(exc))
            return

        self.status_var.set(f"Exported boundary rows → {path}")
        messagebox.showinfo(
            "Exported",
            "Saved six boundary rows to:\n"
            f"{path}\n\nRows follow the preset order: {', '.join(BOUNDARY_NAMES)}",
        )

    def _default_export_name(self):
        if self.current_file:
            stem = os.path.splitext(os.path.basename(self.current_file))[0]
        else:
            stem = "step2"
        return f"{stem}{TRACE_EXPORT_SUFFIX}"
