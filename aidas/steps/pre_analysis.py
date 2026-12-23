"""Optional Heidelberg E2E preview and single-scan export before Step 1."""

from __future__ import annotations

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

import customtkinter as ctk
import numpy as np
from PIL import Image

from aidas.canvas.image_canvas import ImageCanvas
from aidas.ui.components import AppButton
from aidas.ui.path_entry import bind_path_entry
from aidas.ui.theme import COLOR_PAIRS, CONTROLS, SHAPES, TYPOGRAPHY
from aidas.utils.e2e_converter import E2EArchive, export_sdb, open_e2e, read_e2e_preview
from aidas.utils.filesystem import existing_directory, normalize_path_input
from aidas.utils.ui_layout import LAYOUT
from aidas.utils.ui_utils import HoverToolTip, SidebarStepFrame, directory_row, load_ctk_image
from aidas.utils.worker_polling import WorkerCompletionGuard


E2E_PREF_KEY = "pre_analysis_last_e2e_path"


def _combined_preview(oct_image, infrared):
    """Scale a display copy of the IR to the OCT width. Preserve both source arrays."""
    width = oct_image.shape[1]
    if infrared.shape[1] > width:
        height = max(1, round(infrared.shape[0] * width / infrared.shape[1]))
        infrared = np.asarray(Image.fromarray(infrared).resize((width, height), Image.Resampling.LANCZOS))
    elif infrared.shape[1] < width:
        pad = width - infrared.shape[1]
        infrared = np.pad(infrared, ((0, 0), (pad // 2, pad - pad // 2)))
    # Use the same unsigned min/max display range as the Step 1 canvas.
    display = oct_image.astype(np.float32)
    display -= display.min()
    display *= 255 / max(1, float(display.max()))
    return np.vstack((infrared, np.zeros((6, width), np.uint8), display.astype(np.uint8)))


class PreAnalysisFrame(SidebarStepFrame):
    """Browse E2E series and write a verified, single-scan SDB."""

    def __init__(self, parent, *, on_open_sdb, preferences=None):
        super().__init__(parent)
        self._on_open_sdb = on_open_sdb
        self.preferences = preferences
        self.archive: E2EArchive | None = None
        self.output: Path | None = None
        self._series_index = self._scan_index = 0
        self._preview = None
        self._busy = False
        self._job = None
        self._slide_job = None
        self._body_font = ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.body_size)
        self._bold = ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.body_size,
                               weight=TYPOGRAPHY.semibold_weight)
        self.status_var = tk.StringVar(self, value="Open an E2E to preview its OCT scans.")
        self.build_standard_layout(status_var=self.status_var, status_bar_content_margin=True)
        self.content_status_bar.configure(height=CONTROLS.height_md)
        self._build_controls()
        self._build_preview()
        self._restore_source_path()
        self._sync_controls()

    def _build_controls(self):
        selection = self.add_sidebar_section(
            "Heidelberg E2E", padding=LAYOUT.space_md, fill="both", expand=True, pady=0,
        ).body
        self._home_dir = existing_directory("~/Desktop") or Path.home()
        self.source_path_var = tk.StringVar(self, value=str(self._home_dir))
        source, self.source_entry, buttons = directory_row(
            selection, self, self.source_path_var, self.browse_source,
            refresh_command=self._open_source_from_entry, home_command=self._home_source,
            browse_tooltip="Choose a Heidelberg E2E file",
            refresh_tooltip="Open or reload the E2E path",
            home_tooltip=f"Return to {self._home_dir}",
            gap=LAYOUT.space_sm,
        )
        bind_path_entry(self.source_entry, self._open_source_from_entry)
        HoverToolTip(self.source_entry, "Enter an E2E file or folder path and press Enter.")
        source.pack(fill="x", pady=(LAYOUT.space_sm, 0))
        self.open_btn = buttons["browse"]
        self.refresh_btn = buttons["refresh"]
        self.home_btn = buttons["home"]
        info = ctk.CTkFrame(selection, fg_color="transparent", corner_radius=0)
        info.pack(fill="x", pady=LAYOUT.space_md)
        self.source_detail = ctk.CTkLabel(info, text="Use Step 1 for SDB files.", height=18,
                                         font=self._body_font, text_color=COLOR_PAIRS["muted_text"])
        self.source_detail.pack(side="right", padx=(LAYOUT.space_sm, 0))
        self.source_label = ctk.CTkLabel(info, text="No E2E selected", height=18, anchor="w",
                                        font=self._bold, text_color=COLOR_PAIRS["text"])
        self.source_label.pack(side="left", fill="x", expand=True)
        self.source_tooltip = HoverToolTip(self.source_label, "")

        self._build_series_tree(selection)

        # Keep conversion and handoff accessible at the minimum window height.
        footer = ctk.CTkFrame(self.sidebar_shell, fg_color="transparent", corner_radius=0)
        footer.pack(side="bottom", fill="x", before=self.sidebar,
                    padx=(LAYOUT.space_sm, LAYOUT.space_xs), pady=(0, LAYOUT.space_sm))
        self.result_label = ctk.CTkLabel(
            footer, text="", anchor="w", justify="left", height=20, wraplength=300,
            font=self._body_font, text_color=COLOR_PAIRS["muted_text"],
        )
        self.result_label.pack(fill="x", padx=2)
        self.convert_btn = AppButton(footer, text="Convert to SDB…", variant="success",
                                     image=load_ctk_image(self, "ic--baseline-save.png", size=18),
                                     command=self._save_as)
        self.convert_btn.pack(fill="x", padx=2, pady=(LAYOUT.space_xs, 0))
        ttk.Separator(footer, orient="horizontal").pack(fill="x", pady=(LAYOUT.space_xs, 6))
        self.continue_btn = AppButton(footer, text="Go to Step 1", variant="success",
                                      image=load_ctk_image(self, "flat-color-icons--right.png", size=20),
                                      command=self._continue)
        self.continue_btn.pack(fill="x", padx=2, pady=(LAYOUT.space_xs, 0))

    def _build_series_tree(self, parent):
        container = ttk.Frame(parent)
        container.pack(fill="both", expand=True)
        # Four rows are the minimum request. The tree fills the remaining sidebar height.
        self.series_tree = ttk.Treeview(
            container, columns=("number", "series", "scans"), show="headings",
            selectmode="browse", height=4, style="E2ESeries.Treeview",
        )
        for column, title, width in (("number", "#", 42), ("series", "Series ID", 104), ("scans", "Scans", 84)):
            self.series_tree.heading(column, text=title, anchor="center")
            self.series_tree.column(column, width=width, minwidth=width, anchor="center",
                                    stretch=column == "series")
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=self.series_tree.yview)
        self.series_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.series_tree.pack(side="left", fill="both", expand=True)
        self.series_tree.bind("<<TreeviewSelect>>", self._choose_series)
        self.series_tree.bind("<Configure>", self._reveal_series, add="+")

    def _build_preview(self):
        toolbar = ctk.CTkFrame(self.content, fg_color=COLOR_PAIRS["surface_subtle"],
                              corner_radius=SHAPES.corner_radius_md)
        toolbar.pack(fill="x", pady=(0, LAYOUT.space_sm))
        toolbar.grid_columnconfigure(0, weight=1)
        self.view = ctk.CTkSegmentedButton(
            toolbar, values=["Infrared + OCT", "OCT", "Infrared"], command=self._render,
            height=CONTROLS.height_md, width=294, dynamic_resizing=False, font=self._bold,
            selected_color=COLOR_PAIRS["primary_soft"], selected_hover_color=COLOR_PAIRS["primary_soft"],
            unselected_color=COLOR_PAIRS["surface"], unselected_hover_color=COLOR_PAIRS["button_hover"],
            fg_color=COLOR_PAIRS["surface"], text_color=COLOR_PAIRS["text"],
            text_color_disabled=COLOR_PAIRS["disabled_text"],
        )
        self.view.set("Infrared + OCT")
        self.view.grid(row=0, column=0, sticky="w", padx=LAYOUT.space_sm, pady=6)
        self._build_scan_navigation(toolbar)
        self.image_canvas = ImageCanvas(
            self.content, auto_fit_on_resize=True,
            on_zoom_change=self._update_image_status,
        )
        self.image_canvas.pack(fill="both", expand=True)

    def _build_scan_navigation(self, toolbar):
        row = ctk.CTkFrame(toolbar, fg_color="transparent", corner_radius=0)
        row.grid_columnconfigure((0, 2), uniform="arrows")
        row.grid_columnconfigure(1, weight=1)
        self.prev_btn = AppButton(row, text="", width=38, command=lambda: self._move(-1),
                                  image=load_ctk_image(self, "flat-color-icons--left.png", size=18))
        self.prev_btn.grid(row=0, column=0)
        self.next_btn = AppButton(row, text="", width=38, command=lambda: self._move(1),
                                  image=load_ctk_image(self, "flat-color-icons--right.png", size=18))
        self.next_btn.grid(row=0, column=2)
        HoverToolTip(self.prev_btn, "Previous OCT scan")
        HoverToolTip(self.next_btn, "Next OCT scan")
        center = ctk.CTkFrame(row, fg_color="transparent", corner_radius=0)
        center.grid(row=0, column=1, sticky="ew", padx=LAYOUT.space_lg)
        self.scan_label = ctk.CTkLabel(center, text="No scan selected", font=self._bold, height=16,
                                      anchor="center", text_color=COLOR_PAIRS["text"])
        self.scan_label.pack(fill="x", pady=(0, 2))
        self.slider = ctk.CTkSlider(
            center, width=240, height=14, from_=1, to=2, number_of_steps=1, command=self._slide,
            fg_color=COLOR_PAIRS["border_strong"], progress_color=COLOR_PAIRS["primary"],
            button_color=COLOR_PAIRS["primary"], button_hover_color=COLOR_PAIRS["primary_hover"],
        )
        self.slider.set(1)
        self.slider.pack(fill="x")

        def layout(event):
            # Reserve equal margins so the slider stays centered on the canvas.
            margin = self.view.cget("width") + LAYOUT.space_sm + LAYOUT.space_md
            width = self._reverse_widget_scaling(event.width)
            if width - 2 * margin >= 256:
                row.grid(row=0, column=0, padx=margin, pady=6)
            else:
                row.grid(row=1, column=0, padx=0, pady=(0, 6))

        toolbar.bind("<Configure>", layout, add="+")

    @property
    def _series(self):
        return self.archive.series[self._series_index]

    @property
    def _scan(self):
        return self._series.scans[self._scan_index]

    def _sync_controls(self):
        def enable(widget, condition):
            state = "normal" if condition and not self._busy else "disabled"
            if widget.cget("state") != state:
                widget.configure(state=state)

        loaded = self.archive is not None
        viewable = self._preview is not None
        count = len(self._series.scans) if loaded else 0
        for control in (self.source_entry, self.open_btn, self.refresh_btn, self.home_btn):
            enable(control, True)
        unlocked = loaded and not self._busy
        self.series_tree.state(["!disabled" if unlocked else "disabled"])
        self.series_tree.configure(selectmode="browse" if unlocked else "none")
        enable(self.slider, count > 1)
        enable(self.prev_btn, self._scan_index > 0)
        enable(self.next_btn, self._scan_index < count - 1)
        enable(self.view, viewable and self._preview[1] is not None)
        ready = viewable and self._scan.exportable and self._slide_job is None
        enable(self.convert_btn, ready and self.output is None)
        enable(self.continue_btn, ready and self.output is not None)

    def _result(self, message="", color="muted_text"):
        self.result_label.configure(text=message, text_color=COLOR_PAIRS[color])

    def _run(self, message, work, done, *, writing=False):
        """Run archive indexing and file verification outside Tk's event loop."""
        if self._busy:
            return
        self._busy = True
        self._sync_controls()
        self._result(message)
        events = queue.SimpleQueue()

        def worker():
            try:
                events.put(work())
            except Exception as exc:
                events.put(exc.with_traceback(None))

        thread = threading.Thread(target=worker, daemon=not writing)
        guard = WorkerCompletionGuard(thread)

        def poll():
            self._job = None
            try:
                result = events.get_nowait()
            except queue.Empty:
                if not guard.missing_result():
                    self._job = self.after(40, poll)
                    return
                result = RuntimeError("The operation stopped. Please try again.")
            self._busy = False
            self._result()
            if isinstance(result, Exception):
                self._result(str(result) or "Could not process this file.", "danger")
            else:
                done(result)
            self._sync_controls()

        try:
            thread.start()
        except RuntimeError as exc:
            events.put(exc)
        self._job = self.after(40, poll)

    def _show_source_name(self, path):
        name = path.name
        self.source_label.configure(text=name if len(name) <= 22 else name[:13] + "…" + name[-8:])
        self.source_tooltip.text = str(path)

    def _restore_source_path(self):
        """Restore the address without loading an archive or displaying a scan."""
        saved = self.preferences.get(E2E_PREF_KEY) if self.preferences is not None else None
        if not isinstance(saved, str) or not saved:
            return
        path = Path(saved)
        if not path.is_absolute() or path.suffix.lower() != ".e2e":
            return
        try:
            if path.is_file():
                self.source_path_var.set(str(path))
                self._show_source_name(path)
                self.source_detail.configure(text="Press Enter to open")
                return
        except (OSError, ValueError):
            pass
        self.source_path_var.set(str(existing_directory(path.parent) or self._home_dir))

    def _remember_source_path(self, path):
        if self.preferences is not None and self.preferences.get(E2E_PREF_KEY, "") != path:
            self.preferences.set(E2E_PREF_KEY, path)

    def browse_source(self):
        if self._busy:
            return
        address = normalize_path_input(self.source_path_var.get())
        folder = existing_directory(address)
        if folder is None and address:
            folder = existing_directory(Path(address).parent)
        if folder is None:
            folder = self.archive.path.parent if self.archive else self._home_dir
        path = filedialog.askopenfilename(parent=self, title="Open Heidelberg E2E",
                                          filetypes=[("Heidelberg E2E", "*.e2e *.E2E")],
                                          initialdir=str(folder))
        if path:
            self.open_source(path)

    def _open_source_from_entry(self):
        if self._busy:
            return
        address = normalize_path_input(self.source_path_var.get())
        if existing_directory(address):
            self.browse_source()
            return
        path = Path(address)
        if path.suffix.lower() != ".e2e" or not path.is_file():
            self._result("Enter an existing E2E file or folder path.", "danger")
            self.source_entry.focus_set()
            self.source_entry.select_range(0, "end")
            return
        self.open_source(path, refresh=True)

    def _home_source(self):
        if not self._busy:
            self._reset_source(self._home_dir)
            self._remember_source_path("")
            self._sync_controls()

    def _reset_source(self, path):
        self._cancel_slide()
        self.source_path_var.set(str(path))
        self.archive = self._preview = self.output = None
        self._series_index = self._scan_index = 0
        self.image_canvas.set_image(None)
        self.source_label.configure(text="No E2E selected")
        self.source_tooltip.text = ""
        self.source_detail.configure(text="Use Step 1 for SDB files.")
        self.series_tree.delete(*self.series_tree.get_children())
        self.slider.set(1)
        self.scan_label.configure(text="No scan selected")
        self.status_var.set("Open an E2E to preview its OCT scans.")
        self._result()
        self._notify_image_path_changed()

    def open_source(self, path, *, refresh=False):
        if self._busy:
            return
        path = Path(path).absolute()
        same_file = refresh and self.archive is not None and self.archive.path == path
        stamp = self.archive.stamp if same_file else None
        position = (self._series_index, self._scan_index)
        output = self.output
        self._reset_source(path)

        def loaded(archive):
            unchanged = archive.stamp == stamp
            self._source_ready(archive, position if unchanged else (0, 0))
            if unchanged and self._preview is not None and output is not None and output.is_file():
                self._set_output(output)

        self._run("Reading E2E series…", lambda: open_e2e(path), loaded)

    def _source_ready(self, archive, position):
        self.archive = archive
        groups = archive.series
        total = sum(len(series.scans) for series in groups)
        self._show_source_name(self.archive.path)
        self.source_detail.configure(text=f"{len(groups)} series   ·   {total:,} scan{'s' if total != 1 else ''}")
        for index, group in enumerate(groups):
            self.series_tree.insert("", "end", iid=str(index),
                                    values=(index + 1, group.ids[2], len(group.scans)))
        self.view.set("Infrared + OCT")
        self._notify_image_path_changed()
        self._select(*position)
        if self._preview is not None:
            self._remember_source_path(str(self.archive.path))

    def _reveal_series(self, _event):
        selected = self.series_tree.selection()
        if selected:
            self.series_tree.see(selected[0])

    def _choose_series(self, _event):
        selected = self.series_tree.selection()
        if not selected or self.archive is None or self._busy:
            return
        group = int(selected[0])
        if group != self._series_index:
            self._select(group, 0)

    def _move(self, delta):
        self._select(self._series_index, self._scan_index + delta)

    def _slide(self, value):
        self._cancel_slide()
        index = round(value) - 1
        self.scan_label.configure(text=f"Scan {index + 1} of {len(self._series.scans)}")
        self._slide_job = self.after(45, lambda: self._select(self._series_index, index))
        self._sync_controls()

    def _cancel_slide(self):
        if self._slide_job is not None:
            self.after_cancel(self._slide_job)
            self._slide_job = None

    def _select(self, group, index):
        self._cancel_slide()
        if self._preview is not None and (group, index) == (self._series_index, self._scan_index):
            self._sync_controls()
            return
        self._set_output(None)
        self._preview = None
        self._series_index, self._scan_index = group, index
        item = str(group)
        if self.series_tree.selection() != (item,):
            self.series_tree.selection_set(item)
            self.series_tree.focus(item)
            self.series_tree.see(item)
        count = len(self._series.scans)
        self.slider.configure(to=max(2, count), number_of_steps=max(1, count - 1))
        self.slider.set(index + 1)
        self.scan_label.configure(text=f"Scan {index + 1} of {count}")
        self._result()
        try:
            self._preview = read_e2e_preview(self.archive, self._scan)
        except (OSError, ValueError, MemoryError) as exc:
            self.image_canvas.set_image(None)
            self.status_var.set("Preview unavailable")
            self._result(str(exc) or "Could not load this image.", "danger")
        else:
            if not self._scan.exportable:
                self._result("Preview only. A required infrared or auxiliary image is missing or ambiguous.", "warning")
            if self._preview[1] is None:
                self.view.set("OCT")
            self._render(self.view.get())
        self._sync_controls()

    def _render(self, mode):
        if self._preview is None:
            return
        oct_image, infrared = self._preview
        if mode == "OCT" or infrared is None:
            pixels = oct_image
        elif mode == "Infrared":
            pixels = infrared
        else:
            pixels = _combined_preview(oct_image, infrared)
        self.image_canvas.set_image(pixels)

    def _update_image_status(self, scale):
        if self._preview is None:
            return
        infrared = self._preview[1]
        detail = f"OCT {self._scan.width} × {self._scan.height} px"
        if infrared is not None:
            detail += f"    ·    Infrared {infrared.shape[1]} × {infrared.shape[0]} px"
        self.status_var.set(
            f"Series {self._series.ids[2]}    ·    Scan {self._scan_index + 1}    ·    {detail}    ·    Zoom {scale:.0%}"
        )

    def _save_as(self):
        archive, scan = self.archive, self._scan
        filename = f"{archive.path.stem}_{self._series.ids[2]}_scan{self._scan_index + 1:03d}.sdb"
        path = filedialog.asksaveasfilename(
            parent=self, title="Save a new single-scan SDB", filetypes=[("Heidelberg SDB", "*.sdb")],
            defaultextension=".sdb", initialdir=str(archive.path.parent), initialfile=filename,
            confirmoverwrite=False,
        )
        if path:
            self._run("Writing and verifying SDB…",
                      lambda: export_sdb(archive, scan, path),
                      self._set_output, writing=True)

    def _set_output(self, path: Path | None):
        if self.output != path:
            self.output = path
            self._notify_image_path_changed()

    def _continue(self):
        if self.output is None or not self.output.is_file():
            self._set_output(None)
            self._result("The exported SDB is missing. Convert the scan again.", "danger")
            self._sync_controls()
            return
        self._on_open_sdb(self.output)

    def destroy(self):
        self._cancel_slide()
        if self._job is not None:
            self.after_cancel(self._job)
        super().destroy()
