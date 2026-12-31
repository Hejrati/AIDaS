"""Optional Heidelberg E2E preview and single-scan export before Step 1."""

from __future__ import annotations

import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

import customtkinter as ctk
import numpy as np
from PIL import Image

from aidas.canvas.image_canvas import ImageCanvas
from aidas.ui.canvas_prompt import CanvasPrompt, SourceErrorPrompt
from aidas.ui.components import AppButton, SDB_TAB_NAME
from aidas.ui.path_entry import bind_path_entry
from aidas.ui.theme import COLOR_PAIRS, CONTROLS, SHAPES, TYPOGRAPHY
from aidas.utils.cloud_storage import cloud_read_error, is_cloud_path
from aidas.utils.e2e_converter import E2EArchive, export_sdb, open_e2e, read_e2e_preview
from aidas.utils.filesystem import existing_directory, normalize_path_input
from aidas.utils.ui_layout import LAYOUT
from aidas.utils.ui_utils import HoverToolTip, SidebarStepFrame, directory_row, load_ctk_image
from aidas.utils.worker_polling import WorkerCompletionGuard


E2E_PREF_KEY = "pre_analysis_last_e2e_path"
E2E_OPEN_HINT = "Choose a folder containing E2E files. For SDB folders, use Step 1."


def _e2e_files(folder: Path) -> tuple[Path, ...]:
    """List just the selected folder. Only the active archive is indexed."""
    with os.scandir(folder) as entries:
        files = [folder / item.name for item in entries
                 if item.name.lower().endswith(".e2e") and item.is_file()]
    return tuple(sorted(files, key=lambda path: (path.name.casefold(), path.name)))


def _fit_infrared(infrared: np.ndarray, width: int) -> np.ndarray:
    """Prepare the infrared portion of the combined view at the OCT width."""
    if infrared.shape[1] > width:
        height = max(1, round(infrared.shape[0] * width / infrared.shape[1]))
        return np.asarray(Image.fromarray(infrared).resize((width, height), Image.Resampling.LANCZOS))
    if infrared.shape[1] < width:
        pad = width - infrared.shape[1]
        return np.pad(infrared, ((0, 0), (pad // 2, pad - pad // 2)))
    return infrared


def _combined_preview(oct_image: np.ndarray, fitted_infrared: np.ndarray) -> np.ndarray:
    """Compose the infrared and OCT views with a six-pixel black separator."""
    # Use the same unsigned min/max display range as the Step 1 canvas.
    display = oct_image.astype(np.float32)
    display -= display.min()
    display *= 255 / max(1, float(display.max()))
    # Convert into the final buffer so scrolling through a series doesn't
    # allocate a separate byte copy of each OCT image.
    infrared_height = fitted_infrared.shape[0]
    oct_start = infrared_height + 6
    preview = np.empty((oct_start + oct_image.shape[0], oct_image.shape[1]), dtype=np.uint8)
    preview[:infrared_height] = fitted_infrared
    preview[infrared_height:oct_start] = 0
    preview[oct_start:] = display
    return preview


class _ScanSlider(ctk.CTkSlider):
    """Keep the grabbed point on the round thumb under the pointer."""

    _grab_offset = 0.0

    def _clicked(self, event):
        if self.cget("state") != "normal":
            return
        # CTk draws the thumb's center one radius inside each end of the track.
        # Using the full width for input would jump several scans on mouse-down.
        radius = self._canvas.winfo_height() / 2
        travel = max(1, self._canvas.winfo_width() - 2 * radius)
        if event.type == tk.EventType.ButtonPress:
            offset = event.x - (radius + self._value * travel)
            self._grab_offset = offset if abs(offset) <= radius else 0.0
        self._update_value((event.x - radius - self._grab_offset) / travel)


class PreAnalysisFrame(SidebarStepFrame):
    """Browse E2E series and write a verified, single-scan SDB."""

    def __init__(self, parent, *, on_open_sdb, preferences=None):
        super().__init__(parent)
        self._on_open_sdb = on_open_sdb
        self.preferences = preferences
        self._files: tuple[Path, ...] = ()
        self._file_path: Path | None = None
        self.archive: E2EArchive | None = None
        self.output: Path | None = None
        self._series_index = self._scan_index = 0
        self._preview = None
        self._fitted_infrared = None
        self._sdb_prompt = None
        self._busy = False
        self._job = None
        self._slide_job = None
        self._pending_scan = None
        self._slider_held = False
        self._body_font = ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.body_size)
        self._bold = ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.body_size,
                               weight=TYPOGRAPHY.semibold_weight)
        self.status_var = tk.StringVar(self, value=E2E_OPEN_HINT)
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
        self._folder = self._home_dir
        self.source_path_var = tk.StringVar(self, value=str(self._folder))
        source, self.source_entry, buttons = directory_row(
            selection, self, self.source_path_var, self.browse_folder,
            refresh_command=self._open_source_from_entry, home_command=self._home_source,
            browse_tooltip="Choose a folder containing E2E files",
            refresh_tooltip="Refresh the folder and reload the selected E2E",
            home_tooltip=f"Return to {self._home_dir}",
        )
        self.source_entry.configure(width=40)
        bind_path_entry(self.source_entry, self._open_source_from_entry)
        HoverToolTip(self.source_entry, "Enter a folder, E2E or SDB path and press Enter.")
        source.pack(fill="x", pady=(LAYOUT.space_sm, 0))
        self.open_btn = buttons["browse"]
        self.refresh_btn = buttons["refresh"]
        self.home_btn = buttons["home"]

        _, self.file_count = self._list_heading(selection, "E2E files in folder")
        self.file_tree = self._scrollable_tree(selection, ("filename",), show="", height=3)
        self.file_tree.column("filename", width=160, minwidth=80, stretch=True, anchor="w")
        self.file_tree.bind("<<TreeviewSelect>>", self._choose_file)

        self.source_label, self.source_detail = self._list_heading(selection, "Series and scans")
        self.source_tooltip = HoverToolTip(self.source_label, "")
        self.series_tree = self._scrollable_tree(selection, ("scans", "size"), show="tree headings", height=4)
        for column, title, width in (("#0", "Series ID", 116), ("scans", "Scans", 56), ("size", "OCT size (px)", 96)):
            self.series_tree.heading(column, text=title, anchor="center")
            self.series_tree.column(column, width=width, minwidth=80 if column == "#0" else width,
                                    stretch=column == "#0", anchor="w" if column == "#0" else "center")
        self.series_tree.bind("<Configure>", self._fit_series_columns, add="+")
        self.series_tree.bind("<<TreeviewSelect>>", self._choose_series)
        self.series_tree.bind("<<TreeviewOpen>>", self._series_toggled)
        self.series_tree.bind("<<TreeviewClose>>", self._series_toggled)
        HoverToolTip(self.series_tree, "Expand a series to choose a scan, or use the slider above the image.")

        footer = self.add_sidebar_footer()
        self.result_label = ctk.CTkLabel(
            footer, text="", anchor="w", justify="left", height=20, wraplength=300,
            font=self._body_font, text_color=COLOR_PAIRS["muted_text"],
        )
        self.result_label.pack(fill="x", padx=2)
        self.convert_btn = AppButton(footer, text="Convert to SDB…", variant="success",
                                     image=load_ctk_image(self, "ic--baseline-save.png", size=18),
                                     command=self._save_as)
        self.convert_btn.pack(fill="x", padx=2, pady=(LAYOUT.space_xs, 0))
        self.continue_btn = AppButton(footer, text="Go to Step 1", variant="success",
                                      image=load_ctk_image(self, "flat-color-icons--right.png", size=20),
                                      command=self._continue)
        self.pack_footer_action(self.continue_btn)

    def _list_heading(self, parent, title):
        row = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
        row.pack(fill="x", pady=(LAYOUT.space_md, LAYOUT.space_xs))
        label = ctk.CTkLabel(row, text=title, height=18, anchor="w",
                             font=self._bold, text_color=COLOR_PAIRS["text"])
        detail = ctk.CTkLabel(row, text="", height=18, anchor="e",
                              font=self._body_font, text_color=COLOR_PAIRS["muted_text"])
        row.grid_columnconfigure(0, weight=1)
        label.grid(row=0, column=0, sticky="w")
        detail.grid(row=0, column=1, sticky="e", padx=(LAYOUT.space_sm, 0))

        def layout(_event):
            gap = self._apply_widget_scaling(LAYOUT.space_sm)
            stacked = label.winfo_reqwidth() + gap + detail.winfo_reqwidth() > row.winfo_width()
            if stacked != bool(detail.grid_info()["row"]):
                if stacked:
                    detail.grid(row=1, column=0, sticky="w", padx=0)
                else:
                    detail.grid(row=0, column=1, sticky="e", padx=(LAYOUT.space_sm, 0))

        row.bind("<Configure>", layout, add="+")
        detail.bind("<Configure>", layout, add="+")
        return label, detail

    def _fit_series_columns(self, event):
        # The canvas status bar also shows the OCT size. Keep scan names readable first.
        columns = ("scans", "size") if event.width >= 270 else ("scans",)
        if self.series_tree.cget("displaycolumns") != columns:
            self.series_tree.configure(displaycolumns=columns)
            fixed = sum(self.series_tree.column(key, "width") for key in columns)
            self.series_tree.column("#0", width=max(80, event.width - fixed - 4))

    @staticmethod
    def _scrollable_tree(parent, columns, *, show, height):
        container = ttk.Frame(parent)
        container.pack(fill="both", expand=True)
        tree = ttk.Treeview(container, columns=columns, show=show, selectmode="browse",
                            height=height, style="E2ESeries.Treeview")
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)

        def reveal_selection(_event):
            selected = tree.selection()
            if selected:
                tree.see(selected[0])

        tree.bind("<Configure>", reveal_selection)
        return tree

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
        self.slider = _ScanSlider(
            center, width=240, height=14, button_length=0, from_=1, to=2, number_of_steps=1, command=self._slide,
            fg_color=COLOR_PAIRS["border_strong"], progress_color=COLOR_PAIRS["primary"],
            button_color=COLOR_PAIRS["primary"], button_hover_color=COLOR_PAIRS["primary_hover"],
        )
        # CTk also uses the track radius to keep the thumb inside both endpoints.
        self.slider._aidas_preserve_corner_radius = True
        self.slider.set(1)
        self.slider.bind("<ButtonPress-1>", self._start_slide, add="+")
        self.slider.bind("<ButtonRelease-1>", self._end_slide, add="+")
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
        for tree, available in ((self.file_tree, bool(self._files)), (self.series_tree, loaded)):
            unlocked = available and not self._busy
            if tree.instate(["!disabled"]) != unlocked:
                tree.state(["!disabled" if unlocked else "disabled"])
                tree.configure(selectmode="browse" if unlocked else "none")
        enable(self.slider, count > 1)
        enable(self.prev_btn, self._scan_index > 0)
        enable(self.next_btn, self._scan_index < count - 1)
        enable(self.view, viewable and self._preview[1] is not None)
        ready = viewable and self._scan.exportable and not self._slider_held and self._slide_job is None
        enable(self.convert_btn, ready and self.output is None)
        enable(self.continue_btn, ready and self.output is not None)

    def _result(self, message="", color="muted_text"):
        self.result_label.configure(text=message, text_color=COLOR_PAIRS[color])

    def _run(self, message, work, done, *, writing=False, source=None, folder=False):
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
            try:
                if isinstance(result, Exception):
                    if source is None:
                        self._result(str(result) or "Could not process this file.", "danger")
                    else:
                        self._open_failed(source, result, folder=folder)
                else:
                    done(result)
            finally:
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
        """Restore the last folder without opening a patient image on startup."""
        saved = self.preferences.get(E2E_PREF_KEY) if self.preferences is not None else None
        if not isinstance(saved, str) or not saved:
            return
        path = Path(saved)
        if not path.is_absolute():
            return
        folder = existing_directory(path)
        if folder is None and path.suffix.lower() == ".e2e":
            # Remember which row to select when the folder is reopened.
            folder = existing_directory(path.parent)
            if folder is not None:
                self._file_path = folder / path.name
        if folder is not None:
            self._folder = folder
            self.source_path_var.set(str(folder))
            self.status_var.set("Press Enter or Refresh to reopen the saved E2E folder.")

    def _remember_source_path(self, path):
        if self.preferences is not None and self.preferences.get(E2E_PREF_KEY, "") != path:
            self.preferences.set(E2E_PREF_KEY, path)

    def _initial_folder(self):
        address = normalize_path_input(self.source_path_var.get())
        return (existing_directory(address)
                or (existing_directory(Path(address).parent) if address else None)
                or self._folder)

    def browse_folder(self):
        if self._busy or self._sdb_prompt is not None:
            return
        directory = filedialog.askdirectory(
            parent=self, title="Select a folder containing E2E files",
            initialdir=str(self._initial_folder()), mustexist=True,
        )
        if directory:
            self.open_folder(directory)

    def browse_source(self):
        """Retain direct file access from the File menu and error prompts."""
        if self._busy or self._sdb_prompt is not None:
            return
        path = filedialog.askopenfilename(
            parent=self, title="Open Heidelberg E2E or SDB",
            filetypes=[("Heidelberg E2E and SDB", "*.e2e *.E2E *.sdb *.SDB"),
                       ("Heidelberg E2E", "*.e2e *.E2E"), ("Heidelberg SDB", "*.sdb *.SDB")],
            initialdir=str(self._initial_folder()),
        )
        if path:
            self.open_source(path)

    def _open_source_from_entry(self):
        if self._busy or self._sdb_prompt is not None:
            return
        address = normalize_path_input(self.source_path_var.get())
        directory = existing_directory(address)
        if directory is not None:
            self.open_folder(directory)
        else:
            self.open_source(Path(address), refresh=True)

    def open_folder(self, directory, *, selected=None, refresh=True):
        """List E2Es in a worker, then index only the selected archive."""
        if self._busy or self._sdb_prompt is not None:
            return
        folder = Path(directory).absolute()
        if is_cloud_path(folder):
            self._require_local_copy(folder, folder=True)
            return
        preferred = selected or self._file_path

        def listed(files):
            self._folder = folder
            self.source_path_var.set(str(folder))
            self._set_files(files)
            if selected is not None and selected not in files:
                self._clear_preview()
                self._file_path = None
                self._open_failed(selected, FileNotFoundError())
            elif not files:
                self._clear_preview()
                self._file_path = None
                self._remember_source_path(str(folder))
                self.status_var.set("No E2E files in this folder. Choose another folder or use Step 1 for SDB files.")
            else:
                index = files.index(preferred) if preferred in files else 0
                self._load_file(index, refresh=refresh)

        self._run("Looking for E2E files…", lambda: _e2e_files(folder), listed, source=folder, folder=True)

    def _set_files(self, files):
        self._files = files
        self.file_tree.delete(*self.file_tree.get_children())
        for index, path in enumerate(files):
            self.file_tree.insert("", "end", iid=str(index), values=(path.name,))
        self.file_count.configure(text=f"{len(files):,} file{'s' if len(files) != 1 else ''}")

    def _choose_file(self, _event=None):
        selection = self.file_tree.selection()
        if self._busy or not selection:
            return
        index = int(selection[0])
        if self._files[index] != self._file_path:
            self._load_file(index)

    def _home_source(self):
        if not self._busy:
            self._folder = self._home_dir
            self._file_path = None
            self.source_path_var.set(str(self._folder))
            self._set_files(())
            self._clear_preview()
            self._remember_source_path("")
            self._sync_controls()

    def _clear_preview(self):
        """Detach every scan and output from the previous file before reading another."""
        self._cancel_slide()
        self._slider_held = False
        self._fitted_infrared = None
        self.archive = self._preview = self.output = None
        self._series_index = self._scan_index = 0
        self.image_canvas.set_image(None)
        self.source_label.configure(text="Series and scans")
        self.source_tooltip.text = ""
        self.source_detail.configure(text="")
        self.series_tree.delete(*self.series_tree.get_children())
        self.slider.set(1)
        self.scan_label.configure(text="No scan selected")
        self.status_var.set(E2E_OPEN_HINT)
        self._result()
        self._notify_image_path_changed()

    def _offer_sdb(self, path):
        """Keep the E2E session intact until the user chooses where to go."""
        def dismiss():
            self._sdb_prompt.destroy()
            self._sdb_prompt = None

        def open_sdb():
            dismiss()
            if not path.is_file():
                self._result("The selected SDB is no longer available. Choose the file again.", "danger")
                return
            self._on_open_sdb(path)

        self._sdb_prompt = CanvasPrompt(
            self.image_canvas, title=f"Open in {SDB_TAB_NAME}?",
            message="This file is already in SDB format. Use the second tab to review and crop it without conversion.",
            details=path.name, confirm_text=f"1 {SDB_TAB_NAME}", on_confirm=open_sdb, on_cancel=dismiss,
        )
        self._sdb_prompt.cancel_btn.set_variant("danger")

    def _open_failed(self, path, error, *, folder=False):
        """Keep a read failure visible instead of leaving an unexplained blank canvas."""
        if cloud_read_error(error):
            self._require_local_copy(path, folder=folder)
            return
        kind = "folder" if folder else "file"
        if folder:
            self.source_path_var.set(str(self._folder))
        reason = str(error) or f"The {kind} could not be read. Check the {kind} and try again."
        if isinstance(error, PermissionError):
            reason = f"Access denied. Check that you have permission to read the {kind} and close any app locking it."
        elif isinstance(error, FileNotFoundError):
            reason = f"The selected {kind} is no longer available. Check its location and choose it again."
        self._result(reason, "danger")
        self.status_var.set(f"Could not open the selected {kind}.")
        SourceErrorPrompt(self.image_canvas, path, browse=self.browse_folder if folder else self.browse_source,
                          folder=folder, reason=reason)

    def _require_local_copy(self, path, *, folder=False):
        self.source_path_var.set(str(self._folder))
        self._result("Choose a local copy outside cloud storage.", "danger")
        SourceErrorPrompt(self.image_canvas, path, browse=self.browse_folder if folder else self.browse_source,
                          folder=folder, cloud=True)

    def open_source(self, path, *, refresh=False):
        if self._busy or self._sdb_prompt is not None:
            return
        path = Path(path).absolute()
        suffix = path.suffix.lower()
        supported = suffix in {".e2e", ".sdb"}
        if supported and is_cloud_path(path):
            self._require_local_copy(path)
            return
        try:
            valid = supported and path.is_file()
        except OSError as exc:
            self._open_failed(path, exc)
            return
        if not valid:
            if supported and not refresh:
                self._open_failed(path, FileNotFoundError())
                return
            self._result("Enter an existing E2E folder or the full path to an E2E or SDB file.", "danger")
            self.source_entry.focus_set()
            self.source_entry.select_range(0, "end")
            return
        if suffix == ".sdb":
            self.source_path_var.set(str(self._folder))
            self._offer_sdb(path)
            return
        self.open_folder(path.parent, selected=path, refresh=refresh)

    def _load_file(self, index, *, refresh=False):
        path = self._files[index]
        same_file = refresh and self.archive is not None and self.archive.path == path
        stamp = self.archive.stamp if same_file else None
        position = (self._series_index, self._scan_index)
        expanded = {row for row in self.series_tree.get_children() if self.series_tree.item(row, "open")}
        output = self.output
        self._file_path = path
        self._clear_preview()
        self.source_path_var.set(str(self._folder))
        self._show_source_name(path)
        item = str(index)
        if self.file_tree.selection() != (item,):
            self.file_tree.selection_set(item)
        self.file_tree.focus(item)
        self.file_tree.see(item)
        if is_cloud_path(path):
            self._require_local_copy(path)
            self._sync_controls()
            return

        def loaded(archive):
            unchanged = archive.stamp == stamp
            self._source_ready(archive, position if unchanged else (0, 0), expanded if unchanged else None)
            if unchanged and self._preview is not None and output is not None and output.is_file():
                self._set_output(output)

        self._run("Reading E2E series…", lambda: open_e2e(path), loaded, source=path)

    def _source_ready(self, archive, position, expanded):
        self.archive = archive
        groups = archive.series
        total = sum(len(series.scans) for series in groups)
        self.source_detail.configure(text=f"{len(groups)} series   ·   {total:,} scan{'s' if total != 1 else ''}")
        for index, group in enumerate(groups):
            sizes = [f"{scan.width} × {scan.height}" for scan in group.scans]
            size = sizes[0] if len(set(sizes)) == 1 else "Varies"
            show_scans = len(groups) == 1 if expanded is None else str(index) in expanded
            parent = self.series_tree.insert("", "end", iid=str(index), text=str(group.ids[2]),
                                             values=(len(group.scans), size), open=show_scans)
            for scan_index, size in enumerate(sizes):
                self.series_tree.insert(parent, "end", iid=f"{index}:{scan_index}",
                                        text=f"Scan {scan_index + 1}", values=("", size))
        self.view.set("Infrared + OCT")
        self._notify_image_path_changed()
        self._select(*position)
        if self._preview is not None:
            self._remember_source_path(str(self.archive.path))

    def _series_toggled(self, _event):
        # Tk sends TreeviewOpen just before it expands the row.
        self.after_idle(self._sync_scan_row)

    def _sync_scan_row(self):
        if self.archive is None:
            return
        item = str(self._series_index)
        if self.series_tree.item(item, "open"):
            item = f"{item}:{self._scan_index}"
        if self.series_tree.selection() != (item,):
            self.series_tree.selection_set(item)
            self.series_tree.focus(item)
            self.series_tree.see(item)

    def _choose_series(self, _event):
        selected = self.series_tree.selection()
        if not selected or self.archive is None or self._busy:
            return
        parent, _, scan = selected[0].partition(":")
        group = int(parent)
        index = int(scan) if scan else 0
        if group != self._series_index or (scan and index != self._scan_index):
            self._select(group, index)

    def _move(self, delta):
        self._select(self._series_index, self._scan_index + delta)

    def _start_slide(self, _event):
        if self.slider.cget("state") == "normal":
            self._slider_held = True
            self._sync_controls()

    def _slide(self, value):
        if self._busy or self.archive is None:
            return
        index = round(value) - 1
        if self._slide_job is None and self._preview is not None and index == self._scan_index:
            return
        # Motion can arrive faster than a frame can be drawn. Replace the target,
        # never restart the timer or queue a backlog of intermediate scans.
        self._pending_scan = index
        if self._slide_job is None:
            self._slide_job = self.after(0, self._apply_slide)
            if not self._slider_held:
                self._sync_controls()

    def _apply_slide(self):
        self._slide_job = None
        self._select(self._series_index, self._pending_scan)
        if self._slider_held:
            # Give Tk a chance to paint even during an uninterrupted stream of
            # motion events. Only flush drawing, without dispatching more input.
            self.update_idletasks()

    def _end_slide(self, _event):
        self._slider_held = False
        if self._slide_job is not None:
            self._select(self._series_index, self._pending_scan)
        else:
            self._sync_controls()

    def _cancel_slide(self):
        if self._slide_job is not None:
            self.after_cancel(self._slide_job)
            self._slide_job = None
        self._pending_scan = None

    def _select(self, group, index):
        self._cancel_slide()
        if self._preview is not None and (group, index) == (self._series_index, self._scan_index):
            self._sync_controls()
            return
        # A volume typically shares one IR record. Only reuse the exact record
        # from the current archive, since individual slices can have their own.
        scan = self.archive.series[group].scans[index]
        same_series = self._preview is not None and group == self._series_index
        infrared = None
        if same_series and scan.companions[0] is self._scan.companions[0]:
            infrared = self._preview[1]
        if infrared is None or self._scan.width != scan.width:
            self._fitted_infrared = None
        self._set_output(None)
        self._preview = None
        self._series_index, self._scan_index = group, index
        self._sync_scan_row()
        count = len(self._series.scans)
        if self.slider.cget("to") != max(2, count):
            self.slider.configure(to=max(2, count), number_of_steps=max(1, count - 1))
        if self.slider.get() != index + 1:
            self.slider.set(index + 1)
        self.scan_label.configure(text=f"Scan {index + 1} of {count}")
        if self.result_label.cget("text"):
            self._result()
        try:
            oct_image, loaded_ir = read_e2e_preview(self.archive, scan, include_infrared=infrared is None)
            self._preview = (oct_image, loaded_ir if infrared is None else infrared)
            if not self._scan.exportable:
                self._result("Preview only. A required infrared or auxiliary image is missing or ambiguous.", "warning")
            if self._preview[1] is None:
                self.view.set("OCT")
            self._render(self.view.get(), preserve_view=same_series)
        except (OSError, ValueError, MemoryError, tk.TclError) as exc:
            self._preview = self._fitted_infrared = None
            self._slider_held = False
            self.image_canvas.set_image(None)
            self._open_failed(self.archive.path, exc)
        self._sync_controls()

    def _render(self, mode, *, preserve_view=False):
        if self._preview is None:
            return
        oct_image, infrared = self._preview
        if mode == "OCT" or infrared is None:
            pixels = oct_image
        elif mode == "Infrared":
            if preserve_view and self.image_canvas.get_image() is infrared:
                self._update_image_status(self.image_canvas.get_zoom())
                return
            pixels = infrared
        else:
            if self._fitted_infrared is None:
                self._fitted_infrared = _fit_infrared(infrared, oct_image.shape[1])
            pixels = _combined_preview(oct_image, self._fitted_infrared)
        self.image_canvas.set_image(pixels, preserve_view=preserve_view)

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
