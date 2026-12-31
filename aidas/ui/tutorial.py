"""In-app tutorial for optional E2E pre-analysis and the five analysis steps."""

from __future__ import annotations

from collections import OrderedDict
import math
import tkinter as tk
from typing import Callable

import customtkinter as ctk

from aidas.core.display import work_area_bounds
from aidas.ui.components import AppButton
from aidas.ui.rendering import finish_deferred_rendering
from aidas.ui.scrolling import DeferredScrollableFrame as _TutorialScrollableFrame
from aidas.ui.theme import (
    COLOR_PAIRS,
    SHAPES,
    TYPOGRAPHY,
)
from aidas.ui.tutorial_content import (
    OVERVIEW_CARDS,
    TUTORIAL_PAGES,
    StagePointGroups as StagePointGroups,
    TutorialPage,
    tutorial_page_index_for_step,
)
from aidas.ui.windowing import (
    centered_logical_geometry,
    logical_window_size,
    physical_window_size,
    synchronize_window_chrome,
)
from aidas.utils.ui_utils import apply_app_icon_to


class _TextMeasurements:
    """Cache Tk's complete text layout without measuring individual words."""

    MAX_HEIGHTS = 64

    def __init__(self, font: ctk.CTkFont, master: tk.Misc, *, scaling: float = 1.0) -> None:
        # An unmanaged native label computes requested geometry immediately.
        # It never paints or participates in the visible layout, and its parent
        # destroys it with the tutorial. Match CTk's actual scaled font so pixel
        # rounding cannot change line breaks on high-DPI displays.
        self._scaling = scaling
        self._label = tk.Label(
            master, font=font.create_scaled_tuple(scaling),
            borderwidth=0, highlightthickness=0, padx=0, pady=0,
        )
        self._heights: OrderedDict[tuple[tuple[str, ...], int], int] = OrderedDict()

    def copy_height(self, font: ctk.CTkFont, copies: tuple[str, ...], width: int) -> int:
        key = (copies, width)
        if key in self._heights:
            self._heights.move_to_end(key)
            return self._heights[key]
        self._label.configure(
            font=font.create_scaled_tuple(self._scaling),
            wraplength=width * self._scaling,
        )
        height = 0
        for copy in copies:
            self._label.configure(text=copy)
            height = max(height, self._label.winfo_reqheight())
        height = math.ceil(height / self._scaling) + 8
        self._heights[key] = height
        if len(self._heights) > self.MAX_HEIGHTS:
            self._heights.popitem(last=False)
        return height


class _WorkflowOverviewMap(ctk.CTkFrame):
    """Static responsive map of the AIDaS workflow starting at Step 0."""

    TWO_COLUMN_BREAKPOINT = 480
    STEP_CARDS = OVERVIEW_CARDS

    def __init__(self, master, *, available_width: int = 650) -> None:
        super().__init__(
            master,
            fg_color=COLOR_PAIRS["surface_subtle"],
            corner_radius=SHAPES.corner_radius_lg,
            border_width=SHAPES.border_width,
            border_color=COLOR_PAIRS["border"],
        )
        self._layout: str | None = None
        self._available_width: int | None = None
        self._cards: list[ctk.CTkFrame] = []
        self._summary_labels: list[ctk.CTkLabel] = []
        self.grid_columnconfigure(0, weight=1)
        self.card_host = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        self.card_host.grid(row=0, column=0, sticky="ew", padx=10, pady=10)

        for step_index, (title, summary, strong_color, soft_color) in enumerate(self.STEP_CARDS):
            card = ctk.CTkFrame(
                self.card_host,
                width=1,
                fg_color=COLOR_PAIRS["surface"],
                corner_radius=SHAPES.corner_radius_md,
                border_width=SHAPES.border_width,
                border_color=COLOR_PAIRS[strong_color],
            )
            card.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(
                card,
                text=f"{step_index:02d}",
                width=38,
                height=38,
                corner_radius=SHAPES.corner_radius_sm,
                fg_color=COLOR_PAIRS[soft_color],
                text_color=COLOR_PAIRS[strong_color],
                font=ctk.CTkFont(
                    family=TYPOGRAPHY.family,
                    size=TYPOGRAPHY.subtitle_size,
                    weight=TYPOGRAPHY.bold_weight,
                ),
            ).grid(row=0, column=0, sticky="nw", padx=(10, 8), pady=(10, 4))
            ctk.CTkLabel(
                card,
                text=f"STEP {step_index}\n{title}",
                anchor="w",
                justify="left",
                text_color=COLOR_PAIRS[strong_color],
                font=ctk.CTkFont(
                    family=TYPOGRAPHY.family,
                    size=TYPOGRAPHY.caption_size,
                    weight=TYPOGRAPHY.bold_weight,
                ),
            ).grid(row=0, column=1, sticky="ew", padx=(0, 10), pady=(9, 4))
            summary_label = ctk.CTkLabel(
                card,
                text=summary,
                anchor="nw",
                justify="left",
                wraplength=150,
                text_color=COLOR_PAIRS["text"],
                font=ctk.CTkFont(
                    family=TYPOGRAPHY.family,
                    size=TYPOGRAPHY.body_size,
                ),
            )
            summary_label.grid(
                row=1,
                column=0,
                columnspan=2,
                sticky="nsew",
                padx=10,
                pady=(2, 10),
            )
            self._cards.append(card)
            self._summary_labels.append(summary_label)

        self.set_available_width(available_width)

    def set_available_width(self, logical_width: int) -> None:
        """Lay out workflow step cards without introducing horizontal overflow."""

        logical_width = max(220, int(logical_width))
        if logical_width == self._available_width:
            return
        self._available_width = logical_width
        layout = "grid" if logical_width >= self.TWO_COLUMN_BREAKPOINT else "vertical"
        columns = 2 if layout == "grid" else 1
        if layout != self._layout:
            for card in self._cards:
                card.grid_forget()
            for column in range(2):
                self.card_host.grid_columnconfigure(
                    column,
                    weight=1 if column < columns else 0,
                    minsize=0,
                    uniform="overview_step" if columns == 2 else "",
                )
            for index, card in enumerate(self._cards):
                row, column = divmod(index, columns)
                card.grid(row=row, column=column, sticky="nsew", padx=3, pady=3)
            self._layout = layout

        card_width = max(110, (logical_width - 34) // columns)
        wraplength = max(90, card_width - 20)
        for label in self._summary_labels:
            label.configure(wraplength=wraplength)

    @staticmethod
    def stop() -> None:
        """Match the guide lifecycle contract; no timer exists."""


class _WorkflowPipeline(ctk.CTkFrame):
    """Immediate, reader-controlled instructions with a fixed set of reusable rows."""

    SECTIONS = ("1  Prepare", "2  Run & review", "3  Save & continue", "Details")

    def __init__(
        self, master, summaries: tuple[str, str, str],
        stage_points: StagePointGroups, completion_check: str,
        tips: tuple[str, ...] = (), *, available_width: int = 650,
    ) -> None:
        super().__init__(master, fg_color="transparent", corner_radius=0)
        self._available_width = None
        self._section = 0
        self._summaries = summaries
        self._stage_points = stage_points
        self._completion_check = completion_check
        self._tips = tips
        self._body_labels = []
        self._text_measurements = {}
        self._section_values = self.SECTIONS
        self.sections = ctk.CTkSegmentedButton(
            self, values=self.SECTIONS, command=self._section_selected,
            height=38, font=ctk.CTkFont(family=TYPOGRAPHY.family, size=13),
            selected_color=COLOR_PAIRS["primary_soft"],
            selected_hover_color=COLOR_PAIRS["primary_soft"],
            unselected_color=COLOR_PAIRS["surface"],
            unselected_hover_color=COLOR_PAIRS["primary_soft"],
            fg_color=COLOR_PAIRS["surface"],
            text_color=COLOR_PAIRS["text"],
        )
        self.sections.pack(fill="x", pady=(0, 16))
        self.summary = ctk.CTkLabel(
            self, text="", anchor="w", justify="left",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=15, weight="bold"),
        )
        self.summary.pack(fill="x", pady=(0, 10))
        self._body_labels.append((self.summary, 8))
        self.rows = []
        self._badges = []
        # Reuse these rows across sections and pages; avoid repeated widget creation.
        for index in range(max(4, len(tips), *(len(group) for group in stage_points))):
            row = ctk.CTkFrame(self, fg_color=COLOR_PAIRS["surface"], corner_radius=8)
            row.grid_columnconfigure(1, weight=1)
            row.grid_propagate(False)
            row.pack(fill="x", pady=3)
            badge = ctk.CTkLabel(
                row, text=str(index + 1), width=26, height=26, corner_radius=13,
                fg_color=COLOR_PAIRS["primary_soft"], text_color=COLOR_PAIRS["primary"],
                font=ctk.CTkFont(family=TYPOGRAPHY.family, size=13, weight="bold"),
            )
            badge.grid(row=0, column=0, sticky="nw", padx=(12, 10), pady=12)
            label = ctk.CTkLabel(
                row, text="", anchor="nw", justify="left",
                text_color=COLOR_PAIRS["text"],
                font=ctk.CTkFont(family=TYPOGRAPHY.family, size=14),
            )
            label.grid(row=0, column=1, sticky="ew", padx=(0, 14), pady=12)
            self._body_labels.append((label, 80))
            self.rows.append((row, label))
            self._badges.append(badge)
        self.ready = ctk.CTkFrame(
            self, fg_color=COLOR_PAIRS["success_soft"], corner_radius=8,
        )
        self.ready.pack(fill="x", pady=(14, 2))
        ctk.CTkLabel(
            self.ready, text="READY TO CONTINUE WHEN", anchor="w",
            text_color=COLOR_PAIRS["success"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=12, weight="bold"),
        ).pack(fill="x", padx=14, pady=(10, 2))
        self.completion = ctk.CTkLabel(
            self.ready, text=completion_check, anchor="w", justify="left",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=13),
        )
        self.completion.pack(fill="x", padx=14, pady=(0, 12))
        self._body_labels.append((self.completion, 40))
        self.set_available_width(available_width)
        self.sections.set(self.sections.cget("values")[0])
        self._select_section(self.SECTIONS[0])

    def _select_section(self, value: str) -> None:
        self._section = self.SECTIONS.index(value)
        details = self._section == 3
        points = self._tips if details else self._stage_points[self._section]
        summary = "Tips & technical details" if details else self._summaries[self._section]
        if self.summary.cget("text") != summary:
            self.summary.configure(text=summary)
        for index, (row, label) in enumerate(self.rows):
            text = points[index] if index < len(points) else ""
            if label.cget("text") != text:
                label.configure(text=text)
            if index >= len(points):
                if row.winfo_manager():
                    row.pack_forget()
            elif not row.winfo_manager():
                row.pack(fill="x", pady=3, before=self.ready)
        self.winfo_toplevel().event_generate("<<TutorialSectionChanged>>")

    def _section_selected(self, value: str) -> None:
        index = self._section_values.index(value)
        if index != self._section:
            self._select_section(self.SECTIONS[index])

    def replace_content(self, summaries, stage_points, completion_check, tips) -> bool:
        required = max(len(tips), *(len(group) for group in stage_points))
        if required > len(self.rows):
            return False
        self._summaries = summaries
        self._stage_points = stage_points
        self._tips = tips
        self._completion_check = completion_check
        self.completion.configure(text=completion_check)
        self.sections.set(self.sections.cget("values")[0])
        self._select_section(self.SECTIONS[0])
        return True

    def set_available_width(self, logical_width: int) -> None:
        width = max(180, int(logical_width))
        if width == self._available_width:
            return
        self._available_width = width
        for label, inset in self._body_labels:
            label.configure(wraplength=max(100, width - inset))
        self._size_template(width)
        # Keep all section controls reachable on narrow/high-DPI displays.
        values = self.SECTIONS if width >= 540 else ("Prepare", "Run", "Save", "Details")
        if values != self._section_values:
            self._section_values = values
            self.sections.configure(values=values)
            self.sections.set(values[self._section])

    @staticmethod
    def _copy_height(label, copies, width: int, *, measurements=None) -> int:
        """Reserve space for all pages without repeating native word measurements."""

        font = label.cget("font")
        if measurements is None:
            measurements = label.__dict__.setdefault("_tutorial_text_measurements", {})
        # Equal font descriptions can share metrics, including the four body rows.
        # Re-read the description so font changes invalidate cached measurements.
        scaling = label._get_widget_scaling()
        signature = (font.cget("size"), tuple(sorted(font.actual().items())), scaling)
        if signature not in measurements:
            measurements[signature] = _TextMeasurements(font, label, scaling=scaling)
        return measurements[signature].copy_height(font, tuple(copies), width)

    def _size_template(self, width: int) -> None:
        pages = TUTORIAL_PAGES[1:]
        summary_height = self._copy_height(
            self.summary,
            [copy for page in pages for copy in page.summaries] + ["Tips & technical details"],
            max(100, width - 8),
            measurements=self._text_measurements,
        )
        if self.summary.cget("height") != summary_height:
            self.summary.configure(height=summary_height)
        for index, (row, label) in enumerate(self.rows):
            copies = [
                group[index]
                for page in pages
                for group in (*page.stage_points, page.tips)
                if index < len(group)
            ]
            text_height = self._copy_height(
                label, copies, max(100, width - 80),
                measurements=self._text_measurements,
            )
            # Keep the text widget's allocation stable as well as the card's.
            # Otherwise every section swaps in new canvas sizes and paints them.
            if label.cget("height") != text_height:
                label.configure(height=text_height)
            row_height = max(54, text_height + 24)
            if row.cget("height") != row_height:
                row.configure(height=row_height)
        completion_height = self._copy_height(
            self.completion, [page.completion_check for page in pages],
            max(100, width - 40),
            measurements=self._text_measurements,
        )
        if self.completion.cget("height") != completion_height:
            self.completion.configure(height=completion_height)

    @staticmethod
    def stop() -> None:
        """No animation timers or theme-event handlers to tear down."""


class TutorialDialog(ctk.CTkToplevel):
    """Scrollable, keyboard-friendly guide to the complete AIDaS workflow."""

    PREFERRED_WIDTH = 1100
    PREFERRED_HEIGHT = 780
    MINIMUM_WIDTH = 820
    MINIMUM_HEIGHT = 560
    MAX_SCREEN_FRACTION = 0.92
    CONTENT_VIEWPORT_INSET = 270

    def __init__(
        self,
        owner: tk.Misc,
        *,
        initial_page: int = 0,
        on_step_selected: Callable[[int], None] | None = None,
        on_close: Callable[["TutorialDialog"], None] | None = None,
    ) -> None:
        super().__init__(owner)
        # Scrollbars flush Tk's idle queue during their own draws. Keep those
        # flushes from painting the tutorial at intermediate construction sizes.
        self._aidas_defer_canvas_updates = True
        self.withdraw()
        self.title("AIDaS Workflow Tutorial")
        self.configure(fg_color=COLOR_PAIRS["application"])
        self.resizable(True, True)
        self.transient(owner.winfo_toplevel())
        apply_app_icon_to(self)

        bounds = work_area_bounds(self, parent=owner.winfo_toplevel())
        available_width = max(1, bounds[2] - bounds[0])
        available_height = max(1, bounds[3] - bounds[1])
        preferred_physical_width, preferred_physical_height = physical_window_size(
            self,
            self.PREFERRED_WIDTH,
            self.PREFERRED_HEIGHT,
        )
        physical_width = min(
            preferred_physical_width,
            round(available_width * self.MAX_SCREEN_FRACTION),
        )
        physical_height = min(
            preferred_physical_height,
            round(available_height * self.MAX_SCREEN_FRACTION),
        )
        dialog_width, dialog_height = logical_window_size(
            self,
            physical_width,
            physical_height,
        )
        self.minsize(
            min(self.MINIMUM_WIDTH, dialog_width),
            min(self.MINIMUM_HEIGHT, dialog_height),
        )
        self._content_wrap = max(260, min(650, dialog_width - 370))
        self._content_viewport_width = max(
            220,
            dialog_width - self.CONTENT_VIEWPORT_INSET,
        )

        self._owner = owner
        self._page_index = 0
        self._on_step_selected = on_step_selected
        self._on_close_callback = on_close
        self._closing = False
        self._modal_activation_after_id = None
        self._scrollbar_sync_after_id = None
        self._content_resize_after_id = None
        self._pending_content_width = None
        self._text_measurements = {}
        self._navigation_buttons: list[AppButton] = []
        self._wrapped_labels: list[tuple[ctk.CTkLabel, int]] = []
        self._overview_context_labels: list[ctk.CTkLabel] = []
        self._flow_visualizer: _WorkflowOverviewMap | _WorkflowPipeline | None = None

        # Install the native frame and caption while the window is still empty.
        # Installing it after mapping would lay out and paint the full guide twice.
        synchronize_window_chrome(
            self,
            background=COLOR_PAIRS["window_chrome"],
            foreground=COLOR_PAIRS["text"],
            border=COLOR_PAIRS["window_chrome"],
        )
        self._build_ui()
        self.bind("<<TutorialSectionChanged>>", self._on_section_changed)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _event: self.close())
        self.bind("<Alt-Left>", lambda _event: self._previous_page())
        self.bind("<Alt-Right>", lambda _event: self._next_page())
        self.geometry(
            centered_logical_geometry(
                self,
                dialog_width,
                dialog_height,
                parent=owner.winfo_toplevel(),
            )
        )
        self.show_page(initial_page)
        self.deiconify()
        finish_deferred_rendering(self)
        self._schedule_modal_activation()

    @property
    def current_page(self) -> TutorialPage:
        return TUTORIAL_PAGES[self._page_index]

    def _build_ui(self) -> None:
        shell = ctk.CTkFrame(
            self,
            fg_color=COLOR_PAIRS["surface"],
            corner_radius=SHAPES.corner_radius_lg,
            border_width=SHAPES.border_width,
            border_color=COLOR_PAIRS["border"],
        )
        shell.pack(fill="both", expand=True, padx=12, pady=12)
        shell.grid_columnconfigure(1, weight=1)
        shell.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(shell, fg_color="transparent", corner_radius=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=18, pady=(12, 8))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="AIDaS quick guide",
            anchor="w",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.title_size,
                weight=TYPOGRAPHY.bold_weight,
            ),
        ).grid(row=0, column=0, sticky="w")
        self.page_indicator = ctk.CTkLabel(
            header,
            text="",
            height=26,
            corner_radius=13,
            fg_color=COLOR_PAIRS["primary_soft"],
            text_color=COLOR_PAIRS["primary"],
            font=ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.caption_size,
                weight=TYPOGRAPHY.semibold_weight,
            ),
        )
        self.page_indicator.grid(row=0, column=1, sticky="e", padx=(12, 0))
        ctk.CTkLabel(
            header,
            text="Choose a step. Read at your pace. Open the workspace when ready.",
            anchor="w",
            text_color=COLOR_PAIRS["muted_text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.caption_size),
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))

        navigation = ctk.CTkFrame(
            shell,
            width=230,
            fg_color=COLOR_PAIRS["sidebar"],
            corner_radius=SHAPES.corner_radius_md,
            border_width=SHAPES.border_width,
            border_color=COLOR_PAIRS["border"],
        )
        navigation.grid(row=1, column=0, sticky="nsew", padx=(18, 10), pady=(0, 8))
        navigation.grid_propagate(False)
        ctk.CTkLabel(
            navigation,
            text="Tutorial topics",
            anchor="w",
            text_color=COLOR_PAIRS["muted_text"],
            font=ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.caption_size,
                weight=TYPOGRAPHY.semibold_weight,
            ),
        ).pack(fill="x", padx=12, pady=(14, 8))

        for page_index, page in enumerate(TUTORIAL_PAGES):
            button = AppButton(
                navigation,
                text=page.navigation_label,
                variant="ghost",
                anchor="w",
                height=40,
                command=lambda index=page_index: self.show_page(index),
            )
            button.pack(fill="x", padx=8, pady=2)
            self._navigation_buttons.append(button)

        self.content_scroll = _TutorialScrollableFrame(
            shell,
            fg_color=COLOR_PAIRS["surface_subtle"],
            corner_radius=SHAPES.corner_radius_md,
            border_width=SHAPES.border_width,
            border_color=COLOR_PAIRS["border"],
            scrollbar_button_color=COLOR_PAIRS["border_strong"],
            scrollbar_button_hover_color=COLOR_PAIRS["primary"],
        )
        self.content_scroll.grid(row=1, column=1, sticky="nsew", padx=(0, 18), pady=(0, 8))
        self.content_scroll.grid_columnconfigure(0, weight=1)
        self.content_scroll.viewport.configure(
            yscrollcommand=self._update_content_scrollbar,
        )
        self.content_scroll.reserve_vertical_scrollbar_space()
        self.content_scroll.scrollbar.grid_remove()
        # CTkScrollableFrame's outer widget is wider than its real canvas
        # viewport.  Track the viewport itself so wrapped copy and the
        # responsive pipeline cannot request hidden horizontal overflow.
        self.content_scroll.viewport.bind(
            "<Configure>",
            self._on_content_resize,
            add="+",
        )
        self.content_scroll.viewport.bind(
            "<Configure>",
            self._schedule_scrollbar_sync,
            add="+",
        )
        self.page_host = ctk.CTkFrame(
            self.content_scroll,
            fg_color="transparent",
            corner_radius=0,
        )
        self.page_host.grid(row=0, column=0, sticky="ew", padx=12, pady=6)
        self.page_host.grid_columnconfigure(0, weight=1)
        self.page_host.bind("<Configure>", self._schedule_scrollbar_sync, add="+")

        footer = ctk.CTkFrame(shell, fg_color="transparent", corner_radius=0)
        footer.grid(row=2, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 12))
        footer.grid_columnconfigure(0, weight=1)

        self.open_step_button = AppButton(
            footer,
            text="Open step",
            variant="success",
            width=136,
            command=self._open_current_step,
        )
        self.open_step_button.grid(row=0, column=1, sticky="e", padx=(0, 6))

        self.close_button = AppButton(
            footer,
            text="Close",
            variant="danger",
            width=104,
            command=self.close,
        )
        self.close_button.grid(row=0, column=2, sticky="e")

    @staticmethod
    def _body_font(*, bold: bool = False) -> ctk.CTkFont:
        return ctk.CTkFont(
            family=TYPOGRAPHY.family,
            size=TYPOGRAPHY.body_size,
            weight=TYPOGRAPHY.semibold_weight if bold else TYPOGRAPHY.normal_weight,
        )

    def _wrapped_label(
        self,
        parent,
        *,
        wrap_inset: int = 0,
        **kwargs,
    ) -> ctk.CTkLabel:
        """Create a content label whose wrapping follows the live pane width."""

        label = ctk.CTkLabel(
            parent,
            wraplength=max(220, self._content_wrap - wrap_inset),
            **kwargs,
        )
        self._wrapped_labels.append((label, wrap_inset))
        return label

    def _on_content_resize(self, event) -> None:
        """Coalesce resize events so dragging a window cannot flood the UI thread."""

        if getattr(self, "_closing", False):
            return
        try:
            logical_width, _ = logical_window_size(self, int(event.width), 1)
            if logical_width < 100:
                return
        except (AttributeError, TypeError, ValueError):
            return
        if (
            logical_width == self._content_viewport_width
            and getattr(self, "_pending_content_width", None) is None
        ):
            return
        self._pending_content_width = logical_width
        if getattr(self, "_content_resize_after_id", None) is None:
            try:
                self._content_resize_after_id = self.after(40, self._apply_content_resize)
            except tk.TclError:
                self._pending_content_width = None

    def _apply_content_resize(self) -> None:
        """Apply only the most recent logical viewport size."""

        self._content_resize_after_id = None
        logical_width = self._pending_content_width
        self._pending_content_width = None
        if logical_width is None or getattr(self, "_closing", False):
            return
        content_wrap = max(220, min(650, logical_width - 50))
        viewport_changed = logical_width != getattr(
            self,
            "_content_viewport_width",
            None,
        )
        self._content_viewport_width = logical_width
        visualizer = getattr(self, "_flow_visualizer", None)
        if viewport_changed and visualizer is not None:
            visualizer.set_available_width(max(220, logical_width - 24))
        if content_wrap == self._content_wrap:
            return
        self._content_wrap = content_wrap
        for label, wrap_inset in tuple(self._wrapped_labels):
            try:
                label.configure(
                    wraplength=max(220, self._content_wrap - wrap_inset)
                )
            except tk.TclError:
                pass
        self._size_page_headings()
        overview_wrap = max(150, (self._content_wrap - 34) // 2)
        for label in tuple(getattr(self, "_overview_context_labels", ())):
            try:
                label.configure(wraplength=overview_wrap)
            except tk.TclError:
                pass

    def _schedule_scrollbar_sync(self, _event=None) -> None:
        """Recheck overflow after Tk has settled the current page geometry."""

        if getattr(self, "_closing", False):
            return
        if getattr(self, "_scrollbar_sync_after_id", None) is not None:
            return
        try:
            self._scrollbar_sync_after_id = self.after_idle(
                self._sync_content_scrollbar
            )
        except (AttributeError, tk.TclError):
            self._scrollbar_sync_after_id = None

    def _update_content_scrollbar(self, start, end) -> None:
        """Update the thumb without flushing partially updated section layouts."""

        scrollbar = self.content_scroll.scrollbar
        fractions = float(start), float(end)
        if scrollbar.get() == fractions:
            return
        already_deferred = self._aidas_defer_canvas_updates
        self._aidas_defer_canvas_updates = True
        try:
            scrollbar.set(*fractions)
        finally:
            if not already_deferred:
                finish_deferred_rendering(self)

    def _size_page_headings(self) -> None:
        for name, copies in (
            ("_page_title_label", [page.title for page in TUTORIAL_PAGES]),
            ("_page_purpose_label", [page.purpose for page in TUTORIAL_PAGES]),
        ):
            label = self.__dict__.get(name)
            if label is not None:
                height = _WorkflowPipeline._copy_height(
                    label, copies, self._content_wrap,
                    measurements=self._text_measurements,
                )
                if label.cget("height") != height:
                    label.configure(height=height)

    def _on_section_changed(self, _event=None) -> None:
        """Start each selected section at its first instruction."""

        canvas = self.content_scroll.viewport
        if canvas.yview()[0] > 0:
            canvas.yview_moveto(0)
        self._schedule_scrollbar_sync()

    def _sync_content_scrollbar(self) -> None:
        """Hide the scrollbar when the whole tutorial page already fits."""

        self._scrollbar_sync_after_id = None
        if getattr(self, "_closing", False):
            return
        try:
            canvas = self.content_scroll.viewport
            scrollbar = self.content_scroll.scrollbar
            bounds = canvas.bbox("all")
            content_height = 0 if bounds is None else max(0, bounds[3] - bounds[1])
            viewport_height = max(1, int(canvas.winfo_height()))
            has_overflow = content_height > viewport_height + 2
            is_visible = bool(scrollbar.winfo_manager())
            if has_overflow and not is_visible:
                scrollbar.grid()
            elif not has_overflow and is_visible:
                scrollbar.grid_remove()
                canvas.yview_moveto(0)
        except (AttributeError, IndexError, TypeError, ValueError, tk.TclError):
            pass

    def _section_title(self, parent, text: str, *, pady=(18, 8)) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            anchor="w",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.subtitle_size,
                weight=TYPOGRAPHY.bold_weight,
            ),
        ).pack(fill="x", pady=pady)

    def _render_overview_context(self, parent, page: TutorialPage) -> None:
        """Keep the overview's completion check and notes in one compact row."""

        context_panel = ctk.CTkFrame(
            parent,
            fg_color="transparent",
            corner_radius=0,
        )
        context_panel.pack(fill="x", pady=(10, 0))
        for column in range(2):
            context_panel.grid_columnconfigure(
                column,
                weight=1,
                uniform="overview_context",
            )

        context_wrap = max(150, (self._content_wrap - 34) // 2)
        cards = (
            (
                "READY WHEN",
                page.completion_check,
                "success",
                "success_soft",
            ),
            (
                "KEY NOTES",
                "\n".join(f"\u2022  {tip}" for tip in page.tips),
                "primary",
                "surface",
            ),
        )
        for column, (heading, copy, strong_color, background) in enumerate(cards):
            card = ctk.CTkFrame(
                context_panel,
                fg_color=COLOR_PAIRS[background],
                corner_radius=SHAPES.corner_radius_sm,
                border_width=SHAPES.border_width,
                border_color=COLOR_PAIRS[strong_color],
            )
            card.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=(0, 4) if column == 0 else (4, 0),
            )
            ctk.CTkLabel(
                card,
                text=heading,
                anchor="w",
                text_color=COLOR_PAIRS[strong_color],
                font=ctk.CTkFont(
                    family=TYPOGRAPHY.family,
                    size=TYPOGRAPHY.caption_size,
                    weight=TYPOGRAPHY.bold_weight,
                ),
            ).pack(fill="x", padx=8, pady=(6, 1))
            copy_label = ctk.CTkLabel(
                card,
                text=copy,
                anchor="nw",
                justify="left",
                wraplength=context_wrap,
                text_color=COLOR_PAIRS["text"],
                font=ctk.CTkFont(
                    family=TYPOGRAPHY.family,
                    size=TYPOGRAPHY.caption_size,
                ),
            )
            copy_label.pack(fill="both", expand=True, padx=8, pady=(0, 6))
            self._overview_context_labels.append(copy_label)

    def _render_flow(self, parent, page: TutorialPage) -> None:
        available_width = max(220, self._content_viewport_width - 24)
        if page.key == "overview":
            visualizer = _WorkflowOverviewMap(
                parent,
                available_width=available_width,
            )
            pack_options = {"fill": "x"}
        else:
            visualizer = _WorkflowPipeline(
                parent,
                page.summaries,
                page.stage_points,
                page.completion_check,
                page.tips,
                available_width=available_width,
            )
            pack_options = {"fill": "x", "pady": (10, 0)}
        visualizer.pack(**pack_options)
        self._flow_visualizer = visualizer

    def _stop_flow_visualizer(self) -> None:
        visualizer = getattr(self, "_flow_visualizer", None)
        self._flow_visualizer = None
        if visualizer is not None:
            visualizer.stop()

    def _render_page(self, page: TutorialPage) -> None:
        visualizer = getattr(self, "_flow_visualizer", None)
        if page.key != "overview" and isinstance(visualizer, _WorkflowPipeline):
            reused = visualizer.replace_content(
                page.summaries,
                page.stage_points,
                page.completion_check,
                page.tips,
            )
            if reused:
                self._page_title_label.configure(text=page.title)
                self._page_purpose_label.configure(text=page.purpose)
                return

        # Keep both layouts alive. Going through the overview must not destroy
        # and reconstruct the shared template for the workflow steps.
        panels = self.__dict__.setdefault("_page_panels", {})
        kind = "overview" if page.key == "overview" else "step"
        for panel, _visualizer in panels.values():
            panel.pack_forget()

        if "_page_title_label" not in self.__dict__:
            self._page_title_label = self._wrapped_label(
                self.page_host, text="", anchor="w", justify="left",
                text_color=COLOR_PAIRS["text"],
                font=ctk.CTkFont(family=TYPOGRAPHY.family,
                                size=TYPOGRAPHY.heading_size, weight="bold"),
            )
            self._page_title_label.pack(fill="x", pady=(0, 3))
            self._page_purpose_label = self._wrapped_label(
                self.page_host, text="", anchor="nw", justify="left",
                text_color=COLOR_PAIRS["muted_text"], font=self._body_font(),
            )
            self._page_purpose_label.pack(fill="x")
            self._size_page_headings()
        self._page_title_label.configure(text=page.title)
        self._page_purpose_label.configure(text=page.purpose)

        if kind not in panels:
            panel = ctk.CTkFrame(self.page_host, fg_color="transparent")
            if kind == "overview":
                self._section_title(panel, "Workflow steps", pady=(12, 5))
                self._render_flow(panel, page)
                self._render_overview_context(panel, page)
            else:
                self._render_flow(panel, page)
            panels[kind] = (panel, self._flow_visualizer)
        else:
            panel, visualizer = panels[kind]
            self._flow_visualizer = visualizer
            visualizer.set_available_width(max(220, self._content_viewport_width - 24))
            if kind == "step":
                visualizer.replace_content(
                    page.summaries,
                    page.stage_points, page.completion_check, page.tips,
                )
        panels[kind][0].pack(fill="x")

    def show_page(self, page_index: int) -> None:
        """Display one valid page and synchronize all navigation controls."""

        try:
            page_index = int(page_index)
        except (TypeError, ValueError):
            page_index = 0
        self._page_index = max(0, min(len(TUTORIAL_PAGES) - 1, page_index))
        page = self.current_page
        self._render_page(page)

        self.page_indicator.configure(
            text=f"  {self._page_index + 1} of {len(TUTORIAL_PAGES)}  "
        )
        for index, button in enumerate(self._navigation_buttons):
            selected = index == self._page_index
            button.configure(
                fg_color=(
                    COLOR_PAIRS["primary_soft"]
                    if selected
                    else "transparent"
                ),
                hover_color=COLOR_PAIRS["primary_soft"],
                border_color=(
                    COLOR_PAIRS["primary"]
                    if selected
                    else COLOR_PAIRS["border"]
                ),
                text_color=(
                    COLOR_PAIRS["primary"]
                    if selected
                    else COLOR_PAIRS["text"]
                ),
            )

        if page.step_index is None:
            self.open_step_button.grid_remove()
        else:
            self.open_step_button.configure(text=f"Open Step {page.step_index + 1}")
            self.open_step_button.grid()

        try:
            self.content_scroll.viewport.yview_moveto(0)
        except (AttributeError, tk.TclError):
            pass
        self._schedule_scrollbar_sync()

    def show_step(self, step_index: int) -> None:
        """Open the page for the active workflow tab, including pre-analysis."""

        self.show_page(tutorial_page_index_for_step(step_index))

    def _previous_page(self) -> str:
        if self._page_index > 0:
            self.show_page(self._page_index - 1)
        return "break"

    def _next_page(self) -> str:
        if self._page_index < len(TUTORIAL_PAGES) - 1:
            self.show_page(self._page_index + 1)
        return "break"

    def _open_current_step(self) -> None:
        page = self.current_page
        callback = self._on_step_selected
        if page.step_index is None or callback is None:
            return
        step_index = page.step_index
        self.close()
        callback(step_index)

    def _schedule_modal_activation(self, *, delay_ms: int = 50) -> None:
        """Acquire the modal grab only after Windows has mapped the tutorial."""

        pending = getattr(self, "_modal_activation_after_id", None)
        if pending is not None:
            try:
                self.after_cancel(pending)
            except tk.TclError:
                pass
            self._modal_activation_after_id = None
        try:
            self.deiconify()
            self._modal_activation_after_id = self.after(
                max(1, int(delay_ms)),
                self._activate_modal_when_visible,
            )
        except (tk.TclError, TypeError, ValueError):
            self._modal_activation_after_id = None

    def _activate_modal_when_visible(self, attempt: int = 0) -> None:
        """Finish the modal handoff without leaving an invisible input grab."""

        self._modal_activation_after_id = None
        try:
            if not self.winfo_exists():
                return
            if not self.winfo_viewable():
                self.deiconify()
                if attempt < 20:
                    self._modal_activation_after_id = self.after(
                        25,
                        lambda: self._activate_modal_when_visible(attempt + 1),
                    )
                return
            self.lift()
            self.grab_set()
            self.focus_force()
        except tk.TclError:
            self._modal_activation_after_id = None

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._stop_flow_visualizer()
        callback = self._on_close_callback
        self._pending_content_width = None
        for name in ("_modal_activation_after_id", "_scrollbar_sync_after_id", "_content_resize_after_id"):
            job = getattr(self, name, None)
            setattr(self, name, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
        try:
            try:
                self.grab_release()
            except tk.TclError:
                pass
            self.destroy()
        finally:
            if callback is not None:
                callback(self)


__all__ = [
    "TUTORIAL_PAGES",
    "TutorialDialog",
    "TutorialPage",
    "tutorial_page_index_for_step",
]
