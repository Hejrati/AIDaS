"""Workflow milestones, cancellation indicators and completion animations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import pi, sin
import time
import tkinter as tk

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageTk

from aidas.ui.theme import COLOR_PAIRS, SHAPES, TYPOGRAPHY, ColorPair, resolve_color
from aidas.ui.workflow_labels import E2E_TAB_NAME, WORKFLOW_LABELS
from aidas.utils.ui_utils import HoverToolTip, _tint_icon


def _resolve_color(widget: tk.Misc, color: str | ColorPair) -> str:
    """Respect the owning widget's mode during an appearance change."""
    apply_mode = getattr(widget, "_apply_appearance_mode", resolve_color)
    return apply_mode(color)


class ProgressCircle(tk.Canvas):
    """Render a numbered, completed or cancelled workflow milestone."""

    NUMBER_FONT_FAMILY = TYPOGRAPHY.family
    NUMBER_FONT_WEIGHT = "bold"

    @staticmethod
    def default_number_font_size(size: int) -> int:
        """Return the numeral size used by workflow progress markers."""

        return max(9, int(size) // 3)

    def __init__(
        self, master: tk.Misc, size: int = 24, text: str = "",
        bg_color: str | ColorPair | None = None, font_size: int | None = None,
    ) -> None:
        self.size = size
        self.bg_color_ref = bg_color
        self._fill_color_ref = ""
        self._text_color_ref = "black"
        self._state_text = text
        self._pulse_amount = 0.0
        self._status_photo = None
        self._status_signature = None
        self.font_size = (
            font_size
            if font_size is not None
            else self.default_number_font_size(size)
        )
        bg = _resolve_color(master, bg_color) if bg_color else "#000000"
        super().__init__(master, width=size, height=size, bg=bg, highlightthickness=0)
        self.oval_id = self.create_oval(1, 1, size - 1, size - 1, fill="", outline="")
        self.text_id = self.create_text(
            size / 2, size / 2,
            text=text,
            font=(
                self.NUMBER_FONT_FAMILY,
                self.font_size,
                self.NUMBER_FONT_WEIGHT,
            ),
            fill="black"
        )
        self._status_icon_id = self.create_image(0, 0, anchor="nw", state="hidden")

    def _sync_status_icon(self, color: str) -> None:
        """Render completed/cancelled marks without relying on font glyphs."""
        if self._state_text not in ("\u2713", "\u00d7"):
            self.itemconfig(self._status_icon_id, state="hidden")
            return
        signature = (self._state_text, color)
        if signature != self._status_signature:
            scale = 8
            image = Image.new("RGBA", (self.size * scale,) * 2)
            unit = self.size * scale / 24
            paths = (
                (((6, 12), (10, 16), (18, 8)),)
                if self._state_text == "\u2713"
                else (((8, 8), (16, 16)), ((16, 8), (8, 16)))
            )
            draw = ImageDraw.Draw(image)
            stroke = max(1, round(2 * unit))
            radius = stroke / 2
            for path in paths:
                points = [(x * unit, y * unit) for x, y in path]
                draw.line(points, fill=color, width=stroke, joint="curve")
                for x, y in points:
                    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
            self._status_photo = ImageTk.PhotoImage(
                _tint_icon(image.resize((self.size, self.size), Image.Resampling.LANCZOS), color),
                master=self,
            )
            self._status_signature = signature
        self.itemconfig(self._status_icon_id, image=self._status_photo, state="normal")

    def set_completion_pulse(self, amount: float) -> None:
        """Tint the existing circle while keeping its icon and layout fixed."""
        amount = min(1.0, max(0.0, float(amount)))
        if amount != self._pulse_amount:
            self._pulse_amount = amount
            self._apply_aidas_theme()

    def update_state(self, fill_color: str | ColorPair, text_color: str | ColorPair, text: str) -> None:
        self._fill_color_ref = fill_color
        self._text_color_ref = text_color
        self._state_text = text
        self._apply_aidas_theme()

    def _apply_aidas_theme(self) -> None:
        """Refresh native canvas colors without changing workflow progress."""

        fill = _resolve_color(self.master, self._fill_color_ref)
        foreground = _resolve_color(self.master, self._text_color_ref)
        amount = self.__dict__.get("_pulse_amount", 0.0)
        if amount:
            channels = self.winfo_rgb(fill)
            # Pulse away from the foreground to retain readable contrast.
            target = 0 if sum(self.winfo_rgb(foreground)) > 3 * 32767 else 65535
            fill = "#" + "".join(
                f"{round((value + (target - value) * amount) / 257):02x}"
                for value in channels
            )
        background = _resolve_color(self.master, self.bg_color_ref) if self.bg_color_ref else None
        signature = (background, fill, foreground, self._state_text)
        previous = self.__dict__.get("_rendered_state")
        if signature == previous:
            return
        if self.bg_color_ref and (previous is None or background != previous[0]):
            self.configure(bg=background)
        if previous is None or fill != previous[1]:
            self.itemconfig(self.oval_id, fill=fill, outline=fill)
        if previous is None or signature[2:] != previous[2:]:
            self.itemconfig(
                self.text_id, fill=foreground, text=self._state_text,
                state="hidden" if self._state_text in ("\u2713", "\u00d7") else "normal",
            )
            self._sync_status_icon(foreground)
        self._rendered_state = signature

    def destroy(self) -> None:
        super().destroy()
        self._status_photo = None


class WorkflowProgressStrip(ctk.CTkFrame):
    """Show completed workflow milestones independently of tab selection."""

    COMPLETION_PULSE_DURATION_MS = 240

    # The optional 0 badge is separate from the five completion milestones.
    DEFAULT_STEPS = WORKFLOW_LABELS[1:]

    def __init__(
        self,
        master: tk.Misc,
        *,
        step_labels: Sequence[str] | None = None,
        height: int = 40,
    ) -> None:
        super().__init__(
            master,
            height=height,
            corner_radius=0,
            border_width=0,
            fg_color=COLOR_PAIRS["primary_soft"],
        )
        self.pack_propagate(False)
        self.grid_propagate(False)
        self._step_labels = tuple(step_labels or self.DEFAULT_STEPS)
        self._workflow_state = None
        self._completion_animation_job = None
        self._completion_animation_circle = None
        self._completion_animation_generation = 0

        self.center_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.center_frame.place(relx=0.5, rely=0.5, anchor="center")

        self.pre_analysis_badge = ctk.CTkLabel(
            self.center_frame, text="0", width=24, height=24,
            corner_radius=SHAPES.corner_radius_sm,
            fg_color=COLOR_PAIRS["pre_analysis_soft"], text_color=COLOR_PAIRS["pre_analysis"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.body_size,
                             weight=TYPOGRAPHY.bold_weight),
        )
        self.pre_analysis_badge.pack(side="left")
        self.pre_analysis_tooltip = HoverToolTip(self.pre_analysis_badge, f"{E2E_TAB_NAME} (optional)")
        self.pre_analysis_divider = ctk.CTkFrame(
            self.center_frame, width=2, height=18, corner_radius=1,
            fg_color=COLOR_PAIRS["border_strong"],
        )
        self.pre_analysis_divider.pack(side="left", padx=(10, 6))

        self.circles_frame = ctk.CTkFrame(self.center_frame, fg_color="transparent")
        self.circles_frame.pack(side="left", padx=(0, 15))

        self.circles: list[ProgressCircle] = []
        for i in range(len(self._step_labels)):
            circle = ProgressCircle(
                self.circles_frame,
                size=24,
                text=str(i + 1),
                bg_color=COLOR_PAIRS["primary_soft"],
            )
            circle.pack(side="left", padx=4)
            self.circles.append(circle)

        self.workflow_progress_label = ctk.CTkLabel(
            self.center_frame,
            text="",
            width=340,
            anchor="w",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.body_size + 2,
                weight=TYPOGRAPHY.bold_weight,
            ),
        )
        self.workflow_progress_label.pack(side="left", padx=(10, 0))

    def set_completed_steps(self, completed_steps: int) -> None:
        """Compatibility helper for callers with a contiguous completion count."""
        total = max(1, len(self._step_labels))
        count = min(total, max(0, int(completed_steps)))
        self.set_workflow_state(range(count), min(count, total - 1))

    def set_workflow_state(
        self, completed_steps: Iterable[int], active_index: int = 0, cancelled_step: int | None = None,
    ) -> None:
        """Render independent step completion, the active page and cancellation."""
        total = max(1, len(self._step_labels))
        completed = frozenset(index for index in completed_steps if 0 <= index < total)
        active_index = min(total - 1, max(-1, int(active_index)))
        state = (completed, active_index, cancelled_step)
        if state == self._workflow_state:
            return
        self._cancel_completion_animation()
        self._workflow_state = state
        self.pre_analysis_badge.configure(
            fg_color=COLOR_PAIRS["pre_analysis" if active_index == -1 else "pre_analysis_soft"],
            text_color=COLOR_PAIRS["on_primary" if active_index == -1 else "pre_analysis"],
        )
        for index, circle in enumerate(self.circles):
            if index == cancelled_step:
                circle.update_state(fill_color=COLOR_PAIRS["danger"],
                                    text_color=COLOR_PAIRS["on_primary"], text="\u00d7")
            elif index in completed:
                circle.update_state(fill_color=COLOR_PAIRS["success"],
                                    text_color=COLOR_PAIRS["on_primary"], text="\u2713")
            elif index == active_index:
                circle.update_state(fill_color=COLOR_PAIRS["primary"],
                                    text_color=COLOR_PAIRS["on_primary"], text=str(index + 1))
            else:
                circle.update_state(fill_color=COLOR_PAIRS["surface_subtle"],
                                    text_color=COLOR_PAIRS["muted_text"], text=str(index + 1))
        if active_index == -1:
            label = f"{E2E_TAB_NAME}  ·  E2E to SDB"
        elif len(completed) == total:
            label = f"Workflow complete: {total} of {total} steps"
        else:
            name = self._step_labels[active_index].split("  ", 1)[-1]
            label = f"Step {active_index + 1} of {total}: {name}"
            if active_index == cancelled_step:
                label += " \u2014 Cancelled"
        self.workflow_progress_label.configure(text=label)

    def _cancel_completion_animation(self) -> None:
        self._completion_animation_generation += 1
        if self._completion_animation_job is not None:
            try:
                self.after_cancel(self._completion_animation_job)
            except tk.TclError:
                pass
            self._completion_animation_job = None
        circle = self._completion_animation_circle
        self._completion_animation_circle = None
        if circle is not None:
            try:
                circle.set_completion_pulse(0)
            except tk.TclError:
                pass

    def animate_completion(self, completed_index: int) -> None:
        """Briefly pulse the completed badge without creating a glyph overlay."""

        try:
            index = int(completed_index)
        except (TypeError, ValueError):
            return
        if index < 0 or index >= len(self.circles):
            return
        if self._workflow_state is None or index not in self._workflow_state[0]:
            return
        self._cancel_completion_animation()
        circle = self.circles[index]
        self._completion_animation_circle = circle
        generation = self._completion_animation_generation
        started = time.monotonic()

        def render() -> None:
            if generation != self._completion_animation_generation:
                return
            self._completion_animation_job = None
            progress = min(1.0, (time.monotonic() - started) * 1000 / self.COMPLETION_PULSE_DURATION_MS)
            if progress >= 1:
                circle.set_completion_pulse(0)
                self._completion_animation_circle = None
                return
            circle.set_completion_pulse(0.16 * sin(pi * progress))
            self._completion_animation_job = self.after(16, render)

        render()

    def destroy(self) -> None:
        self._cancel_completion_animation()
        super().destroy()

    def select_step(self, index: int) -> None:
        """Compatibility alias for callers that supply a zero-based step index."""

        self.set_completed_steps(index)
