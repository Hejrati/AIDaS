"""Themed prompts and non-blocking warnings for the active canvas."""

from pathlib import Path
import tkinter as tk

import customtkinter as ctk

from aidas.ui.components import AppButton
from aidas.ui.images import AlertIcon
from aidas.ui.theme import COLOR_PAIRS, SHAPES, TYPOGRAPHY
from aidas.utils.ui_layout import LAYOUT


class WarningPanel(ctk.CTkFrame):
    """Shared warning icon, heading and supporting text for banners and dialogs."""

    def __init__(self, parent, *, title="", message="", bg_color="transparent"):
        super().__init__(
            parent, bg_color=bg_color, fg_color=COLOR_PAIRS["danger_soft"],
            border_color=COLOR_PAIRS["danger"], border_width=1, corner_radius=SHAPES.corner_radius_md,
        )
        self.columnconfigure(1, weight=1)
        self.icon = AlertIcon(self)
        self.icon.grid(row=0, column=0, rowspan=2, padx=LAYOUT.space_md, pady=LAYOUT.space_sm)
        self.title = ctk.CTkLabel(
            self, text=title, height=0, anchor="w", justify="left",
            text_color=COLOR_PAIRS["danger"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=15, weight=TYPOGRAPHY.bold_weight),
        )
        self.title.grid(row=0, column=1, sticky="ew", padx=(0, LAYOUT.space_lg), pady=(10, 2))
        self.message = ctk.CTkLabel(
            self, text=message, height=0, anchor="w", justify="left",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.body_size),
        )
        self.message.grid(row=1, column=1, sticky="ew", padx=(0, LAYOUT.space_lg), pady=(0, 10))

    def set_severity(self, severity):
        """Refresh every accent when a prompt is reused for a different scan."""
        accent = COLOR_PAIRS[severity]
        self.configure(fg_color=COLOR_PAIRS[f"{severity}_soft"], border_color=accent)
        self.title.configure(text_color=accent)
        self.icon.set_style(accent, error=severity == "danger")

    def fit_width(self, pixels):
        """Keep text inside the space available after scaling the icon and margins."""
        margins = 2 * LAYOUT.space_md + LAYOUT.space_lg
        wrap = max(80, int(self._reverse_widget_scaling(pixels) - margins - self.icon.cget("width")))
        if self.title.cget("wraplength") != wrap:
            self.title.configure(wraplength=wrap)
            self.message.configure(wraplength=wrap)


class CanvasWarning(WarningPanel):
    """A non-blocking banner inside the image viewport, clear of the scrollbars."""

    def __init__(self, canvas):
        super().__init__(canvas, bg_color=canvas.cget("background"))
        canvas.bind("<Configure>", self._fit_text, add="+")

    def _fit_text(self, _event=None):
        if self.winfo_manager():
            self.fit_width(self.master.winfo_width() - self._apply_widget_scaling(2 * LAYOUT.space_sm))

    def show(self, title, message, *, severity="danger"):
        self.set_severity(severity)
        self.title.configure(text=title)
        self.message.configure(text=message)
        self.place(relx=0.5, y=LAYOUT.space_sm, anchor="n")
        self._fit_text()
        self.lift()


class PromptLayout(ctk.CTkFrame):
    """Keep the warning, explanation and available actions together on the canvas."""

    def __init__(self, parent, *, title="", subtitle="", message="", width=380, bg_color="transparent"):
        super().__init__(
            parent, bg_color=bg_color, fg_color=COLOR_PAIRS["surface_elevated"],
            border_color=COLOR_PAIRS["border_strong"], border_width=1,
            corner_radius=SHAPES.corner_radius_md,
        )
        self._preferred_width = width
        self._layout_size = None
        self.header = WarningPanel(self, title=title, message=subtitle)
        self.title = self.header.title
        self.message = ctk.CTkLabel(
            self, text=message, height=0, anchor="w", justify="left",
            text_color=COLOR_PAIRS["text"], font=(TYPOGRAPHY.family, TYPOGRAPHY.body_size),
        )
        self.options = ctk.CTkFrame(self, fg_color="transparent", height=0)
        self.divider = ctk.CTkFrame(self, height=1, corner_radius=0, fg_color=COLOR_PAIRS["border"])
        self.actions = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        self._fit_prompt()
        # The centered frame moves when the viewport resizes. Binding to the
        # frame keeps the callback lifetime local to this prompt.
        tk.Frame.bind(self, "<Configure>", self._fit_prompt, add="+")

    def show_options(self):
        self.options.grid(row=2, column=0, sticky="ew", padx=LAYOUT.space_md)

    def _fit_prompt(self, _event=None):
        available = int(self._reverse_widget_scaling(self.master.winfo_width()))
        height = int(self._reverse_widget_scaling(self.master.winfo_height()))
        width = min(self._preferred_width, max(280, available - LAYOUT.space_md))
        compact = width < self._preferred_width or height < 280
        if self._layout_size == (width, compact):
            return
        self._layout_size = (width, compact)
        pad = LAYOUT.space_sm if compact else LAYOUT.space_lg
        gap = 6 if compact else LAYOUT.space_md
        self.header.fit_width(self._apply_widget_scaling(width - 2 * gap))
        self.header.grid(row=0, column=0, sticky="ew", padx=gap, pady=(gap, 0))
        self.message.configure(width=width - 2 * pad, wraplength=width - 2 * pad)
        self.message.grid(row=1, column=0, sticky="ew", padx=pad, pady=(gap, 0))
        self.divider.grid(row=3, column=0, sticky="ew", padx=pad, pady=(gap, 0))
        self.actions.grid(row=4, column=0, sticky="ew", padx=gap if compact else pad, pady=gap)


class CanvasPrompt(PromptLayout):
    def __init__(self, parent, *, title, message, details, on_cancel, on_confirm,
                 confirm_text, cancel_text="Cancel", warning=None):
        super().__init__(parent, title=title, subtitle=warning or details, message=message, width=408)
        self._previous_focus = self.focus_get()
        self._previous_grab = self.grab_current()
        if warning:
            self.show_options()
            self.details = ctk.CTkLabel(
                self.options, text=details, height=0, anchor="w", justify="left",
                text_color=COLOR_PAIRS["text"], font=(TYPOGRAPHY.family, TYPOGRAPHY.body_size),
            )
            self.details.pack(fill="x", padx=LAYOUT.space_xs, pady=(LAYOUT.space_sm, 0))
            self.options.bind("<Configure>", self._fit_details, add="+")
            self._fit_details()
        else:
            self.details = self.header.message
        self.cancel_btn = AppButton(self.actions, text=cancel_text, command=on_cancel,
                                    width=1, corner_radius=SHAPES.corner_radius_sm)
        self.cancel_btn.pack(side="left", fill="x", expand=True)
        self.confirm_btn = AppButton(self.actions, text=confirm_text, variant="success",
                                     command=on_confirm, width=1, corner_radius=SHAPES.corner_radius_sm)
        self.confirm_btn.pack(side="right", fill="x", expand=True, padx=(LAYOUT.space_sm, 0))
        tk.Frame.bind(self, "<Escape>", lambda _event: on_cancel())
        self.place(relx=.5, rely=.5, anchor="center")
        self.lift()
        # A background read can fail after the user has switched tabs. Never
        # let an error on a hidden canvas capture input in another workspace.
        if parent.winfo_viewable():
            self._activate()
        else:
            tk.Frame.bind(self, "<Map>", self._activate, add="+")

    def _activate(self, _event=None):
        if self.grab_current() is not self:
            self.grab_set()
            self.focus_set()

    def _fit_details(self, _event=None):
        self.details.configure(wraplength=self.message.cget("wraplength") - LAYOUT.space_sm)

    def destroy(self):
        try:
            if self.grab_current() is self:
                self.grab_release()
                if self._previous_grab and self._previous_grab.winfo_exists():
                    self._previous_grab.grab_set()
            if self._previous_focus and self._previous_focus.winfo_exists():
                self._previous_focus.focus_set()
        except tk.TclError:
            pass
        super().destroy()


class SourceErrorPrompt(CanvasPrompt):
    """Offer a fresh file or folder choice after a blocked or failed import."""

    def __init__(self, parent, path, *, browse, cloud=False, folder=False, reason=""):
        kind = "folder" if folder else "file"
        if cloud:
            title = "Local copy required"
            message = (
                f"This {kind} is in cloud storage or is only available online. "
                "Download it if needed and copy it to your local disk, outside "
                "any synced folders. Then choose the local copy."
            )
            action = "Choose Local Folder" if folder else "Choose Local File"
        else:
            title = f"Could not open the {kind}"
            message = reason
            action = "Choose Another Folder" if folder else "Choose Another File"

        def choose():
            self.destroy()
            browse()

        super().__init__(
            parent, title=title, details=Path(path).name, message=message,
            on_cancel=self.destroy, on_confirm=choose, confirm_text=action,
        )
        self.header.set_severity("danger")
        self.cancel_btn.set_variant("danger")
