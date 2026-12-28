"""On-canvas choice between an open segmentation and a new Step 1 batch."""

import tkinter as tk

import customtkinter as ctk

from aidas.ui.components import AppButton
from aidas.ui.theme import COLOR_PAIRS, SHAPES, TYPOGRAPHY
from aidas.utils.ui_layout import LAYOUT


class SegmentationSessionPrompt(ctk.CTkFrame):
    def __init__(self, parent, *, current, incoming, on_continue, on_load):
        super().__init__(
            parent, fg_color=COLOR_PAIRS["surface_elevated"],
            border_color=COLOR_PAIRS["border"], border_width=1,
            corner_radius=SHAPES.corner_radius_md,
        )
        self._previous_focus = self.focus_get()
        self._previous_grab = self.grab_current()
        pad = LAYOUT.space_lg
        title = ctk.CTkLabel(
            self, text="Previous Segmentation Session Detected",
            text_color=COLOR_PAIRS["text"], anchor="w",
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=16, weight=TYPOGRAPHY.bold_weight),
        )
        title.pack(fill="x", padx=pad, pady=(pad, LAYOUT.space_xs))
        ctk.CTkLabel(
            self, text="Continue the current session or load the newly cropped images?",
            anchor="w", justify="left", wraplength=400, text_color=COLOR_PAIRS["text"],
        ).pack(fill="x", padx=pad, pady=(0, LAYOUT.space_sm))
        self.details = ctk.CTkLabel(
            self, text=f"Open now     {current}\nNew batch    {incoming}",
            text_color=COLOR_PAIRS["muted_text"], anchor="w", justify="left", wraplength=400,
        )
        self.details.pack(fill="x", padx=pad)
        ctk.CTkLabel(
            self, text="Loading new images will close this session and discard any unsaved changes.",
            anchor="w", justify="left", wraplength=400, text_color=COLOR_PAIRS["warning"],
        ).pack(fill="x", padx=pad, pady=LAYOUT.space_md)
        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.pack(fill="x", padx=pad, pady=(0, pad))
        self.continue_btn = AppButton(actions, text="Continue Previous Session",
                                      command=on_continue, width=206)
        self.continue_btn.pack(side="left", fill="x", expand=True)
        self.load_btn = AppButton(actions, text="Load New Images", variant="success",
                                  command=on_load, width=162)
        self.load_btn.pack(side="right", fill="x", expand=True, padx=(LAYOUT.space_sm, 0))
        tk.Frame.bind(self, "<Escape>", lambda _event: on_continue())
        self.place(relx=.5, rely=.5, anchor="center")
        self.lift()
        self.grab_set()
        self.focus_set()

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
