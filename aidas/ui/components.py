"""Reusable CustomTkinter components for the AIDaS application shell."""

from __future__ import annotations

from pathlib import Path
from math import cos, sin, pi
import time
import tkinter as tk
from typing import Callable, Sequence

import customtkinter as ctk
from aidas.ui.scrolling_text import ScrollingText
from PIL import Image, ImageDraw, ImageTk

from aidas.ui.images import OwnedCTkImage
from aidas.ui.theme import COLOR_PAIRS, CONTROLS, SHAPES, TYPOGRAPHY
from aidas.utils.ui_utils import HoverToolTip, _tint_icon


class AppButton(ctk.CTkButton):
    """A semantic CTk button with a small ttk-state compatibility shim."""

    _PALETTE_OPTIONS = (
        "fg_color",
        "hover_color",
        "text_color",
        "border_color",
        "border_width",
        "background_corner_colors",
    )
    _DISABLED_PALETTE = {
        "fg_color": COLOR_PAIRS["surface_subtle"],
        "hover_color": COLOR_PAIRS["surface_subtle"],
        "border_color": COLOR_PAIRS["border"],
        "border_width": SHAPES.border_width,
    }

    def __init__(self, master, *, variant: str = "secondary", preserve_icon_colors: bool = False,
                 raised: bool = False, **kwargs):
        self._raised = raised
        self._aidas_pressed = False
        self._aidas_pointer_pressed = False
        self._aidas_button_destroyed = False
        self._preserve_icon_colors = preserve_icon_colors
        legacy_style = str(kwargs.pop("style", ""))
        kwargs.pop("padding", None)
        if kwargs.get("image") is not None:
            kwargs.setdefault("compound", "left")
        if legacy_style in {"Accent.TButton", "AIDaS.Primary.TButton"}:
            variant = "primary"

        options = {
            "height": CONTROLS.height_md,
            "corner_radius": SHAPES.corner_radius_md,
            "border_width": SHAPES.border_width,
            "text_color_disabled": COLOR_PAIRS["disabled_text"],
            "font": ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.body_size,
                weight=TYPOGRAPHY.semibold_weight,
            ),
        }
        if not isinstance(master, ctk.CTkBaseClass):
            # ttk parents expose only their creation-time background to CTk;
            # a dual color prevents stale light corners after switching dark.
            options["bg_color"] = COLOR_PAIRS["surface"]
        options.update(self._variant_palette(variant))
        options.update(kwargs)
        self._variant = variant
        self._enabled_palette = {
            name: options[name]
            for name in self._PALETTE_OPTIONS
            if name in options
        }
        self._aidas_action_icon_source = options.get("image")
        self._aidas_action_icon_master = master
        self._aidas_tinted_action_icon = None
        self._aidas_action_icon_signature = None
        if options.get("state") == "disabled":
            options.update(self._disabled_palette())
        if self._aidas_action_icon_source is not None:
            options["image"] = self._action_icon_for_state(
                options.get("state", "normal"),
                options["text_color"], options["text_color_disabled"],
            )
        super().__init__(master, **options)

    def _draw(self, no_color_updates=False):
        result = super()._draw(no_color_updates)
        # CTk creates replacement text/image labels during a redraw, so their
        # mouse-down bindings must be installed alongside the canvas binding.
        self._bind_pointer_press()
        self._paint_button_state()
        return result

    def _create_bindings(self, sequence=None):
        super()._create_bindings(sequence)
        if sequence is None or sequence in ("<ButtonPress-1>", "<Button-1>"):
            self._bind_pointer_press(force=sequence is not None)

    def _bind_pointer_press(self, *, force=False):
        for widget in (self._canvas, self._text_label, self._image_label):
            if widget is not None and (force or not getattr(widget, "_aidas_press_binding", None)):
                widget._aidas_press_binding = widget.bind(
                    "<ButtonPress-1>", self._on_press, add="+",
                )

    def _is_visually_pressed(self):
        return self._aidas_pressed or (
            self._aidas_pointer_pressed and self._state != "disabled"
        )

    def _button_fill(self):
        color = self._fg_color
        if self._hover and self._mouse_inside and self._state == "normal":
            color = self._hover_color or color
        if color == "transparent":
            color = self._bg_color
        color = self._apply_appearance_mode(color)
        if self._is_visually_pressed():
            rgb = [value // 257 for value in self.winfo_rgb(color)]
            color = "#" + "".join(f"{round(value * .78):02x}" for value in rgb)
        return color

    def _paint_button_state(self):
        """Render temporary feedback without changing the configured palette."""
        if self._aidas_button_destroyed:
            return
        color = self._button_fill()
        self._canvas.itemconfig("inner_parts", fill=color, outline=color)
        for label in (self._text_label, self._image_label):
            if label is not None:
                label.configure(bg=color)
        self._draw_depth()

    def set_pressed(self, pressed: bool) -> None:
        """Hold visual feedback until explicitly released, including while disabled.

        This changes appearance only. It never invokes the button's command.
        Releasing also clears transient mouse-down feedback, so a completed
        asynchronous action can restore the button independently of mouse-up.
        """
        self._aidas_pressed = bool(pressed)
        if not pressed:
            self._aidas_pointer_pressed = False
        if self._aidas_button_destroyed:
            return
        self._paint_button_state()

    def _on_press(self, event=None):
        if self._state != "disabled":
            self._aidas_pointer_pressed = True
            self._paint_button_state()

    def _draw_depth(self):
        """Add a DPI-aware bevel without changing layout or scheduling animation."""
        if not self._raised:
            return
        self._canvas.delete("aidas_depth")
        pressed = self._is_visually_pressed()
        if self._state == "disabled" and not pressed:
            return
        if self._fg_color == "transparent" and not pressed:
            return
        rgb = [value // 257 for value in self.winfo_rgb(self._button_fill())]

        def shade(target, strength):
            return "#" + "".join(f"{round(value + (target-value)*strength):02x}" for value in rgb)

        width = self._apply_widget_scaling(self._current_width)
        height = self._apply_widget_scaling(self._current_height)
        unit = self._apply_widget_scaling(1)
        radius = min(self._apply_widget_scaling(self._corner_radius), height / 2)
        inset = max(radius, 6 * unit)
        self._canvas.create_line(
            inset, height - 3 * unit, width - inset, height - 3 * unit,
            fill=shade(255, .30) if pressed else shade(0, .34),
            width=(1.5 if pressed else 4) * unit, capstyle="round", tags="aidas_depth",
        )
        self._canvas.create_line(
            inset, 2.5 * unit, width - inset, 2.5 * unit,
            fill=shade(0, .46) if pressed else shade(255, .42),
            width=(3.5 if pressed else 1.5) * unit, capstyle="round", tags="aidas_depth",
        )

    def _on_enter(self, event=None):
        super()._on_enter(event)
        self._paint_button_state()

    def _on_leave(self, event=None):
        self._aidas_pointer_pressed = False
        super()._on_leave(event)
        self._paint_button_state()

    def _remember_workflow_origin(self):
        """Capture the button before its action can close or replace the view."""
        try:
            self._root()._workflow_transition_source = (
                self.winfo_rootx() + self.winfo_width() / 2,
                self.winfo_rooty() + self.winfo_height() / 2,
            )
        except tk.TclError:
            pass

    def _clicked(self, event=None):
        self._remember_workflow_origin()
        return super()._clicked(event)

    def _on_release(self, event=None):
        # Match CTk's enabled/inside release behavior. Mouse-down and held
        # feedback above replace its fixed 100 ms animation, whose callback
        # otherwise outlives buttons destroyed by their own command.
        self._remember_workflow_origin()
        try:
            if self._mouse_inside and self._state != "disabled":
                return super().invoke()
        finally:
            self._aidas_pointer_pressed = False
            self._paint_button_state()

    def invoke(self):
        self._remember_workflow_origin()
        return super().invoke()

    @staticmethod
    def _variant_palette(variant: str):
        palettes = {
            "primary": {
                "fg_color": COLOR_PAIRS["primary"],
                "hover_color": COLOR_PAIRS["primary_hover"],
                "text_color": COLOR_PAIRS["on_primary"],
                "border_color": COLOR_PAIRS["primary"],
            },
            "danger": {
                "fg_color": COLOR_PAIRS["danger"],
                "hover_color": COLOR_PAIRS["danger_hover"],
                "text_color": COLOR_PAIRS["on_primary"],
                "border_color": COLOR_PAIRS["danger"],
            },
            "success": {
                "fg_color": COLOR_PAIRS["success_button"],
                "hover_color": COLOR_PAIRS["success_hover"],
                "text_color": COLOR_PAIRS["on_success_button"],
                "border_color": COLOR_PAIRS["success_button"],
            },
            "warning": {
                "fg_color": COLOR_PAIRS["warning"],
                "hover_color": COLOR_PAIRS["warning_hover"],
                "text_color": COLOR_PAIRS["on_primary"],
                "border_color": COLOR_PAIRS["warning"],
            },
            "exclude": {
                "fg_color": COLOR_PAIRS["exclude"],
                "hover_color": COLOR_PAIRS["exclude_hover"],
                "text_color": COLOR_PAIRS["on_primary"],
                "border_color": COLOR_PAIRS["exclude"],
            },
            "ghost": {
                "fg_color": "transparent",
                "hover_color": COLOR_PAIRS["primary_soft"],
                "text_color": COLOR_PAIRS["text"],
                "border_color": COLOR_PAIRS["border"],
            },
            "secondary": {
                "fg_color": COLOR_PAIRS["button"],
                "hover_color": COLOR_PAIRS["button_hover"],
                "text_color": COLOR_PAIRS["text"],
                "border_color": COLOR_PAIRS["border_strong"],
            },
        }
        return palettes.get(variant, palettes["secondary"])

    def set_variant(self, variant: str) -> None:
        """Change semantic emphasis while preserving state and geometry."""

        self._variant = variant
        self.configure(**self._variant_palette(variant))

    def _disabled_palette(self):
        """Return a neutral palette while preserving a composite's silhouette."""

        disabled = dict(self._DISABLED_PALETTE)
        # Interface tokens are selected before widgets are built, whereas this
        # class-level compatibility constant is initialized at import time.
        # Resolve the color values here so Classic launches use the v2 palette.
        disabled.update(
            fg_color=COLOR_PAIRS["surface_subtle"],
            hover_color=COLOR_PAIRS["surface_subtle"],
            border_color=COLOR_PAIRS["border"],
            border_width=SHAPES.border_width,
        )
        enabled_corners = self._enabled_palette.get("background_corner_colors")
        if enabled_corners is not None:
            enabled_fill = self._enabled_palette.get("fg_color")
            disabled_fill = disabled["fg_color"]
            disabled["background_corner_colors"] = tuple(
                disabled_fill if corner == enabled_fill else corner
                for corner in enabled_corners
            )
        return disabled

    def configure(self, require_redraw=False, **kwargs):
        """Keep semantic colors reserved for enabled, actionable states."""

        requested_state = kwargs.get("state")
        current_state = getattr(self, "_state", "normal")
        target_state = requested_state if requested_state is not None else current_state
        if "image" in kwargs and (kwargs["image"] is None or
                                  kwargs["image"] is not getattr(self, "_aidas_tinted_action_icon", None)):
            self._aidas_action_icon_source = kwargs["image"]

        # Explicit palette changes describe the enabled appearance. This lets
        # callers restyle a disabled button without accidentally making it
        # look actionable before its state changes.
        for name in self._PALETTE_OPTIONS:
            if name in kwargs:
                self._enabled_palette[name] = kwargs[name]

        if target_state == "disabled":
            kwargs.update(self._disabled_palette())
        elif current_state == "disabled" and target_state != "disabled":
            kwargs.update(self._enabled_palette)

        if getattr(self, "_aidas_action_icon_source", None) is not None or "image" in kwargs:
            kwargs["image"] = self._action_icon_for_state(
                target_state,
                self._enabled_palette.get("text_color", COLOR_PAIRS["text"]),
                kwargs.get("text_color_disabled", getattr(self, "_text_color_disabled", COLOR_PAIRS["disabled_text"])),
            )
            # Retinting updates an existing CTkImage through its callbacks.
            # Resubmitting that same object also rebinds callbacks and updates
            # the image label on every unrelated text/state/cursor change.
            if kwargs["image"] is getattr(self, "_image", None):
                kwargs.pop("image")

        if target_state == "disabled":
            self._aidas_pointer_pressed = False
        result = super().configure(require_redraw, **kwargs)
        self._paint_button_state()
        return result

    config = configure

    def _action_icon_for_state(self, state, enabled_color, disabled_color):
        """Match action glyphs to their labels without altering shared images."""
        source = self._aidas_action_icon_source
        if state != "disabled" and getattr(self, "_preserve_icon_colors", False):
            return source
        if not isinstance(source, ctk.CTkImage) or not (
            self._variant in {"primary", "success", "danger", "exclude"}
            or getattr(source, "_aidas_monochrome_action", False)
            or getattr(self, "_preserve_icon_colors", False)
        ):
            return source
        color = disabled_color if state == "disabled" else enabled_color
        light_color, dark_color = color if isinstance(color, (list, tuple)) else (color, color)
        light_source = source.cget("light_image") or source.cget("dark_image")
        dark_source = source.cget("dark_image") or source.cget("light_image")
        size = source.cget("size")
        signature = (id(source), id(light_source), id(dark_source), light_color, dark_color, size)
        if signature != self._aidas_action_icon_signature:
            options = {
                "light_image": _tint_icon(light_source, light_color),
                "dark_image": _tint_icon(dark_source, dark_color),
                "size": size,
            }
            icon = self._aidas_tinted_action_icon
            # CTk validates each theme bitmap against the other even when
            # configure() receives both. Replace the pair together on a size change.
            if icon is None or icon.cget("light_image").size != light_source.size:
                self._aidas_tinted_action_icon = OwnedCTkImage(
                    self._aidas_action_icon_master, **options,
                )
            else:
                icon.configure(**options)
            self._aidas_action_icon_signature = signature
        return self._aidas_tinted_action_icon

    def _apply_aidas_theme(self):
        self.configure()

    def destroy(self):
        self._aidas_button_destroyed = True
        self._aidas_pressed = False
        self._aidas_pointer_pressed = False
        super().destroy()

    def state(self, statespec=None):
        """Support the subset of ttk.Button.state used by workflow panels."""

        was_disabled = self.cget("state") == "disabled"
        if statespec is None:
            return ("disabled",) if was_disabled else ()
        disabled = was_disabled
        for state in statespec:
            if state == "disabled":
                disabled = True
            elif state == "!disabled":
                disabled = False
        if disabled != was_disabled:
            self.configure(state="disabled" if disabled else "normal")
        return ()


def playback_icon(master, *, pause: bool = False) -> OwnedCTkImage:
    """Create a scalable playback glyph that follows its button's text color."""
    scale = 4
    image = Image.new("RGBA", (16 * scale, 16 * scale))
    draw = ImageDraw.Draw(image)
    if pause:
        for x in (4.5, 9):
            draw.rectangle((x * scale, 3 * scale, (x + 2.5) * scale - 1, 13 * scale - 1), fill="white")
    else:
        draw.polygon([(x * scale, y * scale) for x, y in ((4.5, 3), (12.5, 8), (4.5, 13))], fill="white")
    icon = OwnedCTkImage(master, light_image=image, size=(CONTROLS.icon_size, CONTROLS.icon_size))
    icon._aidas_monochrome_action = True
    return icon


class AppRunButton(AppButton):
    """The shared green Run action with a scalable play triangle."""

    _aidas_preserve_corner_radius = True

    def __init__(self, master, *, command, **kwargs):
        kwargs.setdefault("width", 104)
        super().__init__(master, text="Run", variant="success", command=command,
                         image=playback_icon(master), compound="left", **kwargs)


class AppOptionMenu(ctk.CTkOptionMenu):
    """A semantic option menu with a crisp, independently colored chevron."""

    CHEVRON_SIZE = 18

    def __init__(self, master, *, keyboard_navigation=False, **kwargs):
        self._arrow_hovered = False
        self._keyboard_focused = False
        self._arrow_signature = None
        self._arrow_photo = None
        options = {
            "fg_color": COLOR_PAIRS["button"],
            "button_color": COLOR_PAIRS["primary"],
            "button_hover_color": COLOR_PAIRS["primary_hover"],
            "text_color": COLOR_PAIRS["text"],
            "text_color_disabled": COLOR_PAIRS["disabled_text"],
            "dropdown_fg_color": COLOR_PAIRS["surface_elevated"],
            "dropdown_hover_color": COLOR_PAIRS["primary_soft"],
            "dropdown_text_color": COLOR_PAIRS["text"],
        }
        options.update(kwargs)
        super().__init__(master, **options)
        if keyboard_navigation:
            self._text_label.configure(takefocus=True)
            self.bind("<FocusIn>", lambda _event: self._set_keyboard_focus(True))
            self.bind("<FocusOut>", lambda _event: self._set_keyboard_focus(False))
            self.bind("<KeyPress>", self._on_navigation_key)

    def _set_keyboard_focus(self, focused):
        self._keyboard_focused = focused
        self._sync_arrow()

    def _on_navigation_key(self, event):
        if self._state == tk.DISABLED or not self._values:
            return
        key = event.keysym
        if key in ("space", "Return", "F4"):
            self._clicked()
        elif key in ("Up", "Down", "Home", "End"):
            current = self._values.index(self.get()) if self.get() in self._values else 0
            index = {"Up": max(0, current - 1), "Down": min(len(self._values) - 1, current + 1),
                     "Home": 0, "End": len(self._values) - 1}[key]
            if self._values[index] != self.get():
                self._dropdown_callback(self._values[index])
        else:
            return
        return "break"

    @staticmethod
    def _chevron_image(size: int, color: str) -> Image.Image:
        """Supersample the stroke so it stays smooth at fractional DPI scales."""
        supersampling = 8
        image = Image.new("RGBA", (size * supersampling, size * supersampling))
        draw = ImageDraw.Draw(image)
        unit = size * supersampling / 16
        points = [(x * unit, y * unit) for x, y in ((3.5, 6), (8, 10.5), (12.5, 6))]
        stroke = max(1, round(1.8 * unit))
        draw.line(points, fill=color, width=stroke, joint="curve")
        radius = stroke / 2
        for x, y in points:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        rendered = image.resize((size, size), Image.Resampling.LANCZOS)
        glyph = rendered.crop(rendered.getbbox())
        centered = Image.new("RGBA", rendered.size)
        centered.paste(glyph, ((size - glyph.width) // 2, (size - glyph.height) // 2))
        return centered

    def _sync_arrow(self):
        disabled = self._state == tk.DISABLED
        hovering = (self._arrow_hovered or self._keyboard_focused) and self._hover and not disabled and bool(self._values)
        if disabled:
            background = COLOR_PAIRS["surface_subtle"]
            foreground = self._text_color_disabled
        else:
            background = self._button_hover_color if hovering else self._button_color
            foreground = COLOR_PAIRS["on_primary"]
        color = self._apply_appearance_mode(foreground)
        fill = self._apply_appearance_mode(background)
        self._canvas.itemconfig("inner_parts_right", fill=fill, outline=fill)
        # CTk uses the selected-value text color for its small font glyph;
        # that dark foreground has poor contrast against the blue segment.
        self._canvas.itemconfig("dropdown_arrow", state="hidden")
        size = max(8, round(self._apply_widget_scaling(self.CHEVRON_SIZE)))
        signature = (size, color)
        if signature != self._arrow_signature:
            self._arrow_photo = ImageTk.PhotoImage(self._chevron_image(size, color), master=self._canvas)
            self._arrow_signature = signature
        tag = "aidas_dropdown_arrow"
        # Position the image by its top-left pixel. Tk's center anchor adds
        # a pixel of bias when fractional DPI produces an odd image size.
        position = (
            round(self._apply_widget_scaling(self._current_width - self._current_height / 2) - size / 2),
            round(self._apply_widget_scaling(self._current_height / 2) - size / 2),
        )
        if self._canvas.find_withtag(tag):
            self._canvas.coords(tag, *position)
            self._canvas.itemconfig(tag, image=self._arrow_photo)
        else:
            self._canvas.create_image(*position, anchor="nw", image=self._arrow_photo, tags=tag)
        self._canvas.tag_raise(tag)

    def _draw(self, no_color_updates=False):
        super()._draw(no_color_updates)
        self._sync_arrow()

    def _on_enter(self, event=0):
        self._arrow_hovered = True
        super()._on_enter(event)
        self._sync_arrow()

    def _on_leave(self, event=0):
        self._arrow_hovered = False
        super()._on_leave(event)
        self._sync_arrow()


class _SplitOptionsButton(AppButton):
    """Keep the dropdown icon centered without native label padding."""

    def _create_grid(self):
        super()._create_grid()
        if self._image_label is not None and self._text_label is None:
            self._image_label.grid_forget()
            self._image_label.configure(
                borderwidth=0, highlightthickness=0, padx=0, pady=0,
            )
            self._image_label.place(relx=0.5, rely=0.5, anchor="center")


class AppSplitButton(ctk.CTkFrame):
    """Primary action with a conventional, two-part split-button shape."""

    CHEVRON_SIZE = 16
    DEFAULT_WIDTH = 198
    SEGMENT_WIDTH = 40

    def __init__(
        self,
        master,
        *,
        text: str,
        command: Callable[[], object],
        options_command: Callable[[], object],
        image=None,
        width: int = DEFAULT_WIDTH,
        height: int = CONTROLS.height_lg,
        bg_color=None,
        variant: str = "primary",
    ) -> None:
        corner_radius = SHAPES.corner_radius_md
        total_width = max(self.SEGMENT_WIDTH + 48, int(width))
        divider_width = 1
        action_width = max(48, total_width - self.SEGMENT_WIDTH)
        exterior_color = bg_color or COLOR_PAIRS["surface"]
        palette = AppButton._variant_palette(variant)
        fill_color = palette["fg_color"]
        text_color = palette["text_color"]

        super().__init__(
            master,
            width=total_width,
            height=height,
            corner_radius=0,
            border_width=0,
            bg_color=exterior_color,
            fg_color="transparent",
        )
        self.grid_propagate(False)
        self.grid_rowconfigure(0, weight=1)
        # The child buttons provide DPI-scaled requested widths. Unscaled
        # grid minimums would push the dropdown outside the frame below 100%.
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)

        # CustomTkinter uses this same background-corner technique for its
        # segmented button.  The exterior corners remain rounded while the
        # two inside edges are filled square, producing one clean silhouette
        # instead of two rounded buttons placed beside one another.
        self.action_button = AppButton(
            self,
            text=text,
            variant=variant,
            width=action_width,
            height=height,
            corner_radius=corner_radius,
            border_width=0,
            bg_color=exterior_color,
            background_corner_colors=(
                exterior_color,
                fill_color,
                fill_color,
                exterior_color,
            ),
            command=command,
            image=image,
            compound="left",
        )
        self.action_button.grid(row=0, column=0, sticky="nsew")

        self.divider = ctk.CTkFrame(
            self,
            width=divider_width,
            height=max(1, int(height) - 16),
            corner_radius=0,
            fg_color=text_color,
        )

        # Keep a high-resolution source so CTk can render smooth edges at
        # each display scale without depending on a font's triangle glyph.
        chevron_source_size = self.CHEVRON_SIZE * 4

        def chevron_image(color):
            source = AppOptionMenu._chevron_image(chevron_source_size, color)
            glyph = source.crop(source.getbbox())
            centered = Image.new("RGBA", source.size)
            centered.paste(glyph, (
                (source.width - glyph.width) // 2,
                (source.height - glyph.height) // 2,
            ))
            return centered

        chevron = OwnedCTkImage(
            self,
            light_image=chevron_image(text_color[0]),
            dark_image=chevron_image(text_color[1]),
            size=(self.CHEVRON_SIZE, self.CHEVRON_SIZE),
        )
        self.options_button = _SplitOptionsButton(
            self,
            text="",
            image=chevron,
            variant=variant,
            width=self.SEGMENT_WIDTH,
            height=height,
            corner_radius=corner_radius,
            border_width=0,
            bg_color=exterior_color,
            background_corner_colors=(
                fill_color,
                exterior_color,
                exterior_color,
                fill_color,
            ),
            command=options_command,
            anchor="center",
        )
        self.options_button.grid(row=0, column=1, sticky="nsew")

        # Overlay the separator at the join so it does not consume a column
        # or cut a one-pixel notch into the top and bottom edges.
        self.divider.place(
            relx=1.0,
            x=-self.SEGMENT_WIDTH,
            rely=0.5,
            anchor="center",
        )
        self.divider.lift()


class WorkflowNavigation(ctk.CTkFrame):
    """Independent workflow buttons without a connecting segmented track."""

    GAP = 6

    def __init__(
        self,
        master,
        *,
        values: Sequence[str],
        command: Callable[[str], None],
        height: int = CONTROLS.height_md,
    ) -> None:
        super().__init__(
            master,
            height=height,
            corner_radius=0,
            border_width=0,
            fg_color="transparent",
        )
        self.grid_propagate(False)
        self._values = tuple(str(value) for value in values)
        self._command = command
        self._value = ""
        self._buttons_dict: dict[str, ctk.CTkButton] = {}

        for index, value in enumerate(self._values):
            button_column = index * 2
            self.grid_columnconfigure(
                button_column,
                weight=1,
                uniform="workflow_step",
            )
            if index < len(self._values) - 1:
                self.grid_columnconfigure(
                    button_column + 1,
                    weight=0,
                    minsize=self.GAP,
                )
            button = ctk.CTkButton(
                self,
                text=value,
                command=lambda selected=value: self._choose(selected),
                height=height,
                corner_radius=SHAPES.corner_radius_md,
                border_width=SHAPES.border_width,
                border_color=COLOR_PAIRS["border_strong"],
                fg_color=COLOR_PAIRS["button"],
                hover_color=COLOR_PAIRS["button_hover"],
                text_color=COLOR_PAIRS["text"],
                font=ctk.CTkFont(
                    family=TYPOGRAPHY.family,
                    size=TYPOGRAPHY.body_size,
                    weight=TYPOGRAPHY.semibold_weight,
                ),
            )
            button.grid(
                row=0,
                column=button_column,
                sticky="nsew",
            )
            self._buttons_dict[value] = button
        self.grid_rowconfigure(0, weight=1)

    def _choose(self, value: str) -> None:
        self.set(value)
        self._command(value)

    def set(self, value: str) -> None:
        """Select one known workflow value without invoking the callback."""

        selected = str(value)
        if selected not in self._buttons_dict or selected == self._value:
            return
        previous = self._buttons_dict.get(self._value)
        if previous is not None:
            self._style_button(previous, selected=False)
        self._value = selected
        self._style_button(self._buttons_dict[selected], selected=True)

    def get(self) -> str:
        return self._value

    @staticmethod
    def _style_button(button: ctk.CTkButton, *, selected: bool) -> None:
        button.configure(
            fg_color=(
                COLOR_PAIRS["primary"]
                if selected
                else COLOR_PAIRS["button"]
            ),
            hover_color=(
                COLOR_PAIRS["primary_hover"]
                if selected
                else COLOR_PAIRS["button_hover"]
            ),
            border_color=(
                COLOR_PAIRS["primary"]
                if selected
                else COLOR_PAIRS["border_strong"]
            ),
            text_color=(
                COLOR_PAIRS["on_primary"]
                if selected
                else COLOR_PAIRS["text"]
            ),
        )


def _header_action_icon(kind: str, color: str) -> Image.Image:
    """Render matching 384px glyphs from geometry, independent of installed fonts."""

    scale = 16
    icon = Image.new("RGBA", (24 * scale, 24 * scale))
    draw = ImageDraw.Draw(icon)

    def points(values):
        return [(round(x * scale), round(y * scale)) for x, y in values]

    if kind == "settings":
        gear = []
        for tooth in range(8):
            for offset, radius in ((-.5, 7), (-.3, 7), (-.2, 10),
                                   (.2, 10), (.3, 7), (.5, 7)):
                angle = (tooth + offset) * pi / 4
                gear.append((12 + cos(angle) * radius, 12 + sin(angle) * radius))
        draw.polygon(points(gear), fill=color)
        draw.ellipse((9 * scale, 9 * scale, 15 * scale, 15 * scale), fill=(0, 0, 0, 0))
    elif kind == "help":
        draw.ellipse((2 * scale, 2 * scale, 22 * scale, 22 * scale),
                     outline=color, width=round(1.7 * scale))
        # Two cubic curves form a smooth question mark at any display scale.
        curve = []
        for start, control1, control2, end in (
            ((9, 8), (9, 4.5), (15.5, 4.5), (15.5, 8)),
            ((15.5, 8), (15.5, 10.5), (12, 10), (12, 13)),
        ):
            for i in range(33):
                t = i / 32
                curve.append(tuple((1-t)**3 * start[j] + 3*(1-t)**2*t * control1[j]
                                   + 3*(1-t)*t*t * control2[j] + t**3 * end[j]
                                   for j in (0, 1)))
        draw.line(points(curve), fill=color, width=round(1.8 * scale), joint="curve")
        draw.ellipse((11 * scale, 15.5 * scale, 13 * scale, 17.5 * scale), fill=color)
    elif kind == "feedback":
        # A silver extrusion and pearl face echo the dimensional settings asset.
        draw.polygon(points(((6, 16), (5, 22), (13, 17))), fill="#657787")
        draw.rounded_rectangle((2 * scale, 4 * scale, 22 * scale, 19 * scale),
                               radius=4 * scale, fill="#657787")
        mask = Image.new("L", icon.size)
        face = ImageDraw.Draw(mask)
        face.polygon(points(((6, 15), (5, 21), (13, 16))), fill=255)
        face.rounded_rectangle((2 * scale, 3 * scale, 22 * scale, 18 * scale),
                               radius=4 * scale, fill=255)
        gradient = Image.new("RGBA", icon.size)
        shading = ImageDraw.Draw(gradient)
        top, bottom = (255, 255, 255), (163, 180, 197)
        for y in range(icon.height):
            fraction = max(0, min(1, (y / scale - 3) / 18))
            shade = tuple(round(a + (b-a) * fraction) for a, b in zip(top, bottom))
            shading.line((0, y, icon.width, y), fill=(*shade, 255))
        icon.paste(gradient, (0, 0), mask)
        draw = ImageDraw.Draw(icon)
        draw.rounded_rectangle((2.5 * scale, 3.5 * scale, 21.5 * scale, 17.5 * scale),
                               radius=3.5 * scale, outline="#F7FAFD", width=round(.5 * scale))
        for center in (7.5, 12, 16.5):
            # A small lower highlight makes each dot read as an inset.
            draw.ellipse(((center-1) * scale, 10 * scale,
                          (center+1) * scale, 12 * scale), fill="#F4F7FA")
            draw.ellipse(((center-1) * scale, 9.5 * scale,
                          (center+1) * scale, 11.5 * scale), fill="#46596A")
    else:
        raise ValueError(f"Unknown header action icon: {kind}")
    return icon


class WorkflowHeader(ctk.CTkFrame):
    """Brand bar, workflow navigation, and appearance control for the app."""

    DEFAULT_STEPS = (
        "Pre Analysis",
        "1  Load & Crop",
        "2  Segment",
        "3  Flatten",
        "4  rrMCP/AR",
        "5  Create Excel File",
    )

    def __init__(
        self,
        master,
        *,
        version: str,
        on_step_selected: Callable[[int], None],
        on_settings_selected: Callable[[], None] | None = None,
        on_help_selected: Callable[[], None] | None = None,
        on_feedback_selected: Callable[[], None] | None = None,
        logo_path: str | None = None,
        settings_icon_path: str | None = None,
        help_icon_path: str | None = None,
        step_labels: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            master,
            height=96,
            corner_radius=0,
            border_width=0,
            fg_color=COLOR_PAIRS["surface"],
        )
        self.grid_columnconfigure(0, weight=1)
        self._on_step_selected = on_step_selected
        self._step_labels = tuple(step_labels or self.DEFAULT_STEPS)

        top = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        top.grid(row=0, column=0, sticky="ew", padx=18, pady=(10, 6))
        top.grid_columnconfigure(1, weight=1)

        logo_holder = ctk.CTkFrame(
            top,
            width=42,
            height=42,
            corner_radius=SHAPES.corner_radius_md,
            fg_color=COLOR_PAIRS["primary_soft"],
        )
        logo_holder.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        logo_holder.grid_propagate(False)
        self.logo_image = None
        if logo_path and Path(logo_path).is_file():
            with Image.open(logo_path) as source:
                logo = source.convert("RGBA").copy()
            self.logo_image = ctk.CTkImage(
                light_image=logo,
                dark_image=logo,
                size=(34, 34),
            )
            ctk.CTkLabel(logo_holder, text="", image=self.logo_image).place(relx=0.5, rely=0.5, anchor="center")
        else:
            ctk.CTkLabel(
                logo_holder,
                text="A",
                text_color=COLOR_PAIRS["primary"],
                font=ctk.CTkFont(
                    family=TYPOGRAPHY.family,
                    size=TYPOGRAPHY.title_size,
                    weight=TYPOGRAPHY.bold_weight,
                ),
            ).place(relx=0.5, rely=0.5, anchor="center")

        title_row = ctk.CTkFrame(top, fg_color="transparent", corner_radius=0)
        title_row.grid(row=0, column=1, sticky="sw")
        ctk.CTkLabel(
            title_row,
            text="AIDaS",
            anchor="w",
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(
                family=TYPOGRAPHY.family,
                size=TYPOGRAPHY.title_size,
                weight=TYPOGRAPHY.bold_weight,
            ),
        ).pack(side="left")
        ctk.CTkLabel(
            title_row,
            text=f"v{version}",
            width=54,
            height=22,
            corner_radius=11,
            fg_color=COLOR_PAIRS["primary_soft"],
            text_color=COLOR_PAIRS["version_badge_text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.caption_size),
        ).pack(side="left", padx=(8, 0))
        subtitle_row = ctk.CTkFrame(
            top,
            fg_color="transparent",
            corner_radius=0,
        )
        subtitle_row.grid(row=1, column=1, sticky="nw")
        ctk.CTkLabel(
            subtitle_row,
            text="OCT image processing workspace",
            anchor="w",
            text_color=COLOR_PAIRS["muted_text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.caption_size),
        ).pack(side="left")
        self.workflow_progress = None
        self.workflow_progress_label = None

        header_actions = ctk.CTkFrame(top, fg_color="transparent", corner_radius=0)
        header_actions.grid(row=0, column=2, rowspan=2, sticky="e")

        # Keep DPI-aware generated fallbacks; use the original gear/help assets
        # supplied by the application and a matching shaded feedback glyph.
        def action_image(kind, light, dark):
            return OwnedCTkImage(
                header_actions,
                light_image=_header_action_icon(kind, light),
                dark_image=_header_action_icon(kind, dark),
                size=(24, 24),
            )

        if settings_icon_path and Path(settings_icon_path).is_file():
            with Image.open(settings_icon_path) as source:
                settings_icon = source.convert("RGBA").copy()
            self.settings_image = OwnedCTkImage(
                header_actions, light_image=settings_icon, dark_image=settings_icon,
                size=(24, 24),
            )
        else:
            self.settings_image = action_image("settings", "#526174", "#E2E8F0")
        if help_icon_path and Path(help_icon_path).is_file():
            with Image.open(help_icon_path) as source:
                help_icon = source.convert("RGBA").copy()
            self.help_image = OwnedCTkImage(
                header_actions, light_image=help_icon, dark_image=help_icon,
                size=(24, 24),
            )
        else:
            self.help_image = action_image("help", "#176DA6", "#69C2FF")
        self.feedback_image = action_image("feedback", "#334155", "#FFFFFF")
        self.settings_button = ctk.CTkButton(
            header_actions,
            text="",
            image=self.settings_image,
            command=on_settings_selected,
            state="normal" if on_settings_selected is not None else "disabled",
            width=36,
            height=36,
            corner_radius=SHAPES.corner_radius_md,
            border_width=SHAPES.border_width,
            border_color=COLOR_PAIRS["border_strong"],
            fg_color=COLOR_PAIRS["button"],
            hover_color=COLOR_PAIRS["button_hover"],
            text_color=COLOR_PAIRS["text"],
            font=ctk.CTkFont(family="Segoe Fluent Icons", size=21),
            anchor="center",
        )
        self.settings_button.pack(side="left", padx=(0, 4))
        self.settings_tooltip = HoverToolTip(self.settings_button, "Open settings")
        self.help_button = ctk.CTkButton(
            header_actions,
            text="",
            image=self.help_image,
            command=on_help_selected,
            state="normal" if on_help_selected is not None else "disabled",
            width=36,
            height=36,
            corner_radius=SHAPES.corner_radius_md,
            border_width=SHAPES.border_width,
            border_color=COLOR_PAIRS["primary"],
            fg_color=COLOR_PAIRS["button"],
            hover_color=COLOR_PAIRS["primary_soft"],
            text_color=COLOR_PAIRS["primary"],
            font=ctk.CTkFont(
                family="Segoe Fluent Icons",
                size=21,
            ),
            anchor="center",
        )
        self.help_button.pack(side="left")
        self.help_tooltip = HoverToolTip(
            self.help_button,
            "Open the AIDaS workflow tutorial",
        )

        self.feedback_button = ctk.CTkButton(
            header_actions, text="", image=self.feedback_image, command=on_feedback_selected,
            state="normal" if on_feedback_selected is not None else "disabled",
            width=36, height=36, corner_radius=SHAPES.corner_radius_md,
            border_width=SHAPES.border_width, border_color=COLOR_PAIRS["border_strong"],
            fg_color=COLOR_PAIRS["button"], hover_color=COLOR_PAIRS["button_hover"],
            anchor="center",
        )
        self.feedback_button.pack(side="left", padx=(4, 0))
        self.feedback_button._canvas.configure(takefocus=1)
        self.feedback_button.bind("<Return>", lambda _event: self.feedback_button.invoke(), add="+")
        self.feedback_button.bind("<space>", lambda _event: self.feedback_button.invoke(), add="+")
        self.feedback_tooltip = HoverToolTip(self.feedback_button, "Send feedback or report a problem")

        self.navigation = WorkflowNavigation(
            self,
            values=list(self._step_labels),
            command=self._navigate,
            height=34,
        )
        self.navigation.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 10))
        self.select_step(0)

    def _navigate(self, label: str) -> None:
        try:
            index = self._step_labels.index(label)
        except ValueError:
            return
        self._on_step_selected(index)

    def select_step(self, index: int) -> None:
        if 0 <= int(index) < len(self._step_labels):
            selected_index = int(index)
            self.navigation.set(self._step_labels[selected_index])
            self._set_workflow_progress(selected_index)

    def _set_workflow_progress(self, index: int) -> None:
        """(Legacy) Kept for compatibility. Updates are now handled by WorkflowProgressStrip."""
        pass


class AppStatusBar(ctk.CTkFrame):
    """Compact application-wide status bar with an activity indicator."""

    def __init__(self, master, *, text: str) -> None:
        super().__init__(
            master,
            height=30,
            corner_radius=0,
            border_width=0,
            fg_color=COLOR_PAIRS["surface_subtle"],
        )
        self.pack_propagate(False)
        ctk.CTkLabel(
            self,
            text="\u25cf",
            width=18,
            text_color=COLOR_PAIRS["success"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=10),
        ).pack(side="left", padx=(10, 0))
        self.label = ScrollingText(
            self,
            text=text,
            padding=0,
            fg_color=COLOR_PAIRS["surface_subtle"],
            text_color=COLOR_PAIRS["muted_text"],
            font=ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.caption_size),
        )
        self.label.pack(side="left", fill="x", expand=True, padx=(2, 12))

    def set_text(self, text: str) -> None:
        self.label.configure(text=text)


def _resolve_color(widget, color):
    if hasattr(widget, "_apply_appearance_mode"):
        return widget._apply_appearance_mode(color)
    if isinstance(color, (list, tuple)):
        mode = ctk.get_appearance_mode()
        return color[0] if mode.lower() == "light" else color[1]
    return color

class ProgressCircle(tk.Canvas):
    NUMBER_FONT_FAMILY = TYPOGRAPHY.family
    NUMBER_FONT_WEIGHT = "bold"

    @staticmethod
    def default_number_font_size(size: int) -> int:
        """Return the numeral size used by workflow progress markers."""

        return max(9, int(size) // 3)

    def __init__(self, master, size=24, text="", bg_color=None, font_size=None):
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
        self.oval_id = self.create_oval(1, 1, size-1, size-1, fill="", outline="")
        self.text_id = self.create_text(
            size/2, size/2,
            text=text,
            font=(
                self.NUMBER_FONT_FAMILY,
                self.font_size,
                self.NUMBER_FONT_WEIGHT,
            ),
            fill="black"
        )
        self._status_icon_id = self.create_image(0, 0, anchor="nw", state="hidden")

    def _sync_status_icon(self, color):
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

    def set_completion_pulse(self, amount):
        """Tint the existing circle while keeping its icon and layout fixed."""
        amount = min(1.0, max(0.0, float(amount)))
        if amount != self._pulse_amount:
            self._pulse_amount = amount
            self._apply_aidas_theme()

    def update_state(self, fill_color, text_color, text):
        self._fill_color_ref = fill_color
        self._text_color_ref = text_color
        self._state_text = text
        self._apply_aidas_theme()

    def _apply_aidas_theme(self) -> None:
        """Refresh native canvas colors without changing workflow progress."""

        f_color = _resolve_color(self.master, self._fill_color_ref)
        t_color = _resolve_color(self.master, self._text_color_ref)
        amount = self.__dict__.get("_pulse_amount", 0.0)
        if amount:
            channels = self.winfo_rgb(f_color)
            # Pulse away from the foreground to retain readable contrast.
            target = 0 if sum(self.winfo_rgb(t_color)) > 3 * 32767 else 65535
            f_color = "#" + "".join(
                f"{round((value + (target - value) * amount) / 257):02x}"
                for value in channels
            )
        background = _resolve_color(self.master, self.bg_color_ref) if self.bg_color_ref else None
        signature = (background, f_color, t_color, self._state_text)
        previous = self.__dict__.get("_rendered_state")
        if signature == previous:
            return
        if self.bg_color_ref and (previous is None or background != previous[0]):
            self.configure(bg=background)
        if previous is None or f_color != previous[1]:
            self.itemconfig(self.oval_id, fill=f_color, outline=f_color)
        if previous is None or signature[2:] != previous[2:]:
            self.itemconfig(
                self.text_id, fill=t_color, text=self._state_text,
                state="hidden" if self._state_text in ("\u2713", "\u00d7") else "normal",
            )
            self._sync_status_icon(t_color)
        self._rendered_state = signature

    def destroy(self):
        super().destroy()
        self._status_photo = None


class WorkflowProgressStrip(ctk.CTkFrame):
    """Show completed workflow milestones independently of tab selection."""

    COMPLETION_PULSE_DURATION_MS = 240

    # Pre Analysis is optional. Only the five numbered steps earn badges.
    DEFAULT_STEPS = WorkflowHeader.DEFAULT_STEPS[1:]

    def __init__(
        self,
        master,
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

        self.circles_frame = ctk.CTkFrame(self.center_frame, fg_color="transparent")
        self.circles_frame.pack(side="left", padx=(0, 15))
        
        self.circles = []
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
        self.set_workflow_state(set(range(count)), min(count, total - 1))

    def set_workflow_state(self, completed_steps, active_index=0, cancelled_step=None) -> None:
        """Render independent step completion, the active page and cancellation."""
        total = max(1, len(self._step_labels))
        completed = {index for index in completed_steps if 0 <= index < total}
        active_index = min(total - 1, max(-1, int(active_index)))
        state = (frozenset(completed), active_index, cancelled_step)
        if state == self._workflow_state:
            return
        self._cancel_completion_animation()
        self._workflow_state = state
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
            label = "Pre Analysis  ·  E2E to SDB"
        elif len(completed) == total:
            label = f"Workflow complete: {total} of {total} steps"
        else:
            name = self._step_labels[active_index].split("  ", 1)[-1]
            label = f"Step {active_index + 1} of {total}: {name}"
            if active_index == cancelled_step:
                label += " \u2014 Cancelled"
        self.workflow_progress_label.configure(text=label)

    def _cancel_completion_animation(self):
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

    def destroy(self):
        self._cancel_completion_animation()
        super().destroy()

    def select_step(self, index: int) -> None:
        """Compatibility alias for callers that supply a zero-based step index."""

        self.set_completed_steps(index)


__all__ = [
    "AppButton",
    "AppSplitButton",
    "AppStatusBar",
    "ProgressCircle",
    "WorkflowHeader",
    "WorkflowNavigation",
    "WorkflowProgressStrip",
]
