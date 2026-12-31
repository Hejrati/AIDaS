"""CustomTkinter application menu bar for the AIDaS window chrome.

The standard Tk menu uses operating-system colors that cannot reliably follow
CustomTkinter's light/dark appearance.  This component keeps the familiar
File/View/Help layout while rendering both the menu row and its popups with the
shared semantic AIDaS palette.
"""

from __future__ import annotations

from dataclasses import dataclass
import tkinter as tk
from typing import Callable, Literal, Sequence

import customtkinter as ctk

from aidas.core.display import work_area_bounds
from aidas.ui.popups import PopupPanel
from aidas.ui.theme import COLORS, COLOR_PAIRS, TYPOGRAPHY


MenuItemKind = Literal["command", "heading", "separator"]


@dataclass(frozen=True)
class _MenuItem:
    """Description of one popup row."""

    kind: MenuItemKind
    label: str = ""
    command: Callable[[], None] | None = None
    checked: bool = False
    enabled: bool = True


class _PopupSeparator(ctk.CTkFrame):
    """One solid pixel row with symmetric, DPI-scaled insets and spacing."""

    # The row's outer four-pixel margin supplies the other half of the inset.
    _INSET = 4
    _GAP = 4

    def __init__(self, master) -> None:
        self._line_id = None
        super().__init__(
            master, height=2 * self._GAP + 1, corner_radius=0,
            border_width=0, fg_color=COLOR_PAIRS["menu_surface"],
        )
        # Axis-aligned rules need integer pixels, not antialiased strokes.
        self._line_id = tk.Canvas.create_rectangle(self._canvas, 0, 0, 0, 0, outline="")
        self._resize_rule()

    def _resize_rule(self) -> None:
        scale = self._get_widget_scaling()
        self.configure(height=(2 * round(self._GAP * scale) + 1) / scale)

    def _set_scaling(self, *args, **kwargs) -> None:
        super()._set_scaling(*args, **kwargs)
        self._resize_rule()

    def _draw(self, no_color_updates=False) -> None:
        super()._draw(no_color_updates)
        if self._line_id is None:
            return
        scale = self._get_widget_scaling()
        width = round(self._current_width * scale)
        height = round(self._current_height * scale)
        inset = round(self._INSET * scale)
        y = (height - 1) // 2
        tk.Canvas.coords(self._canvas, self._line_id, inset, y, width - inset, y + 1)
        tk.Canvas.itemconfigure(
            self._canvas, self._line_id,
            fill=self._apply_appearance_mode(COLOR_PAIRS["menu_separator"]),
        )


class _PopupCommandRow(ctk.CTkFrame):
    """Paint a command on the frame's canvas without nested label widgets."""

    _CORNER_RADIUS = 4

    def __init__(
        self,
        master,
        *,
        width: int,
        height: int,
        label: str,
        checked: bool,
        enabled: bool,
        check_column_width: int,
        font: ctk.CTkFont,
        on_enter: Callable[[], None],
        on_leave: Callable[[], None],
        on_invoke: Callable[[], None],
    ) -> None:
        self._enabled = bool(enabled)
        self._checked = bool(checked)
        self._selected = False
        self._font = font
        self._check_column_width = check_column_width
        self._text_id = None
        super().__init__(
            master,
            width=width,
            height=height,
            corner_radius=self._CORNER_RADIUS,
            border_width=0,
            fg_color=COLOR_PAIRS["menu_surface"],
            cursor="arrow",
        )
        self._on_enter = on_enter
        self._on_leave = on_leave
        self._on_invoke = on_invoke
        self._pressed = False
        # Draw a geometric tick through the shared antialiased renderer. A
        # font glyph is baseline-dependent and gets jagged at small sizes.
        self._check_id = self._canvas.create_line(
            0, 0, 0, 0, 0, 0, width=1.5, capstyle=tk.ROUND, joinstyle=tk.ROUND,
        )
        self._text_id = self._canvas.create_text(0, 0, text=label, anchor="w")
        self._draw()
        self.bind("<Enter>", self._handle_enter, add="+")
        self.bind("<Leave>", self._handle_leave, add="+")
        self.bind("<ButtonPress-1>", self._handle_press, add="+")
        self.bind("<ButtonRelease-1>", self._handle_invoke, add="+")

    def _draw(self, no_color_updates=False) -> None:
        super()._draw(no_color_updates)
        if self._text_id is None:
            return
        scale = self._get_widget_scaling()
        center_y = self._current_height * scale / 2
        center_x = self._check_column_width * scale / 2
        self._canvas.coords(
            self._check_id,
            center_x - 4 * scale, center_y,
            center_x - scale, center_y + 3 * scale,
            center_x + 4.5 * scale, center_y - 3 * scale,
        )
        self._canvas.itemconfigure(self._check_id, width=1.5 * scale)
        self._canvas.coords(self._text_id, self._check_column_width * scale, center_y)
        font = self._apply_font_scaling(self._font)
        self._canvas.itemconfigure(self._text_id, font=font)
        self._paint_text()

    def _paint_text(self) -> None:
        token = "menu_hover_text" if self._selected else "menu_text"
        if not self._enabled:
            token = "menu_disabled_text"
        color = self._apply_appearance_mode(COLOR_PAIRS[token])
        self._canvas.itemconfigure(self._text_id, fill=color)
        self._canvas.itemconfigure(
            self._check_id, fill=color, state="normal" if self._checked else "hidden"
        )

    def set_checked(self, checked: bool) -> None:
        checked = bool(checked)
        if checked != self._checked:
            self._checked = checked
            self._paint_text()

    def _handle_enter(self, _event=None) -> None:
        if getattr(self, "_enabled", True):
            self._on_enter()

    def _handle_leave(self, _event=None) -> None:
        self._pressed = False
        self._on_leave()

    def _handle_press(self, _event=None) -> str:
        if not getattr(self, "_enabled", True):
            self._pressed = False
            return "break"
        self._pressed = True
        self._on_enter()
        return "break"

    def _handle_invoke(self, event=None) -> str:
        pressed = self._pressed
        self._pressed = False
        if (
            getattr(self, "_enabled", True)
            and pressed
            and self._event_is_inside(event)
        ):
            self._on_invoke()
        return "break"

    def _event_is_inside(self, event) -> bool:
        if event is None:
            return False
        try:
            x = int(event.x_root)
            y = int(event.y_root)
            left = self.winfo_rootx()
            top = self.winfo_rooty()
            return (
                left <= x < left + self.winfo_width()
                and top <= y < top + self.winfo_height()
            )
        except (AttributeError, tk.TclError, TypeError, ValueError):
            return False

    def set_selected(self, selected: bool) -> None:
        """Repaint only when pointer or keyboard selection changes."""

        selected = bool(selected) and self._enabled
        if selected == self._selected:
            return
        self._selected = selected
        self.configure(fg_color=COLOR_PAIRS["menu_hover" if selected else "menu_surface"])

    def set_enabled(self, enabled: bool) -> None:
        """Apply disabled semantics without replacing the cached row."""

        enabled = bool(enabled)
        if enabled == self._enabled:
            return
        self._enabled = enabled
        self._pressed = False
        if not enabled:
            self.set_selected(False)
        self._paint_text()


class _PopupMenu(tk.Toplevel):
    """Borderless CTk popup with mouse and keyboard navigation."""

    _MENU_WIDTH = 220
    _ITEM_MARGIN_X = 4
    _ITEM_GAP_Y = 0
    _EDGE_PADDING_Y = 4
    _ITEM_HEIGHT = 24
    _CHECK_COLUMN_WIDTH = 26
    _HEADING_HEIGHT = 22
    _FONT_SIZE = 13

    def __init__(
        self,
        master,
        *,
        items: Sequence[_MenuItem],
        on_close: Callable[["_PopupMenu"], None],
        on_cycle: Callable[[int], None],
    ) -> None:
        super().__init__(master)
        self.withdraw()
        self.overrideredirect(True)
        self.transient(master.winfo_toplevel())
        self.configure(background=COLORS.menu_surface)

        self._items = tuple(items)
        self._menu_bar = master
        self._on_close = on_close
        self._on_cycle = on_cycle
        self._closed = False
        self._visible = False
        self._selected = -1
        self._buttons: dict[int, _PopupCommandRow] = {}
        self._command_indices: list[int] = []
        self._separators: list[_PopupSeparator] = []
        self._outside_binding: str | None = None
        self._focus_after_id: str | None = None
        self._focus_check_after_id: str | None = None

        # Share fonts and use the longest label to avoid clipping at high DPI.
        command_font = ctk.CTkFont(family=TYPOGRAPHY.family, size=self._FONT_SIZE)
        heading_font = ctk.CTkFont(family=TYPOGRAPHY.family, size=TYPOGRAPHY.caption_size)
        menu_width = max(
            self._MENU_WIDTH,
            max((command_font.measure(item.label) for item in self._items), default=0)
            + self._CHECK_COLUMN_WIDTH + 24,
        )

        panel = PopupPanel(self, width=menu_width, corner_radius=4)
        self._panel = panel
        panel.pack(fill="both", expand=True)

        for index, item in enumerate(self._items):
            if item.kind == "separator":
                separator = _PopupSeparator(panel)
                separator.pack(fill="x", padx=self._ITEM_MARGIN_X)
                self._separators.append(separator)
                continue

            if item.kind == "heading":
                ctk.CTkLabel(
                    panel,
                    text=item.label.upper(),
                    height=self._HEADING_HEIGHT,
                    anchor="w",
                    text_color=COLOR_PAIRS["menu_muted_text"],
                    font=heading_font,
                ).pack(
                    fill="x",
                    padx=(
                        self._ITEM_MARGIN_X + self._CHECK_COLUMN_WIDTH,
                        self._ITEM_MARGIN_X,
                    ),
                    pady=(self._EDGE_PADDING_Y if index == 0 else 0, 0),
                )
                continue

            button = _PopupCommandRow(
                panel,
                width=menu_width - (2 * self._ITEM_MARGIN_X),
                height=self._ITEM_HEIGHT,
                label=item.label,
                checked=item.checked,
                enabled=item.enabled,
                check_column_width=self._CHECK_COLUMN_WIDTH,
                font=command_font,
                on_enter=lambda row=index: self._select(row),
                on_leave=lambda row=index: self._clear_selection(row),
                on_invoke=lambda row=index: self._invoke(row),
            )
            button.pack(
                fill="x",
                padx=self._ITEM_MARGIN_X,
                pady=(
                    self._EDGE_PADDING_Y if index == 0 else self._ITEM_GAP_Y,
                    self._EDGE_PADDING_Y
                    if index == len(self._items) - 1
                    else self._ITEM_GAP_Y,
                ),
            )
            self._buttons[index] = button
            if item.enabled:
                self._command_indices.append(index)

        # Negotiate once during construction; cached opens retain this layout.
        panel.update_idletasks()
        requested_width = max(1, panel.winfo_reqwidth())
        requested_height = max(1, panel.winfo_reqheight())
        self._layout_scaling = panel._get_widget_scaling()
        self.geometry(f"{requested_width}x{requested_height}")

        self.bind("<Escape>", self._close_from_event, add="+")
        self.bind("<Up>", lambda _event: self._move_selection(-1), add="+")
        self.bind("<Down>", lambda _event: self._move_selection(1), add="+")
        self.bind("<Home>", lambda _event: self._select_edge(first=True), add="+")
        self.bind("<End>", lambda _event: self._select_edge(first=False), add="+")
        self.bind("<Return>", self._invoke_selected, add="+")
        self.bind("<KP_Enter>", self._invoke_selected, add="+")
        self.bind("<Left>", lambda _event: self._cycle(-1), add="+")
        self.bind("<Right>", lambda _event: self._cycle(1), add="+")
        self.bind("<FocusOut>", self._schedule_focus_check, add="+")

        self._owner = master.winfo_toplevel()

    def set_items(self, items: Sequence[_MenuItem]) -> None:
        """Refresh commands, checks, and states without rebuilding widgets."""

        updated = tuple(items)
        if len(updated) != len(self._items) or any(
            old.kind != new.kind or old.label != new.label
            for old, new in zip(self._items, updated)
        ):
            raise ValueError("Cached popup menu structure cannot change")
        self._items = updated
        enabled_indices: list[int] = []
        for index, row in self._buttons.items():
            row.set_checked(updated[index].checked)
            row.set_enabled(updated[index].enabled)
            if updated[index].enabled:
                enabled_indices.append(index)

        self._command_indices = enabled_indices
        if self._selected not in self._command_indices:
            previous = self._buttons.get(self._selected)
            if previous is not None:
                previous.set_selected(False)
            self._selected = -1
            if self._visible and self._command_indices:
                self._select(self._command_indices[0])

    def show(self, anchor: ctk.CTkButton) -> None:
        """Position and reveal a prebuilt popup without recreating its rows."""

        if self._closed:
            return
        if self._visible:
            self._position_below(anchor)
            self.lift()
            return
        self._visible = True
        self._position_below(anchor)
        # A binding on the owning root receives clicks from its normal widget
        # tree, but not clicks inside this separate popup toplevel. Install it
        # only while visible so the cached hidden menus remain inert.
        self._outside_binding = self._owner.bind(
            "<ButtonPress-1>", self._close_from_owner_click, add="+"
        )
        self.deiconify()
        self.lift()
        self._focus_after_id = self.after_idle(self._focus_if_visible)

    def hide(self) -> None:
        """Withdraw the popup for fast reuse on the next menu click."""

        if self._closed or not self._visible:
            return
        self._visible = False
        self._clear_selection()
        self._cancel_focus_callbacks()
        self._remove_outside_binding()
        self.withdraw()
        self._on_close(self)

    def _focus_if_visible(self) -> None:
        self._focus_after_id = None
        if self._visible and not self._closed:
            try:
                self.focus_force()
            except tk.TclError:
                pass

    def _cancel_focus_callbacks(self) -> None:
        for name in ("_focus_after_id", "_focus_check_after_id"):
            pending = getattr(self, name, None)
            if pending is not None:
                self.after_cancel(pending)
                setattr(self, name, None)

    def _remove_outside_binding(self) -> None:
        binding = self._outside_binding
        self._outside_binding = None
        if not binding:
            return
        try:
            self._owner.unbind("<ButtonPress-1>", binding)
        except tk.TclError:
            pass

    def _position_below(self, anchor: ctk.CTkButton) -> None:
        scaling = self._panel._get_widget_scaling()
        if scaling != self._layout_scaling:
            # Only scaling changes require new geometry negotiation. Ordinary
            # opens must not flush unrelated idle work across the application.
            self.update_idletasks()
            self._layout_scaling = scaling
        # Tk toplevel geometry is in physical pixels. Re-read the CTk panel's
        # request so a cached popup follows changes to widget/DPI scaling.
        width = max(1, self._panel.winfo_reqwidth())
        height = max(1, self._panel.winfo_reqheight())
        x = anchor.winfo_rootx()
        y = anchor.winfo_rooty() + anchor.winfo_height()
        left, top, right, bottom = work_area_bounds(self, parent=self._owner)
        x = max(left, min(x, right - width))
        if y + height > bottom:
            y = max(top, anchor.winfo_rooty() - height)
        self.geometry(f"{width}x{height}+{x}+{y}")

    def _apply_aidas_theme(self) -> None:
        self.configure(background=COLORS.menu_surface)

    def _clear_selection(self, index: int | None = None) -> None:
        if index is not None and index != self._selected:
            return
        previous = self._buttons.get(self._selected)
        if previous is not None:
            previous.set_selected(False)
        self._selected = -1

    def _select(self, index: int) -> None:
        if index not in self._command_indices:
            return
        if index == self._selected:
            return
        previous = self._buttons.get(self._selected)
        if previous is not None:
            previous.set_selected(False)
        self._selected = index
        self._buttons[index].set_selected(True)

    def _move_selection(self, delta: int) -> str:
        if not self._command_indices:
            return "break"
        try:
            position = self._command_indices.index(self._selected)
        except ValueError:
            position = 0 if delta >= 0 else len(self._command_indices) - 1
        else:
            position = (position + delta) % len(self._command_indices)
        self._select(self._command_indices[position])
        return "break"

    def _select_edge(self, *, first: bool) -> str:
        if self._command_indices:
            self._select(self._command_indices[0 if first else -1])
        return "break"

    def _invoke(self, index: int) -> None:
        item = self._items[index]
        command = item.command
        if not item.enabled or command is None:
            return
        self.hide()
        command()

    def _invoke_selected(self, _event=None) -> str:
        if self._selected in self._command_indices:
            self._invoke(self._selected)
        return "break"

    def _cycle(self, delta: int) -> str:
        # The owner captures the active menu before hiding this cached popup,
        # then reveals the adjacent cached menu.
        self._on_cycle(delta)
        return "break"

    def _close_from_event(self, _event=None) -> str:
        self.hide()
        return "break"

    def _close_from_owner_click(self, event=None) -> None:
        # Menu-bar buttons own their toggle/switch behavior. Let their command
        # run after ButtonPress instead of destroying and reopening the popup.
        widget = getattr(event, "widget", None)
        while widget is not None:
            if widget is self._menu_bar:
                return
            widget = getattr(widget, "master", None)
        self.hide()

    def _schedule_focus_check(self, _event=None) -> None:
        if self._visible and not self._closed and self._focus_check_after_id is None:
            self._focus_check_after_id = self.after(20, self._close_if_focus_outside)

    def _close_if_focus_outside(self) -> None:
        self._focus_check_after_id = None
        if self._closed or not self._visible:
            return
        focused = self.focus_get()
        widget = focused
        while widget is not None:
            if widget is self:
                return
            widget = getattr(widget, "master", None)
        self.hide()

    def destroy(self) -> None:
        if self._closed:
            return
        was_visible = self._visible
        self._closed = True
        self._visible = False
        self._cancel_focus_callbacks()
        self._remove_outside_binding()
        try:
            super().destroy()
        finally:
            if was_visible:
                self._on_close(self)


class ApplicationMenuBar(ctk.CTkFrame):
    """Fully themed File/View/Help application menu.

    The widget is an ordinary CTk frame: callers can ``pack`` or ``grid`` it at
    the top of a window.  ``set_appearance`` updates the checked View entry;
    CustomTkinter itself automatically redraws every dual-color token.
    """

    MENU_NAMES = ("File", "View", "Help")
    _BAR_HEIGHT = 30
    _BUTTON_WIDTH = 50
    _BUTTON_HEIGHT = 24
    _ROW_PADDING_X = 6
    _ROW_PADDING_Y = (2, 3)
    _BUTTON_GAP = 2

    def __init__(
        self,
        master,
        *,
        appearance_modes: Sequence[str],
        current_appearance: str,
        set_appearance_command: Callable[[str], None],
        browse_e2e_command: Callable[[], None],
        browse_sdb_command: Callable[[], None],
        check_updates_command: Callable[[], None],
        about_command: Callable[[], None],
        exit_command: Callable[[], None] | None = None,
        interface_modes: Sequence[str] = (),
        current_interface: str = "Modern",
        set_interface_command: Callable[[str], None] | None = None,
        tutorial_command: Callable[[], None] | None = None,
        feedback_command: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            master,
            height=self._BAR_HEIGHT,
            corner_radius=0,
            border_width=0,
            fg_color=COLOR_PAIRS["menu_bar"],
        )
        self.pack_propagate(False)
        self.grid_propagate(False)

        self._appearance_modes = tuple(str(mode) for mode in appearance_modes)
        self._current_appearance = self._canonical_appearance(current_appearance)
        self._set_appearance_command = set_appearance_command
        self._interface_modes = tuple(str(mode) for mode in interface_modes)
        self._current_interface = self._canonical_interface(current_interface)
        self._set_interface_command = set_interface_command
        self._browse_e2e_command = browse_e2e_command
        self._browse_sdb_command = browse_sdb_command
        self._check_updates_command = check_updates_command
        self._about_command = about_command
        self._tutorial_command = tutorial_command
        self._feedback_command = feedback_command
        self._exit_command = exit_command or master.winfo_toplevel().destroy
        self._popup: _PopupMenu | None = None
        self._popup_cache: dict[str, _PopupMenu] = {}
        self._active_menu: str | None = None
        self._buttons: dict[str, ctk.CTkButton] = {}
        self._root_bindings: list[tuple[str, str]] = []
        self._suspended = False

        row = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        row.pack(
            side="top",
            fill="x",
            padx=self._ROW_PADDING_X,
            pady=self._ROW_PADDING_Y,
        )
        for menu_name in self.MENU_NAMES:
            button = ctk.CTkButton(
                row,
                text=menu_name,
                command=lambda name=menu_name: self._toggle_menu(name),
                width=self._BUTTON_WIDTH,
                height=self._BUTTON_HEIGHT,
                corner_radius=4,
                border_width=0,
                fg_color="transparent",
                hover_color=COLOR_PAIRS["menu_hover"],
                text_color=COLOR_PAIRS["menu_text"],
                font=ctk.CTkFont(
                    family=TYPOGRAPHY.family,
                    size=TYPOGRAPHY.body_size,
                ),
            )
            button.pack(side="left", padx=(0, self._BUTTON_GAP))
            button.bind("<Enter>", lambda _event, name=menu_name: self._hover_menu(name), add="+")
            button.bind("<Down>", lambda _event, name=menu_name: self._open_from_key(name), add="+")
            button.bind("<Return>", lambda _event, name=menu_name: self._open_from_key(name), add="+")
            button.bind("<space>", lambda _event, name=menu_name: self._open_from_key(name), add="+")
            button.bind("<Left>", lambda _event, name=menu_name: self._focus_adjacent(name, -1), add="+")
            button.bind("<Right>", lambda _event, name=menu_name: self._focus_adjacent(name, 1), add="+")
            self._buttons[menu_name] = button

        ctk.CTkFrame(
            self,
            height=1,
            corner_radius=0,
            fg_color=COLOR_PAIRS["border"],
        ).place(relx=0, rely=1, relwidth=1, anchor="sw")

        self._bind_root_shortcuts()

        # Popup construction is the expensive part of CustomTkinter menus
        # (font/canvas creation and anti-aliased drawing). Build each menu once
        # while the startup splash is visible, then only show/hide it on click.
        for menu_name in self.MENU_NAMES:
            self._popup_cache[menu_name] = self._create_popup(menu_name)

    def _bind_root_shortcuts(self) -> None:
        if self._root_bindings:
            return
        owner = self.winfo_toplevel()
        for sequence, name in (("<Alt-f>", "File"), ("<Alt-v>", "View"), ("<Alt-h>", "Help")):
            binding = owner.bind(
                sequence,
                lambda _event, menu=name: self._open_from_key(menu),
                add="+",
            )
            if binding:
                self._root_bindings.append((sequence, binding))
        binding = owner.bind("<F10>", lambda _event: self._open_from_key("File"), add="+")
        if binding:
            self._root_bindings.append(("<F10>", binding))

    def _unbind_root_shortcuts(self) -> None:
        try:
            owner = self.winfo_toplevel()
        except tk.TclError:
            owner = None
        for sequence, binding in self._root_bindings:
            if owner is None:
                break
            try:
                owner.unbind(sequence, binding)
            except tk.TclError:
                # One stale Tcl command must not prevent the remaining global
                # shortcuts from being released before this menu is cached.
                continue
        self._root_bindings.clear()

    def suspend(self) -> None:
        """Hide the Modern menu and disable its global shortcuts for reuse."""

        self._suspended = True
        self.close_menu()
        for popup in self._popup_cache.values():
            popup.hide()
        self._unbind_root_shortcuts()
        try:
            self.pack_forget()
        except tk.TclError:
            pass

    def resume(self) -> None:
        """Reactivate a cached Modern menu after leaving Classic mode."""

        self._suspended = False
        self._bind_root_shortcuts()

    @property
    def current_appearance(self) -> str:
        """Return the appearance currently marked in the View menu."""

        return self._current_appearance

    def set_appearance(self, mode: str) -> None:
        """Update the checked appearance entry without invoking its callback."""

        self._current_appearance = self._canonical_appearance(mode)
        popup = self._popup_cache.get("View")
        if popup is not None:
            popup.set_items(self._items_for("View"))

    @property
    def current_interface(self) -> str:
        """Return the interface style currently marked in the View menu."""

        return self._current_interface

    def set_interface(self, mode: str) -> None:
        """Update the checked interface preference without invoking it."""

        self._current_interface = self._canonical_interface(mode)
        popup = self._popup_cache.get("View")
        if popup is not None:
            popup.set_items(self._items_for("View"))

    def close_menu(self) -> None:
        """Close the active popup, if any."""

        popup = self._popup
        if popup is not None:
            popup.hide()

    def _canonical_appearance(self, mode: object) -> str:
        requested = str(mode)
        for candidate in self._appearance_modes:
            if candidate.casefold() == requested.casefold():
                return candidate
        return requested

    def _canonical_interface(self, mode: object) -> str:
        requested = str(mode)
        for candidate in self._interface_modes:
            if candidate.casefold() == requested.casefold():
                return candidate
        if self._interface_modes:
            return self._interface_modes[0]
        return requested

    @property
    def appearance_enabled(self) -> bool:
        """Return whether appearance commands are available in this shell."""

        interface_modes = getattr(self, "_interface_modes", ())
        current = getattr(self, "_current_interface", "Modern")
        return not interface_modes or str(current).casefold() == "modern"

    def _items_for(self, menu_name: str) -> tuple[_MenuItem, ...]:
        if menu_name == "File":
            return (
                _MenuItem("command", "Open E2E or SDB...", self._browse_e2e_command),
                _MenuItem("command", "Browse SDB Parent Directory", self._browse_sdb_command),
                _MenuItem("separator"),
                _MenuItem("command", "Exit", self._exit_command),
            )
        if menu_name == "View":
            interface_items = tuple(
                _MenuItem(
                    "command",
                    mode,
                    lambda selected=mode: self._select_interface(selected),
                    checked=mode == self._current_interface,
                )
                for mode in getattr(self, "_interface_modes", ())
            )
            appearance_items = tuple(
                _MenuItem(
                    "command",
                    mode,
                    lambda selected=mode: self._select_appearance(selected),
                    checked=mode == self._current_appearance,
                    enabled=self.appearance_enabled,
                )
                for mode in self._appearance_modes
            )
            if interface_items:
                return (
                    _MenuItem("heading", "Interface"),
                    *interface_items,
                    _MenuItem("separator"),
                    _MenuItem("heading", "Appearance"),
                    *appearance_items,
                )
            return (_MenuItem("heading", "Appearance"), *appearance_items)
        tutorial_command = getattr(self, "_tutorial_command", None)
        tutorial_items = (
            (
                _MenuItem("command", "Workflow Tutorial...", tutorial_command),
                _MenuItem("separator"),
            )
            if tutorial_command is not None
            else ()
        )
        return (
            *tutorial_items,
            *((_MenuItem("command", "Send feedback...", self._feedback_command),)
              if getattr(self, "_feedback_command", None) is not None else ()),
            _MenuItem("command", "Check for Updates...", self._check_updates_command),
            _MenuItem("separator"),
            _MenuItem("command", "About", self._about_command),
        )

    def _select_appearance(self, mode: str) -> None:
        if not self.appearance_enabled:
            return
        self.set_appearance(mode)
        self._set_appearance_command(self._current_appearance)

    def _select_interface(self, mode: str) -> None:
        self.set_interface(mode)
        callback = self._set_interface_command
        if callback is None:
            return
        selected = self._current_interface
        # A popup row invokes this method from ButtonRelease.  Replacing the
        # application chrome synchronously from that callback can suspend the
        # menu and destroy its active focus chain before Tk has completed the
        # event.  Let the popup callback return first, then switch shells.
        try:
            self.after_idle(lambda: callback(selected))
        except tk.TclError:
            callback(selected)

    def _toggle_menu(self, menu_name: str) -> None:
        if self._active_menu == menu_name and self._popup is not None:
            self.close_menu()
            return
        self._open_menu(menu_name)

    def _create_popup(self, menu_name: str) -> _PopupMenu:
        return _PopupMenu(
            self,
            items=self._items_for(menu_name),
            on_close=self._popup_closed,
            on_cycle=self._cycle_menu,
        )

    def _open_menu(self, menu_name: str) -> None:
        if getattr(self, "_suspended", False) or menu_name not in self._buttons:
            return
        old_popup = self._popup
        if old_popup is not None:
            # Clear first so its close notification cannot overwrite the new
            # active-menu state while switching between cached popups.
            self._popup = None
            old_popup.hide()
        self._reset_button_colors()
        self._active_menu = menu_name
        anchor = self._buttons[menu_name]
        anchor.configure(fg_color=COLOR_PAIRS["menu_hover"])
        popup = self._popup_cache[menu_name]
        popup.set_items(self._items_for(menu_name))
        self._popup = popup
        popup.show(anchor)

    def _open_from_key(self, menu_name: str) -> str:
        self._open_menu(menu_name)
        if self._popup is not None:
            self._popup._select_edge(first=True)
        return "break"

    def _hover_menu(self, menu_name: str) -> None:
        if self._popup is not None and self._active_menu != menu_name:
            self._open_menu(menu_name)

    def _popup_closed(self, popup: _PopupMenu) -> None:
        if self._popup is popup:
            self._popup = None
            self._active_menu = None
            self._reset_button_colors()

    def _reset_button_colors(self) -> None:
        for button in self._buttons.values():
            if button.cget("fg_color") != "transparent":
                button.configure(fg_color="transparent")

    def _cycle_menu(self, delta: int) -> None:
        active = self._active_menu
        try:
            position = self.MENU_NAMES.index(active) if active is not None else 0
        except ValueError:
            position = 0
        self._open_from_key(self.MENU_NAMES[(position + delta) % len(self.MENU_NAMES)])

    def _focus_adjacent(self, menu_name: str, delta: int) -> str:
        position = self.MENU_NAMES.index(menu_name)
        self._buttons[self.MENU_NAMES[(position + delta) % len(self.MENU_NAMES)]].focus_set()
        return "break"

    def destroy(self) -> None:
        self.close_menu()
        for popup in self._popup_cache.values():
            popup.destroy()
        self._popup_cache.clear()
        self._unbind_root_shortcuts()
        super().destroy()


__all__ = ["ApplicationMenuBar"]
