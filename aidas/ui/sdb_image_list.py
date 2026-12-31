"""Step 1 image rows with a fixed column for the crop status."""

from io import BytesIO
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw

from aidas.ui.theme import COLORS, COLOR_PAIRS, resolve_color


# Keep the icon fill and tooltip background identical across theme changes.
SDB_STATUS_COLORS = {
    "success": (COLOR_PAIRS["success"], COLOR_PAIRS["surface"]),
    "warning": ("#F5A623", "#382400"),
    "danger": (COLOR_PAIRS["danger"], COLOR_PAIRS["surface"]),
    "uncropped": ("#C4CED8", "#152235"),
}


def _status_icon(status, size):
    """Draw at high resolution so the marks are legible without a symbol font."""
    fill, ink = map(resolve_color, SDB_STATUS_COLORS[status])
    if status == "uncropped":
        image = Image.new("RGBA", (size, size))
        edge = max(1, round(size / 12))
        ImageDraw.Draw(image).rectangle(
            (edge, edge, size - edge - 1, size - edge - 1),
            fill=fill, outline="#687886", width=max(1, round(size / 16)),
        )
        return image

    # The outer edge keeps the mark visible on a same-color selection.
    image = Image.new("RGBA", (128, 128))
    draw = ImageDraw.Draw(image)
    if status == "warning":
        draw.polygon([(64, 0), (128, 121), (0, 121)], fill=COLORS.surface)
        draw.polygon([(64, 13), (118, 115), (10, 115)], fill=fill)
        draw.rounded_rectangle((56, 47, 71, 81), radius=6, fill=ink)
        draw.ellipse((56, 90, 71, 105), fill=ink)
    else:
        draw.ellipse((0, 0, 127, 127), fill=fill, outline=ink, width=7)
        if status == "success":
            draw.line([(29, 63), (53, 87), (99, 40)], fill=ink, width=16, joint="curve")
        else:
            draw.line((38, 38, 90, 90), fill=ink, width=16)
            draw.line((38, 90, 90, 38), fill=ink, width=16)
    return image.resize((size, size), Image.Resampling.LANCZOS)


class SdbImageList(ttk.Treeview):
    """Keep status icons and filenames together during selection and scrolling."""

    def __init__(self, parent):
        super().__init__(
            parent, columns=("filename",), show="tree", height=5,
            selectmode="browse", style="SdbImage.Treeview",
        )
        self.column("filename", width=160, minwidth=60, stretch=True, anchor="w")
        self._icons = {status: tk.PhotoImage(master=self) for status in SDB_STATUS_COLORS}
        self._statuses = []
        self._apply_aidas_theme()
        self.bind("<<TreeviewSelect>>", self._sync_selection_style)

    def status_icon(self, status):
        """Use the same Tk image in the legend and every matching row."""
        return self._icons[status]

    def _apply_aidas_theme(self):
        scale = self.winfo_fpixels("1i") / 96
        size = round(16 * scale)
        width = round(28 * scale)
        self.column("#0", width=width, minwidth=width, stretch=False, anchor="center")
        for status, icon in self._icons.items():
            # Update in place so legend labels follow theme and DPI changes too.
            data = BytesIO()
            _status_icon(status, size).save(data, format="PNG")
            icon.configure(data=data.getvalue(), format="png")
            self.tag_configure(status, image=icon)
            if status != "uncropped":
                self.tag_configure(status, foreground=getattr(COLORS, status),
                                   background=getattr(COLORS, status + "_soft"))

    def replace_rows(self, rows):
        self.delete(*self.get_children())
        self._statuses.clear()
        for index, (label, status) in enumerate(rows):
            self.insert("", "end", iid=str(index), values=(label,), tags=(status,))
            self._statuses.append(status)

    def update_statuses(self, statuses):
        for index, status in enumerate(statuses):
            if self._statuses[index] != status:
                self.item(str(index), tags=(status,))
                self._statuses[index] = status
        self._sync_selection_style()

    def curselection(self):
        """Return numeric indices into the step's ordered SDB paths."""
        return tuple(map(int, self.selection()))

    def select_index(self, index):
        row = str(index)
        self.selection_set(row)
        self.focus(row)
        self.see(row)
        self._sync_selection_style()

    def _sync_selection_style(self, _event=None):
        selection = self.curselection()
        status = self._statuses[selection[0]] if selection else "uncropped"
        style = "SdbImage.Treeview" if status == "uncropped" else f"{status}.SdbImage.Treeview"
        if self.cget("style") != style:
            self.configure(style=style)
