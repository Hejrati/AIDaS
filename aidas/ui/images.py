"""DPI-aware images attached to their owning Tk interpreter."""

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageTk

from aidas.ui.theme import COLOR_PAIRS, resolve_color


class OwnedCTkImage(ctk.CTkImage):
    """Keep CTk's image scaling/cache behavior without using Tk's default root.

    CustomTkinter's PhotoImage factories omit ``master``, which selects the
    first Tk interpreter even when the displaying widget belongs to another.
    An image belongs to one interpreter, just like its owning widget.
    """

    def __init__(self, master, **kwargs):
        self._aidas_image_master = master
        super().__init__(**kwargs)

    def _get_scaled_light_photo_image(self, scaled_size):
        if scaled_size not in self._scaled_light_photo_images:
            self._scaled_light_photo_images[scaled_size] = ImageTk.PhotoImage(
                self._light_image.resize(scaled_size), master=self._aidas_image_master,
            )
        return self._scaled_light_photo_images[scaled_size]

    def _get_scaled_dark_photo_image(self, scaled_size):
        if scaled_size not in self._scaled_dark_photo_images:
            self._scaled_dark_photo_images[scaled_size] = ImageTk.PhotoImage(
                self._dark_image.resize(scaled_size), master=self._aidas_image_master,
            )
        return self._scaled_dark_photo_images[scaled_size]


def close_icon(master, *, size: int) -> OwnedCTkImage:
    """Draw the tab and button X on a transparent background for theme tinting."""
    side = size * 4
    inset = round(side * 2.5 / 12)
    far = side - inset - 1
    stroke = max(1, round(side * 1.75 / 12))
    image = Image.new("RGBA", (side, side))
    draw = ImageDraw.Draw(image)
    draw.line((inset, inset, far, far), fill="white", width=stroke)
    draw.line((inset, far, far, inset), fill="white", width=stroke)
    icon = OwnedCTkImage(master, light_image=image, dark_image=image, size=(size, size))
    icon._aidas_monochrome_action = True
    return icon


class AlertIcon(ctk.CTkLabel):
    """Draw a warning triangle or a circled X independently of installed fonts."""

    def __init__(self, master, *, size=30, **kwargs):
        super().__init__(master, text="", width=size, height=size, **kwargs)
        self._icon_size = size
        self._render_key = None
        self.set_style(COLOR_PAIRS["danger"])

    def set_style(self, color, *, error=False):
        self._color_pair = color
        self._error = error
        self._apply_aidas_theme()

    def _apply_aidas_theme(self):
        color = resolve_color(self._color_pair)
        if self._render_key == (color, self._error):
            return
        # Start with a square, high-resolution master for all display scales.
        image = Image.new("RGBA", (240, 240))
        draw = ImageDraw.Draw(image)
        clear = (0, 0, 0, 0)
        if self._error:
            draw.ellipse((10, 10, 229, 229), fill=color)
            draw.line((76, 76, 163, 163), fill=clear, width=24)
            draw.line((76, 163, 163, 76), fill=clear, width=24)
            for x in (76, 163):
                for y in (76, 163):
                    draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill=clear)
        else:
            points = [(120, 30), (218, 206), (22, 206)]
            draw.polygon(points, fill=color)
            draw.line(points + points[:1], width=24, fill=color)
            for x, y in points:
                draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill=color)
            draw.rounded_rectangle((109, 80, 131, 150), radius=11, fill=clear)
            draw.ellipse((108, 166, 132, 190), fill=clear)
        self.configure(image=OwnedCTkImage(self, light_image=image, size=(self._icon_size,) * 2))
        self._render_key = (color, self._error)
