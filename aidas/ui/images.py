"""DPI-aware images attached to their owning Tk interpreter."""

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageTk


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
