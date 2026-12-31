from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import ttk
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import customtkinter as ctk
import numpy as np
from PIL import ImageColor

from aidas.steps.step1_resize_raw import Step1Frame
from aidas.ui.theme import COLORS, configure_ttk_styles, resolve_color
from aidas.utils.ui_utils import HoverToolTip
from tests.support.sdb_fixture import build_cmdb, oct_chunk


class Step1LayoutTests(unittest.TestCase):
    def _new_frame(self):
        root = ctk.CTk()
        root.attributes("-alpha", 0)
        self.addCleanup(root.destroy)
        self.addCleanup(HoverToolTip.dismiss_active)
        with patch.object(Step1Frame, "refresh_sdb_list"):
            frame = Step1Frame(root)
        frame.pack(fill="both", expand=True)
        root.geometry("1024x680")
        root.update()
        return frame

    def test_crop_scan_picker_stays_inside_the_canvas_when_scrollbar_visibility_changes(self):
        frame = self._new_frame()
        frame._sdb_crop_selection = SimpleNamespace(layouts=[1, 2], shifted_scans=set())
        frame._sdb_image_info = SimpleNamespace(frame_count=2, scan_index=1)
        frame.view_mode_var.set("source")
        frame._update_sdb_crop_picker()
        picker = frame.sdb_crop_picker_panel
        canvas = frame.image_canvas.canvas
        scrollbar = frame.image_canvas._vsb
        for visible in (True, False, True):
            with self.subTest(visible=visible):
                if visible:
                    scrollbar.grid()
                else:
                    scrollbar.grid_remove()
                frame.update_idletasks()
                self.assertTrue(picker.winfo_ismapped())
                right = picker.winfo_rootx() + picker.winfo_width()
                gap = canvas.winfo_rootx() + canvas.winfo_width() - right
                self.assertGreater(gap, 0)
                self.assertEqual(gap, picker.winfo_rooty() - canvas.winfo_rooty())
                if visible:
                    self.assertLess(right, scrollbar.winfo_rootx())

    def test_saved_crop_warning_keeps_its_icon_and_instructions_inside_the_viewport(self):
        frame = self._new_frame()
        frame._crop_mismatch = True
        frame._update_sdb_warning()
        frame.update()
        warning = frame.sdb_warning
        viewport = frame.image_canvas.canvas
        self.assertIs(warning.master, viewport)
        self.assertTrue(warning.winfo_ismapped())
        self.assertIsNone(frame.grab_current())
        self.assertIsInstance(warning.icon.cget("image"), ctk.CTkImage)
        self.assertEqual(warning.icon.cget("text"), "")
        self.assertGreaterEqual(warning.icon.winfo_width(), 24)
        self.assertEqual(warning.icon.winfo_width(), warning.icon.winfo_height())
        self.assertLess(warning.icon.winfo_x() + warning.icon.winfo_width(), warning.title.winfo_x())
        self.assertEqual(warning.title.winfo_x(), warning.message.winfo_x())
        self.assertIn("Crop & Scale", warning.message.cget("text"))
        for width in (1024, 740, 1200):
            with self.subTest(width=width):
                frame.winfo_toplevel().geometry(f"{width}x680")
                frame.update()
                self.assertGreater(warning.winfo_x(), 0)
                self.assertLess(warning.winfo_x() + warning.winfo_width(), viewport.winfo_width())
                self.assertLess(warning.message.winfo_y() + warning.message.winfo_height(),
                                warning.winfo_height())
        frame._crop_mismatch = False
        frame._update_sdb_warning()
        frame.update()
        self.assertFalse(warning.winfo_ismapped())

    def test_scan_prompt_and_read_only_banner_follow_the_same_severity(self):
        frame = self._new_frame()
        words = np.full((80, 100), 9950, dtype=np.uint16)
        shifted = words.copy()
        shifted[:, :24] = 65535
        cases = (
            ([words, words + 15], "warning", True),
            ([shifted], "danger", False),
            ([words, shifted], "danger", True),
            ([shifted, shifted], "danger", False),
            ([words, words + 30], "warning", True),
        )

        def check_alert(panel, severity):
            accent = getattr(COLORS, severity)
            self.assertEqual(resolve_color(panel.cget("fg_color")), getattr(COLORS, severity + "_soft"))
            self.assertEqual(resolve_color(panel.cget("border_color")), accent)
            self.assertEqual(panel.title._label.cget("foreground"), accent)
            image = panel.icon.cget("image").cget("light_image")
            # The circle extends past the triangle, and the X cuts through its diagonal.
            edge = image.getpixel((image.width // 6, image.height // 2))
            diagonal = image.getpixel((image.width // 3, 2 * image.height // 3))
            solid, cutout = (edge, diagonal) if severity == "danger" else (diagonal, edge)
            self.assertEqual(solid, (*ImageColor.getrgb(accent), 255))
            self.assertEqual(cutout[3], 0)

        with tempfile.TemporaryDirectory() as directory:
            for index, (scans, severity, can_continue) in enumerate(cases):
                with self.subTest(case=index, severity=severity):
                    path = Path(directory) / f"Scan {index} with a long filename that wraps to a second line.sdb"
                    path.write_bytes(build_cmdb([
                        oct_chunk(100, 80, scan, slice_id=i) for i, scan in enumerate(scans)
                    ]))
                    self.assertFalse(frame._open_raw(str(path)))
                    frame.update()
                    prompt = frame.sdb_preview_prompt
                    header = prompt.header
                    title = "Multiple OCT scans detected" if severity == "warning" else "Horizontal OCT shift detected"
                    self.assertEqual(header.title.cget("text"), title)
                    self.assertEqual(header.message.cget("text"), path.name)
                    self.assertEqual(header.icon.cget("image").cget("size"),
                                     frame.sdb_warning.icon.cget("image").cget("size"))
                    check_alert(header, severity)
                    self.assertLess(header.winfo_y() + header.winfo_height(), prompt.message.winfo_y())
                    self.assertEqual(frame.sdb_preview_scan_row.winfo_ismapped(), can_continue)
                    self.assertEqual(frame.sdb_preview_continue_btn.winfo_ismapped(), can_continue)
                    self.assertTrue(frame.sdb_preview_open_btn.winfo_ismapped())
                    self.assertTrue(frame.sdb_preview_cancel_btn.winfo_ismapped())
                    frame.sdb_preview_open_btn.invoke()
                    frame.update()
                    self.assertFalse(prompt.winfo_ismapped())
                    self.assertTrue(frame.sdb_warning.winfo_ismapped())
                    check_alert(frame.sdb_warning, severity)

    def test_legend_icons_and_labels_share_actionable_hover_help(self):
        frame = self._new_frame()
        hints = {
            "Cropped": ("This image is cropped and ready for Step 2.", "Go to Step 2"),
            "Needs attention": ("This file contains multiple OCT scans.", "Continue", "Crop & Scale"),
            "Invalid": ("This file is unreadable or contains a shifted OCT scan.",
                        "unshifted scan", "replace the file", "skip"),
            "Uncropped": ("This image needs cropping.", "Double-click", "crop box", "Crop & Scale"),
        }
        for item in frame.sdb_status_legend.winfo_children():
            icon, caption = item.winfo_children()
            label = caption.cget("text")
            with self.subTest(label=label):
                icon.event_generate("<Enter>")
                tip = HoverToolTip._pending_tooltip
                self.assertIsNotNone(tip)
                self.assertIs(tip.widget, item)
                status, *actions = hints[label]
                self.assertTrue(tip.text.startswith(status), tip.text)
                for phrase in actions:
                    self.assertIn(phrase, tip.text)
                item.event_generate("<Leave>")
                self.assertIsNone(HoverToolTip._pending_tooltip)
                caption.event_generate("<Enter>")
                self.assertIs(HoverToolTip._pending_tooltip, tip)
                item.event_generate("<Leave>")

    def test_legend_tooltip_backgrounds_match_the_status_icons(self):
        frame = self._new_frame()
        colors = {
            "Cropped": COLORS.success,
            "Needs attention": "#F5A623",
            "Invalid": COLORS.danger,
            "Uncropped": "#C4CED8",
        }
        for item in frame.sdb_status_legend.winfo_children():
            icon, caption = item.winfo_children()
            label = caption.cget("text")
            with (
                self.subTest(label=label),
                patch.object(tk.Toplevel, "deiconify"),
                patch.object(item, "winfo_containing", return_value=icon),
            ):
                icon.event_generate("<Enter>")
                frame.update()
                tip = HoverToolTip._active_tooltip
                self.assertIsNotNone(tip)
                panel = tip.tipwindow.winfo_children()[0]
                self.assertEqual(resolve_color(panel.cget("fg_color")), colors[label])
                text = panel.winfo_children()[0]._label
                self.assertEqual(text.cget("background"), colors[label])
                self.assertNotEqual(text.cget("foreground"), colors[label])
                item.event_generate("<Leave>")

    def test_padded_status_column_opens_the_correct_file_after_scrolling(self):
        frame = self._new_frame()
        configure_ttk_styles(ttk.Style(frame))
        paths = [f"folder/scan-{i}.sdb" for i in range(20)]
        frame._sdb_directory_files = {"folder": paths}
        frame._active_sdb_directory = "folder"
        frame._populate_sdb_files("folder", select_first=True)
        tree = frame.sdb_listbox
        frame.update()
        tree.select_index(12)
        frame.update()
        self.assertEqual(tree.curselection(), (12,))
        self.assertEqual(tree.item("11", "tags"), ("uncropped",))
        x, y, width, height = tree.bbox("11", "#0")
        icon = tree.status_icon("uncropped")
        self.assertGreaterEqual(width - icon.width(), 8)
        self.assertGreater(height, icon.height())
        self.assertEqual(tree.bbox("11", "filename")[0], x + width)

        def double_click(y):
            for timestamp in (1000, 1100):
                for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
                    tree.event_generate(event, x=x + width // 2, y=y, time=timestamp)
            frame.update()

        with patch.object(frame, "_open_raw") as open_raw:
            double_click(y + height // 2)
            self.assertEqual(tree.curselection(), (11,))
            open_raw.assert_called_once_with(path=paths[11])

            frame._sdb_directory_files["folder"] = paths[:1]
            frame._populate_sdb_files("folder", select_first=True)
            frame.update()
            double_click(tree.winfo_height() - 5)
            open_raw.assert_called_once_with(path=paths[11])

    def test_handoff_action_stays_in_a_fixed_sidebar_footer(self):
        frame = self._new_frame()
        footer = frame.step_actions_footer
        button = frame.batch_segment_cropped_btn
        self.assertIs(footer.master, frame.sidebar_shell)
        self.assertEqual(footer.pack_info()["side"], "bottom")
        self.assertIs(button.master, footer)
        self.assertEqual(button.pack_info()["fill"], "x")
        for height in (680, 520, 760):
            with self.subTest(height=height):
                frame.winfo_toplevel().geometry(f"1024x{height}")
                frame.update_idletasks()
                self.assertTrue(button.winfo_ismapped())
                self.assertLessEqual(frame.sidebar.winfo_rooty() + frame.sidebar.winfo_height(),
                                     button.winfo_rooty())
                self.assertLessEqual(button.winfo_rooty() + button.winfo_height(),
                                     frame.sidebar_shell.winfo_rooty() + frame.sidebar_shell.winfo_height())


if __name__ == "__main__":
    unittest.main()
