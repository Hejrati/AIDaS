"""Interaction checks for the optional E2E workspace."""

from pathlib import Path
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import customtkinter as ctk
import numpy as np

from aidas.core.config import Config
from aidas.steps.pre_analysis import PreAnalysisFrame
from aidas.steps.step1_resize_raw import Step1Frame
from aidas.ui.theme import COLOR_PAIRS
from aidas.utils.e2e_converter import export_sdb, open_e2e
from aidas.utils.sdb_reader import detect_sdb_image, read_sdb_image
from tests.support.sdb_fixture import build_cmdb, ir_chunk, oct_chunk


class PreAnalysisTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = ctk.CTk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.errors = []
        self.root.report_callback_exception = lambda _type, error, _tb: self.errors.append(error)
        self.opened = []
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Config, "CONFIG_DIR", folder / "config"))
        self.enterContext(patch.object(Config, "CONFIG_FILE", Config.CONFIG_DIR / "preferences.json"))
        self.frame = self._new_frame()
        self.source = folder / "test.E2E"
        self.destination = self.source.with_name("converted.sdb")
        records = [
            oct_chunk(16, 8, np.full((8, 16), value), slice_id=index * 2)
            for index, value in enumerate((1000, 2000, 3000))
        ]
        records.extend(ir_chunk(16, 16, kind=kind, slice_id=-1)
                       for kind in (0x40000000, 0x40002710, 0x40002711, 0x40002712))
        self.source.write_bytes(build_cmdb(records))

    def _new_frame(self):
        frame = PreAnalysisFrame(self.root, preferences=Config(), on_open_sdb=self.opened.append)
        frame.pack(fill="both", expand=True)
        self.root.update_idletasks()
        return frame

    def _settle(self):
        deadline = time.monotonic() + 10
        while self.frame._busy or self.frame._slide_job:
            self.root.update()
            self.assertFalse(self.errors, self.errors)
            self.assertLess(time.monotonic(), deadline, "Pre Analysis stopped responding")
            time.sleep(.005)
        self.root.update()
        self.assertFalse(self.errors, self.errors)

    def _save(self):
        with patch("aidas.steps.pre_analysis.filedialog.asksaveasfilename", return_value=str(self.destination)):
            self.frame.convert_btn.invoke()
            self._settle()

    def test_reopening_restores_the_last_good_path_without_loading_until_requested(self):
        with patch("aidas.steps.pre_analysis.filedialog.askopenfilename", return_value=str(self.source)):
            self.frame.open_btn.invoke()
            self._settle()
        broken = self.source.with_name("broken.e2e")
        broken.write_bytes(b"CMDb")
        self.frame.open_source(broken)
        self._settle()
        self.frame.destroy()
        self.frame = self._new_frame()
        self.assertEqual(self.frame.source_path_var.get(), str(self.source))
        self.assertIsNone(self.frame.archive)
        self.assertIsNone(self.frame.image_canvas.get_image())
        with patch("aidas.steps.pre_analysis.filedialog.askopenfilename", return_value="") as choose:
            self.frame.open_btn.invoke()
            self.assertEqual(Path(choose.call_args.kwargs["initialdir"]), self.source.parent)
        self.assertEqual(Config().get("pre_analysis_last_e2e_path"), str(self.source))
        self.assertIsNone(Config().get("sdb_dir"))
        self.frame.refresh_btn.invoke()
        self._settle()
        self.assertEqual(self.frame.archive.path, self.source)
        self.frame.home_btn.invoke()
        self.assertEqual(Config().get("pre_analysis_last_e2e_path"), "")

    def test_missing_saved_file_falls_back_to_its_folder_then_home(self):
        prefs = self.frame.preferences
        prefs.set("pre_analysis_last_e2e_path", str(self.source.parent / "missing.e2e"))
        self.frame.destroy()
        self.frame = self._new_frame()
        self.assertEqual(Path(self.frame.source_path_var.get()), self.source.parent)
        prefs.set("pre_analysis_last_e2e_path", str(self.source.parent / "missing" / "test.e2e"))
        self.frame.destroy()
        self.frame = self._new_frame()
        self.assertEqual(Path(self.frame.source_path_var.get()), self.frame._home_dir)

    def test_path_entry_and_refresh_keep_the_selected_scan_and_home_clears_it(self):
        frame = self.frame
        home = frame.source_path_var.get()
        self.root.attributes("-alpha", 0)
        self.root.geometry("1024x680")
        self.root.deiconify()
        self.root.update()
        entry = frame.source_entry._entry
        entry.focus_force()
        self.root.update()
        frame.source_path_var.set(f'  "{self.source}"  ')
        entry.event_generate("<Return>")
        self._settle()
        self.assertEqual(frame.archive.path, self.source)
        self.assertEqual(frame.source_path_var.get(), str(self.source))
        self.assertEqual(Config().get("pre_analysis_last_e2e_path"), str(self.source))
        frame.next_btn.invoke()
        frame.refresh_btn.invoke()
        self.assertEqual(frame.source_entry.cget("state"), "disabled")
        self._settle()
        self.assertEqual(frame._scan_index, 1)
        self.assertEqual(frame.source_entry.cget("state"), "normal")
        frame.home_btn.invoke()
        self.assertEqual(frame.source_path_var.get(), home)
        self.assertIsNone(frame.archive)
        self.assertIsNone(frame.image_canvas.get_image())
        self.assertEqual(frame.convert_btn.cget("state"), "disabled")

    def test_browse_uses_entered_folder_and_invalid_path_retains_active_preview(self):
        frame = self.frame
        frame.source_path_var.set(str(self.source.parent))
        with patch("aidas.steps.pre_analysis.filedialog.askopenfilename", return_value=str(self.source)) as choose:
            frame.open_btn.invoke()
            self._settle()
        self.assertEqual(Path(choose.call_args.kwargs["initialdir"]), self.source.parent.resolve())
        self.assertEqual(frame.archive.path, self.source)
        frame.source_path_var.set(str(self.destination))
        frame.refresh_btn.invoke()
        self.assertIn("existing E2E", frame.result_label.cget("text"))
        self.assertEqual(frame.archive.path, self.source)
        self.assertIsNotNone(frame.image_canvas.get_image())

    def test_series_tree_switches_previews_and_restores_selection_on_refresh(self):
        chunks = []
        for number, count in enumerate((3, 2)):
            ids = (1, 2, 27000 + number)
            chunks.extend(oct_chunk(16, 8, np.full((8, 16), 100 * number + i), ids=ids, slice_id=i * 2)
                          for i in range(count))
            chunks.extend(ir_chunk(16, 16, ids=ids, kind=kind, slice_id=-1)
                          for kind in (0x40000000, 0x40002710, 0x40002711, 0x40002712))
        self.source.write_bytes(build_cmdb(chunks))
        frame = self.frame
        tree = frame.series_tree
        frame.open_source(self.source)
        self.assertTrue(tree.instate(["disabled"]))
        self._settle()
        first, second = tree.get_children()
        self.assertEqual(tree.item(first, "values"), ("1", "27000", "3"))
        self.assertEqual(tree.item(second, "values"), ("2", "27001", "2"))
        self.assertEqual(tree.selection(), (first,))
        self._save()
        tree.selection_set(second)
        self._settle()
        self.assertEqual((frame._series_index, frame._scan_index), (1, 0))
        self.assertEqual(frame.scan_label.cget("text"), "Scan 1 of 2")
        self.assertIsNone(frame.output)
        self.assertEqual(frame.continue_btn.cget("state"), "disabled")
        self.assertEqual(frame.convert_btn.cget("state"), "normal")
        frame.next_btn.invoke()
        frame.refresh_btn.invoke()
        self._settle()
        self.assertEqual(tree.selection(), (second,))
        self.assertEqual(tree.focus(), second)
        self.assertEqual(frame.scan_label.cget("text"), "Scan 2 of 2")
        frame._render("OCT")
        np.testing.assert_array_equal(frame.image_canvas.get_image(), np.full((8, 16), 101))
        frame.home_btn.invoke()
        self.assertFalse(tree.get_children())
        self.assertTrue(tree.instate(["disabled"]))

    def test_nearby_sdb_does_not_select_a_scan_or_control_conversion(self):
        archive = open_e2e(self.source)
        export_sdb(archive, archive.series[0].scans[1], self.source.with_name("sample.SDB"))
        frame = self.frame
        frame.open_source(self.source)
        self.assertEqual(frame.convert_btn.cget("state"), "disabled")
        self._settle()
        self.assertEqual(frame._scan_index, 0)
        self.assertEqual(frame.convert_btn.cget("state"), "normal")
        self.assertEqual(frame.convert_btn.cget("fg_color"), COLOR_PAIRS["success_button"])
        self.assertEqual(frame.continue_btn.cget("state"), "disabled")
        self.assertEqual(frame.image_canvas.get_image().shape, (30, 16))
        self.assertIsNone(frame.image_canvas.get_roi())
        frame._render("Infrared")
        np.testing.assert_array_equal(frame.image_canvas.get_image(), np.full((16, 16), 127))
        frame._render("OCT")
        np.testing.assert_array_equal(frame.image_canvas.get_image(), np.full((8, 16), 1000))
        self._save()
        info = detect_sdb_image(self.destination)
        np.testing.assert_array_equal(read_sdb_image(self.destination, info), frame.image_canvas.get_image())
        self.assertEqual(frame.result_label.cget("text"), "")

    def test_canvas_status_tracks_zoom_alongside_the_scan_dimensions(self):
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        for mode in ("Infrared + OCT", "OCT", "Infrared"):
            with self.subTest(mode=mode):
                frame._render(mode)
                self.assertIn(f"Zoom {frame.image_canvas.get_zoom():.0%}", frame.status_var.get())
                frame.image_canvas.set_zoom(1.25)
                status = frame.status_var.get()
                self.assertIn("Scan 1", status)
                self.assertIn("OCT 16 × 8 px", status)
                self.assertIn("Infrared 16 × 16 px", status)
                self.assertIn("Zoom 125%", status)
        frame.home_btn.invoke()
        self.assertNotIn("Zoom", frame.status_var.get())

    def test_top_toolbar_and_aligned_footer_adapt_to_window_width(self):
        frame = self.frame
        self.root.attributes("-alpha", 0)
        # Let the layout reach each requested size on small Windows desktops.
        self.root.maxsize(1800, 1100)
        self.root.deiconify()

        def center(widget):
            return widget.winfo_rootx() + widget.winfo_width() / 2

        def bottom(widget):
            return widget.winfo_rooty() + widget.winfo_height()

        heights = {}
        for size in ("1024x680", "1280x820", "1440x900", "1024x680"):
            with self.subTest(size=size):
                self.root.geometry(size)
                self.root.update()
                heights[size] = frame.series_tree.winfo_height()
                self.assertLess(bottom(frame.series_tree), frame.convert_btn.winfo_rooty())
                canvas = frame.image_canvas
                inset = frame.view.winfo_rootx() - canvas.winfo_rootx()
                self.assertTrue(0 <= inset < 20)
                self.assertAlmostEqual(center(frame.slider), center(canvas), delta=1)
                midpoint = (center(frame.prev_btn) + center(frame.next_btn)) / 2
                self.assertAlmostEqual(center(frame.scan_label), midpoint, delta=1)
                self.assertAlmostEqual(center(frame.slider), midpoint, delta=1)
                group_y = (frame.scan_label.winfo_rooty() + bottom(frame.slider)) / 2
                for arrow in (frame.prev_btn, frame.next_btn):
                    self.assertAlmostEqual(group_y, (arrow.winfo_rooty() + bottom(arrow)) / 2, delta=1)
                    self.assertGreaterEqual(frame.scan_label.winfo_rooty(), arrow.winfo_rooty() - 1)
                    self.assertLessEqual(bottom(frame.slider), bottom(arrow) + 1)
                self.assertLessEqual(bottom(frame.view), canvas.winfo_rooty())
                if frame.prev_btn.winfo_rooty() < bottom(frame.view):
                    self.assertLess(frame.view.winfo_rootx() + frame.view.winfo_width(),
                                    frame.prev_btn.winfo_rootx())
                for widget in (frame.prev_btn, frame.scan_label, frame.slider, frame.next_btn):
                    self.assertTrue(widget.winfo_ismapped())
                    self.assertLessEqual(bottom(widget), canvas.winfo_rooty())
                self.assertAlmostEqual(frame.continue_btn.winfo_rooty(),
                                       frame.content_status_bar.winfo_rooty(), delta=1)
                self.assertAlmostEqual(bottom(frame.continue_btn), bottom(frame.content_status_bar), delta=1)
        self.assertGreater(heights["1280x820"], heights["1024x680"])
        self.assertGreater(heights["1440x900"], heights["1280x820"])
        section = frame.ctrl.winfo_children()[0]
        expanded_height = section.winfo_height()
        section.toggle()
        self.root.update()
        self.assertLess(section.winfo_height(), expanded_height)
        section.toggle()
        self.root.update()
        self.assertEqual(section.winfo_height(), expanded_height)
        frame.sidebar.queue_refresh()
        pending = self.root.tk.call("after", "info")
        jobs = frame.sidebar._scroll_refresh_jobs
        self.assertTrue(set(jobs).issubset(pending))
        frame.destroy()
        self.assertTrue(set(jobs).isdisjoint(self.root.tk.call("after", "info")))

    def test_conversion_enables_only_handoff_until_selection_changes(self):
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        frame.next_btn.invoke()
        with patch("aidas.steps.pre_analysis.filedialog.asksaveasfilename", return_value=str(self.destination)):
            frame.convert_btn.invoke()
            self.assertEqual(frame.convert_btn.cget("state"), "disabled")
            self.assertEqual(frame.continue_btn.cget("state"), "disabled")
            self._settle()
        self.assertEqual(frame.output, self.destination)
        self.assertEqual(frame.convert_btn.cget("state"), "disabled")
        self.assertNotEqual(frame.convert_btn.cget("fg_color"), COLOR_PAIRS["success_button"])
        self.assertEqual(frame.continue_btn.cget("state"), "normal")
        self.assertEqual(frame.continue_btn.cget("fg_color"), COLOR_PAIRS["success_button"])
        with patch("aidas.steps.pre_analysis.filedialog.asksaveasfilename") as dialog:
            frame.convert_btn.invoke()
            dialog.assert_not_called()
        frame._render("Infrared")
        frame._slide(2)
        self._settle()
        frame.refresh_btn.invoke()
        self._settle()
        self.assertEqual(frame.convert_btn.cget("state"), "disabled")
        frame.continue_btn.invoke()
        self.assertEqual(self.opened, [self.destination])
        frame._slide(3)
        self.assertEqual(frame.continue_btn.cget("state"), "disabled")
        self._settle()
        self.assertIsNone(frame.output)
        self.assertEqual(frame.convert_btn.cget("state"), "normal")
        self.assertEqual(frame.continue_btn.cget("state"), "disabled")
        self.destination = self.source.with_name("independent.sdb")
        self._save()
        info = detect_sdb_image(self.destination)
        np.testing.assert_array_equal(read_sdb_image(self.destination, info), np.full((8, 16), 3000))

    def test_failed_load_cannot_export_the_previous_scan(self):
        self.frame.open_source(self.source)
        self._settle()
        self._save()
        self.assertTrue(self.destination.is_file())
        broken = self.source.with_name("broken.e2e")
        broken.write_bytes(b"CMDb")
        self.frame.open_source(broken)
        self._settle()
        self.assertIsNone(self.frame.image_canvas.get_image())
        self.assertIsNone(self.frame.output)
        self.assertIsNone(self.frame.archive)
        self.assertEqual(self.frame.continue_btn.cget("state"), "disabled")
        self.assertEqual(self.frame.convert_btn.cget("state"), "disabled")
        self.assertIn("Truncated", self.frame.result_label.cget("text"))

    def test_cancel_failed_save_and_missing_output_keep_conversion_available(self):
        self.destination.write_bytes(b"existing file")
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        with patch("aidas.steps.pre_analysis.filedialog.asksaveasfilename", return_value=""):
            frame.convert_btn.invoke()
        self.assertEqual(frame.convert_btn.cget("state"), "normal")
        self.assertEqual(frame.continue_btn.cget("state"), "disabled")
        self._save()
        self.assertEqual(self.destination.read_bytes(), b"existing file")
        self.assertIn("already exists", frame.result_label.cget("text"))
        self.assertEqual(frame.convert_btn.cget("state"), "normal")
        self.assertEqual(frame.continue_btn.cget("state"), "disabled")
        self.destination = self.source.with_name("new.sdb")
        self._save()
        self.destination.rename(self.source.with_name("moved.sdb"))
        frame.continue_btn.invoke()
        self.assertFalse(self.opened)
        self.assertIn("missing", frame.result_label.cget("text"))
        self.assertEqual(frame.convert_btn.cget("state"), "normal")
        self.assertEqual(frame.continue_btn.cget("state"), "disabled")


class Step1HandoffTests(unittest.TestCase):
    def test_open_exact_file_and_leave_previous_queue_intact_if_declined(self):
        step = Step1Frame.__new__(Step1Frame)
        step._sdb_preview = None
        step._bright_pixel_notice_pending = False
        step._open_raw = Mock(side_effect=[False, True])
        step.set_sdb_directory = Mock(return_value=True)
        step.refresh_sdb_list = Mock()
        path = Path("output/second.sdb").absolute()
        step.open_converted_sdb(path)
        step.set_sdb_directory.assert_not_called()
        step.refresh_sdb_list.assert_not_called()
        step.open_converted_sdb(path)
        step._open_raw.assert_called_with(path=str(path), show_saved=False)
        step.set_sdb_directory.assert_called_once_with(str(path.parent))
        step.refresh_sdb_list.assert_called_once_with()
