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
from aidas.steps.pre_analysis import PreAnalysisFrame, _combined_preview
from aidas.steps.step1_resize_raw import Step1Frame
from aidas.ui.canvas_prompt import SourceErrorPrompt
from aidas.ui.theme import COLOR_PAIRS, get_interface_mode, refresh_interface_widgets, set_interface_mode
from aidas.utils.e2e_converter import export_sdb, open_e2e
from aidas.utils.sdb_reader import detect_sdb_image, read_sdb_image
from tests.support.sdb_fixture import build_cmdb, ir_chunk, oct_chunk


class CombinedPreviewTests(unittest.TestCase):
    def test_infrared_separator_and_normalized_oct_keep_the_original_pixels(self):
        infrared = np.arange(12, dtype=np.uint8).reshape(3, 4)
        infrared.setflags(write=False)
        for oct_image, expected in (
            ([100, 101, 102, 104], [0, 63, 127, 255]),
            ([65535, 65535, 65535, 65535], [0, 0, 0, 0]),
            ([65535, 0, 257, 514], [255, 0, 1, 2]),
        ):
            with self.subTest(scan=oct_image):
                words = np.array([oct_image], dtype="<u2")
                words.setflags(write=False)
                preview = _combined_preview(words, infrared)
                self.assertEqual(preview.dtype, np.uint8)
                np.testing.assert_array_equal(preview[:3], infrared)
                np.testing.assert_array_equal(preview[3:9], np.zeros((6, 4), dtype=np.uint8))
                np.testing.assert_array_equal(preview[9:], [expected])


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
        self.root.update()  # Deliver tree selections that may start a read.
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

    def _error_prompt(self):
        self.root.update()
        prompts = [child for child in self.frame.image_canvas.winfo_children()
                   if isinstance(child, SourceErrorPrompt)]
        self.assertEqual(len(prompts), 1)
        return prompts[0]

    def test_folder_picker_lists_only_immediate_e2es_and_reads_the_selected_file(self):
        frame = self.frame
        folder = self.source.parent
        second = folder / "zeta.e2e"
        chunks = [oct_chunk(16, 8, np.full((8, 16), 4200), slice_id=0)]
        chunks.extend(ir_chunk(16, 16, kind=kind, slice_id=-1)
                      for kind in (0x40000000, 0x40002710, 0x40002711, 0x40002712))
        second.write_bytes(build_cmdb(chunks))
        nested = folder / "nested.E2E"
        nested.mkdir()
        (nested / "inside.e2e").touch()
        (folder / "unrelated.sdb").touch()
        with (patch("aidas.steps.pre_analysis.filedialog.askdirectory", return_value=str(folder)) as choose,
              patch("aidas.steps.pre_analysis.filedialog.askopenfilename") as file_picker,
              patch("aidas.steps.pre_analysis.open_e2e", wraps=open_e2e) as read):
            frame.open_btn.invoke()
            self._settle()
            self.assertTrue(choose.call_args.kwargs["mustexist"])
            file_picker.assert_not_called()
            read.assert_called_once_with(self.source)
            items = frame.file_tree.get_children()
            self.assertEqual([frame.file_tree.set(item, "filename") for item in items], [self.source.name, second.name])
            self.assertEqual(frame.file_tree.selection(), items[:1])
            self.assertEqual(frame.file_count.cget("text"), "2 files")
            self.assertEqual(frame.scan_label.cget("text"), "Scan 1 of 3")
            self._save()
            self.assertEqual(frame.output, self.destination)
            frame.file_tree.selection_set(items[1])
            self._settle()
            self.assertEqual(read.call_count, 2)
            read.assert_called_with(second)
            self.assertEqual(frame.archive.path, second)
            self.assertEqual(frame.source_label.cget("text"), second.name)
            self.assertEqual(frame.scan_label.cget("text"), "Scan 1 of 1")
            self.assertEqual(frame.slider.cget("state"), "disabled")
            self.assertIsNone(frame.output)
            self.assertEqual(frame.continue_btn.cget("state"), "disabled")
            self.assertEqual(len(frame.series_tree.get_children(frame.series_tree.get_children()[0])), 1)
            np.testing.assert_array_equal(frame._preview[0], np.full((8, 16), 4200))
            self.destination = folder / "second.sdb"
            self._save()
            np.testing.assert_array_equal(read_sdb_image(self.destination, detect_sdb_image(self.destination)),
                                          np.full((8, 16), 4200))

    def test_scan_rows_follow_slider_and_choose_the_exported_scan(self):
        frame = self.frame
        frame.source_path_var.set(str(self.source.parent))
        frame._open_source_from_entry()
        self._settle()
        tree = frame.series_tree
        series, = tree.get_children()
        self.assertTrue(tree.item(series, "open"))
        scans = tree.get_children(series)
        self.assertEqual([tree.item(i, "text") for i in scans], ["Scan 1", "Scan 2", "Scan 3"])
        self.assertEqual(tree.selection(), (scans[0],))
        frame._slide(2)
        self._settle()
        self.assertEqual(tree.selection(), (scans[1],))
        tree.selection_set(scans[2])
        self._settle()
        self.assertEqual(frame.slider.get(), 3)
        self.assertEqual(frame.scan_label.cget("text"), "Scan 3 of 3")
        self._save()
        np.testing.assert_array_equal(read_sdb_image(self.destination, detect_sdb_image(self.destination)),
                                      np.full((8, 16), 3000))

    def test_cancel_preserves_selection_empty_folder_clears_it_and_refresh_finds_new_files(self):
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        self._save()
        with patch("aidas.steps.pre_analysis.filedialog.askdirectory", return_value=""):
            frame.open_btn.invoke()
        self.assertEqual(frame.archive.path, self.source)
        self.assertEqual(frame.output, self.destination)
        empty = self.source.parent / "empty"
        empty.mkdir()
        frame.open_folder(empty)
        self._settle()
        self.assertFalse(frame.file_tree.get_children())
        self.assertFalse(frame.series_tree.get_children())
        self.assertIn("No E2E files", frame.status_var.get())
        self.assertIsNone(frame.image_canvas.get_image())
        self.assertIsNone(frame.output)
        self.assertEqual(frame.continue_btn.cget("state"), "disabled")
        self.assertEqual(frame.convert_btn.cget("state"), "disabled")
        added = empty / "New.E2e"
        added.write_bytes(self.source.read_bytes())
        frame.refresh_btn.invoke()
        self._settle()
        self.assertEqual(frame.archive.path, added)
        self.assertEqual(frame.file_count.cget("text"), "1 file")
        frame.home_btn.invoke()
        self.assertFalse(frame.file_tree.get_children())
        self.assertFalse(frame.series_tree.get_children())

    def test_cloud_folder_is_blocked_before_listing_and_can_retry_with_local_folder(self):
        frame = self.frame
        folder = self.source.parent
        remote = folder / "remote"
        with (patch("aidas.steps.pre_analysis.is_cloud_path", side_effect=lambda p: p == remote),
              patch("aidas.steps.pre_analysis.filedialog.askdirectory", side_effect=[str(remote), str(folder)])):
            with patch("aidas.steps.pre_analysis._e2e_files") as listing:
                frame.open_btn.invoke()
                prompt = self._error_prompt()
                listing.assert_not_called()
            self.assertEqual(prompt.confirm_btn.cget("text"), "Choose Local Folder")
            prompt.confirm_btn.invoke()
            self._settle()
        self.assertEqual(frame.archive.path, self.source)

    def test_folder_error_restores_previous_selection_and_allows_retry(self):
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        missing = self.source.parent / "missing"
        frame.source_path_var.set(str(missing))
        frame.open_folder(missing)
        self._settle()
        prompt = self._error_prompt()
        self.assertEqual(prompt.title.cget("text"), "Could not open the folder")
        self.assertEqual(prompt.confirm_btn.cget("text"), "Choose Another Folder")
        self.assertEqual(frame.source_path_var.get(), str(self.source.parent))
        self.assertEqual(frame.archive.path, self.source)
        prompt.cancel_btn.invoke()

    def test_cloud_picker_blocks_reads_and_allows_retry_with_a_local_copy(self):
        frame = self.frame
        self.root.attributes("-alpha", 0)
        self.root.geometry("1024x680")
        self.root.deiconify()
        self.root.update()
        remote = self.source.with_name("remote.E2E")
        remote.touch()
        with (patch("aidas.steps.pre_analysis.is_cloud_path", side_effect=lambda p: p == remote),
              patch("aidas.steps.pre_analysis.filedialog.askopenfilename",
                    side_effect=[str(remote), str(self.source)]),
              patch("aidas.steps.pre_analysis.open_e2e", wraps=open_e2e) as read):
            frame.browse_source()
            prompt = self._error_prompt()
            self.assertTrue(prompt.winfo_viewable())
            self.assertIs(prompt.grab_current(), prompt)
            self.assertEqual(prompt.title.cget("text"), "Local copy required")
            self.assertEqual(prompt.details.cget("text"), remote.name)
            self.assertIn("local disk", prompt.message.cget("text"))
            self.assertEqual(prompt.cancel_btn.cget("fg_color"), COLOR_PAIRS["danger"])
            self.assertEqual(prompt.confirm_btn.cget("text"), "Choose Local File")
            self.assertEqual(prompt.confirm_btn.cget("fg_color"), COLOR_PAIRS["success_button"])
            self.assertFalse(Config().get("pre_analysis_last_e2e_path"))
            read.assert_not_called()
            prompt.confirm_btn.invoke()
            self._settle()
            read.assert_called_once_with(self.source)
        self.assertFalse(prompt.winfo_exists())
        self.assertIsNone(frame.grab_current())
        self.assertEqual(frame.archive.path, self.source)
        self.assertIsNotNone(frame.image_canvas.get_image())

    def test_cloud_sdb_and_e2e_entries_preserve_the_active_preview_and_output(self):
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        self._save()
        current = frame.image_canvas.get_image()
        with patch("aidas.steps.pre_analysis.is_cloud_path", return_value=True):
            for name in ("other.SDB", "other.e2e"):
                frame.source_path_var.set(str(self.source.with_name(name)))
                frame.refresh_btn.invoke()
                prompt = self._error_prompt()
                self.assertIsNone(frame._sdb_prompt)
                prompt.cancel_btn.invoke()
                self.assertFalse(self.opened)
                self.assertEqual(frame.source_path_var.get(), str(self.source.parent))
                self.assertEqual(Config().get("pre_analysis_last_e2e_path"), str(self.source))
                self.assertIs(frame.image_canvas.get_image(), current)
                self.assertEqual(frame.output, self.destination)

    def test_read_errors_offer_help_for_the_actual_cause(self):
        provider = OSError("Cloud provider is unavailable")
        provider.winerror = 362
        for error, title, detail in (
            (PermissionError("Denied"), "Could not open the file", "Access denied"),
            (ValueError("Invalid E2E header"), "Could not open the file", "Invalid E2E header"),
            (provider, "Local copy required", "local disk"),
        ):
            with self.subTest(error=error), patch("aidas.steps.pre_analysis.open_e2e", side_effect=error):
                self.frame.open_source(self.source)
                self._settle()
                prompt = self._error_prompt()
                self.assertEqual(prompt.title.cget("text"), title)
                self.assertIn(detail, prompt.message.cget("text"))
                self.assertEqual(self.frame.open_btn.cget("state"), "normal")
                self.assertEqual(self.frame.convert_btn.cget("state"), "disabled")
                prompt.cancel_btn.invoke()

    def test_delayed_error_on_a_hidden_tab_does_not_capture_other_tabs(self):
        self.root.attributes("-alpha", 0)
        self.root.geometry("1024x680")
        self.root.deiconify()
        self.root.update()
        self.frame.pack_forget()
        self.root.update()
        with patch("aidas.steps.pre_analysis.open_e2e", side_effect=PermissionError("Denied")):
            self.frame.open_source(self.source)
            self._settle()
        self.assertIsNone(self.root.grab_current())
        self.frame.pack(fill="both", expand=True)
        prompt = self._error_prompt()
        self.assertTrue(prompt.winfo_viewable())
        self.assertIs(self.root.grab_current(), prompt)
        prompt.cancel_btn.invoke()
        self.assertIsNone(self.root.grab_current())

    def test_missing_file_and_preview_error_leave_the_picker_usable(self):
        frame = self.frame
        frame.open_source(self.source.with_name("removed.E2E"))
        prompt = self._error_prompt()
        self.assertIn("no longer available", prompt.message.cget("text"))
        prompt.cancel_btn.invoke()
        with patch.object(frame, "_render", side_effect=tk.TclError("Could not display image")):
            frame.open_source(self.source)
            self._settle()
        prompt = self._error_prompt()
        self.assertIn("Could not display image", prompt.message.cget("text"))
        self.assertIsNone(frame.image_canvas.get_image())
        self.assertIsNone(frame._preview)
        self.assertEqual(frame.open_btn.cget("state"), "normal")
        self.assertEqual(frame.convert_btn.cget("state"), "disabled")
        prompt.cancel_btn.invoke()

    def test_reopening_restores_the_last_good_path_without_loading_until_requested(self):
        with patch("aidas.steps.pre_analysis.filedialog.askopenfilename", return_value=str(self.source)):
            self.frame.browse_source()
            self._settle()
        broken = self.source.with_name("broken.e2e")
        broken.write_bytes(b"CMDb")
        self.frame.open_source(broken)
        self._settle()
        self.frame.destroy()
        self.frame = self._new_frame()
        self.assertEqual(self.frame.source_path_var.get(), str(self.source.parent))
        self.assertIsNone(self.frame.archive)
        self.assertIsNone(self.frame.image_canvas.get_image())
        self.assertFalse(self.frame.file_tree.get_children())
        self.assertIn("Refresh", self.frame.status_var.get())
        with patch("aidas.steps.pre_analysis.filedialog.askdirectory", return_value="") as choose:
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
        self.assertEqual(frame.source_path_var.get(), str(self.source.parent))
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
        with patch("aidas.steps.pre_analysis.filedialog.askdirectory", return_value=str(self.source.parent)) as choose:
            frame.open_btn.invoke()
            self._settle()
        self.assertEqual(Path(choose.call_args.kwargs["initialdir"]), self.source.parent.resolve())
        self.assertEqual(frame.archive.path, self.source)
        frame.source_path_var.set(str(self.destination))
        frame.refresh_btn.invoke()
        self.assertIn("existing E2E", frame.result_label.cget("text"))
        self.assertEqual(frame.archive.path, self.source)
        self.assertIsNotNone(frame.image_canvas.get_image())

    def test_picker_offers_existing_sdb_on_canvas_without_parsing_or_previewing_it(self):
        frame = self.frame
        selected = self.source.with_name("second.SDB")
        selected.write_bytes(b"selected file")
        self.root.attributes("-alpha", 0)
        self.root.geometry("1024x680")
        self.root.deiconify()
        self.root.update()
        with (patch("aidas.steps.pre_analysis.filedialog.askopenfilename", return_value=str(selected)) as choose,
              patch("aidas.steps.pre_analysis.open_e2e") as reader):
            frame.browse_source()
            self._settle()
            patterns = choose.call_args.kwargs["filetypes"][0][1].split()
            for suffix in ("*.sdb", "*.SDB", "*.e2e", "*.E2E"):
                self.assertIn(suffix, patterns)
            reader.assert_not_called()
        prompt = frame._sdb_prompt
        self.assertIs(prompt.master, frame.image_canvas)
        self.assertTrue(prompt.winfo_viewable())
        self.assertIn("Load and Crop .SDB", prompt.title.cget("text"))
        self.assertIn("second tab", prompt.message.cget("text"))
        self.assertEqual(prompt.details.cget("text"), selected.name)
        self.assertEqual(prompt.cancel_btn.cget("fg_color"), COLOR_PAIRS["danger"])
        self.assertEqual(prompt.confirm_btn.cget("text"), "1 Load and Crop .SDB")
        self.assertLess(prompt.confirm_btn._text_label.winfo_reqwidth(), prompt.confirm_btn.winfo_width())
        self.assertEqual(prompt.confirm_btn.cget("fg_color"), COLOR_PAIRS["success_button"])
        self.assertFalse(self.opened)
        self.assertIsNone(frame.image_canvas.get_image())
        self.assertIsNone(frame.output)
        self.assertFalse(Config().get("pre_analysis_last_e2e_path"))
        prompt.confirm_btn.invoke()
        self.assertEqual(self.opened, [selected])
        self.assertIsNone(frame._sdb_prompt)
        self.assertIsNone(frame.grab_current())

    def test_cancel_pasted_sdb_preserves_e2e_scan_and_verified_output(self):
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        frame.next_btn.invoke()
        self._save()
        pixels = frame.image_canvas.get_image().copy()
        archive = frame.archive
        selected = self.destination.with_name("different.sDb")
        selected.write_bytes(b"other scan")
        frame.source_path_var.set(f'  "{selected}"  ')
        frame.refresh_btn.invoke()
        frame._sdb_prompt.cancel_btn.invoke()
        self._settle()
        self.assertFalse(self.opened)
        self.assertIsNone(frame._sdb_prompt)
        self.assertIs(frame.archive, archive)
        self.assertEqual(frame._scan_index, 1)
        self.assertEqual(frame.output, self.destination)
        self.assertEqual(frame.source_path_var.get(), str(self.source.parent))
        self.assertEqual(Config().get("pre_analysis_last_e2e_path"), str(self.source))
        self.assertEqual(frame.continue_btn.cget("state"), "normal")
        np.testing.assert_array_equal(frame.image_canvas.get_image(), pixels)

    def test_missing_sdb_at_confirmation_keeps_user_in_pre_analysis(self):
        self.destination.write_bytes(b"original")
        self.frame.open_source(self.destination)
        self.destination.unlink()
        self.frame._sdb_prompt.confirm_btn.invoke()
        self.assertFalse(self.opened)
        self.assertIsNone(self.frame._sdb_prompt)
        self.assertIn("no longer available", self.frame.result_label.cget("text"))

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
        self.assertEqual(tree.item(first, "text"), "27000")
        self.assertEqual(tree.item(first, "values"), ("3", "16 × 8"))
        self.assertEqual(tree.item(second, "text"), "27001")
        self.assertEqual(tree.item(second, "values"), ("2", "16 × 8"))
        self.assertEqual([len(tree.get_children(row)) for row in (first, second)], [3, 2])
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
        tree.item(first, open=True)
        scan = tree.get_children(first)[2]
        tree.selection_set(scan)
        self._settle()
        self.assertEqual((frame._series_index, frame._scan_index), (0, 2))
        frame.refresh_btn.invoke()
        self._settle()
        self.assertTrue(tree.item(first, "open"))
        self.assertEqual(tree.selection(), (scan,))
        self.assertEqual(frame.slider.get(), 3)
        np.testing.assert_array_equal(frame._preview[0], np.full((8, 16), 2))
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

    def test_scan_slider_keeps_room_for_its_thumb_when_switching_interfaces(self):
        self.addCleanup(set_interface_mode, get_interface_mode(), redraw=False)
        slider = self.frame.slider
        for mode in ("Classic", "Modern", "Classic"):
            with self.subTest(mode=mode):
                set_interface_mode(mode, redraw=False)
                refresh_interface_widgets(self.frame)
                half_height = slider.cget("height") / 2
                thumb_radius = min(slider.cget("button_corner_radius"), half_height)
                self.assertGreater(thumb_radius, 0)
                self.assertGreaterEqual(slider.cget("corner_radius"), thumb_radius)

    def test_drag_shows_scans_while_held_and_releases_on_the_latest_scan(self):
        self.root.attributes("-alpha", 0)
        self.root.geometry("1024x680")
        self.root.deiconify()
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        frame.view.set("OCT")
        frame._render("OCT")
        frame.image_canvas.set_zoom(2)
        track = frame.slider._canvas
        width, y = track.winfo_width(), track.winfo_height() // 2
        track.event_generate("<ButtonPress-1>", x=0, y=y)
        for x, number in ((width // 2, 2), (width, 3), (0, 1)):
            track.event_generate("<B1-Motion>", x=x, y=y)
            self.root.update()
            self.assertFalse(self.errors, self.errors)
            self.assertEqual(frame.scan_label.cget("text"), f"Scan {number} of 3")
            self.assertIn(f"Scan {number}", frame.status_var.get())
            np.testing.assert_array_equal(frame.image_canvas.get_image(), np.full((8, 16), number * 1000))
            self.assertEqual(frame.image_canvas.get_zoom(), 2)
            self.assertEqual(frame.convert_btn.cget("state"), "disabled")

        # A burst should keep one paint scheduled, even when it reverses direction.
        track.event_generate("<B1-Motion>", x=width, y=y)
        pending = frame._slide_job
        self.assertIsNotNone(pending)
        track.event_generate("<B1-Motion>", x=width // 2, y=y)
        self.assertEqual(frame._slide_job, pending)
        track.event_generate("<ButtonRelease-1>", x=width // 2, y=y)
        self.assertIsNone(frame._slide_job)
        self.assertEqual(frame._scan_index, 1)
        self.assertEqual(frame.convert_btn.cget("state"), "normal")
        self._save()
        info = detect_sdb_image(self.destination)
        np.testing.assert_array_equal(read_sdb_image(self.destination, info), np.full((8, 16), 2000))

    def test_grabbing_the_thumb_does_not_jump_in_a_long_series(self):
        self.source.write_bytes(build_cmdb([oct_chunk(16, 8, slice_id=i * 2) for i in range(61)]))
        self.root.attributes("-alpha", 0)
        self.root.geometry("1024x680")
        self.root.deiconify()
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        track = frame.slider._canvas
        width = track.winfo_width()
        radius = track.winfo_height() // 2
        for number, x in ((1, radius), (61, width - radius), (39, round(radius + (width - 2 * radius) * 38 / 60) + 3)):
            with self.subTest(scan=number):
                frame._select(0, number - 1)
                track.event_generate("<ButtonPress-1>", x=x, y=radius)
                self.root.update()
                self.assertEqual(frame.slider.get(), number)
                track.event_generate("<ButtonRelease-1>", x=x, y=radius)
                self.assertEqual(frame._scan_index, number - 1)
        track.event_generate("<ButtonPress-1>", x=width // 2, y=radius)
        track.event_generate("<ButtonRelease-1>", x=width // 2, y=radius)
        self.assertEqual(frame._scan_index, 30)
        self.assertFalse(self.errors, self.errors)

    def test_combined_view_reuses_only_the_matching_infrared_and_checks_the_source(self):
        self.source.write_bytes(build_cmdb([
            oct_chunk(16, 8, slice_id=0), oct_chunk(16, 8, slice_id=2),
            oct_chunk(16, 8, slice_id=4), oct_chunk(12, 8, slice_id=6),
            ir_chunk(32, 32, np.full((32, 32), 33), slice_id=-1),
            ir_chunk(32, 32, np.full((32, 32), 91), slice_id=4),
        ]))
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        original = frame._preview[1]
        fitted = frame._fitted_infrared
        frame._slide(2)
        self._settle()
        self.assertIs(frame._preview[1], original)
        self.assertIs(frame._fitted_infrared, fitted)
        for number, width, value in ((4, 12, 33), (3, 16, 91), (1, 16, 33)):
            frame._slide(number)
            self._settle()
            pixels = frame.image_canvas.get_image()
            self.assertEqual(pixels.shape, (width + 6 + 8, width))
            np.testing.assert_array_equal(pixels[:width], np.full((width, width), value))
        self.source.write_bytes(b"changed")
        frame._slide(2)
        self._settle()
        self.assertIsNone(frame.image_canvas.get_image())
        self.assertIn("changed", frame.result_label.cget("text"))

    def test_reset_during_a_pending_slide_cancels_the_old_preview(self):
        frame = self.frame
        frame.open_source(self.source)
        self._settle()
        frame._slide(3)
        frame.home_btn.invoke()
        self._settle()
        self.assertIsNone(frame._slide_job)
        self.assertIsNone(frame._fitted_infrared)
        self.assertIsNone(frame.image_canvas.get_image())
        self.assertEqual(frame.scan_label.cget("text"), "No scan selected")

    def test_high_dpi_folder_picker_keeps_both_lists_and_all_actions_visible(self):
        frame = self.frame
        sample = self.source.with_name("sample_E2E_right.E2E")
        sample.write_bytes(self.source.read_bytes())
        self.addCleanup(ctk.set_widget_scaling, ctk.ScalingTracker.widget_scaling)
        self.root.attributes("-alpha", 0)
        self.root.geometry("1100x750")
        self.root.deiconify()
        ctk.set_widget_scaling(1.5)
        self.root.update()
        frame.workspace.sash_place(0, 320, 0)
        self.root.update()
        frame.open_folder(sample.parent)
        self._settle()
        for widget in (frame.source_entry, frame.open_btn, frame.refresh_btn, frame.home_btn):
            self.assertTrue(widget.winfo_ismapped())
            self.assertGreaterEqual(widget.winfo_width() + 1, widget.winfo_reqwidth())
        for tree in (frame.file_tree, frame.series_tree):
            self.assertTrue(tree.winfo_ismapped())
            self.assertGreaterEqual(tree.winfo_height(), tree.winfo_reqheight())
        for label in (frame.source_label, frame.source_detail, frame.file_count):
            self.assertGreaterEqual(label.winfo_width() + 1, label._label.winfo_reqwidth())
        self.assertEqual(frame.series_tree.xview(), (0.0, 1.0))
        self.assertLess(frame.open_btn.winfo_rootx() + frame.open_btn.winfo_width(),
                        frame.refresh_btn.winfo_rootx())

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
                self.assertTrue(frame.file_tree.winfo_ismapped())
                self.assertLess(bottom(frame.file_tree), frame.source_label.winfo_rooty())
                self.assertLess(bottom(frame.source_label), frame.series_tree.winfo_rooty())
                self.assertTrue(frame.home_btn.winfo_ismapped())
                self.assertGreaterEqual(frame.open_btn.winfo_width(), frame.open_btn.winfo_reqwidth())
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
        self._error_prompt().cancel_btn.invoke()
        self.assertFalse(self.frame.series_tree.get_children())
        self.assertTrue(self.frame.file_tree.instate(["!disabled"]))
        self.frame.file_tree.selection_set(self.frame.file_tree.get_children()[1])
        self._settle()
        self.assertEqual(self.frame.archive.path, self.source)
        self.assertIsNone(self.frame.output)
        self.assertEqual(self.frame.convert_btn.cget("state"), "normal")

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
    def test_existing_sdb_replaces_pending_preview_and_uses_normal_saved_crop_checks(self):
        step = Step1Frame.__new__(Step1Frame)
        step._sdb_preview = object()
        step._bright_pixel_notice_pending = False
        step._resolve_sdb_preview = Mock(side_effect=lambda _accept: setattr(step, "_sdb_preview", None))
        step._open_raw = Mock(return_value=True)
        step.set_sdb_directory = Mock(return_value=True)
        step.refresh_sdb_list = Mock()
        path = Path("output/selected.SDB").absolute()
        step.open_sdb_from_pre_analysis(path, show_saved=True)
        step._resolve_sdb_preview.assert_called_once_with(False)
        step._open_raw.assert_called_once_with(path=str(path), show_saved=True)
        self.assertEqual(step._active_sdb_directory, str(path.parent))
        step.refresh_sdb_list.assert_called_once_with()

    def test_open_exact_file_and_leave_previous_queue_intact_if_declined(self):
        step = Step1Frame.__new__(Step1Frame)
        step._sdb_preview = None
        step._bright_pixel_notice_pending = False
        step._open_raw = Mock(side_effect=[False, True])
        step.set_sdb_directory = Mock(return_value=True)
        step.refresh_sdb_list = Mock()
        path = Path("output/second.sdb").absolute()
        step.open_sdb_from_pre_analysis(path, show_saved=False)
        step.set_sdb_directory.assert_not_called()
        step.refresh_sdb_list.assert_not_called()
        step.open_sdb_from_pre_analysis(path, show_saved=False)
        step._open_raw.assert_called_with(path=str(path), show_saved=False)
        step.set_sdb_directory.assert_called_once_with(str(path.parent))
        step.refresh_sdb_list.assert_called_once_with()
