from pathlib import Path
import queue
import tempfile
import threading
from types import SimpleNamespace
from tkinter import ttk
import unittest
from unittest.mock import Mock, patch

import customtkinter as ctk
import numpy as np
from scipy.signal import find_peaks

from aidas.steps.step1_resize_raw import Step1Frame, _SdbProblem
from aidas.ui.theme import COLORS, configure_ttk_styles
from aidas.utils.crop_metadata import CropRecord
from aidas.utils.bright_pixels import _occupied_intensities, detect_bright_pixels_in_bands
from aidas.utils.filesystem import DirectoryScanLimitExceeded, find_sdb_directories
from aidas.utils.worker_polling import WorkerCompletionGuard
from aidas.utils.oct_crop import _transition_peaks
from tests.support.sdb_fixture import build_cmdb, oct_chunk


class PreviewEquivalenceTests(unittest.TestCase):
    def test_transition_peaks_match_scipy_including_plateaus_and_endpoints(self):
        rng = np.random.default_rng(47)
        signals = [np.array(values, dtype=float) for values in (
            [], [0], [0, 1], [0, 2, 2, 0], [0, 2, 2, 2, 0],
            [2, 2, 1, 2, 2], [0, 2, 0, 2, 0], [0, np.nan, 2, 0],
        )]
        signals += [rng.integers(0, 10, size=300).astype(float) for _ in range(100)]
        signals += [rng.random(300) for _ in range(100)]
        for signal in signals:
            for threshold in (0, 0.5, 3, 9, 11):
                expected, _ = find_peaks(signal, height=threshold, distance=2)
                np.testing.assert_array_equal(_transition_peaks(signal, threshold), expected)

    def test_integer_histograms_match_sorted_unique_exactly(self):
        rng = np.random.default_rng(19)
        for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32):
            limits = np.iinfo(dtype)
            samples = rng.integers(limits.min, limits.max, size=10000, dtype=dtype)
            samples[:2] = (limits.min, limits.max)
            expected = np.unique(samples, return_counts=True)
            actual = _occupied_intensities(samples)
            for observed, reference in zip(actual, expected):
                np.testing.assert_array_equal(observed, reference)

    def test_bright_pixel_masks_and_thresholds_match_the_original_histogram(self):
        rng = np.random.default_rng(61)
        for dtype in (np.int16, np.uint16, np.float64):
            for _ in range(5):
                image = rng.integers(0, 2000, size=(256, 128)).astype(dtype)
                image[40, 60] = 30000
                original = image.copy()
                actual = detect_bright_pixels_in_bands(image)
                with patch("aidas.utils.bright_pixels._occupied_intensities",
                           side_effect=lambda samples: np.unique(samples, return_counts=True)):
                    expected = detect_bright_pixels_in_bands(image)
                np.testing.assert_array_equal(actual.mask, expected.mask)
                self.assertEqual(actual.threshold, expected.threshold)
                np.testing.assert_array_equal(image, original)


class SidebarScanTests(unittest.TestCase):
    def _frame(self):
        frame = Step1Frame.__new__(Step1Frame)
        frame._active_sdb_directory = "old"
        frame._sdb_directory_files = {}
        frame._saved_output_directories = set()
        frame.sdb_scan_more_label = Mock()
        frame.sdb_scan_tooltip = SimpleNamespace(text="")
        frame.sdb_dir_var = SimpleNamespace(get=lambda: "root")
        frame._render_sdb_directories = Mock()
        frame._preview_selected_sdb = Mock()
        frame.after = Mock(return_value="scan-poll")
        frame.after_cancel = Mock()
        return frame

    def test_refresh_returns_while_worker_is_blocked_and_applies_result_on_poll(self):
        frame = self._frame()
        started, release = threading.Event(), threading.Event()
        events = queue.Queue()
        worker_threads = []
        result = ({"old": ["old/image.sdb"]}, set(), [], {})

        def scan(_root, _cancelled):
            worker_threads.append(threading.get_ident())
            started.set()
            release.wait(3)
            return result

        try:
            with patch.object(Step1Frame, "_scan_sdb_directory", side_effect=scan), \
                    patch("aidas.steps.step1_resize_raw.queue.Queue", return_value=events):
                frame.refresh_sdb_list(preview_first=True)
                self.assertTrue(started.wait(1))
                self.assertNotEqual(worker_threads, [threading.get_ident()])
                self.assertTrue(frame._sdb_scan_pending)
                frame._preview_selected_sdb.assert_not_called()
                release.set()
                delivered = events.get(timeout=2)
                events.put(delivered)
                poll = frame.after.call_args.args[1]
                poll()
            self.assertFalse(frame._sdb_scan_pending)
            self.assertEqual(frame._sdb_directory_files, result[0])
            self.assertEqual(frame._active_sdb_directory, "old")
            frame._preview_selected_sdb.assert_called_once()
        finally:
            release.set()
            frame._cancel_sdb_scan()

    def test_cancelled_or_changed_root_never_publishes_a_stale_queue(self):
        frame = self._frame()
        events = queue.Queue()
        events.put(({"stale": []}, set(), [], {}))
        cancelled = frame._sdb_scan_cancel = threading.Event()
        frame._sdb_scan_pending = True
        frame._sdb_scan_after_id = "scan-poll"
        frame._cancel_sdb_scan()
        frame._poll_sdb_scan(events, cancelled, "root", None, True)
        self.assertEqual(frame._sdb_directory_files, {})
        frame._preview_selected_sdb.assert_not_called()
        frame.after_cancel.assert_called_once_with("scan-poll")

        cancelled = frame._sdb_scan_cancel = threading.Event()
        frame._poll_sdb_scan(events, cancelled, "different-root", None, True)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(frame._sdb_directory_files, {})

    def test_oversized_scan_is_inline_and_never_previews_partial_results(self):
        frame = self._frame()
        frame.status_var = SimpleNamespace(set=Mock())
        events = queue.Queue()
        error = DirectoryScanLimitExceeded()
        events.put(error)
        cancelled = frame._sdb_scan_cancel = threading.Event()
        frame._sdb_scan_pending = True
        with patch("aidas.steps.step1_resize_raw.messagebox.showerror") as popup:
            frame._poll_sdb_scan(events, cancelled, "root", None, True)
        self.assertFalse(frame._sdb_scan_pending)
        self.assertEqual(frame._sdb_directory_files, {})
        self.assertEqual(frame._saved_output_directories, set())
        frame.status_var.set.assert_called_once_with(str(error))
        self.assertIn("select another folder", frame.sdb_scan_more_label.configure.call_args.kwargs["text"])
        frame._preview_selected_sdb.assert_not_called()
        frame.after.assert_not_called()
        popup.assert_not_called()

    def test_dead_scan_worker_without_result_stops_after_five_empty_polls(self):
        frame = self._frame()
        frame._sdb_scan_pending = True
        frame._sdb_scan_guard = WorkerCompletionGuard(SimpleNamespace(is_alive=lambda: False))
        cancelled = frame._sdb_scan_cancel = threading.Event()
        events = queue.Queue()
        for _ in range(5):
            frame._poll_sdb_scan(events, cancelled, "root", None, True)
        self.assertEqual(frame.after.call_count, 4)
        self.assertFalse(frame._sdb_scan_pending)
        self.assertIsNone(frame._sdb_scan_after_id)
        self.assertIn("without returning a result", str(frame._sdb_scan_error))
        frame._preview_selected_sdb.assert_not_called()

    def test_live_scan_is_not_aborted_by_five_poll_rule(self):
        frame = self._frame()
        frame._sdb_scan_pending = True
        frame._sdb_scan_guard = WorkerCompletionGuard(SimpleNamespace(is_alive=lambda: True))
        cancelled = frame._sdb_scan_cancel = threading.Event()
        events = queue.Queue()
        for _ in range(25):
            frame._poll_sdb_scan(events, cancelled, "root", None, True)
        self.assertTrue(frame._sdb_scan_pending)
        self.assertEqual(frame.after.call_count, 25)
        self.assertNotIn("_sdb_scan_error", frame.__dict__)

    def test_queued_completion_wins_over_dead_worker_guard(self):
        frame = self._frame()
        frame._sdb_scan_pending = True
        frame._sdb_scan_guard = WorkerCompletionGuard(SimpleNamespace(is_alive=lambda: False))
        cancelled = frame._sdb_scan_cancel = threading.Event()
        events = queue.Queue()
        for _ in range(4):
            frame._poll_sdb_scan(events, cancelled, "root", None, True)
        events.put(({"valid": ["valid/image.sdb"]}, set(), [], {}))
        frame._poll_sdb_scan(events, cancelled, "root", None, True)
        self.assertEqual(frame._sdb_directory_files, {"valid": ["valid/image.sdb"]})
        self.assertFalse(frame._sdb_scan_pending)
        self.assertNotIn("_sdb_scan_error", frame.__dict__)
        frame._preview_selected_sdb.assert_called_once()

    def test_scan_thread_start_failure_restores_state_immediately(self):
        frame = self._frame()
        with patch("aidas.steps.step1_resize_raw.threading.Thread") as thread:
            thread.return_value.start.side_effect = RuntimeError("Cannot create scan thread")
            frame.refresh_sdb_list(preview_first=True)
        self.assertFalse(frame._sdb_scan_pending)
        self.assertIn("Cannot create scan thread", str(frame._sdb_scan_error))
        frame.after.assert_not_called()
        frame._preview_selected_sdb.assert_not_called()

    def test_scan_thread_construction_failure_does_not_leave_a_pending_scan(self):
        frame = self._frame()
        with patch("aidas.steps.step1_resize_raw.threading.Thread", side_effect=RuntimeError("No thread resources")):
            frame.refresh_sdb_list(preview_first=True)
        self.assertFalse(frame._sdb_scan_pending)
        self.assertIn("No thread resources", str(frame._sdb_scan_error))
        frame.after.assert_not_called()

    def test_scan_keeps_order_and_ignores_unverified_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.sdb").touch()
            (root / "A.SDB").touch()
            (root / "light.hdr").touch()
            (root / "light.img").touch()
            files, saved, errors, flagged = Step1Frame._scan_sdb_directory(root, threading.Event())
            self.assertEqual(files[str(root)], [str(root / "A.SDB"), str(root / "b.sdb")])
            self.assertEqual(saved, {})
            self.assertEqual(errors, [])
            self.assertEqual(flagged, {})
            cancelled = threading.Event()
            cancelled.set()
            self.assertEqual(find_sdb_directories(root, cancel_event=cancelled)[0], {})

    def test_scan_flags_malformed_multiscan_and_shifted_before_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            words = np.full((80, 100), 9950, dtype=np.uint16)
            (root / "single.sdb").write_bytes(build_cmdb([oct_chunk(100, 80, words)]))
            (root / "legacy.sdb").write_bytes(bytes(range(128)))
            (root / "malformed.sdb").write_bytes(b"CMDb")
            (root / "multiple.sdb").write_bytes(build_cmdb([oct_chunk(7, 3), oct_chunk(7, 3, slice_id=2)]))
            words[:, :24] = 65535
            (root / "shift.sdb").write_bytes(build_cmdb([oct_chunk(100, 80, words)]))
            (root / "multiple-shifted.sdb").write_bytes(build_cmdb([
                oct_chunk(7, 3), oct_chunk(100, 80, words, slice_id=2),
            ]))

            with patch("aidas.utils.sdb_reader._edb_confirmation") as read_metadata:
                files, _, _, flagged = Step1Frame._scan_sdb_directory(root, threading.Event())

            self.assertEqual(len(files[str(root)]), 6)
            self.assertEqual(flagged, {
                Step1Frame._path_key(root / "malformed.sdb"): _SdbProblem.UNREADABLE,
                Step1Frame._path_key(root / "multiple.sdb"): _SdbProblem.MULTIPLE,
                Step1Frame._path_key(root / "multiple-shifted.sdb"): _SdbProblem.MULTIPLE_SHIFTED,
                Step1Frame._path_key(root / "shift.sdb"): _SdbProblem.SHIFTED,
            })
            read_metadata.assert_not_called()

    def test_rescan_restores_repaired_files_and_previews_an_unflagged_file(self):
        frame = self._frame()
        paths = ["root/multiple.sdb", "root/repaired.sdb"]
        multiple, repaired = map(Step1Frame._path_key, paths)
        frame._rejected_sdbs = {repaired: _SdbProblem.UNREADABLE}
        frame._sdb_files = paths
        frame.sdb_listbox = Mock()
        frame.sdb_listbox.curselection.return_value = (0,)
        events = queue.Queue()
        events.put(({"root": paths}, set(), [], {multiple: _SdbProblem.MULTIPLE}))

        frame._poll_sdb_scan(events, threading.Event(), "root", None, True)

        self.assertEqual(frame._rejected_sdbs, {multiple: _SdbProblem.MULTIPLE})
        self.assertFalse(frame._sdb_image_is_saved("root", paths[1]))
        frame.sdb_listbox.select_index.assert_called_once_with(1)
        frame._preview_selected_sdb.assert_called_once()

        frame._preview_selected_sdb.reset_mock()
        events.put(({"root": paths}, set(), [], {
            multiple: _SdbProblem.MULTIPLE, repaired: _SdbProblem.SHIFTED,
        }))
        frame._poll_sdb_scan(events, threading.Event(), "root", None, True)
        frame._preview_selected_sdb.assert_not_called()

    def test_multiscan_row_matches_legend_after_save_refresh_and_undo(self):
        root = ctk.CTk()
        root.withdraw()
        self.addCleanup(root.destroy)
        style = ttk.Style(root)
        configure_ttk_styles(style)
        with patch.object(Step1Frame, "refresh_sdb_list"):
            frame = Step1Frame(root)
        tree = frame.sdb_listbox
        for item, (label, status) in zip(frame.sdb_status_legend.winfo_children(), (
            ("Cropped", "success"), ("Needs attention", "warning"), ("Invalid", "danger"),
            ("Uncropped", "uncropped"),
        ), strict=True):
            marker, caption = item.winfo_children()
            self.assertEqual(caption.cget("text"), label)
            icon = tree.status_icon(status)
            self.assertEqual(icon.width(), icon.height())
            self.assertGreater(icon.width(), 0)
            self.assertEqual(tree.tk.splitlist(marker.cget("image")), (str(icon),))
            self.assertEqual(tree.tk.splitlist(tree.tag_configure(status, "image")), (str(icon),))

        def assert_color(expected):
            status, = tree.item("0", "tags")
            self.assertEqual(str(tree.tag_configure(status, "foreground")), expected)
            self.assertEqual(style.lookup(tree.cget("style"), "background", ("selected",)), expected)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "two_oct_scans.sdb"
            words = np.full((80, 100), 9950, dtype=np.uint16)
            path.write_bytes(build_cmdb([
                oct_chunk(100, 80, words), oct_chunk(100, 80, words + 15, slice_id=2),
            ]))
            frame.sdb_dir_var.set(directory)
            frame._sdb_directory_files = {directory: [str(path)]}
            self.assertFalse(frame._open_raw(str(path)))
            frame.sdb_preview_scan_var.set("2")
            self.assertTrue(frame._continue_sdb_preview())
            assert_color(COLORS.warning)
            start, width, height = frame._crop_oct_layout
            frame._set_roi_and_entries(0, start // frame.raw_image.shape[1], width, height)
            self.assertTrue(frame._crop_and_scale())
            assert_color(COLORS.success)
            self.assertEqual(frame.sdb_listbox.curselection(), (0,))
            self.assertIn("Multiple OCT scans", frame.sdb_listbox.set("0", "filename"))
            frame._refresh_sdb_progress_colors()
            assert_color(COLORS.success)
            frame._render_sdb_directories()
            assert_color(COLORS.success)
            self.assertTrue(frame._reset())
            assert_color(COLORS.warning)

    def test_folder_switch_changes_only_two_list_rows_and_keeps_completion_colors(self):
        root = ctk.CTk()
        root.withdraw()
        try:
            with patch.object(Step1Frame, "refresh_sdb_list"):
                frame = Step1Frame(root)
            frame._sdb_directories = [f"folder-{i}" for i in range(1000)]
            frame._sdb_directory_labels = list(frame._sdb_directories)
            frame._sdb_directory_files = {folder: [folder + "/image.sdb"] for folder in frame._sdb_directories}
            frame._active_sdb_directory = "folder-0"
            frame._saved_output_directories = {frame._path_key("folder-0")}
            frame._light_output_sources = {frame._path_key("folder-0"): CropRecord("image.sdb", "s", "i", "h")}
            frame._refresh_sdb_directory_rows()
            completed_color = frame.sdb_directory_listbox.itemcget(0, "background")
            frame._active_sdb_directory = "folder-999"
            with patch.object(frame.sdb_directory_listbox, "delete", wraps=frame.sdb_directory_listbox.delete) as delete:
                frame._refresh_sdb_directory_rows()
                self.assertEqual(delete.call_count, 2)
                self.assertEqual(delete.call_args_list[0].args, (0,))
            self.assertEqual(frame.sdb_directory_listbox.size(), 1000)
            self.assertTrue(frame.sdb_directory_listbox.get(999).startswith("▶"))
            self.assertEqual(frame.sdb_directory_listbox.curselection(), (999,))
            self.assertEqual(frame.sdb_directory_listbox.itemcget(0, "background"), completed_color)
            frame._saved_output_directories.clear()
            frame._refresh_sdb_directory_rows()
            self.assertEqual(frame.sdb_directory_listbox.itemcget(0, "background"), "")
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
