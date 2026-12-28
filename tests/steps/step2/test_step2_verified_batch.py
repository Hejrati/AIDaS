"""Step 1 handoffs and explicit switches while a Step 2 session is open."""

from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import customtkinter as ctk
import numpy as np

from aidas.steps.step2_annotate import Step2Frame
from tests.support.sdb_fixture import write_tracked_crop


class VerifiedBatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.old = self.folder / "TESTING"
        self.fresh = self.folder / "fresh"
        self.keys = {}
        self._save(self.old, 11)
        self._save(self.fresh, 73)
        try:
            self.root = ctk.CTk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(self.root.destroy)
        self.root.attributes("-alpha", 0)
        self.root.geometry("1060x670+0+0")
        self.source = Mock()
        with patch.object(Step2Frame, "_start_ai_device_probe"):
            self.frame = Step2Frame(self.root, source_step=self.source,
                                    preferences={"show_step2_annotation_tutorial": False})
        self.frame.pack(fill="both", expand=True)
        self.frame.aidas_model_path = str(self.folder / "model.onnx")
        Path(self.frame.aidas_model_path).touch()
        dialogs = patch("aidas.steps.step2_annotate.messagebox")
        self.dialogs = dialogs.start()
        self.addCleanup(dialogs.stop)
        self.root.update()

    def _save(self, directory, value):
        directory.mkdir(exist_ok=True)
        source = directory / "scan.sdb"
        source.write_bytes(b"same source")
        pixels = np.full((32, 64), value, dtype=np.uint16)
        self.keys[directory] = write_tracked_crop(source, pixels).crop_key(directory)

    def _queue(self, *folders):
        self.source.ready_crop_batch.return_value = frozenset(self.keys[f] for f in folders)
        self.source.verified_step2_folders.return_value = list(folders)

    def _send(self, *folders):
        self._queue(*folders)
        self.frame.start_batch_segmentation_for_folders(folders)
        self.root.update()

    def test_exact_queue_ignores_other_valid_crops_and_preserves_selection(self):
        other = self.folder / "other"
        self._save(other, 25)
        self._send(self.fresh, other, self.fresh)
        panel = self.frame.batch_segmentation_panel
        self.assertEqual([Path(r["folder"]) for r in panel.table.selected_rows()], [self.fresh, other])
        panel.table._toggle_all_ready()
        self._send(other, self.fresh)
        self.assertIs(self.frame.batch_segmentation_panel, panel)
        self.assertEqual(panel.table.selected_rows(), [])
        self.assertIsNone(self.frame._session_prompt)
        self.assertFalse(self.dialogs.mock_calls)

    def test_rejects_incomplete_queue_standalone_and_stale_batches(self):
        standalone = self.folder / "legacy"
        standalone.mkdir()
        for filename in ("light.img", "light.hdr"):
            (standalone / filename).touch()
        self._queue(self.fresh, self.old)
        for folders in ([self.old], [self.fresh, standalone], [self.fresh, self.folder / "missing"]):
            self.frame.start_batch_segmentation_for_folders(folders)
            self.assertIsNone(self.frame.batch_segmentation_panel)
        self.assertEqual(self.dialogs.showwarning.call_count, 3)
        self._send(self.fresh)
        panel = self.frame.batch_segmentation_panel
        self._save(self.fresh, 41)
        with patch.object(self.frame, "_collect_folder_fovea_lines") as picker:
            panel._run_selected()
        picker.assert_not_called()
        self.assertIs(self.frame.batch_segmentation_panel, panel)
        self.assertEqual(self.dialogs.showwarning.call_count, 4)

    def test_same_filename_recrop_while_prompt_open_cannot_replace_session(self):
        self._send(self.old)
        previous = self.frame.batch_segmentation_panel
        self._save(self.old, 43)
        self._send(self.old)
        prompt = self.frame._session_prompt
        self.assertIs(prompt.master, self.frame.canvas_area)
        self.assertTrue(prompt.winfo_ismapped())
        self._save(self.old, 55)
        self._queue(self.old)
        prompt.load_btn.invoke()
        self.dialogs.showwarning.assert_called_once()
        self.assertIs(self.frame.batch_segmentation_panel, previous)
        self.assertTrue(previous.winfo_exists())
        self.assertIsNone(self.frame._session_prompt)
        self._send(self.old)
        self.frame._session_prompt.load_btn.invoke()
        self.assertFalse(previous.winfo_exists())
        self.assertEqual(self.frame._step1_session_key, {self.keys[self.old]})
        self.dialogs.askyesno.assert_not_called()

    def test_fovea_and_side_can_both_switch_without_starting_the_old_worker(self):
        frame = self.frame
        for stage in ("fovea", "side"):
            with self.subTest(stage=stage):
                self._send(self.old)
                waits = []

                def switch(choice):
                    waits.append(choice)
                    if stage == "side" and len(waits) == 1:
                        choice.set("fovea")
                        return
                    frame.fovea_x = 19
                    self._queue(self.fresh)
                    frame.offer_step1_batch()
                    self.root.update()
                    prompt = frame._session_prompt
                    self.assertIn("fresh", prompt.details.cget("text"))
                    prompt.continue_btn.invoke()
                    self.assertEqual(frame.fovea_x, 19)
                    self.assertEqual(choice.get(), "")
                    self.assertTrue(frame._batch_fovea_picker_active)
                    self._send(self.fresh)
                    frame._session_prompt.load_btn.invoke()
                    self.assertEqual(choice.get(), "cancel")

                with (patch.object(frame, "wait_variable", side_effect=switch),
                      patch.object(frame, "_run_aidas_batch_segmentation") as worker,
                      patch("aidas.steps.step2_annotate.notify_workflow_cancelled") as cancelled):
                    frame.batch_segmentation_panel._run_selected()
                self.assertEqual(len(waits), 2 if stage == "side" else 1)
                self.assertFalse(frame._batch_fovea_picker_active)
                worker.assert_not_called()
                cancelled.assert_not_called()
                panel = frame.batch_segmentation_panel
                self.assertEqual([Path(r["folder"]) for r in panel.table.selected_rows()], [self.fresh])
                frame._close_step2_batch_segmentation_panel()
        self.assertFalse(self.dialogs.mock_calls)

    def test_tab_entry_preserves_unsaved_results_until_explicit_replacement(self):
        frame = self.frame
        trace = {"RPE": {"points": [(0, 2), (63, 2)], "color": "#ffb703"}}
        frame._open_aidas_batch_results_viewer([{"input": str(self.old / "light.img"), "traces": trace}])
        self.root.update()
        notebook = frame.batch_results_notebook
        frame.fovea_x = 24
        self._queue()
        frame.offer_step1_batch()
        self.assertIsNone(frame._session_prompt)
        self._queue(self.fresh)
        frame.offer_step1_batch()
        frame._session_prompt.continue_btn.invoke()
        frame.offer_step1_batch()
        self.assertIsNone(frame._session_prompt)
        self.assertIs(frame.batch_results_notebook, notebook)
        self.assertEqual(frame.fovea_x, 24)
        self._send(self.fresh)
        frame._session_prompt.load_btn.invoke()
        self.assertIsNone(frame.batch_results_notebook)
        self.assertFalse(frame._batch_result_states)
        self.assertEqual(frame._step1_session_key, {self.keys[self.fresh]})
        self.assertFalse(self.dialogs.mock_calls)

    def test_running_worker_finishes_before_a_switch_is_offered(self):
        frame = self.frame
        self._send(self.old)
        previous = frame.batch_segmentation_panel
        frame._set_segmentation_running(True)
        self._send(self.fresh)
        self.assertIsNone(frame._session_prompt)
        self.assertIs(frame.batch_segmentation_panel, previous)
        frame._set_segmentation_running(False)
        self.root.update()
        frame._session_prompt.continue_btn.invoke()
        self.assertIs(frame.batch_segmentation_panel, previous)
        self.assertFalse(self.dialogs.mock_calls)

    def test_late_worker_read_cannot_use_a_different_verified_crop_at_the_same_path(self):
        frame = self.frame
        path = str(self.old / "light.img")
        expected = {path: self.keys[self.old]}
        self._save(self.old, 55)
        frame._post_worker_ui = lambda callback, **_options: callback()
        frame._on_aidas_batch_segmenter_worker_done = Mock()
        frame._write_segmenter_log_file = Mock(return_value=None)
        frame._append_segmenter_log = Mock()
        frame._aidas_worker_command = Mock()
        with patch("aidas.steps.step2_annotate.AIWorkerClient") as client:
            client.return_value.startup_result = {}
            frame._run_aidas_batch_segmenter_worker(
                [path], frame.aidas_model_path, "auto", 0, 1,
                {frame._image_pair_key(path): 8}, {}, expected_crops=expected,
            )
        result = frame._on_aidas_batch_segmenter_worker_done.call_args.args[0]
        client.return_value.predict.assert_not_called()
        self.assertFalse(result["results"])
        self.assertIn("could not be verified", result["failures"][0]["error"])
