from __future__ import annotations

import unittest
import tkinter as tk
from unittest.mock import patch

import numpy as np

from aidas.steps.step1_resize_raw import Step1Frame
from aidas.utils.ui_utils import NativeNumericSpinbox


class _ControlStub:
    def __init__(self, state="normal"):
        self.state = state
        self.configure_calls = []

    def cget(self, name):
        if name != "state":
            raise KeyError(name)
        return self.state

    def configure(self, **options):
        self.configure_calls.append(dict(options))
        if "state" in options:
            self.state = options["state"]


class _UnexpectedContainerTraversal:
    def winfo_children(self):
        raise AssertionError("semantic state updates must not traverse widget internals")


class _VariableStub:
    def __init__(self, value=None, *, error=None):
        self.value = value
        self.error = error

    def get(self):
        if self.error is not None:
            raise self.error
        return self.value

    def set(self, value):
        self.error = None
        self.value = value


class _ImageCanvasStub:
    def __init__(self):
        self.image = np.zeros((20, 30), dtype=np.uint16)

    def get_image(self):
        return self.image

    def get_zoom(self):
        return 0.5


class Step1RedrawStateTests(unittest.TestCase):
    def test_mouse_status_updates_are_throttled_and_use_latest_sample(self):
        frame = Step1Frame.__new__(Step1Frame)
        frame._pending_mouse_status = None
        frame._mouse_status_after_id = None
        frame.image_canvas = _ImageCanvasStub()
        frame.status_var = _VariableStub("")
        scheduled = []
        frame.after = lambda delay, callback: scheduled.append((delay, callback)) or "after#1"

        frame._on_mouse_moved(1, 2, 3)
        frame._on_mouse_moved(10, 11, 12)

        self.assertEqual(len(scheduled), 1)
        self.assertEqual(scheduled[0][0], Step1Frame.MOUSE_STATUS_INTERVAL_MS)
        self.assertEqual(frame.status_var.value, "")

        scheduled[0][1]()

        self.assertEqual(
            frame.status_var.value,
            "Image: 30 × 20 px (16-bit unsigned)  ·  Zoom: 50%  ·  Cursor: X 10, Y 11  ·  Pixel value: 12",
        )
        self.assertIsNone(frame._pending_mouse_status)
        self.assertIsNone(frame._mouse_status_after_id)

    def test_control_state_update_is_idempotent(self):
        control = _ControlStub("normal")

        self.assertFalse(Step1Frame._set_control_enabled(control, True))
        self.assertTrue(Step1Frame._set_control_enabled(control, False))
        self.assertFalse(Step1Frame._set_control_enabled(control, False))

        self.assertEqual(control.configure_calls, [{"state": "disabled"}])

    def test_sdb_parameter_toggle_uses_only_semantic_controls(self):
        frame = Step1Frame.__new__(Step1Frame)
        frame.sdb_params_frame = _UnexpectedContainerTraversal()
        names = (
            "width_stepper",
            "width_reset_btn",
            "height_stepper",
            "height_reset_btn",
            "offset_stepper",
            "offset_reset_btn",
            "endian_checkbox",
        )
        controls = []
        for name in names:
            control = _ControlStub("normal")
            setattr(frame, name, control)
            controls.append(control)

        frame._set_sdb_parameters_enabled(False)
        frame._set_sdb_parameters_enabled(False)

        for control in controls:
            self.assertEqual(control.configure_calls, [{"state": "disabled"}])

    def test_processing_state_refresh_only_configures_changed_controls(self):
        frame = Step1Frame.__new__(Step1Frame)
        frame.raw_image = object()
        frame.processed_image = None
        frame.undo_crop_btn = _ControlStub("disabled")
        frame.crop_btn = _ControlStub("normal")
        frame.crop_options_btn = _ControlStub("normal")
        frame.target_view_radio = _ControlStub("normal")
        frame.source_view_radio = _ControlStub("normal")

        frame._update_processing_controls()
        self.assertFalse(any(
            control.configure_calls
            for control in (
                frame.undo_crop_btn,
                frame.crop_btn,
                frame.crop_options_btn,
                frame.target_view_radio,
                frame.source_view_radio,
            )
        ))

        frame.processed_image = object()
        frame._update_processing_controls()
        frame._update_processing_controls()

        self.assertEqual(frame.undo_crop_btn.configure_calls, [{"state": "normal"}])
        self.assertEqual(frame.crop_btn.configure_calls, [{"state": "disabled"}])
        self.assertEqual(frame.crop_options_btn.configure_calls, [{"state": "disabled"}])
        self.assertEqual(frame.source_view_radio.configure_calls, [{"state": "disabled"}])
        self.assertEqual(frame.target_view_radio.configure_calls, [])

    def test_queue_refresh_only_updates_changed_progress_and_navigation(self):
        frame = Step1Frame.__new__(Step1Frame)
        frame._sdb_directory_files = {
            "folder": ["folder/first.sdb", "folder/second.sdb"],
        }
        frame._sdb_directories = ["folder"]
        frame._cropped_sdb_files = set()
        frame._saved_output_directories = set()
        frame.current_file = "folder/first.sdb"
        frame.queue_progress_var = _VariableStub("(0/2)")
        frame.back_sdb_btn = _ControlStub("disabled")
        frame.next_sdb_btn = _ControlStub("normal")

        with patch.object(frame.queue_progress_var, "set", wraps=frame.queue_progress_var.set) as update:
            frame._update_queue_controls()
            frame._update_queue_controls()
            update.assert_not_called()

            frame._cropped_sdb_files.add(frame._path_key("folder/second.sdb"))
            frame._update_queue_controls()
            frame._update_queue_controls()

            update.assert_called_once_with("(1/2)")

        self.assertEqual(frame.back_sdb_btn.configure_calls, [])
        self.assertEqual(frame.next_sdb_btn.configure_calls, [{"state": "disabled"}])

    def test_numeric_spinbox_does_not_reconfigure_same_state(self):
        spinbox = object.__new__(NativeNumericSpinbox)
        spinbox._button_state = "normal"
        spinbox.entry = _ControlStub("normal")
        spinbox.up_button = _ControlStub("normal")
        spinbox.down_button = _ControlStub("normal")

        spinbox.configure(state="normal")
        spinbox.configure(state="disabled")
        spinbox.configure(state="disabled")

        self.assertEqual(spinbox.cget("state"), "disabled")
        self.assertEqual(spinbox.entry.configure_calls, [{"state": "disabled"}])
        self.assertEqual(spinbox.up_button.configure_calls, [{"state": "disabled"}])
        self.assertEqual(spinbox.down_button.configure_calls, [{"state": "disabled"}])

    def test_numeric_spinbox_dynamic_maximum_clamps_the_current_value(self):
        spinbox = object.__new__(NativeNumericSpinbox)
        spinbox.minimum = 1
        spinbox.maximum = 10
        spinbox.var = _VariableStub("9")

        spinbox.configure(maximum=3)

        self.assertEqual(spinbox.maximum, 3)
        self.assertEqual(spinbox.var.get(), "3")

    def test_numeric_spinbox_arrows_recover_from_invalid_typed_text(self):
        spinbox = object.__new__(NativeNumericSpinbox)
        spinbox.minimum = 1
        spinbox.maximum = 10
        spinbox.var = _VariableStub(error=tk.TclError("invalid number"))

        spinbox._step(1)

        self.assertEqual(spinbox.var.get(), "1")


if __name__ == "__main__":
    unittest.main()
