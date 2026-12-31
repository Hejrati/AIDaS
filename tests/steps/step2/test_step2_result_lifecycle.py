import inspect
import tkinter as tk
import unittest
from unittest import mock

import customtkinter as ctk
import numpy as np

from aidas.steps.step2_annotate import Step2Frame


class _CanvasStub:
    def __init__(self, manager=""):
        self.manager = manager
        self.pack_calls = []
        self.pack_forget_calls = 0

    def winfo_manager(self):
        return self.manager

    def pack(self, **options):
        self.manager = "pack"
        self.pack_calls.append(options)

    def pack_forget(self):
        self.manager = ""
        self.pack_forget_calls += 1


class _NotebookStub:
    def __init__(self, tabs=()):
        self._tabs = list(tabs)
        self.destroyed = False

    def tabs(self):
        return tuple(self._tabs)

    def nametowidget(self, name):
        return name

    def forget(self, tab):
        if tab in self._tabs:
            self._tabs.remove(tab)

    def destroy(self):
        self.destroyed = True


class _ControlStub:
    def __init__(self, state="normal"):
        self.state_value = state

    def cget(self, option):
        if option != "state":
            raise KeyError(option)
        return self.state_value

    def configure(self, **options):
        self.state_value = options["state"]


class _TtkStateControlStub:
    """Model ttk's distinct state option and state-token APIs."""

    def __init__(self):
        self.option_state = "normal"
        self.disabled_token = False

    def cget(self, option):
        if option != "state":
            raise KeyError(option)
        return self.option_state

    def configure(self, **options):
        self.option_state = options["state"]
        self.disabled_token = self.option_state == "disabled"

    def state(self, statespec=None):
        if statespec is None:
            return ("disabled",) if self.disabled_token else ()
        for state in statespec:
            if state == "disabled":
                self.disabled_token = True
            elif state == "!disabled":
                self.disabled_token = False

    def is_disabled(self):
        return self.disabled_token


class Step2ResultLifecycleTests(unittest.TestCase):
    def test_loaded_results_start_at_the_canvas_and_failed_results_show_the_error(self):
        root = None
        try:
            try:
                root = ctk.CTk()
                root.withdraw()
                root.attributes("-alpha", 0)
                root.geometry("1024x680+0+0")
            except tk.TclError as exc:
                self.skipTest(f"A transparent Tk test window is unavailable: {exc}")

            image = np.zeros((4, 8), dtype=np.uint16)
            trace = {"RPE": {"points": [(0, 2), (7, 2)], "color": "#ffb703"}}
            with (
                mock.patch.object(Step2Frame, "_start_ai_device_probe"),
                mock.patch.object(
                    Step2Frame,
                    "_read_image_for_annotation",
                    side_effect=[(image, None, False), OSError("image is unavailable")],
                ),
            ):
                frame = Step2Frame(root)
                frame.pack(fill="both", expand=True)
                root.deiconify()
                frame._open_aidas_batch_results_viewer(
                    [
                        {"input": "loaded.img", "traces": trace},
                        {"input": "missing.img", "traces": trace},
                    ]
                )
                notebook = frame.batch_results_notebook
                loaded_id, failed_id = notebook.tabs()
                loaded_page = notebook.nametowidget(loaded_id)
                loaded_canvas = frame._batch_result_tab_canvases[loaded_id]
                notebook.select(loaded_id)
                root.update()

                self.assertEqual(loaded_canvas.winfo_rooty(), loaded_page.winfo_rooty())
                self.assertFalse(
                    any(isinstance(child, ctk.CTkLabel) for child in loaded_page.winfo_children())
                )

                notebook.select(failed_id)
                root.update()
                failed_page = notebook.nametowidget(failed_id)
                error_labels = [
                    child for child in failed_page.winfo_children()
                    if isinstance(child, ctk.CTkLabel)
                ]
                self.assertEqual(len(error_labels), 1)
                error_label = error_labels[0]
                self.assertTrue(error_label.winfo_ismapped())
                self.assertIn("missing.img", error_label.cget("text"))
                self.assertIn("image is unavailable", error_label.cget("text"))
                failed_canvas = frame._batch_result_tab_canvases[failed_id]
                self.assertLess(error_label.winfo_rooty(), failed_canvas.winfo_rooty())
        finally:
            if root is not None:
                root.destroy()

    def test_fixed_boundary_lists_do_not_show_redundant_scrollbars(self):
        source = inspect.getsource(Step2Frame._build_controls)
        lists_start = source.index("self.boundary_incomplete_listbox = tk.Listbox")
        lists_end = source.index("for attribute, symbol, command, tooltip", lists_start)
        lists_source = source[lists_start:lists_end]

        self.assertEqual(lists_source.count("height=6"), 2)
        self.assertNotIn("ttk.Scrollbar", lists_source)
        self.assertNotIn("yscrollcommand", lists_source)

    def test_save_and_handoff_actions_are_in_a_fixed_sidebar_footer(self):
        source = inspect.getsource(Step2Frame._build_controls)
        actions_start = source.index("self.step_actions_footer = self.add_sidebar_footer()")
        actions_end = source.index("# help_section", actions_start)
        footer_source = inspect.getsource(Step2Frame.add_sidebar_footer)
        actions_source = source[actions_start:actions_end]

        self.assertIn("self.sidebar_shell,", footer_source)
        self.assertIn("before=self.sidebar", footer_source)
        self.assertEqual(actions_source.count("self.step_actions_footer,"), 2)
        self.assertIn("self.pack_footer_action(self.continue_to_step3_button)", actions_source)
        self.assertNotIn("ttk.Frame(segmentation)", actions_source)

    def test_sidebar_omits_legacy_manual_orientation_controls(self):
        source = inspect.getsource(Step2Frame._build_controls)

        self.assertNotIn("flip_sides_button", source)
        self.assertNotIn("Swap left / right sides", source)
        self.assertNotIn("Image Sides and Saving", source)
        self.assertNotIn("Left: Temporal", source)
        self.assertNotIn("Left: Nasal", source)

    def test_fixed_footer_actions_keep_their_semantic_states(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame.active_boundary = None
        frame._segmenter_running = False
        from aidas.steps.step2_annotate import BOUNDARY_NAMES
        frame._batch_result_states = {"tab": {"traces": dict.fromkeys(BOUNDARY_NAMES, {})}}
        frame._completed_boundary_names = lambda: []
        frame._incomplete_boundary_names = lambda: []
        frame._has_clearable_boundary_markers = lambda: False
        frame._all_required_boundaries_complete = lambda: True
        frame.revert_line_btn = _ControlStub("disabled")
        frame.revert_all_lines_btn = _ControlStub("disabled")
        frame.ai_line_btn = _ControlStub("disabled")
        frame.ai_all_lines_btn = _ControlStub("disabled")
        frame.saved_button = _ControlStub("disabled")
        frame.save_all_button = _ControlStub("disabled")
        frame.continue_to_step3_button = _ControlStub("disabled")

        frame._update_boundary_action_buttons()

        self.assertEqual(frame.saved_button.state_value, "normal")
        self.assertEqual(frame.save_all_button.state_value, "normal")
        self.assertEqual(frame.continue_to_step3_button.state_value, "normal")

        frame._segmenter_running = True
        frame._update_boundary_action_buttons()

        self.assertEqual(frame.saved_button.state_value, "disabled")
        self.assertEqual(frame.save_all_button.state_value, "disabled")
        self.assertEqual(frame.continue_to_step3_button.state_value, "disabled")

    def test_segmentation_completion_reenables_the_folder_selector(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame._segmenter_running = False
        frame._active_ai_core_limit = 0
        frame._active_ai_using_gpu = False
        frame.batch_segmentation_panel = None
        frame.batch_ai_button = _TtkStateControlStub()
        frame.image_data = object()
        frame._update_boundary_action_buttons = mock.Mock()
        frame._cancel_progress_animation = mock.Mock()
        frame._sync_boundary_canvas_state = mock.Mock()

        frame._set_segmentation_running(True)
        self.assertTrue(frame.batch_ai_button.is_disabled())

        frame._set_segmentation_running(False)
        self.assertFalse(frame.batch_ai_button.is_disabled())
        self.assertEqual(frame.batch_ai_button.option_state, "normal")

    def test_segmentation_reaches_nested_actions_and_restores_editing_constraints(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame.image_data = object()
        frame._drawing_locked = True
        frame._sync_boundary_canvas_state = mock.Mock()
        frame._update_boundary_action_buttons = mock.Mock()
        frame.fovea_stepper = _ControlStub()
        frame.saved_button = _ControlStub()
        frame.continue_to_step3_button = _ControlStub()
        for button in (frame.fovea_stepper, frame.saved_button, frame.continue_to_step3_button):
            button.winfo_children = lambda: ()

        def container(*children):
            widget = mock.Mock(spec=["winfo_children"])
            widget.winfo_children.return_value = children
            return widget

        frame.fovea_frame = container(frame.fovea_stepper)
        frame.step_actions_footer = container(container(frame.saved_button), frame.continue_to_step3_button)
        frame._set_segmentation_running(True)
        self.assertEqual(frame.saved_button.state_value, "disabled")
        self.assertEqual(frame.continue_to_step3_button.state_value, "disabled")
        self.assertEqual(frame.fovea_stepper.state_value, "disabled")

        frame._set_segmentation_running(False)
        self.assertEqual(frame.saved_button.state_value, "normal")
        self.assertEqual(frame.continue_to_step3_button.state_value, "normal")
        self.assertEqual(frame.fovea_stepper.state_value, "disabled")

    def test_fovea_exit_lock_uses_the_reversible_button_state_api(self):
        source = inspect.getsource(Step2Frame._collect_folder_fovea_lines)

        self.assertIn(
            "self._set_control_enabled(self.batch_ai_button, False)",
            source,
        )
        self.assertNotIn('self.batch_ai_button.state(["disabled"])', source)
        finally_block = source[source.index("finally:") :]
        self.assertIn("self._update_batch_ai_button_state()", finally_block)

    def test_fovea_picker_keeps_the_folder_selector_disabled(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame.batch_segmentation_panel = None
        frame._segmenter_running = False
        frame._batch_fovea_picker_active = True

        self.assertFalse(frame._batch_ai_button_enabled())

        frame._batch_fovea_picker_active = False
        self.assertTrue(frame._batch_ai_button_enabled())

    def _new_batch_guard_frame(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame._segmenter_running = False
        frame._batch_fovea_picker_active = False
        frame.batch_segmentation_panel = None
        frame.batch_results_notebook = None
        frame._batch_result_states = {}
        frame._close_step2_batch_segmentation_panel = mock.Mock()
        frame._finish_batch_results_session = mock.Mock()
        return frame

    def test_new_batch_without_an_open_session_needs_no_confirmation(self):
        frame = self._new_batch_guard_frame()

        with mock.patch(
            "aidas.steps.step2_annotate.messagebox.askyesno"
        ) as confirm:
            self.assertTrue(frame._prepare_for_new_batch_session())

        confirm.assert_not_called()
        frame._close_step2_batch_segmentation_panel.assert_not_called()
        frame._finish_batch_results_session.assert_not_called()

    def test_declining_new_batch_keeps_the_previous_session_untouched(self):
        frame = self._new_batch_guard_frame()
        notebook = _NotebookStub(tabs=("tab",))
        states = {}
        frame.batch_results_notebook = notebook
        frame._batch_result_states = states

        with mock.patch(
            "aidas.steps.step2_annotate.messagebox.askyesno",
            return_value=False,
        ) as confirm:
            opened = frame._prepare_for_new_batch_session()

        self.assertFalse(opened)
        self.assertIsNone(frame.batch_segmentation_panel)
        self.assertIs(frame.batch_results_notebook, notebook)
        self.assertIs(frame._batch_result_states, states)
        frame._close_step2_batch_segmentation_panel.assert_not_called()
        frame._finish_batch_results_session.assert_not_called()
        _title, prompt = confirm.call_args.args
        self.assertIn("close the previous session", prompt.lower())
        self.assertIn("discard", prompt.lower())
        self.assertEqual(confirm.call_args.kwargs["default"], "no")

    def test_active_fovea_picker_refuses_a_second_batch(self):
        frame = self._new_batch_guard_frame()
        frame._batch_fovea_picker_active = True

        with mock.patch(
            "aidas.steps.step2_annotate.messagebox.showinfo"
        ) as notice, mock.patch(
            "aidas.steps.step2_annotate.messagebox.askyesno"
        ) as confirm:
            opened = frame._prepare_for_new_batch_session()

        self.assertFalse(opened)
        notice.assert_called_once()
        confirm.assert_not_called()
        frame._close_step2_batch_segmentation_panel.assert_not_called()
        frame._finish_batch_results_session.assert_not_called()

    def test_confirming_new_batch_discards_the_previous_session_in_order(self):
        frame = self._new_batch_guard_frame()
        frame.batch_segmentation_panel = object()
        notebook = _NotebookStub(tabs=("tab",))
        frame.batch_results_notebook = notebook
        frame._batch_result_states = {"tab": {}}
        calls = []
        frame._close_step2_batch_segmentation_panel.side_effect = (
            lambda **_kwargs: calls.append("panel")
        )
        frame._finish_batch_results_session.side_effect = (
            lambda *_args: calls.append("results")
        )

        with mock.patch(
            "aidas.steps.step2_annotate.messagebox.askyesno",
            return_value=True,
        ):
            opened = frame._prepare_for_new_batch_session()

        self.assertTrue(opened)
        self.assertEqual(calls, ["panel", "results"])
        frame._close_step2_batch_segmentation_panel.assert_called_once_with(
            restore_previous=False
        )
        frame._finish_batch_results_session.assert_called_once_with(
            notebook,
            "Previous Step 2 batch session discarded.",
        )

    def test_new_batch_opener_stops_before_mutation_when_guard_is_declined(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame._prepare_for_new_batch_session = mock.Mock(return_value=False)

        opened = frame._open_step2_batch_segmentation_panel("new-root")

        self.assertFalse(opened)
        frame._prepare_for_new_batch_session.assert_called_once_with()

    def test_single_preview_stays_hidden_while_batch_folder_panel_is_open(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame.single_image_canvas = _CanvasStub(manager="pack")
        batch_canvas = object()
        frame.image_canvas = batch_canvas
        frame.batch_results_notebook = None
        frame.batch_segmentation_panel = object()
        frame._active_batch_result_tab = "existing-tab"

        shown = frame._show_single_image_canvas()

        self.assertFalse(shown)
        self.assertEqual(frame.single_image_canvas.pack_forget_calls, 1)
        self.assertEqual(frame.single_image_canvas.pack_calls, [])
        self.assertIs(frame.image_canvas, batch_canvas)
        self.assertEqual(frame._active_batch_result_tab, "existing-tab")

    def test_single_preview_can_return_after_batch_folder_panel_closes(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame.single_image_canvas = _CanvasStub()
        frame.image_canvas = frame.single_image_canvas
        frame.batch_results_notebook = None
        frame.batch_segmentation_panel = None

        shown = frame._show_single_image_canvas()

        self.assertTrue(shown)
        self.assertEqual(len(frame.single_image_canvas.pack_calls), 1)

    def test_pending_step1_crop_does_not_mutate_hidden_result_editor(self):
        frame = Step2Frame.__new__(Step2Frame)
        prepared = (object(), "new-crop.img", True)
        frame._pending_external_image = prepared
        frame.batch_segmentation_panel = object()
        frame.current_file = "active-result.img"
        frame.image_data = object()
        frame._input_analyze_template = {"width": 10}
        frame._source_was_8bit = False
        frame._show_image = mock.Mock()

        rendered = frame.render_pending_external_image()

        self.assertFalse(rendered)
        self.assertIs(frame._pending_external_image, prepared)
        self.assertEqual(frame.current_file, "active-result.img")
        self.assertEqual(frame._input_analyze_template, {"width": 10})
        self.assertFalse(frame._source_was_8bit)
        frame._show_image.assert_not_called()

    def _session_frame(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame._batch_result_canvases = [object()]
        frame._batch_result_tab_canvases = {"tab": object()}
        frame._batch_result_states = {"tab": {}}
        frame._active_batch_result_tab = "tab"
        frame._single_editor_state = {"image": object()}
        frame._clear_image_display = mock.Mock()
        frame._update_batch_ai_button_state = mock.Mock()
        return frame

    def test_finishing_last_result_restores_new_batch_action_only_after_clear(self):
        frame = self._session_frame()
        notebook = _NotebookStub()
        frame.batch_results_notebook = notebook

        frame._finish_batch_results_session(notebook, "Done")

        self.assertTrue(notebook.destroyed)
        self.assertIsNone(frame.batch_results_notebook)
        self.assertEqual(frame._batch_result_canvases, [])
        self.assertEqual(frame._batch_result_tab_canvases, {})
        self.assertEqual(frame._batch_result_states, {})
        self.assertIsNone(frame._active_batch_result_tab)
        self.assertIsNone(frame._single_editor_state)
        frame._clear_image_display.assert_called_once_with("Done")
        frame._update_batch_ai_button_state.assert_called_once_with()

    def test_last_result_keeps_new_batch_clickable_but_image_actions_disabled(self):
        frame = self._session_frame()
        notebook = _NotebookStub()
        frame.batch_results_notebook = notebook
        frame.batch_ai_button = _ControlStub("disabled")
        frame.saved_button = _ControlStub("normal")
        frame.save_all_button = _ControlStub("normal")
        frame.continue_to_step3_button = _ControlStub("normal")
        frame._segmenter_running = False
        frame.batch_segmentation_panel = None

        def clear_empty_editor(_message):
            for control in (
                frame.saved_button,
                frame.save_all_button,
                frame.continue_to_step3_button,
            ):
                control.configure(state="disabled")

        frame._clear_image_display = mock.Mock(side_effect=clear_empty_editor)
        frame._update_batch_ai_button_state = (
            lambda: Step2Frame._update_batch_ai_button_state(frame)
        )

        frame._finish_batch_results_session(notebook, "Done")

        self.assertEqual(frame.batch_ai_button.state_value, "normal")
        self.assertEqual(frame.saved_button.state_value, "disabled")
        self.assertEqual(frame.save_all_button.state_value, "disabled")
        self.assertEqual(frame.continue_to_step3_button.state_value, "disabled")

    def test_manual_close_last_tab_uses_shared_session_teardown(self):
        frame = self._session_frame()
        canvas = object()
        notebook = mock.Mock()
        notebook.tabs.return_value = ()
        frame._batch_result_canvases = [canvas]
        frame._batch_result_tab_canvases = {"tab": canvas}
        frame._batch_result_states = {"tab": {}}
        frame._confirm_close_batch_result_tab = mock.Mock(return_value=True)
        frame._sync_active_batch_result_state = mock.Mock()
        frame._finish_batch_results_session = mock.Mock()

        frame._close_batch_result_tab(notebook, "tab", canvas)

        frame._finish_batch_results_session.assert_called_once_with(
            notebook,
            "All batch result images saved or removed. No image is loaded.",
        )

    def test_save_all_close_last_tab_uses_shared_session_teardown(self):
        frame = self._session_frame()
        notebook = _NotebookStub()
        frame.batch_results_notebook = notebook
        frame._finish_batch_results_session = mock.Mock()

        frame._close_saved_batch_result_tabs(["tab"])

        frame._finish_batch_results_session.assert_called_once_with(
            notebook,
            "All batch result images were saved and closed.",
        )


if __name__ == "__main__":
    unittest.main()
