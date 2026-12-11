from __future__ import annotations

from pathlib import Path
import queue
import subprocess
import sys
import textwrap
from types import SimpleNamespace
import unittest
from unittest import mock

from aidas.steps.step4_analyze_isez import AutoDetectionRunResult, ISezROI, Step4Frame
from tests.support.paths import PROJECT_ROOT


class _Notebook:
    def __init__(self, tabs, current=None, on_select=None):
        self.order = list(tabs)
        self.current = current or self.order[0]
        self.on_select = on_select
        self.selections = []

    def tabs(self):
        return tuple(self.order)

    def select(self, tab=None):
        if tab is not None:
            self.current = str(tab)
            self.selections.append(self.current)
            if self.on_select is not None:
                self.on_select(self.current)
        return self.current


def _frame(*folders: str) -> Step4Frame:
    frame = object.__new__(Step4Frame)
    frame.batch_roi_tab_states = {
        f"tab-{index}": {
            "folder": Path(folder),
            "path": Path(folder) / "_flat_LIGHT.hdr",
            "complete": False,
            "loaded": True,
        }
        for index, folder in enumerate(folders)
    }
    frame.batch_roi_notebook = _Notebook(frame.batch_roi_tab_states)
    frame._active_batch_roi_tab = "tab-0"
    return frame


class Step4ImageNavigationTests(unittest.TestCase):
    @staticmethod
    def _review_frame(*folders, active="tab-0", suffixes=("fovea",)):
        frame = _frame(*folders)
        frame._active_batch_roi_tab = frame.batch_roi_notebook.current = active
        frame.current_path = frame.batch_roi_tab_states[active]["path"]
        frame.current_roi_idx = 0
        frame.rois = [ISezROI(suffix, 1, 4, 1, 140) for suffix in suffixes]
        frame.profile_clicks = [25.0, 110.0]
        frame.image = object()
        frame.canvas = None
        frame._auto_saving_roi = False
        frame._roi_context_generation = 1
        frame.completed = {}
        frame.excluded_rois = set()
        frame.roi_clicks = {}
        frame.auto_detection_reviews = {}
        frame.winfo_viewable = mock.Mock(return_value=True)
        frame.status_var = mock.Mock()
        frame.after_idle = mock.Mock(return_value="review-handoff-idle")
        for name in (
            "_refresh_roi_list", "_start_roi_update_animation", "_select_roi_in_list",
            "_draw_roi_overview_grid", "_update_build_stack_button_state",
            "_sync_active_batch_roi_state", "_sync_entry_vars_from_clicks",
            "_render_current_roi", "_close_profile_zoom", "_build_stack_outputs",
        ):
            setattr(frame, name, mock.Mock())
        return frame

    def test_completed_nasal_review_prefers_the_same_subjects_temporal_tab(self):
        frame = self._review_frame(
            "a/renamed nasal", "b/temporal", "a/Temporal", "b/nasal",
        )
        result = SimpleNamespace(start=25, end=110)
        with mock.patch("aidas.steps.step4_analyze_isez.analyze_and_save_roi", return_value=result):
            frame._auto_save_current_roi()

        self.assertIs(frame.completed["fovea"], result)
        self.assertEqual(frame.batch_roi_notebook.selections, [])
        frame.after_idle.call_args.args[0]()

        self.assertEqual(frame.batch_roi_notebook.selections, ["tab-2"])
        frame._build_stack_outputs.assert_not_called()

    def test_confirming_foveola_early_waits_for_the_last_roi_confirmation(self):
        frame = self._review_frame("a/nasal", "a/temporal", suffixes=("fovea", "01"))
        result = SimpleNamespace(start=25, end=110)
        with mock.patch("aidas.steps.step4_analyze_isez.analyze_and_save_roi", return_value=result):
            self.assertTrue(frame._save_profile_zoom_clicks(0, 25, 110))
            frame.after_idle.assert_not_called()
            self.assertEqual(frame.batch_roi_notebook.selections, [])

            frame.current_roi_idx = 1
            self.assertTrue(frame._save_profile_zoom_clicks(1, 25, 110))

        frame.after_idle.assert_called_once()
        frame.after_idle.call_args.args[0]()
        self.assertEqual(frame.batch_roi_notebook.selections, ["tab-1"])

    def test_auto_detection_result_completing_last_roi_advances_to_temporal(self):
        frame = self._review_frame("a/nasal", "a/temporal", suffixes=("fovea", "01"))
        fovea = frame.completed["fovea"] = SimpleNamespace(start=25, end=110)
        frame._auto_detecting = True
        frame._auto_detection_events = queue.Queue()
        frame._open_automatic_profile_review = mock.Mock()
        result = SimpleNamespace(start=30, end=105)
        frame._auto_detection_events.put(("done", AutoDetectionRunResult(
            completed={"01": result}, reviews={}, roi_clicks={"01": [30.0, 105.0]},
            removed_clicks=set(), review_count=0, current_roi_idx=1,
        )))

        frame._poll_auto_detection_events(frame._auto_detection_events)

        self.assertIs(frame.completed["fovea"], fovea)
        self.assertIs(frame.completed["01"], result)
        self.assertFalse(frame._auto_detecting)
        self.assertEqual(frame.batch_roi_notebook.selections, [])
        frame._open_automatic_profile_review.assert_not_called()
        frame.after_idle.assert_called_once()
        frame.after_idle.call_args.args[0]()
        self.assertEqual(frame.batch_roi_notebook.selections, ["tab-1"])

    def test_final_temporal_review_with_confirmed_foveola_runs_normal_stack_action(self):
        frame = self._review_frame("a/nasal", "a/temporal", active="tab-1")
        frame.batch_roi_tab_states["tab-0"]["completed"] = {"fovea": object()}
        frame.auto_detection_reviews["fovea"] = "Check the boundaries"
        result = SimpleNamespace(start=25, end=110)
        with mock.patch("aidas.steps.step4_analyze_isez.analyze_and_save_roi", return_value=result):
            self.assertTrue(frame._save_profile_zoom_clicks(0, 25, 110))

        self.assertIs(frame.completed["fovea"], result)
        self.assertEqual(frame.auto_detection_reviews, {})
        frame._build_stack_outputs.assert_not_called()
        frame.after_idle.call_args.args[0]()

        frame._close_profile_zoom.assert_called_once_with()
        frame._build_stack_outputs.assert_called_once_with()
        self.assertEqual(frame.batch_roi_notebook.selections, [])

    def test_temporal_review_continues_to_another_subject_before_building(self):
        frame = self._review_frame("a/temporal", "b/nasal")
        frame.completed["fovea"] = object()

        frame._queue_completed_roi_handoff()
        frame.after_idle.call_args.args[0]()

        self.assertEqual(frame.batch_roi_notebook.selections, ["tab-1"])
        frame._build_stack_outputs.assert_not_called()

    def test_handoff_skips_saved_and_fully_reviewed_tabs_and_wraps_in_notebook_order(self):
        frame = self._review_frame(
            "a/nasal", "b/nasal", "b/temporal", "c/temporal", active="tab-1",
            suffixes=("01", "02"),
        )
        frame.completed = {"01": object(), "02": object()}
        frame.batch_roi_tab_states["tab-2"].update(complete=True, saved_stack_files=object())
        frame.batch_roi_tab_states["tab-3"].update(
            completed={"01": object()}, excluded_rois={"02"},
            auto_detection_reviews={"02": "Check the boundaries"},
        )

        frame._queue_completed_roi_handoff()
        frame.after_idle.call_args.args[0]()

        self.assertEqual(frame.batch_roi_notebook.selections, ["tab-0"])

    def test_review_flag_still_blocks_handoff_for_an_included_roi_with_a_result(self):
        frame = self._review_frame("subject/nasal", "subject/temporal", suffixes=("01",))
        frame.completed["01"] = object()
        frame.auto_detection_reviews["01"] = "Check the boundaries"

        frame._queue_completed_roi_handoff()

        frame.after_idle.assert_not_called()
        self.assertEqual(frame.batch_roi_notebook.selections, [])

    def test_last_excluded_plot_remains_available_until_review_leaves_it(self):
        for action in ("close", "next", "restore"):
            with self.subTest(action=action):
                frame = self._review_frame("a/nasal", "a/temporal", suffixes=("01", "02"))
                frame.excluded_rois.add("01")
                frame.auto_detection_reviews["01"] = "Check boundaries"
                frame.completed["02"] = object()
                dialog = frame._profile_zoom_dialog = object()
                frame._start_roi_review_pulse = mock.Mock()

                frame._queue_completed_roi_handoff()
                frame.after_idle.call_args.args[0]()
                frame._close_profile_zoom.assert_not_called()
                self.assertEqual(frame.batch_roi_notebook.selections, [])
                frame.after_idle.reset_mock()
                if action == "next":
                    frame._profile_zoom_options = mock.Mock(return_value={"profile": object()})
                    frame._remember_current_roi_clicks = frame._load_current_roi_clicks = mock.Mock()
                    frame._navigate_profile_zoom(1)
                else:
                    if action == "restore":
                        frame.excluded_rois.clear()
                    frame._profile_zoom_closed(dialog)
                if action == "restore":
                    frame.after_idle.assert_not_called()
                    frame._start_roi_review_pulse.assert_called_once_with()
                else:
                    frame.after_idle.assert_called_once()
                    frame.after_idle.call_args.args[0]()
                    self.assertEqual(frame.batch_roi_notebook.selections, ["tab-1"])

    def test_excluding_final_temporal_foveola_does_not_build_automatically(self):
        frame = self._review_frame("subject/temporal")
        frame.excluded_rois.add("fovea")
        frame.completed["fovea"] = object()

        frame._queue_completed_roi_handoff()

        frame.after_idle.assert_not_called()
        frame._build_stack_outputs.assert_not_called()

    def test_last_nasal_tab_stays_open_without_an_unfinished_destination(self):
        frame = self._review_frame("subject/nasal", "subject/temporal")
        frame.completed["fovea"] = object()
        frame.batch_roi_tab_states["tab-1"]["complete"] = True

        frame._queue_completed_roi_handoff()

        frame.after_idle.assert_not_called()
        frame._build_stack_outputs.assert_not_called()
        self.assertEqual(frame.batch_roi_notebook.selections, [])

    def test_stale_handoff_does_not_advance_after_context_or_review_changes(self):
        for field, value in (
            ("_roi_context_generation", 2), ("current_path", Path("b/nasal/other.hdr")),
            ("_active_batch_roi_tab", "tab-1"), ("completed", {}),
            ("_stack_building", True), ("_batch_roi_open_cancel", object()),
        ):
            with self.subTest(field=field):
                frame = self._review_frame("a/nasal", "a/temporal")
                frame.completed["fovea"] = object()
                frame._queue_completed_roi_handoff()
                frame.after_idle.assert_called_once()

                setattr(frame, field, value)
                frame.after_idle.call_args.args[0]()

                self.assertIsNone(frame._roi_review_handoff_after_id)
                self.assertEqual(frame.batch_roi_notebook.selections, [])
                frame._build_stack_outputs.assert_not_called()

    def test_manual_tab_selection_takes_precedence_over_a_queued_handoff(self):
        frame = self._review_frame("a/nasal", "a/temporal", "b/nasal")
        frame.completed["fovea"] = object()
        frame._queue_completed_roi_handoff()

        frame.batch_roi_notebook.select("tab-2")
        frame.after_idle.call_args.args[0]()

        self.assertEqual(frame.batch_roi_notebook.selections, ["tab-2"])

    def test_temporal_target_does_not_depend_on_tab_order(self):
        frame = self._review_frame("subject/Temporal", "subject/Mito490 OD- bad nasal", active="tab-1")

        self.assertEqual(frame._next_roi_review_tab(), "tab-0")

    def test_removed_tab_state_cannot_be_selected(self):
        frame = self._review_frame("a/nasal", "a/temporal")
        frame.completed["fovea"] = object()
        frame._queue_completed_roi_handoff()

        del frame.batch_roi_tab_states["tab-1"]
        frame.after_idle.call_args.args[0]()

        self.assertEqual(frame.batch_roi_notebook.selections, [])

    def test_manual_tab_switch_preserves_unsaved_roi_edits_during_review(self):
        frame = _frame("subject/nasal", "subject/temporal")
        frame.batch_roi_notebook.on_select = frame._activate_batch_roi_tab
        frame.completed = {"01": object()}
        frame.auto_detection_reviews = {"02": "review"}
        frame.roi_clicks = {"02": [12.25, 28.5]}
        frame._roi_adjust_bounds = {"02": False}
        frame.current_roi_idx = 1
        frame.profile_clicks = [12.25, 28.5]
        frame.volume = object()
        frame.image = object()
        frame.current_path = Path("subject/nasal/_flat_LIGHT.hdr")
        frame.current_stem = "_flat_LIGHT"
        frame.output_dir_var = mock.Mock(get=lambda: "subject/nasal")
        frame.canvas = None
        frame.figure = None
        frame.ax_profile = None
        frame.ax_roi_grid = None
        frame.empty_placeholder = None
        frame._current_profile = None
        frame._plot_theme_signature = lambda: ("light",)
        frame._close_profile_zoom = mock.Mock()
        frame._hide_roi_grid_hint = mock.Mock()
        frame._cancel_roi_update_animations = mock.Mock()
        frame._restore_batch_roi_tab_from_cache = mock.Mock(return_value=True)
        frame._confirm_current_roi = mock.Mock()
        frame._build_stack_outputs = mock.Mock()

        frame.batch_roi_notebook.select("tab-1")

        state = frame.batch_roi_tab_states["tab-0"]
        self.assertEqual(state["current_roi_idx"], 1)
        self.assertEqual(state["profile_clicks"], [12.25, 28.5])
        self.assertEqual(state["roi_clicks"], {"02": [12.25, 28.5]})
        self.assertEqual(state["completed"], frame.completed)
        self.assertEqual(state["auto_detection_reviews"], {"02": "review"})
        self.assertEqual(state["roi_adjust_bounds"], {"02": False})
        self.assertIsNot(state["profile_clicks"], frame.profile_clicks)
        self.assertIsNot(state["roi_clicks"]["02"], frame.roi_clicks["02"])
        self.assertEqual(frame._active_batch_roi_tab, "tab-1")
        self.assertEqual(frame.current_roi_idx, 1)
        frame._confirm_current_roi.assert_not_called()
        frame._build_stack_outputs.assert_not_called()

    def test_real_tabs_preserve_unsaved_edits_and_advance_after_final_exclusion(self):
        script = textwrap.dedent(
            """
            from pathlib import Path
            from tempfile import TemporaryDirectory
            import customtkinter as ctk
            import numpy as np
            from aidas.steps.step4_analyze_isez import Step4Frame
            from aidas.utils.io_utils import write_analyze
            from tests.support.step4 import settle_roi_tab

            ctk.set_widget_scaling(1.0)
            ctk.set_window_scaling(1.0)
            root = ctk.CTk()
            root.withdraw()
            root.attributes('-alpha', 0.0)
            root.geometry('980x450+10000+10000')
            frame = Step4Frame(root)
            frame.pack(fill='both', expand=True)
            frame._open_automatic_profile_review = lambda: None
            frame.rois = frame.rois[:2]
            try:
                with TemporaryDirectory() as temporary:
                    image = np.repeat(np.linspace(20, 80, 450, dtype=np.int16)[:, None], 3000, axis=1)
                    paths = []
                    for side in ('nasal', 'temporal'):
                        path = Path(temporary) / side / '_flat_LIGHT.hdr'
                        path.parent.mkdir()
                        write_analyze(str(path), image)
                        paths.append(path)
                    frame._open_batch_roi_tabs(paths)
                    root.deiconify()
                    settle_roi_tab(frame)
                    sidebar_actions = {
                        child.cget('text') for child in frame.sidebar_footer.winfo_children()
                        if isinstance(child, ctk.CTkButton)
                    }
                    assert sidebar_actions.isdisjoint({'Go to temporal', 'Go to next image'})
                    tabs = frame.batch_roi_notebook.tabs()
                    frame.profile_clicks = [80.25, 100.5]
                    frame._remember_current_roi_clicks()
                    frame.batch_roi_notebook.select(tabs[1])
                    settle_roi_tab(frame)
                    assert frame._active_batch_roi_tab == tabs[1]
                    assert frame.batch_roi_tab_states[tabs[0]]['profile_clicks'] == [80.25, 100.5]
                    assert not frame.batch_roi_tab_states[tabs[0]]['complete']

                    frame.batch_roi_notebook.select(tabs[0])
                    settle_roi_tab(frame)
                    assert frame.profile_clicks == [80.25, 100.5]
                    assert frame.current_roi_idx == 0
                    frame.auto_detection_reviews['02'] = 'Check the boundaries'
                    assert frame._set_roi_exclusion(0, True)
                    settle_roi_tab(frame)
                    assert frame._active_batch_roi_tab == tabs[0]
                    assert frame._set_roi_exclusion(1, True)
                    settle_roi_tab(frame)

                    assert frame._active_batch_roi_tab == tabs[1]
                    assert frame.batch_roi_tab_states[tabs[0]]['excluded_rois'] == {'01', '02'}
                    assert not frame.batch_roi_tab_states[tabs[0]]['complete']
                    assert frame.excluded_rois == set()
            finally:
                root.destroy()
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
