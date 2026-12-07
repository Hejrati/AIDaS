import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from aidas.steps.step4_analyze_isez import AutoDetectionRunResult, ProfileBoundaryDetection, Step4Frame


class Step4ProfileNavigationTests(unittest.TestCase):
    """Navigation changes the active preview without closing or saving it."""

    def _frame(self):
        frame = Step4Frame.__new__(Step4Frame)
        frame.image = object()
        frame.rois = [SimpleNamespace(suffix=f"{index + 1:02d}") for index in range(6)]
        frame.current_roi_idx = 0
        frame.profile_clicks = [3.0, 60.0]
        frame.roi_clicks = {"04": [12.0, 180.0]}
        frame.completed = {
            "01": SimpleNamespace(start=2, end=65, manual_bounds=False),
            "04": SimpleNamespace(start=10, end=190, manual_bounds=True),
            "06": SimpleNamespace(start=20, end=75, manual_bounds=False),
        }
        frame._roi_adjust_bounds = {"04": False}
        frame._current_profile = np.arange(80, dtype=float)
        frame._profile_zoom_dialog = mock.Mock(roi_index=0)
        frame._opening_profile_zoom = False
        frame._auto_save_after_id = None
        frame.start_var = mock.Mock()
        frame.end_var = mock.Mock()
        frame._select_roi_in_list = mock.Mock()
        frame._render_current_roi = mock.Mock()
        frame._sync_active_batch_roi_state = mock.Mock()
        frame._close_profile_zoom = mock.Mock()
        frame._save_current_roi = mock.Mock()
        frame._save_profile_zoom_clicks = mock.Mock()
        frame._apply_profile_zoom_clicks = mock.Mock()
        frame._profile_zoom_measurements = mock.Mock()
        frame._profile_zoom_closed = mock.Mock()
        frame._queue_roi_auto_save = mock.Mock()
        frame.after_cancel = mock.Mock()
        frame._roi_overview_result = mock.Mock(
            side_effect=lambda index: frame.completed.get(frame.rois[index].suffix)
        )
        return frame

    @staticmethod
    def _profile_for(_image, roi):
        return np.arange(200 if roi.suffix == "04" else 80, dtype=float)

    def test_opening_zoom_exposes_all_profiles_around_review_flags_and_gaps(self):
        frame = self._frame()
        frame.current_path = Path("subject/temporal/_flat_LIGHT.hdr")
        frame.auto_detection_reviews = {"02": "Uncertain"}
        with (
            mock.patch("aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for),
            mock.patch("aidas.steps.step4_analyze_isez.Step4ProfileZoomDialog") as constructor,
        ):
            frame._profile_zoom_dialog = None
            frame._open_profile_zoom(0)

        options = constructor.call_args.kwargs
        self.assertEqual(options["source_folder"], "temporal")
        self.assertEqual(options["navigation_indices"], list(range(6)))
        self.assertEqual(options["on_navigate"], frame._navigate_profile_zoom)
        self.assertEqual(options["on_set_excluded"], frame._set_profile_zoom_exclusion)
        frame._save_current_roi.assert_not_called()
        frame._apply_profile_zoom_clicks.assert_not_called()

    def test_current_profile_options_keep_applied_bounds_and_saved_reference_separate(self):
        frame = self._frame()
        with mock.patch(
            "aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for
        ):
            options = frame._profile_zoom_options(0)

        self.assertEqual((options["start"], options["end"]), (3.0, 60.0))
        self.assertEqual(options["saved_bounds"], (2, 65))
        self.assertTrue(options["adjust_bounds"])
        self.assertTrue(options["saved_adjust_bounds"])
        self.assertEqual(options["roi_suffix"], "01")
        self.assertEqual(options["roi_index"], 0)

    def test_other_profile_options_use_its_own_selection_and_manual_mode(self):
        frame = self._frame()
        with mock.patch(
            "aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for
        ):
            options = frame._profile_zoom_options(3)

        self.assertEqual((options["start"], options["end"]), (12.0, 180.0))
        self.assertEqual(options["saved_bounds"], (10, 190))
        self.assertFalse(options["adjust_bounds"])
        self.assertFalse(options["saved_adjust_bounds"])
        self.assertEqual(frame.current_roi_idx, 0)
        self.assertEqual(frame.profile_clicks, [3.0, 60.0])

    def test_navigation_activates_target_before_preview_and_preserves_window(self):
        frame = self._frame()
        dialog = frame._profile_zoom_dialog
        observed = []

        def render_target():
            observed.append((frame.current_roi_idx, len(frame._current_profile)))
            self.assertEqual(frame.profile_clicks, [12.0, 180.0])

        frame._render_current_roi.side_effect = render_target
        with mock.patch(
            "aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for
        ):
            options = frame._navigate_profile_zoom(3)

        self.assertEqual(observed, [(3, 200)])
        self.assertEqual(options["roi_index"], frame.current_roi_idx)
        self.assertEqual((options["start"], options["end"]), (12.0, 180.0))
        self.assertIs(frame._profile_zoom_dialog, dialog)
        self.assertEqual(frame.roi_clicks["01"], [3.0, 60.0])
        frame._select_roi_in_list.assert_called_once_with()
        frame._close_profile_zoom.assert_not_called()
        dialog.close.assert_not_called()
        frame._save_current_roi.assert_not_called()
        frame._save_profile_zoom_clicks.assert_not_called()
        frame._apply_profile_zoom_clicks.assert_not_called()
        frame._queue_roi_auto_save.assert_not_called()

    def test_navigation_uses_target_profile_length_for_entry_values(self):
        frame = self._frame()
        with mock.patch(
            "aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for
        ):
            frame._navigate_profile_zoom(3)

        self.assertEqual(frame._current_profile.size, 200)
        frame.start_var.set.assert_called_with("12")
        frame.end_var.set.assert_called_with("180")

    def test_invalid_target_leaves_active_editor_unchanged(self):
        for target in (-1, 6):
            with self.subTest(target=target):
                frame = self._frame()
                dialog = frame._profile_zoom_dialog
                with mock.patch(
                    "aidas.steps.step4_analyze_isez.intensity_profile",
                    side_effect=self._profile_for,
                ):
                    self.assertIsNone(frame._navigate_profile_zoom(target))
                self.assertEqual(frame.current_roi_idx, 0)
                self.assertEqual(frame.profile_clicks, [3.0, 60.0])
                self.assertIs(frame._profile_zoom_dialog, dialog)
                frame._select_roi_in_list.assert_not_called()
                frame._render_current_roi.assert_not_called()
                frame._close_profile_zoom.assert_not_called()

    def test_navigation_loads_an_incomplete_profile_without_saving(self):
        frame = self._frame()
        with mock.patch("aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for):
            options = frame._navigate_profile_zoom(1)

        self.assertEqual(frame.current_roi_idx, 1)
        self.assertTrue(options["requires_confirmation"])
        self.assertIsNone(options["start"])
        self.assertIsNone(options["end"])
        frame._save_current_roi.assert_not_called()

    def test_excluded_profile_preserves_saved_bounds_and_can_update_without_closing(self):
        frame = self._frame()
        frame.excluded_rois = {"01"}
        frame._set_roi_exclusion = mock.Mock(return_value=False)
        with mock.patch("aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for):
            options = frame._profile_zoom_options(0)

        self.assertTrue(options["excluded"])
        self.assertEqual(options["saved_bounds"], (2, 65))
        self.assertFalse(frame._set_profile_zoom_exclusion(0, False))
        frame._set_roi_exclusion.assert_called_once_with(0, False, close_zoom=False)

    def test_navigation_without_image_leaves_editor_unchanged(self):
        frame = self._frame()
        frame.image = None

        self.assertIsNone(frame._navigate_profile_zoom(3))

        self.assertEqual(frame.current_roi_idx, 0)
        frame._render_current_roi.assert_not_called()
        frame._save_current_roi.assert_not_called()

    def _automatic_review_frame(self):
        frame = self._frame()
        frame.rois = [SimpleNamespace(suffix=f"{index + 1:02d}") for index in range(21)]
        frame.rois[20].suffix = "fovea"
        frame.current_roi_idx = 20
        frame._automatic_profile_review_ready = True
        frame._profile_zoom_dialog = None
        frame._remember_current_roi_clicks = mock.Mock()
        frame._load_current_roi_clicks = mock.Mock()
        frame._open_profile_zoom = mock.Mock()
        return frame

    def test_automatic_review_starts_at_roi_one_and_opens_only_once(self):
        frame = self._automatic_review_frame()
        frame.auto_detection_reviews = {"fovea": "Manual"}

        frame._open_automatic_profile_review()
        # Closing the editor, rendering, and revisiting the same file must not
        # repeatedly force the review window back onto the user.
        frame._profile_zoom_dialog = None
        frame._open_automatic_profile_review()

        self.assertEqual(frame.current_roi_idx, 0)
        frame._open_profile_zoom.assert_called_once_with(0)
        frame._save_current_roi.assert_not_called()
        frame._queue_roi_auto_save.assert_not_called()

    def test_automatic_preview_browses_excluded_flagged_incomplete_and_foveola_plots(self):
        frame = self._automatic_review_frame()
        frame.excluded_rois = {"01"}
        frame.roi_clicks["02"] = [10.0, 60.0]
        frame.auto_detection_reviews = {"03": "Uncertain"}
        frame.completed.update({"03": frame.completed["04"], "fovea": frame.completed["04"]})
        del frame._open_profile_zoom

        with (
            mock.patch("aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for),
            mock.patch("aidas.steps.step4_analyze_isez.Step4ProfileZoomDialog") as constructor,
        ):
            frame._open_automatic_profile_review()

        options = constructor.call_args.kwargs
        self.assertEqual(options["roi_index"], 0)
        self.assertEqual(options["navigation_indices"], list(range(21)))
        self.assertTrue(options["excluded"])
        self.assertEqual(options["on_foveola"], frame._continue_to_foveola)
        self.assertTrue(frame._automatic_profile_review_opened)

    def test_flagged_profile_without_preview_opens_with_empty_boundaries(self):
        frame = self._frame()
        frame.auto_detection_reviews = {"02": "Uncertain", "03": "Manual"}
        with mock.patch("aidas.steps.step4_analyze_isez.intensity_profile", side_effect=self._profile_for):
            options = frame._profile_zoom_options(2)

        self.assertTrue(options["review_required"])
        self.assertIsNone(options["start"])
        self.assertIsNone(options["end"])

    def test_wider_estimate_previews_match_and_yield_to_manual_edits(self):
        frame = self._frame()
        del frame._roi_overview_result
        frame.auto_detection_reviews = {"03": ProfileBoundaryDetection(
            start=80, peak=97, end=115, confidence=0.98, accepted=False, prominence=5.0,
            quadratic_r2=0.92, reason="Confirm the wider End suggestion.", extended_end_search=True,
        )}
        with (
            mock.patch("aidas.steps.step4_analyze_isez.intensity_profile", return_value=np.arange(150, dtype=float)),
            mock.patch("aidas.steps.step4_analyze_isez.analyze_and_save_roi") as preview,
        ):
            for active_index in (0, 2):
                frame.current_roi_idx = active_index
                frame.profile_clicks = []
                self.assertIs(frame._roi_overview_result(2), preview.return_value)
                preview.assert_called_with(
                    frame.image, frame.rois[2], start_click=80, end_click=115, adjust_bounds=True,
                )
            options = frame._profile_zoom_options(2)
            self.assertEqual((options["start"], options["end"]), (80, 115))
            self.assertTrue(options["review_required"])
            self.assertIsNone(options["saved_bounds"])
            self.assertNotIn("03", frame.roi_clicks)
            self.assertNotIn("03", frame.completed)
            frame.current_roi_idx = 0
            frame.roi_clicks["03"] = [82.0, 112.0]
            options = frame._profile_zoom_options(2)
            self.assertIs(frame._roi_overview_result(2), preview.return_value)
            preview.assert_called_with(
                frame.image, frame.rois[2], start_click=82, end_click=112, adjust_bounds=True,
            )
            self.assertIsNone(frame._roi_overview_result(1))

        self.assertEqual((options["start"], options["end"]), (82, 112))

    def test_closing_review_resumes_grid_highlights_without_opening_other_flags(self):
        frame = self._frame()
        dialog = frame._profile_zoom_dialog
        del frame._profile_zoom_closed
        frame.auto_detection_reviews = {"03": "Manual"}
        frame.after_idle = mock.Mock()
        frame._start_roi_review_pulse = mock.Mock()

        frame._profile_zoom_closed(dialog)

        self.assertIsNone(frame._profile_zoom_dialog)
        frame._start_roi_review_pulse.assert_called_once_with()
        frame.after_idle.assert_not_called()

    def test_new_detection_run_reopens_review_after_the_previous_review_closed(self):
        frame = self._automatic_review_frame()
        frame.batch_roi_notebook = None
        frame.auto_detection_reviews = {}
        frame.status_var = mock.Mock()
        frame._refresh_roi_list = mock.Mock()
        result = AutoDetectionRunResult(
            completed={}, reviews={}, roi_clicks={}, removed_clicks=set(),
            review_count=0, current_roi_idx=20,
        )

        frame._apply_auto_detection_run(result)
        frame._apply_auto_detection_run(result)

        preview = mock.call(0)
        self.assertEqual(frame._open_profile_zoom.call_args_list, [preview, preview])
        self.assertEqual(frame.current_roi_idx, 0)
        frame._save_current_roi.assert_not_called()

    def test_automatic_review_starts_at_first_roi_when_peripheral_results_exist(self):
        frame = self._automatic_review_frame()
        frame.completed = {"04": object(), "fovea": object()}

        frame._open_automatic_profile_review()

        frame._open_profile_zoom.assert_called_once_with(0)
        frame._automatic_profile_review_opened = False
        frame.completed = {"fovea": object()}
        frame.auto_detection_reviews = {"fovea": "Manual"}
        frame._open_profile_zoom.reset_mock()
        frame._open_automatic_profile_review()
        frame._open_profile_zoom.assert_not_called()

        frame._review_next_plot()
        frame._open_profile_zoom.assert_called_once_with(20)

    def test_automatic_review_leaves_grid_open_when_peripheral_results_all_need_review(self):
        frame = self._automatic_review_frame()
        frame.completed = {}
        frame.auto_detection_reviews = {"02": "Uncertain", "fovea": "Manual"}

        frame._open_automatic_profile_review()
        frame._open_profile_zoom.assert_not_called()

        frame._review_next_plot()
        frame._open_profile_zoom.assert_called_once_with(1)

    def test_automatic_review_waits_for_loading_and_respects_finished_or_destroyed_files(self):
        for name in ("_stack_building", "_stack_build_complete", "_step4_destroying", "_batch_roi_open_cancel"):
            with self.subTest(name=name):
                frame = self._automatic_review_frame()
                setattr(frame, name, True)

                frame._open_automatic_profile_review()

                frame._open_profile_zoom.assert_not_called()
                self.assertFalse(frame.__dict__.get("_automatic_profile_review_opened", False))

    def test_automatic_review_has_independent_once_only_state_per_file_tab(self):
        frame = self._automatic_review_frame()
        frame.batch_roi_notebook = object()
        frame.batch_roi_tab_states = {
            "first": {"_automatic_profile_review_ready": True},
            "second": {"_automatic_profile_review_ready": True},
            "done": {"_automatic_profile_review_ready": True, "complete": True},
        }
        for key in ("first", "second", "first", "done"):
            frame._active_batch_roi_tab = key
            frame._open_automatic_profile_review()

        preview = mock.call(0)
        self.assertEqual(frame._open_profile_zoom.call_args_list, [preview, preview])

    def test_foveola_action_selects_manual_roi_without_saving(self):
        frame = self._automatic_review_frame()
        frame.status_var = mock.Mock()
        frame.current_roi_idx = 19

        frame._continue_to_foveola()

        self.assertEqual(frame.current_roi_idx, 20)
        frame._close_profile_zoom.assert_called_once_with()
        frame._load_current_roi_clicks.assert_called_once_with()
        frame._render_current_roi.assert_called_once_with()
        frame._save_current_roi.assert_not_called()
        frame._queue_roi_auto_save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
