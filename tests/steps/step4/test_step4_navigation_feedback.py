"""Visible navigation feedback through the real Step 4 zoom editor."""

import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest import mock

import customtkinter as ctk
import numpy as np
from matplotlib.backend_bases import MouseEvent
from PIL import Image

from aidas.steps.step4_analyze_isez import RESULTS_HEADERS, Step4ProfileZoomDialog
from aidas.ui.components import AppButton
from aidas.ui.theme import COLOR_PAIRS
from aidas.utils.ui_utils import asset_path


def _glyph(button):
    return button.cget("image").cget("light_image").getchannel("A")


class _QuietRoot(ctk.CTk):
    _deactivate_windows_window_header_manipulation = True


class Step4NavigationFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.root = _QuietRoot()
        self.root.attributes("-alpha", 0)
        self.root.geometry("400x180+0+0")
        self.callback_errors = []
        self.root.report_callback_exception = lambda *error: self.callback_errors.append(error)
        self.root.update()
        self.profile = np.sin(np.linspace(0, 10, 100)) + 2
        self.navigate = mock.Mock(side_effect=self._profile_options)
        self.dialog = None

    def tearDown(self):
        self.root.destroy()
        self.assertFalse(self.callback_errors, f"Unexpected Tk callback errors: {self.callback_errors}")

    def _profile_options(self, index):
        return {
            "roi_index": index, "roi_suffix": f"{index + 1:02d}",
            "profile": self.profile, "start": 20, "end": 70,
            "adjust_bounds": False,
        }

    def _open_dialog(self, *, feedback_ms=None, navigation=True, navigation_indices=None, **options):
        size_window = Step4ProfileZoomDialog._size_and_center_on_active_screen

        def invisible_size(dialog):
            dialog.attributes("-alpha", 0)
            size_window(dialog)

        with mock.patch.object(Step4ProfileZoomDialog, "_size_and_center_on_active_screen", invisible_size):
            self.dialog = Step4ProfileZoomDialog(
                self.root, **(self._profile_options(0) | options),
                on_preview=lambda *_args, **_kwargs: {k: 1.0 for k in RESULTS_HEADERS[1:]},
                on_apply=mock.Mock(return_value=True), on_save=mock.Mock(return_value=True),
                on_close=mock.Mock(), navigation_indices=navigation_indices or [0, 3, 5],
                on_navigate=self.navigate if navigation else None,
            )
        if feedback_ms is not None:
            self.dialog.NAVIGATION_FEEDBACK_MS = feedback_ms
        self.root.update()
        return self.dialog

    def test_confirm_advances_to_the_adjacent_plot_only_after_a_successful_save(self):
        dialog = self._open_dialog(review_required=True, navigation_indices=[0, 1, 2])
        dialog._on_save_callback.side_effect = [False, True]
        self.navigate.side_effect = lambda index: self._profile_options(index) | {"review_required": index == 2}

        self.assertIn("Confirm them as shown", dialog.instructions_label.cget("text"))
        self.assertEqual(dialog.save_button.cget("text"), "Confirm and Next")
        self.assertEqual(dialog.save_button.cget("fg_color"), COLOR_PAIRS["success_button"])
        self.assertEqual(dialog.save_button.cget("state"), "normal")
        self.assertFalse(dialog.apply_button.winfo_manager())
        self.assertTrue(dialog.plot_number_label.winfo_ismapped())
        self.assertEqual(dialog.next_plot_button.cget("state"), "normal")

        dialog.save_button.invoke()

        self.assertTrue(dialog.winfo_exists())
        self.navigate.assert_not_called()
        self.assertEqual(dialog.save_button.cget("state"), "normal")

        dialog.save_button.invoke()
        self._wait_for_navigation()

        self.assertTrue(dialog.winfo_exists())
        self.assertEqual(dialog.roi_index, 1)
        self.assertFalse(dialog._review_required)
        self.navigate.assert_called_once_with(1)
        self.assertEqual(
            dialog._on_save_callback.call_args_list,
            [mock.call(0, 20, 70, adjust_bounds=False)] * 2,
        )
        dialog._on_close_callback.assert_not_called()
        for button in (dialog.previous_plot_button, dialog.next_plot_button):
            self.assertEqual(button.cget("fg_color"), COLOR_PAIRS["primary"])
            self.assertEqual(button.cget("hover_color"), COLOR_PAIRS["primary_hover"])
            self.assertEqual(button.cget("border_color"), COLOR_PAIRS["primary"])
            self.assertEqual(button.cget("text_color"), COLOR_PAIRS["on_primary"])

        dialog.previous_plot_button.invoke()
        self._wait_for_navigation()
        self.assertEqual(dialog.roi_index, 0)
        self.assertFalse(dialog._review_required)
        self.assertFalse(dialog._has_pending_changes())

    def test_review_requires_two_distinct_points_when_there_is_no_suggestion(self):
        dialog = self._open_dialog(start=None, end=None, review_required=True, navigation_indices=[0])

        self.assertIn("Select the Start and End points", dialog.instructions_label.cget("text"))
        self.assertEqual(dialog.save_button.cget("text"), "Confirm and Close")
        self.assertEqual(dialog.save_button.cget("state"), "disabled")
        self.assertFalse(dialog._start_line.get_visible())
        self.assertFalse(dialog._end_line.get_visible())

        for sample in (20, 20):
            dialog._on_press(SimpleNamespace(inaxes=dialog.ax, xdata=sample, button=1))
            self.assertIn("Select the second boundary", dialog.instructions_label.cget("text"))
            self.assertEqual(dialog.save_button.cget("state"), "disabled")
        self.assertTrue(dialog._start_line.get_visible())
        self.assertFalse(dialog._end_line.get_visible())
        dialog._on_save_callback.assert_not_called()

        dialog._on_press(SimpleNamespace(inaxes=dialog.ax, xdata=70, button=1))

        self.assertEqual(dialog.save_button.cget("state"), "normal")
        self.assertTrue(dialog._end_line.get_visible())
        dialog.save_button.invoke()
        dialog._on_save_callback.assert_called_once_with(0, 20, 70, adjust_bounds=False)
        dialog._on_close_callback.assert_called_once_with(dialog)
        self.navigate.assert_not_called()

    def _wait_for(self, predicate, message="Navigation did not finish"):
        deadline = time.monotonic() + 3
        while not predicate():
            self.root.update()
            if time.monotonic() >= deadline:
                self.fail(message)
            time.sleep(0.005)

    def _wait_for_navigation(self):
        self._wait_for(lambda: not self.dialog._actions_busy and
                       self.dialog.__dict__.get("_navigation_feedback_button") is None)

    def _key(self, key):
        chart = self.dialog.canvas.get_tk_widget()
        chart.focus_force()
        self.root.update()
        chart.event_generate(f"<KeyPress-{key}>")
        chart.event_generate(f"<KeyRelease-{key}>")

    def test_mouse_press_is_visible_and_holds_until_destination_is_drawn(self):
        dialog = self._open_dialog()
        button = dialog.next_plot_button
        pointer_target = button._text_label
        observations = []

        def load(index):
            observations.append(("load", button._is_visually_pressed(), dialog._actions_busy))
            return self._profile_options(index)

        draw = dialog.canvas.draw

        def draw_target(*args, **kwargs):
            if dialog.roi_index == 3:
                observations.append(("draw", button._is_visually_pressed(), dialog._actions_busy))
            return draw(*args, **kwargs)

        self.navigate.side_effect = load
        with mock.patch.object(dialog.canvas, "draw", side_effect=draw_target):
            pointer_target.event_generate("<Enter>")
            pointer_target.event_generate("<ButtonPress-1>", x=3, y=3)
            self.assertTrue(button._is_visually_pressed())
            self.navigate.assert_not_called()
            pointer_target.event_generate("<ButtonRelease-1>", x=3, y=3)
            self.assertTrue(button._is_visually_pressed())
            self.assertTrue(dialog._actions_busy)
            self.navigate.assert_not_called()
            self._wait_for_navigation()

        self.assertEqual(dialog.roi_index, 3)
        self.navigate.assert_called_once_with(3)
        self.assertIn(("load", True, True), observations)
        self.assertIn(("draw", True, True), observations)
        self.assertFalse(button._is_visually_pressed())
        self.assertEqual(button.cget("state"), "normal")

    def test_arrow_keys_press_matching_button_and_release_after_loading(self):
        dialog = self._open_dialog()
        for key, button, target in (("Right", dialog.next_plot_button, 3),
                                    ("Left", dialog.previous_plot_button, 0)):
            with self.subTest(key=key):
                seen = []
                self.navigate.side_effect = lambda index: (
                    seen.append(button._is_visually_pressed()) or self._profile_options(index)
                )
                self._key(key)
                self.assertTrue(button._is_visually_pressed())
                self.assertTrue(dialog._actions_busy)
                self._wait_for_navigation()
                self.assertEqual(dialog.roi_index, target)
                self.assertEqual(seen, [True])
                self.assertFalse(button._is_visually_pressed())
        self.assertEqual(self.navigate.call_args_list, [mock.call(3), mock.call(0)])

    def test_repeated_keys_before_load_do_not_skip_a_profile(self):
        dialog = self._open_dialog(feedback_ms=0)
        chart = dialog.canvas.get_tk_widget()
        chart.focus_force()
        self.root.update()

        for _ in range(8):
            chart.event_generate("<KeyPress-Right>")
        chart.event_generate("<KeyRelease-Right>")
        self.navigate.assert_not_called()
        self.assertTrue(dialog.next_plot_button._is_visually_pressed())
        self._wait_for_navigation()

        self.navigate.assert_called_once_with(3)
        self.assertEqual(dialog.roi_index, 3)

    def test_roi_20_can_be_visited_from_both_sides_and_continue_to_foveola(self):
        foveola = mock.Mock()
        self.navigate.side_effect = lambda index: self._profile_options(index) | {"can_change_exclusion": True}
        dialog = self._open_dialog(
            roi_index=18, roi_suffix="19", source_folder="nasal", navigation_indices=list(range(21)),
            on_foveola=foveola, foveola_after_index=19, can_change_exclusion=True,
            on_set_excluded=lambda _index, excluded: excluded,
        )
        dialog._move_boundary("start", 25, refresh_measurements=True)
        for direction, roi_number in (("Right", 20), ("Right", 21), ("Left", 20), ("Left", 19), ("Right", 20)):
            with self.subTest(direction=direction, roi=roi_number):
                button = dialog.next_plot_button if direction == "Right" else dialog.previous_plot_button
                button.invoke()
                self._wait_for_navigation()
                self.assertEqual(dialog.title(), f"ROI Profile Editor — NASAL — ROI {roi_number}")
                self.assertEqual(dialog.cancel_button.cget("text"), "Now do foveola" if roi_number == 20 else "Cancel")
                self.assertEqual(dialog.cancel_button.cget("state"), "normal")
                self.assertEqual(dialog.exclusion_button.cget("state"), "normal")
                if roi_number == 19:
                    self.assertEqual((dialog._start, dialog._end), (25, 70))
        dialog.cancel_button.invoke()
        foveola.assert_called_once_with()
        self.assertFalse(dialog.winfo_exists())
        dialog._on_save_callback.assert_not_called()
        dialog._on_apply_callback.assert_not_called()

    def test_browsing_feedback_preserves_unapplied_drafts(self):
        dialog = self._open_dialog(feedback_ms=0)
        dialog._move_boundary("start", 25, refresh_measurements=True)
        self._key("Right")
        self._wait_for_navigation()
        dialog._move_boundary("end", 65, refresh_measurements=True)
        self._key("Left")
        self._wait_for_navigation()
        self.assertEqual((dialog._start, dialog._end), (25, 70))
        self.assertTrue(dialog._has_pending_changes())
        self._key("Right")
        self._wait_for_navigation()
        self.assertEqual((dialog._start, dialog._end), (20, 65))
        self.assertTrue(dialog._has_pending_changes())
        dialog._on_apply_callback.assert_not_called()
        dialog._on_save_callback.assert_not_called()

    def test_previous_and_next_visit_flagged_incomplete_and_excluded_profiles(self):
        set_excluded = mock.Mock()
        dialog = self._open_dialog(
            feedback_ms=0, navigation_indices=[0, 1, 2, 3],
            can_change_exclusion=True, on_set_excluded=set_excluded,
        )

        def load(index):
            options = self._profile_options(index)
            options["can_change_exclusion"] = index != 3
            if index in (1, 2):
                options.update(start=None, end=None, requires_confirmation=True, review_required=index == 1)
            if index == 3:
                options.update(excluded=True, read_only=True)
            return options

        self.navigate.side_effect = load
        for direction, expected in (("Right", 1), ("Right", 2), ("Right", 3), ("Left", 2), ("Left", 1), ("Left", 0)):
            with self.subTest(direction=direction, expected=expected):
                self._key(direction)
                self._wait_for_navigation()
                self.assertEqual(dialog.roi_index, expected)
                self.assertTrue(dialog.plot_number_label.winfo_ismapped())
                button = dialog.exclusion_button
                self.assertEqual(dialog._exclusion_title.get_visible(), expected == 3)
                self.assertFalse(dialog._include_hint.get_visible())
                if expected == 3:
                    self.assertEqual(button.cget("text"), "Include")
                    self.assertEqual(button.cget("state"), "disabled")
                    self.assertEqual(button.cget("fg_color"), COLOR_PAIRS["surface_subtle"])
                    dialog._on_press(SimpleNamespace(inaxes=dialog.ax, xdata=38, button=1))
                    button.invoke()
                else:
                    self.assertEqual(button.cget("text"), "Exclude")
                    self.assertEqual(button.cget("state"), "normal")
                    self.assertEqual(button.cget("fg_color"), COLOR_PAIRS["exclude"])
        set_excluded.assert_not_called()
        dialog._on_apply_callback.assert_not_called()
        dialog._on_save_callback.assert_not_called()

    def test_exclusion_toggle_keeps_the_profile_open_and_preserves_measurements(self):
        set_excluded = mock.Mock(side_effect=lambda _index, excluded: excluded)
        dialog = self._open_dialog(on_set_excluded=set_excluded, can_change_exclusion=True)
        dialog._move_boundary("start", 25, refresh_measurements=True)
        values = {name: variable.get() for name, variable in dialog.measurement_vars.items()}
        self.assertEqual(dialog.exclusion_button.cget("text"), "Exclude")
        for button, label, color in (
            (dialog.save_button, "Save and Exit", "success_button"),
            (dialog.apply_button, "Apply", "primary"),
            (dialog.cancel_button, "Cancel", "danger"),
        ):
            self.assertIsInstance(button, AppButton)
            self.assertEqual(button.cget("text"), label)
            self.assertEqual(button.cget("fg_color"), COLOR_PAIRS[color])
        self.assertIsNone(dialog.apply_button.cget("image"))

        dialog.exclusion_button.invoke()

        self.assertTrue(dialog.winfo_exists())
        self.assertEqual(dialog.exclusion_button.cget("text"), "Include")
        self.assertEqual(dialog.save_button.cget("state"), "disabled")
        self.assertEqual({name: variable.get() for name, variable in dialog.measurement_vars.items()}, values)
        self.assertTrue(dialog._exclusion_shade.get_visible())
        self.assertGreaterEqual(dialog._exclusion_shade.get_alpha(), 0.65)
        self.assertGreater(dialog._exclusion_shade.get_zorder(), dialog._boundary_curve.get_zorder())
        self.assertEqual(dialog._exclusion_title.get_text(), "Excluded")
        self.assertTrue(dialog._exclusion_title.get_visible())
        self.assertTrue(dialog._include_hint.get_visible())

        x, y = dialog.ax.transAxes.transform((0.5, 0.5))
        for name, button, double in (
            ("motion_notify_event", None, False), ("button_press_event", 3, False),
            ("button_press_event", 1, False), ("button_release_event", 1, False),
            ("button_press_event", 1, True), ("button_release_event", 1, False),
        ):
            event = MouseEvent(name, dialog.canvas, x, y, button=button, dblclick=double)
            dialog.canvas.callbacks.process(name, event)
            if button is None:
                self.assertEqual(dialog.canvas.get_tk_widget().cget("cursor"), "hand2")
                self.assertFalse(dialog._crosshair_x.get_visible())

        self.assertFalse(dialog._exclusion_title.get_visible())
        self.assertFalse(dialog._exclusion_shade.get_visible())
        self.assertFalse(dialog._include_hint.get_visible())
        self.assertEqual(dialog.exclusion_button.cget("text"), "Exclude")
        self.assertEqual(dialog.save_button.cget("state"), "normal")
        self.assertEqual((dialog._start, dialog._end), (25, 70))
        self.assertEqual(set_excluded.call_args_list, [mock.call(0, True), mock.call(0, False)])
        dialog._on_apply_callback.assert_not_called()
        dialog._on_save_callback.assert_not_called()

    def test_clicking_an_excluded_incomplete_plot_only_restores_inclusion(self):
        set_excluded = mock.Mock(side_effect=lambda _index, excluded: excluded)
        dialog = self._open_dialog(
            excluded=True, review_required=True, start=None, end=None,
            can_change_exclusion=True, on_set_excluded=set_excluded,
        )
        self.assertTrue(dialog._exclusion_title.get_visible())
        dialog._on_press(SimpleNamespace(inaxes=None, xdata=None, button=1))
        event = SimpleNamespace(inaxes=dialog.ax, xdata=38, button=1)
        dialog._actions_busy = True
        dialog._on_press(event)
        set_excluded.assert_not_called()
        dialog._actions_busy = False
        dialog._on_press(event)
        set_excluded.assert_called_once_with(0, False)
        self.assertEqual(dialog._pending_boundary_samples, ())
        self.assertEqual(dialog.save_button.cget("state"), "disabled")
        dialog._on_press(event)
        self.assertEqual(dialog._pending_boundary_samples, (38,))

    def test_focused_excluded_plot_accepts_keyboard_inclusion(self):
        set_excluded = mock.Mock(side_effect=lambda _index, excluded: excluded)
        dialog = self._open_dialog(can_change_exclusion=True, on_set_excluded=set_excluded)
        chart = dialog.canvas.get_tk_widget()
        for key in ("Return", "space"):
            dialog.exclusion_button.invoke()
            chart.focus_force()
            self.root.update()
            chart.event_generate(f"<KeyPress-{key}>")
            self.assertFalse(dialog._exclusion_title.get_visible())
            self.assertEqual((dialog._start, dialog._end), (20, 70))
        self.assertEqual(set_excluded.call_args_list, [mock.call(0, True), mock.call(0, False)] * 2)
        dialog._on_save_callback.assert_not_called()

    def test_review_choices_fit_together_and_tab_in_display_order(self):
        dialog = self._open_dialog(
            review_required=True, can_change_exclusion=True, on_set_excluded=mock.Mock(),
            navigation_indices=[0, 1],
        )
        width, height = tk.Wm.wm_minsize(dialog)
        tk.Wm.wm_geometry(dialog, f"{width}x{height}")
        self.addCleanup(ctk.set_widget_scaling, ctk.ScalingTracker.widget_scaling)
        ctk.set_widget_scaling(1.25)
        self.root.update()
        exclude, confirm, cancel = dialog.exclusion_button, dialog.save_button, dialog.cancel_button
        self.assertFalse(dialog.apply_button.winfo_ismapped())
        with Image.open(asset_path("ic--baseline-save.png")) as floppy:
            self.assertEqual(_glyph(confirm).tobytes(), floppy.convert("RGBA").getchannel("A").tobytes())
        cross = _glyph(cancel)
        side = cross.width
        self.assertTrue(all(cross.getpixel((x, y)) for x, y in (
            (side // 3, side // 3), (side // 2, side // 2), (side // 3, 2 * side // 3),
        )))
        self.assertEqual(cross.getpixel((side // 2, side // 3)), 0)
        for button in (confirm, cancel, dialog.previous_plot_button):
            self.assertLess(button._image_label.winfo_x(), button._text_label.winfo_x())
        self.assertLess(dialog.next_plot_button._text_label.winfo_x(), dialog.next_plot_button._image_label.winfo_x())
        for left, right in ((exclude, confirm), (confirm, cancel)):
            self.assertTrue(left.winfo_viewable() and right.winfo_viewable())
            self.assertEqual(left.winfo_rooty(), right.winfo_rooty())
            gap = right.winfo_rootx() - (left.winfo_rootx() + left.winfo_width())
            self.assertGreaterEqual(gap, 0)
            self.assertLess(gap, left.winfo_width() / 2)
            self.assertIs(left.tk_focusNext(), right)
        self.assertGreaterEqual(exclude.winfo_rootx(), dialog.winfo_rootx())
        self.assertLessEqual(cancel.winfo_rootx() + cancel.winfo_width(),
                             dialog.winfo_rootx() + dialog.winfo_width())

    def test_exclusion_color_and_icon_follow_the_keyboard_action_in_both_themes(self):
        set_excluded = mock.Mock(side_effect=lambda _index, excluded: excluded)
        dialog = self._open_dialog(
            review_required=True, can_change_exclusion=True, on_set_excluded=set_excluded,
        )
        exclude = dialog.exclusion_button
        self.addCleanup(ctk.set_appearance_mode, "System")
        for mode, index in (("Light", 0), ("Dark", 1)):
            with self.subTest(mode=mode):
                ctk.set_appearance_mode(mode)
                self.root.update()
                self.assertEqual(exclude._text_label.cget("bg"), COLOR_PAIRS["exclude"][index])
                self.assertEqual(exclude._text_label.cget("fg"), COLOR_PAIRS["on_primary"][index])
                exclude_glyph = _glyph(exclude).tobytes()
                exclude.focus_force()
                self.root.update()
                exclude.event_generate("<KeyPress-space>")
                self.assertEqual(exclude.cget("text"), "Include")
                self.assertEqual(exclude._text_label.cget("bg"), COLOR_PAIRS["primary"][index])
                self.assertNotEqual(_glyph(exclude).tobytes(), exclude_glyph)
                dialog._apply_aidas_theme()
                self.assertTrue(dialog._exclusion_title.get_visible())
                self.assertTrue(dialog._include_hint.get_visible())
                self.assertEqual(dialog.save_button.cget("state"), "disabled")
                exclude.event_generate("<KeyPress-Return>")
                self.assertEqual(exclude.cget("text"), "Exclude")
                self.assertEqual(_glyph(exclude).tobytes(), exclude_glyph)
                self.assertEqual(dialog.save_button.cget("state"), "normal")
        self.assertEqual(set_excluded.call_args_list, [mock.call(0, True), mock.call(0, False)] * 2)
        dialog._on_save_callback.assert_not_called()

    def test_old_release_cannot_clear_feedback_for_a_new_navigation(self):
        dialog = self._open_dialog(feedback_ms=10000)
        dialog.next_plot_button.invoke()
        self.root.update()
        self.assertEqual(dialog.roi_index, 3)
        self.assertFalse(dialog._actions_busy)
        old_token = dialog._navigation_feedback_token
        self.assertTrue(dialog.next_plot_button._is_visually_pressed())
        dialog.NAVIGATION_FEEDBACK_MS = 0
        dialog.previous_plot_button.invoke()
        self.assertFalse(dialog.next_plot_button._is_visually_pressed())
        self.assertTrue(dialog.previous_plot_button._is_visually_pressed())

        # A release callback already dispatched for the old image is harmless.
        dialog._release_navigation_feedback(old_token)
        self.assertTrue(dialog.previous_plot_button._is_visually_pressed())
        self._wait_for_navigation()
        self.assertEqual(dialog.roi_index, 0)
        self.assertFalse(dialog.previous_plot_button._is_visually_pressed())
        self.assertEqual(self.navigate.call_args_list, [mock.call(3), mock.call(0)])

    def test_pending_navigation_does_not_accept_boundary_edits(self):
        dialog = self._open_dialog(feedback_ms=0)
        dialog.next_plot_button.invoke()
        self.assertTrue(dialog._actions_busy)
        with mock.patch.object(dialog, "_move_boundary") as move:
            event = SimpleNamespace(button=1, inaxes=dialog.ax, xdata=35)
            dialog._on_press(event)
            dialog._on_motion(event)
            dialog._on_release(event)
            move.assert_not_called()
        self._wait_for_navigation()
        self.assertEqual(dialog.roi_index, 3)

    def test_endpoints_and_unavailable_navigation_never_latch_feedback(self):
        dialog = self._open_dialog(feedback_ms=0)
        self.assertEqual(dialog.previous_plot_button.cget("fg_color"), COLOR_PAIRS["surface_subtle"])
        self.assertEqual(dialog.next_plot_button.cget("fg_color"), COLOR_PAIRS["primary"])
        self._key("Left")
        self.navigate.assert_not_called()
        self.assertFalse(dialog.previous_plot_button._is_visually_pressed())
        self.assertIsNone(dialog.__dict__.get("_navigation_feedback_button"))
        for target in (3, 5):
            self._key("Right")
            self._wait_for_navigation()
            self.assertEqual(dialog.roi_index, target)
            self.assertEqual(dialog.previous_plot_button.cget("fg_color"), COLOR_PAIRS["primary"])
        self._key("Right")
        self.assertEqual(self.navigate.call_count, 2)
        self.assertEqual(dialog.next_plot_button.cget("state"), "disabled")
        self.assertEqual(dialog.next_plot_button.cget("fg_color"), COLOR_PAIRS["surface_subtle"])
        self.assertFalse(dialog.next_plot_button._is_visually_pressed())
        dialog._on_navigate_callback = None
        self._key("Left")
        self.assertEqual(self.navigate.call_count, 2)
        self.assertFalse(dialog.previous_plot_button._is_visually_pressed())
        self.assertIsNone(dialog.__dict__.get("_navigation_feedback_button"))

    def test_missing_destination_clears_feedback_and_restores_controls(self):
        dialog = self._open_dialog()
        self.navigate.side_effect = None
        self.navigate.return_value = None
        dialog.next_plot_button.invoke()
        self.assertTrue(dialog.next_plot_button._is_visually_pressed())
        self._wait_for_navigation()
        self.assertEqual(dialog.roi_index, 0)
        self.assertFalse(dialog.next_plot_button._is_visually_pressed())
        self.assertEqual(dialog.next_plot_button.cget("state"), "normal")
        self.navigate.assert_called_once_with(3)

    def test_callback_error_releases_feedback_and_allows_retry(self):
        dialog = self._open_dialog(feedback_ms=0)
        self.navigate.side_effect = RuntimeError("Could not load target profile")
        dialog.next_plot_button.invoke()
        self._wait_for_navigation()
        self.assertEqual(len(self.callback_errors), 1)
        self.assertIs(self.callback_errors[0][0], RuntimeError)
        self.callback_errors.clear()
        self.assertEqual(dialog.roi_index, 0)
        self.assertFalse(dialog.next_plot_button._is_visually_pressed())
        self.assertEqual(dialog.next_plot_button.cget("state"), "normal")
        self.navigate.side_effect = self._profile_options
        dialog.next_plot_button.invoke()
        self._wait_for_navigation()
        self.assertEqual(dialog.roi_index, 3)

    def test_button_refresh_error_before_navigation_is_queued_allows_retry(self):
        dialog = self._open_dialog(feedback_ms=0)
        refresh = dialog._update_action_states

        def fail_when_disabling():
            refresh()
            if dialog._actions_busy:
                raise ValueError("Button refresh failed")

        with mock.patch.object(dialog, "_update_action_states", side_effect=fail_when_disabling):
            with self.assertRaisesRegex(ValueError, "Button refresh failed"):
                dialog.next_plot_button.invoke()
        self.assertFalse(dialog._actions_busy)
        self.assertFalse(dialog.next_plot_button._is_visually_pressed())
        self.assertEqual(dialog.next_plot_button.cget("state"), "normal")
        self.assertEqual(dialog.cancel_button.cget("state"), "normal")
        self.navigate.assert_not_called()
        dialog.next_plot_button.invoke()
        self._wait_for_navigation()
        self.navigate.assert_called_once_with(3)

    def test_button_refresh_error_after_loading_releases_navigation_feedback(self):
        dialog = self._open_dialog()
        refresh = dialog._update_action_states

        def fail_when_enabling():
            refresh()
            if not dialog._actions_busy:
                raise ValueError("Button refresh failed")

        with mock.patch.object(dialog, "_update_action_states", side_effect=fail_when_enabling):
            dialog.next_plot_button.invoke()
            self._wait_for_navigation()
        self.assertEqual([str(error[1]) for error in self.callback_errors], ["Button refresh failed"])
        self.callback_errors.clear()
        self.assertEqual(dialog.roi_index, 3)
        self.assertFalse(dialog.next_plot_button._is_visually_pressed())
        dialog.previous_plot_button.invoke()
        self._wait_for_navigation()
        self.assertEqual(dialog.roi_index, 0)

    def test_close_before_deferred_load_cancels_navigation(self):
        dialog = self._open_dialog()
        dialog.next_plot_button.invoke()
        self.assertTrue(dialog._actions_busy)
        dialog.close()
        self.root.update()
        self.navigate.assert_not_called()
        self.assertFalse(dialog.winfo_exists())

    def test_close_during_release_delay_cancels_feedback_callback(self):
        dialog = self._open_dialog(feedback_ms=250)
        dialog.next_plot_button.invoke()
        self._wait_for(lambda: dialog.roi_index == 3)
        dialog.close()
        finished = tk.BooleanVar(master=self.root, value=False)
        self.root.after(300, lambda: finished.set(True))
        self.root.wait_variable(finished)
        self.assertFalse(dialog.winfo_exists())
        self.navigate.assert_called_once_with(3)


if __name__ == "__main__":
    unittest.main()
