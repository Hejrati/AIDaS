from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import numpy as np
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from aidas.core.config import STEP4_AUTO_DETECTION_DEFAULTS
from aidas.steps import step4_analyze_isez as module


def plot_frame():
    frame = module.Step4Frame.__new__(module.Step4Frame)
    samples = np.arange(1, 152, dtype=float)
    profile = np.full(samples.size, 12.0)
    bell = (samples >= 76) & (samples <= 100)
    profile[bell] = 25 - .12 * (samples[bell] - 88) ** 2
    frame.image = np.repeat(profile[:, None] * 3, 63, axis=1)
    frame.rois = [module.ISezROI(str(i), i * 3 + 1, i * 3 + 3, low=1, high=151) for i in range(21)]
    frame.completed = {roi.suffix: module.analyze_and_save_roi(
        frame.image, roi, start_click=76, end_click=100) for roi in frame.rois[:20]}
    frame.roi_clicks = {suffix: [float(result.start), float(result.end)]
                        for suffix, result in frame.completed.items()}
    frame.excluded_rois = set()
    frame.auto_detection_reviews = {frame.rois[20].suffix: "manual"}
    frame._roi_adjust_bounds = {}
    frame._flashing_updated_rois = set()
    frame.current_roi_idx = 20
    frame.profile_clicks = []
    frame.figure = Figure(figsize=(8, 5), dpi=100)
    frame.canvas = FigureCanvasAgg(frame.figure)
    grid = frame.figure.add_gridspec(2, 1, height_ratios=[1.35, .95])
    frame.ax_roi_grid = frame.figure.add_subplot(grid[0, 0])
    frame.ax_profile = frame.figure.add_subplot(grid[1, 0])
    frame.figure.subplots_adjust(left=.065, right=.965, bottom=.085, top=.985, hspace=.13)
    frame.canvas._aidas_roi_grid_axes = frame.ax_roi_grid
    frame.canvas.mpl_connect("draw_event", frame._cache_roi_grid_background)
    widget = Mock()
    widget.winfo_manager.return_value = "pack"
    widget.winfo_viewable.return_value = False
    frame.canvas.get_tk_widget = lambda: widget
    frame._ensure_plot_canvas = lambda: None
    frame._place_line_positioning_checkbox = Mock()
    frame._update_profile_status = lambda profile: None
    frame._update_confirm_button_state = lambda: None
    return frame


class Step4RenderingPerformanceTests(unittest.TestCase):
    def test_lower_profile_draws_provisional_boundaries_until_the_user_edits(self):
        frame = plot_frame()
        frame.current_roi_idx = 0
        suffix = frame.rois[0].suffix
        del frame.roi_clicks[suffix]
        del frame.completed[suffix]
        frame.auto_detection_reviews[suffix] = module.ProfileBoundaryDetection(
            start=80, peak=97, end=115, confidence=0.98, accepted=False, prominence=5.0,
            quadratic_r2=0.92, reason="Confirm the wider End suggestion.", extended_end_search=True,
        )

        frame._render_current_roi()

        _, _, start, end = frame.ax_profile._aidas_profile_artists
        self.assertEqual((start.get_xdata()[0], end.get_xdata()[0]), (80, 115))
        self.assertTrue(start.get_visible() and end.get_visible())
        self.assertEqual(frame.profile_clicks, [])
        self.assertNotIn(suffix, frame.roi_clicks)
        self.assertNotIn(suffix, frame.completed)

        frame.profile_clicks = [82.0, 114.0]
        frame._render_current_roi()
        self.assertEqual((start.get_xdata()[0], end.get_xdata()[0]), (82, 114))

        frame.current_roi_idx = 20
        frame.profile_clicks = []
        frame._render_current_roi()
        self.assertFalse(start.get_visible() or end.get_visible())

    def test_auto_detection_prepares_exact_metrics_on_worker_before_tab_visit(self):
        frame = plot_frame()
        roi = frame.rois[0]
        detection = module.ProfileBoundaryDetection(
            start=76, peak=88, end=100, confidence=.95, accepted=True,
            prominence=10, quadratic_r2=.99, reason="accepted",
        )
        main_thread = threading.get_ident()
        measurement_threads = []
        measure = module.imagej_shape_measurements_from_frame

        def record_measurement(image):
            measurement_threads.append(threading.get_ident())
            return measure(image)

        with (
            patch.object(module, "detect_profile_boundaries", return_value=detection),
            patch.object(module, "apply_profile_detection_consistency", side_effect=lambda values, **_: values),
            patch.object(module, "imagej_shape_measurements_from_frame", side_effect=record_measurement),
            ThreadPoolExecutor(max_workers=1) as worker,
        ):
            run = worker.submit(
                module.Step4Frame._compute_auto_detection_run,
                frame.image, [roi], set(), dict(STEP4_AUTO_DETECTION_DEFAULTS),
            ).result(timeout=20)

        self.assertEqual(len(measurement_threads), 1)
        self.assertNotEqual(measurement_threads[0], main_thread)
        result = run.completed[roi.suffix]
        with module.make_isez_plot_image(result) as image:
            measurements = measure(image)
        expected = tuple(f"{measurements[name]:.2f}" for name in module.RESULTS_HEADERS[1:])
        frame.completed = run.completed
        with patch.object(module, "imagej_shape_measurements_from_frame", side_effect=AssertionError("Remeasured on tab visit")):
            self.assertEqual(frame._roi_metric_values(roi), expected)

        # Editing arrays in place and replacing the result must both invalidate
        # values prepared by the worker, just as for a previously visited tab.
        with patch.object(module, "imagej_shape_measurements_from_frame", wraps=measure) as remeasure:
            result.normalized_y[0] += 1
            frame._roi_metric_values(roi)
            self.assertEqual(remeasure.call_count, 1)
            frame.completed[roi.suffix] = module.analyze_and_save_roi(
                frame.image, roi, start_click=77, end_click=100,
            )
            frame._roi_metric_values(roi)
            self.assertEqual(remeasure.call_count, 2)

    def test_optional_metric_preparation_failure_keeps_accepted_roi_and_progress(self):
        frame = plot_frame()
        roi = frame.rois[0]
        detection = module.ProfileBoundaryDetection(
            start=76, peak=88, end=100, confidence=.95, accepted=True,
            prominence=10, quadratic_r2=.99, reason="accepted",
        )
        progress = []
        with (
            patch.object(module, "detect_profile_boundaries", return_value=detection),
            patch.object(module, "apply_profile_detection_consistency", side_effect=lambda values, **_: values),
            patch.object(module.Step4Frame, "_result_metric_values", side_effect=RuntimeError("Optional preview unavailable")),
        ):
            run = module.Step4Frame._compute_auto_detection_run(
                frame.image, [roi], set(), dict(STEP4_AUTO_DETECTION_DEFAULTS),
                lambda done, total: progress.append((done, total)),
            )

        self.assertEqual(run.reviews, {})
        self.assertEqual(run.review_count, 0)
        self.assertEqual(run.removed_clicks, set())
        result = run.completed[roi.suffix]
        self.assertEqual(run.roi_clicks[roi.suffix], [float(result.start), float(result.end)])
        np.testing.assert_array_equal(result.normalized_y, frame.completed[roi.suffix].normalized_y)
        self.assertEqual(progress, [(0, 2), (1, 2), (2, 2)])

    def test_metrics_follow_the_result_across_tabs_and_refresh_after_edits(self):
        frame = plot_frame()
        roi = frame.rois[0]
        first = frame.completed
        other_tab = {roi.suffix: module.analyze_and_save_roi(
            frame.image, roi, start_click=77, end_click=100)}
        with patch.object(module, "imagej_shape_measurements_from_frame", return_value={"AR": 2.0}) as measure:
            expected = frame._roi_metric_values(roi)
            frame.completed = other_tab
            frame._roi_metric_values(roi)
            frame.completed = first
            self.assertEqual(frame._roi_metric_values(roi), expected)
            self.assertEqual(measure.call_count, 2)
            # Changes in an array must invalidate even an otherwise identical
            # result object; swapping the result also starts with a fresh cache.
            frame.completed[roi.suffix].normalized_y[0] += 1
            frame._roi_metric_values(roi)
            self.assertEqual(measure.call_count, 3)
            frame.completed[roi.suffix] = module.analyze_and_save_roi(
                frame.image, roi, start_click=76, end_click=101)
            frame._roi_metric_values(roi)
            self.assertEqual(measure.call_count, 4)

    def test_reused_grid_and_profile_match_fresh_render_after_exclusion_and_theme_changes(self):
        reused = plot_frame()
        reused._render_current_roi()
        boxes = tuple(reused.ax_roi_grid.patches)
        ticks = tuple(cell["exclude_tick"] for cell in reused.ax_roi_grid._aidas_grid_cells)
        profile_line = reused.ax_profile._aidas_profile_artists[0]
        palette = module._plot_palette()
        light = dict(palette, axes="#ffffff", figure="#f0f0f0", text="#111111", line="#111111")
        for index, colors, exclusions in (
            (0, palette, {0, 20}), (7, light, {3, 7}), (20, palette, set()),
        ):
            fresh = plot_frame()
            for frame in (fresh, reused):
                frame.current_roi_idx = index
                frame.excluded_rois = {frame.rois[item].suffix for item in exclusions}
                frame.profile_clicks = list(frame.roi_clicks.get(frame.rois[index].suffix, []))
                frame._flashing_updated_rois = {frame.rois[2].suffix}
                frame.auto_detection_reviews[frame.rois[3].suffix] = "review"
                with patch.object(module, "_plot_palette", return_value=colors):
                    frame._render_current_roi()
            np.testing.assert_array_equal(reused.canvas.buffer_rgba(), fresh.canvas.buffer_rgba())
            self.assertEqual(tuple(reused.ax_roi_grid.patches), boxes)
            self.assertEqual(tuple(cell["exclude_tick"] for cell in reused.ax_roi_grid._aidas_grid_cells), ticks)
            self.assertIs(reused.ax_profile._aidas_profile_artists[0], profile_line)
            self.assertEqual(len(reused.ax_roi_grid.patches), 42)
            self.assertEqual(len(reused.ax_profile.lines), 3)

    def test_every_roi_is_checked_and_included_by_default_including_unsaved_roi21(self):
        frame = plot_frame()
        self.assertEqual(len(frame.rois), 21)
        self.assertNotIn(frame.rois[20].suffix, frame.completed)
        frame._render_current_roi()
        self.assertEqual(frame.excluded_rois, set())
        for cell in frame.ax_roi_grid._aidas_grid_cells:
            self.assertTrue(cell["exclude_box"].get_visible())
            self.assertTrue(cell["exclude_tick"].get_visible())

    def test_every_real_roi_has_a_checkbox_including_unprocessed_and_excluded_profiles(self):
        frame = plot_frame()
        frame.excluded_rois = {frame.rois[index].suffix for index in (0, 20)}
        for width in (8, 3):
            frame.figure.set_size_inches(width, 5)
            frame._render_current_roi()
            cells = frame.ax_roi_grid._aidas_grid_cells
            self.assertEqual(len(cells), 21)
            for index, cell in enumerate(cells):
                self.assertTrue(cell["exclude_box"].get_visible())
                self.assertEqual(cell["exclude_tick"].get_visible(), index not in (0, 20))
                # The top-left target is drawn inside its own ROI, including
                # ROI 21, which has no saved result or profile curve yet.
                x, y = cell["exclude_box"].get_xy()
                self.assertTrue(index % 7 <= x < index % 7 + .5)
                self.assertTrue(2 - index // 7 + .5 < y < 3 - index // 7)
                bounds = cell["exclude_box"].get_window_extent()
                self.assertGreater(bounds.width, 0)
                self.assertGreater(bounds.height, 0)
            self.assertFalse(cells[0]["curve"].get_visible())
            self.assertFalse(cells[20]["curve"].get_visible())

        frame.rois = frame.rois[:2]
        frame.current_roi_idx = 0
        frame._render_current_roi()
        for index, cell in enumerate(frame.ax_roi_grid._aidas_grid_cells):
            self.assertEqual(cell["exclude_box"].get_visible(), index < 2)
            self.assertEqual(cell["exclude_tick"].get_visible(), index == 1)

    def test_resize_keeps_checkbox_square_and_its_hit_target_aligned(self):
        frame = plot_frame()
        frame._render_current_roi()
        for width, height in ((12, 4), (4, 8)):
            frame.figure.set_size_inches(width, height)
            frame._on_plot_canvas_configure(SimpleNamespace(widget=frame.canvas.get_tk_widget()))
            for index, cell in enumerate(frame.ax_roi_grid._aidas_grid_cells):
                bounds = cell["exclude_box"].get_window_extent()
                self.assertAlmostEqual(bounds.width, bounds.height)
                event = MouseEvent("button_press_event", frame.canvas,
                                   (bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2)
                self.assertTrue(frame._roi_exclusion_checkbox_hit(index, event))

    def test_checkbox_hover_explains_checked_inclusion_and_unchecked_exclusion(self):
        frame = plot_frame()
        with patch.object(frame, "_can_change_roi_exclusion", return_value=True):
            for exclusions, expected in (
                (set(), "Uncheck to exclude this ROI from Excel"),
                ({frame.rois[0].suffix}, "Check to include this ROI"),
            ):
                frame.excluded_rois = exclusions
                frame._render_current_roi()
                bounds = frame.ax_roi_grid._aidas_grid_cells[0]["exclude_box"].get_window_extent()
                event = MouseEvent("motion_notify_event", frame.canvas,
                                   (bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2)
                frame._on_plot_motion(event)
                hint = frame.ax_roi_grid._aidas_hover_hint
                self.assertTrue(hint.get_visible())
                self.assertEqual(hint.get_text(), expected)

    def test_hover_blits_only_the_grid_and_restores_its_original_pixels(self):
        frame = plot_frame()
        frame._render_current_roi()
        before = np.asarray(frame.canvas.buffer_rgba()).copy()
        x, y = frame.ax_roi_grid.transData.transform((.5, 2.5))
        with patch.object(frame.canvas, "draw_idle") as full_draw, \
                patch.object(frame.canvas, "blit", wraps=frame.canvas.blit) as blit:
            frame._on_plot_motion(MouseEvent("motion_notify_event", frame.canvas, x, y))
            self.assertTrue(frame.ax_roi_grid._aidas_hover_hint.get_visible())
            self.assertFalse(np.array_equal(before, frame.canvas.buffer_rgba()))
            frame._hide_roi_grid_hint()
            full_draw.assert_not_called()
            self.assertEqual(blit.call_count, 2)
            np.testing.assert_array_equal(frame.canvas.buffer_rgba(), before)

    def test_review_outline_keeps_blinking_until_the_last_flag_clears(self):
        frame = plot_frame()
        frame._render_current_roi()
        outline = frame.ax_roi_grid._aidas_review_outline
        flagged_cell = frame.ax_roi_grid._aidas_grid_cells[20]
        face = flagged_cell["box"].get_facecolor()
        before = np.asarray(frame.canvas.buffer_rgba()).copy()
        frame.after = Mock(return_value="pulse")
        frame.after_cancel = Mock()
        frame.canvas.get_tk_widget().winfo_viewable.return_value = True
        dialog = frame._profile_zoom_dialog = object()
        self.assertEqual(len(outline.get_segments()), 1)

        with patch.object(frame.canvas, "draw_idle") as full_draw, \
                patch.object(frame, "_draw_roi_overview_grid") as rebuild_grid, \
                patch.object(frame.canvas, "blit", wraps=frame.canvas.blit) as blit:
            frame._start_roi_review_pulse()
            frame.after.assert_not_called()
            frame._profile_zoom_closed(dialog)
            for index in range(10):
                phase = index % 2 == 0
                self.assertEqual(outline.get_visible(), phase)
                self.assertEqual(np.array_equal(frame.canvas.buffer_rgba(), before), not phase)
                self.assertEqual(flagged_cell["status"].get_text(), "Needs review")
                self.assertEqual(flagged_cell["box"].get_facecolor(), face)
                self.assertEqual(frame._roi_review_pulse_after_id, "pulse")
                delay, pulse = frame.after.call_args.args
                self.assertGreaterEqual(delay, 600)
                if index < 9:
                    pulse()
            full_draw.assert_not_called()
            rebuild_grid.assert_not_called()
            self.assertEqual(blit.call_count, 10)

        frame.auto_detection_reviews.clear()
        frame._draw_roi_overview_grid()
        frame.after_cancel.assert_called_once_with("pulse")
        self.assertIsNone(frame._roi_review_pulse_after_id)
        self.assertFalse(outline.get_visible())

    def test_review_outline_pauses_when_canvas_is_hidden_and_restarts_when_mapped(self):
        frame = plot_frame()
        frame._render_current_roi()
        frame.after = Mock(return_value="pulse")
        frame.after_cancel = Mock()
        widget = frame.canvas.get_tk_widget()
        event = SimpleNamespace(widget=widget, type=tk.EventType.Map)

        widget.winfo_viewable.return_value = True
        frame._on_roi_grid_visibility_changed(event)
        self.assertEqual(frame._roi_review_pulse_after_id, "pulse")
        self.assertFalse(frame.ax_roi_grid._aidas_review_outline.get_visible())

        widget.winfo_viewable.return_value = False
        event.type = tk.EventType.Unmap
        frame._on_roi_grid_visibility_changed(event)
        frame.after_cancel.assert_called_once_with("pulse")
        self.assertIsNone(frame._roi_review_pulse_after_id)

        widget.winfo_viewable.return_value = True
        event.type = tk.EventType.Map
        frame._on_roi_grid_visibility_changed(event)
        self.assertEqual(frame._roi_review_pulse_after_id, "pulse")

    def test_review_outline_omits_excluded_tiles_and_is_canceled_when_switching_images(self):
        frame = plot_frame()
        frame.auto_detection_reviews[frame.rois[0].suffix] = "uncertain"
        frame.excluded_rois.add(frame.rois[0].suffix)
        frame._render_current_roi()
        outline = frame.ax_roi_grid._aidas_review_outline
        self.assertEqual(len(outline.get_segments()), 1)
        np.testing.assert_allclose(outline.get_segments()[0][0], (6.03, 0.03))

        frame.after = Mock(return_value="pulse")
        frame.after_cancel = Mock()
        frame.canvas.get_tk_widget().winfo_viewable.return_value = True
        frame._start_roi_review_pulse()
        self.assertTrue(outline.get_visible())
        frame._invalidate_roi_work()
        frame.after_cancel.assert_called_once_with("pulse")
        self.assertIsNone(frame._roi_review_pulse_after_id)
        self.assertFalse(outline.get_visible())

    def test_hidden_canvas_configure_does_not_resize_the_active_figure(self):
        frame = module.Step4Frame.__new__(module.Step4Frame)
        frame.canvas = Mock()
        frame.figure = Mock()
        frame._place_line_positioning_checkbox = Mock()
        frame._on_plot_canvas_configure(SimpleNamespace(widget=object(), width=100, height=100))
        frame.figure.set_size_inches.assert_not_called()
        frame.canvas.draw_idle.assert_not_called()
        frame._place_line_positioning_checkbox.assert_not_called()
        frame._on_plot_canvas_configure(SimpleNamespace(widget=frame.canvas.get_tk_widget()))
        frame._place_line_positioning_checkbox.assert_called_once()

    def test_hover_cleanup_includes_text_outside_narrow_grid_edges(self):
        frame = plot_frame()
        frame.figure.set_size_inches(3, 5)
        frame._render_current_roi()
        before = np.asarray(frame.canvas.buffer_rgba()).copy()
        x, y = frame.ax_roi_grid.transData.transform((6.5, 2.5))
        frame._on_plot_motion(MouseEvent("motion_notify_event", frame.canvas, x, y))
        self.assertTrue(frame.ax_roi_grid._aidas_hover_hint.get_visible())
        self.assertEqual(frame.ax_roi_grid._aidas_hover_hint.get_text(), "Double-click to zoom")
        frame._hide_roi_grid_hint()
        np.testing.assert_array_equal(frame.canvas.buffer_rgba(), before)


if __name__ == "__main__":
    unittest.main()
