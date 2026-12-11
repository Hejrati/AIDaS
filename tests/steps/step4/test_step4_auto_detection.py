from __future__ import annotations


from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from aidas.steps.step4_analyze_isez import (
    AUTO_CONFIDENCE_THRESHOLD,
    AUTO_MANUAL_ONLY_ROI_INDEX,
    ISezROI,
    ProfileBoundaryDetection,
    Step4Frame,
    apply_profile_detection_consistency,
    detect_profile_boundaries,
)
from aidas.core.config import STEP4_AUTO_DETECTION_DEFAULTS

from tests.support.paths import PROJECT_ROOT


def _bell_profile() -> np.ndarray:
    samples = np.arange(1, 151, dtype=np.float64)
    profile = np.full(samples.size, 12.0)
    bell = (samples >= 76) & (samples <= 100)
    profile[bell] = 25.0 - 0.12 * (samples[bell] - 88.0) ** 2
    return profile


def _late_end_profile(valley: int) -> np.ndarray:
    samples = np.arange(1, 151, dtype=np.float64)
    return np.interp(samples, [1, 72, 80, 97, valley, 135, 150], [8, 8.5, 7.5, 16.2, 13.7, 18, 18])


def _detection(start: int, end: int, *, accepted: bool = True) -> ProfileBoundaryDetection:
    return ProfileBoundaryDetection(
        start=start,
        peak=(start + end) // 2,
        end=end,
        confidence=0.95,
        accepted=accepted,
        prominence=8.0,
        quadratic_r2=0.9,
        reason="accepted" if accepted else "review",
    )


def _run_peaks_with_half_widths(*half_widths: int):
    """Each image column is an ROI with valleys at 90 minus and plus its half-width."""
    offsets = np.arange(1, 151) - 90
    columns = [
        12.0 + np.cos(np.clip(offsets, -2 * width, 2 * width) * np.pi / width)
        for width in half_widths
    ]
    image = 3.0 * np.column_stack(columns)
    rois = [
        ISezROI(f"{i:02d}", i, i, low=1, high=image.shape[0])
        for i in range(1, image.shape[1] + 1)
    ]
    return Step4Frame._compute_auto_detection_run(image, rois, set(), STEP4_AUTO_DETECTION_DEFAULTS)


class _VariableStub:
    def __init__(self):
        self.value = ""

    def set(self, value):
        self.value = value


class Step4AutomaticBoundaryDetectionTests(unittest.TestCase):
    def test_detects_two_minima_around_a_quadratic_bell(self):
        result = detect_profile_boundaries(_bell_profile())

        self.assertEqual((result.start, result.peak, result.end), (76, 88, 100))
        self.assertTrue(result.accepted)
        self.assertGreaterEqual(result.confidence, AUTO_CONFIDENCE_THRESHOLD)
        self.assertGreaterEqual(result.quadratic_r2, 0.9)

    def test_interpolates_non_finite_samples_without_moving_the_bell(self):
        profile = _bell_profile()
        profile[[82, 87, 93]] = np.nan

        result = detect_profile_boundaries(profile)

        self.assertTrue(result.accepted)
        self.assertLessEqual(abs(result.start - 76), 1)
        self.assertLessEqual(abs(result.end - 100), 1)

    def test_monotonic_profile_is_returned_for_manual_review(self):
        result = detect_profile_boundaries(np.linspace(1.0, 20.0, 150))

        self.assertFalse(result.accepted)
        self.assertEqual(result.confidence, 0.0)
        self.assertIn("no valid", result.reason)

    def test_auto_run_clears_narrow_or_peakless_proposals_but_keeps_wider_suggestions(self):
        rois = [ISezROI(f"{index:02d}", 1, 2) for index in range(1, 6)]
        detections = [
            _detection(80, 87),
            _detection(80, 96),
            replace(_detection(80, 100, accepted=False), peak=100),
            _detection(78, 100, accepted=False),
            _detection(78, 100),
        ]
        saved = SimpleNamespace(start=78, end=100)
        with (
            mock.patch("aidas.steps.step4_analyze_isez.intensity_profile", return_value=_bell_profile()),
            mock.patch("aidas.steps.step4_analyze_isez.detect_profile_boundaries", side_effect=detections),
            mock.patch("aidas.steps.step4_analyze_isez._extended_end_suggestion", return_value=None) as retry,
            mock.patch("aidas.steps.step4_analyze_isez.adjust_isez_bounds", side_effect=[
                (80, 88, 0.0), (88, 93, 0.0), (80, 100, 0.0), (78, 100, 0.0), (78, 100, 0.0),
            ]),
            mock.patch("aidas.steps.step4_analyze_isez.analyze_and_save_roi", return_value=saved) as analyze,
        ):
            run = Step4Frame._compute_auto_detection_run(object(), rois, set(), STEP4_AUTO_DETECTION_DEFAULTS)

        self.assertEqual(run.removed_clicks, {"01", "02", "03"})
        self.assertIn("7 samples apart", run.reviews["01"])
        self.assertIn("5 samples apart", run.reviews["02"])
        self.assertIn("No reliable peak", run.reviews["03"])
        self.assertIs(run.reviews["04"], detections[3])
        self.assertEqual(run.roi_clicks, {"04": [78.0, 100.0], "05": [78.0, 100.0]})
        self.assertEqual(run.completed, {"05": saved})
        analyze.assert_called_once()
        self.assertEqual(retry.call_count, 3)

    def test_narrow_majority_cannot_reject_two_usable_rois(self):
        run = _run_peaks_with_half_widths(3, 3, 3, 12, 12)

        self.assertEqual(
            {suffix: (roi.start, roi.end) for suffix, roi in run.completed.items()},
            {"04": (78, 102), "05": (78, 102)},
        )
        self.assertEqual(set(run.reviews), {"01", "02", "03"})
        self.assertEqual(run.removed_clicks, set(run.reviews))
        for reason in run.reviews.values():
            self.assertIn("6 samples apart", reason)

    def test_consensus_still_flags_a_usable_outlier_for_confirmation(self):
        run = _run_peaks_with_half_widths(3, 3, 3, 12, 12, 12, 4)

        self.assertEqual(set(run.completed), {"04", "05", "06"})
        self.assertEqual(run.roi_clicks["07"], [86.0, 94.0])
        self.assertFalse(run.reviews["07"].accepted)
        self.assertIn("consensus near 78-102", run.reviews["07"].reason)

    def test_extended_end_requires_a_real_minimum_and_leaves_it_for_confirmation(self):
        roi = ISezROI("01", 1, 2)
        valid = _late_end_profile(117)
        missing_context = valid.copy()
        missing_context[116] = np.nan
        for label, profile, found in (
            ("actual valley", valid, True),
            ("still falling at the limit", _late_end_profile(119), False),
            ("image edge", valid[:116], False),
            ("nonfinite context", missing_context, False),
            ("monotonic profile", np.linspace(1, 20, 150), False),
        ):
            with self.subTest(label=label), mock.patch(
                "aidas.steps.step4_analyze_isez.intensity_profile", return_value=profile,
            ):
                run = Step4Frame._compute_auto_detection_run(object(), [roi], set(), STEP4_AUTO_DETECTION_DEFAULTS)

                self.assertEqual(run.completed, {})
                self.assertEqual(run.roi_clicks, {})
                self.assertEqual(run.removed_clicks, {"01"})
                review = run.reviews["01"]
                if found:
                    self.assertTrue(review.extended_end_search)
                    self.assertFalse(review.accepted)
                    self.assertEqual((review.start, review.peak, review.end), (79, 98, 116))
                else:
                    self.assertIsInstance(review, str)

    def test_extended_end_checks_the_unchanged_consensus(self):
        rois = [ISezROI(f"{index:02d}", 1, 2) for index in range(1, 5)]
        with mock.patch(
            "aidas.steps.step4_analyze_isez.intensity_profile",
            side_effect=[_late_end_profile(117)] + [_bell_profile()] * 3,
        ):
            run = Step4Frame._compute_auto_detection_run(object(), rois, set(), STEP4_AUTO_DETECTION_DEFAULTS)

        self.assertIsInstance(run.reviews["01"], str)
        self.assertNotIn("01", run.roi_clicks)
        self.assertEqual(set(run.completed), {"02", "03", "04"})
        self.assertTrue(all((roi.start, roi.end) == (76, 100) for roi in run.completed.values()))

    def test_cross_roi_consistency_rejects_a_boundary_outlier(self):
        detections = [
            _detection(77 + index % 3, 99 + index % 3)
            for index in range(20)
        ]
        detections.append(_detection(90, 110))

        results = apply_profile_detection_consistency(detections)

        self.assertTrue(all(item.accepted for item in results[:-1]))
        self.assertFalse(results[-1].accepted)
        self.assertIn("consensus", results[-1].reason)

    def test_consistency_skips_batches_with_fewer_than_three_accepted_references(self):
        pending = [_detection(86, 94, accepted=False)] * 4 + [_detection(78, 102, accepted=False)]
        candidate = _detection(78, 102)
        for count in range(3):
            with self.subTest(accepted=count):
                detections = pending + [candidate] * count
                self.assertEqual(apply_profile_detection_consistency(detections), detections)
                self.assertEqual(
                    apply_profile_detection_consistency([candidate], reference=detections), [candidate],
                )

    def test_cross_roi_consistency_tolerance_is_measured_in_samples(self):
        detections = [
            _detection(100, 120),
            _detection(100, 120),
            _detection(100, 120),
            _detection(108, 120),
        ]

        permissive = apply_profile_detection_consistency(
            detections,
            minimum_tolerance=10.0,
        )
        strict = apply_profile_detection_consistency(
            detections,
            minimum_tolerance=5.0,
        )

        self.assertTrue(permissive[-1].accepted)
        self.assertFalse(strict[-1].accepted)

    def test_auto_detect_accepts_confident_roi_and_marks_uncertain_roi(self):
        frame = object.__new__(Step4Frame)
        frame.image = object()
        frame.current_path = Path("study") / "_flat_LIGHT.hdr"
        frame.rois = [ISezROI("01", 1, 2), ISezROI("02", 3, 4)]
        frame.completed = {}
        frame.auto_detection_reviews = {}
        frame.roi_clicks = {}
        frame.current_roi_idx = 0
        frame._auto_detecting = False
        frame._stack_build_complete = False
        frame.batch_roi_notebook = None
        frame._active_batch_roi_tab = None
        frame.status_var = _VariableStub()
        frame._close_profile_zoom = mock.Mock()
        frame._cancel_roi_update_animations = mock.Mock()
        frame._update_auto_detect_button_state = mock.Mock()
        frame._update_build_stack_button_state = mock.Mock()
        frame.update_idletasks = mock.Mock()
        frame._load_current_roi_clicks = mock.Mock()
        frame._refresh_roi_list = mock.Mock()
        frame._select_roi_in_list = mock.Mock()
        frame._render_current_roi = mock.Mock()
        frame._open_automatic_profile_review = mock.Mock()
        frame._start_background_worker = lambda worker: worker()
        frame.after = lambda _delay, callback: callback()
        custom_parameters = dict(STEP4_AUTO_DETECTION_DEFAULTS)
        custom_parameters.update(
            step4_auto_start_min=72,
            step4_auto_start_max=91,
            step4_auto_end_min=92,
            step4_auto_end_max=112,
            step4_auto_savgol_window=11,
            step4_auto_confidence_percent=70.0,
            step4_auto_min_quadratic_r2=0.6,
            step4_auto_consistency_tolerance=8.0,
        )
        frame.preferences = SimpleNamespace(
            get=lambda key, default=None: custom_parameters.get(key, default)
        )

        accepted = _detection(78, 100)
        uncertain = _detection(79, 101, accepted=False)
        saved = SimpleNamespace(start=78, end=100)
        with mock.patch(
            "aidas.steps.step4_analyze_isez.intensity_profile",
            return_value=_bell_profile(),
        ), mock.patch(
            "aidas.steps.step4_analyze_isez.detect_profile_boundaries",
            side_effect=[accepted, uncertain],
        ) as detect, mock.patch(
            "aidas.steps.step4_analyze_isez.apply_profile_detection_consistency",
            side_effect=lambda values, **_kwargs: values,
        ) as consistency, mock.patch(
            "aidas.steps.step4_analyze_isez.analyze_and_save_roi",
            return_value=saved,
        ):
            frame._auto_detect_all_rois()

        self.assertIs(frame.completed["01"], saved)
        self.assertNotIn("02", frame.completed)
        self.assertIs(frame.auto_detection_reviews["02"], uncertain)
        self.assertEqual(frame.roi_clicks["02"], [79.0, 101.0])
        self.assertEqual(frame.current_roi_idx, 1)
        self.assertIn("amber", frame.status_var.value)
        self.assertFalse(frame._auto_detecting)
        self.assertTrue(frame._automatic_profile_review_ready)
        frame._open_automatic_profile_review.assert_called_once_with()
        self.assertEqual(
            detect.call_args.kwargs,
            {
                "start_range": (72, 91),
                "end_range": (92, 112),
                "smoothing_window": 11,
                "confidence_threshold": 0.7,
                "minimum_quadratic_r2": 0.6,
            },
        )
        self.assertEqual(consistency.call_args.kwargs["minimum_tolerance"], 8.0)

    def test_auto_detect_never_processes_roi_21(self):
        frame = object.__new__(Step4Frame)
        frame.image = object()
        frame.current_path = Path("study") / "_flat_LIGHT.hdr"
        frame.rois = [ISezROI(f"{index + 1:02d}", index * 2 + 1, index * 2 + 2) for index in range(21)]
        frame.completed = {}
        frame.auto_detection_reviews = {}
        frame.roi_clicks = {}
        frame.current_roi_idx = 0
        frame._auto_detecting = False
        frame._stack_build_complete = False
        frame.batch_roi_notebook = None
        frame._active_batch_roi_tab = None
        frame.status_var = _VariableStub()
        frame._close_profile_zoom = mock.Mock()
        frame._cancel_roi_update_animations = mock.Mock()
        frame._update_auto_detect_button_state = mock.Mock()
        frame._update_build_stack_button_state = mock.Mock()
        frame.update_idletasks = mock.Mock()
        frame._load_current_roi_clicks = mock.Mock()
        frame._refresh_roi_list = mock.Mock()
        frame._select_roi_in_list = mock.Mock()
        frame._render_current_roi = mock.Mock()
        frame._open_automatic_profile_review = mock.Mock()
        frame._start_background_worker = lambda worker: worker()
        frame.after = lambda _delay, callback: callback()

        detection = _detection(78, 100)
        saved = SimpleNamespace(start=78, end=100)
        with mock.patch(
            "aidas.steps.step4_analyze_isez.intensity_profile",
            return_value=_bell_profile(),
        ) as profile, mock.patch(
            "aidas.steps.step4_analyze_isez.detect_profile_boundaries",
            return_value=detection,
        ) as detect, mock.patch(
            "aidas.steps.step4_analyze_isez.analyze_and_save_roi",
            return_value=saved,
        ) as analyze:
            frame._auto_detect_all_rois()

        manual_roi = frame.rois[AUTO_MANUAL_ONLY_ROI_INDEX]
        self.assertEqual(profile.call_count, 20)
        self.assertEqual(detect.call_count, 20)
        self.assertEqual(analyze.call_count, 20)
        self.assertNotIn(manual_roi.suffix, frame.completed)
        self.assertNotIn(manual_roi.suffix, frame.roi_clicks)
        self.assertIn(manual_roi.suffix, frame.auto_detection_reviews)
        self.assertIn("must be selected manually", frame.auto_detection_reviews[manual_roi.suffix])
        self.assertEqual(frame.current_roi_idx, AUTO_MANUAL_ONLY_ROI_INDEX)

    def test_readme_documents_ranges_scoring_and_manual_review(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

        for text in (
            "Auto-detect ROIs 1-20",
            "ROI 21 is deliberately excluded",
            "70-90",
            "90-110",
            "Savitzky-Golay",
            "66%",
            "amber",
        ):
            with self.subTest(text=text):
                self.assertIn(text, readme)

    def test_savitzky_golay_polynomial_order_is_fixed_at_degree_two(self):
        with mock.patch(
            "scipy.signal.savgol_filter",
            side_effect=lambda values, **_kwargs: values,
        ) as smoother:
            detect_profile_boundaries(_bell_profile(), smoothing_window=11)

        self.assertEqual(smoother.call_args.kwargs["polyorder"], 2)


if __name__ == "__main__":
    unittest.main()
