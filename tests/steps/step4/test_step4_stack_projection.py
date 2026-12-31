"""Check exact MAX_Stack pixels and working memory as more ROIs are included."""

import unittest
from unittest.mock import patch
from weakref import ref

import numpy as np

from aidas.steps import step4_analyze_isez as step4


def reference_projection(image, rois):
    """Reproduce the original stack of independently encoded ROI overlays."""
    original = step4.to_uint8_display(image)
    frames = [step4._jpeg_roundtrip_uint8(step4.roi_overlay_image(image, roi)) for roi in rois]
    return np.maximum.reduce([original, *frames])


class StackProjectionTests(unittest.TestCase):
    def assert_projection_matches(self, image, rois):
        before = image.copy()
        expected = reference_projection(image, rois)
        actual = step4.max_stack_projection_image(image, rois)
        self.assertEqual(actual.dtype, np.uint8)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(image, before)
        self.assertFalse(np.shares_memory(actual, image))

    def test_full_21_roi_stack_preserves_every_pixel(self):
        image = np.random.default_rng(18).integers(0, 256, (450, 2850), dtype=np.uint8)
        self.assert_projection_matches(image, step4.default_isez_rois())

    def test_empty_single_and_partial_selections_preserve_display_scaling(self):
        rois = [step4.ISezROI(str(i), i, i + 9, low=3, high=48) for i in (1, 13, 25)]
        samples = np.random.default_rng(42).integers(0, 36000, (48, 80), dtype=np.uint16)
        floats = samples.astype(np.float32)
        floats[0, :3] = np.nan, np.inf, -np.inf
        for image in (samples[:, ::2], floats, np.full_like(floats, 12.5), np.full_like(floats, np.nan)):
            for selected in ([], rois[:1], rois[::2]):
                with self.subTest(dtype=image.dtype, count=len(selected)):
                    self.assert_projection_matches(image, selected)

    def test_normalizes_source_once_and_releases_each_decoded_overlay(self):
        image = np.arange(48 * 80, dtype=np.uint16).reshape(48, 80)
        rois = [step4.ISezROI(str(i), i, i + 9, low=3, high=48) for i in range(1, 60, 3)]
        decoded = []
        decode = step4._jpeg_roundtrip_uint8

        def track_frame(overlay):
            frame = decode(overlay)
            decoded.append(ref(frame))
            self.assertLessEqual(sum(item() is not None for item in decoded), 2)
            return frame

        with (
            patch.object(step4, "_jpeg_roundtrip_uint8", track_frame),
            patch.object(step4, "to_uint8_display", wraps=step4.to_uint8_display) as scale,
        ):
            step4.max_stack_projection_image(image, rois)
        self.assertEqual(len(decoded), len(rois))
        self.assertEqual(sum(call.args[0] is image for call in scale.call_args_list), 1)


if __name__ == "__main__":
    unittest.main()
