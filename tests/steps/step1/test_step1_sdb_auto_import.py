from __future__ import annotations

import os
import tempfile
import unittest
from itertools import accumulate
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from aidas.canvas.image_canvas import ImageCanvas
from aidas.steps.step1_resize_raw import Step1Frame, _SdbProblem
from aidas.utils.io_utils import read_analyze, read_raw_oct, write_analyze
from aidas.utils.sdb_reader import detect_sdb_image, read_sdb_view

from tests.support.retina import curved_retina
from tests.support.sdb_fixture import build_cmdb, ir_chunk, metadata_chunk, oct_chunk


STEP1 = "aidas.steps.step1_resize_raw"


class _Variable:
    """Run write callbacks even for identical values, as a Tk variable does."""

    def __init__(self, value, callback=None):
        self.value = value
        self.callback = callback

    def get(self):
        return self.value

    def set(self, value):
        self.value = value
        if self.callback is not None:
            self.callback()


class _Canvas:
    def __init__(self):
        self.image = None
        self.roi_enabled = False
        self.roi = None
        self.zoom = 1.0
        self.canvas = Mock()
        self._render_visible_image = Mock()
        self.canvas.xview.return_value = (0.0, 1.0)
        self.canvas.yview.return_value = (0.0, 1.0)

    def get_image(self):
        return self.image

    def set_image(self, image):
        self.image = image
        self.zoom = 1.0

    def enable_roi(self, enabled):
        self.roi_enabled = enabled
        if not enabled:
            self.roi = None

    def get_roi(self):
        return self.roi

    def set_roi(self, roi):
        self.roi = roi

    def get_zoom(self):
        return self.zoom

    def set_zoom(self, zoom):
        self.zoom = zoom


class Step1SdbAutoImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.errors = self.enterContext(patch(f"{STEP1}.messagebox.showerror"))
        self.warnings = self.enterContext(patch(f"{STEP1}.messagebox.showwarning"))
        self.enterContext(patch.object(Step1Frame, "_ask_bright_pixel_action", return_value=False))

    def _frame(self, *, width=8, height=6, offset=0):
        frame = Step1Frame.__new__(Step1Frame)
        frame.default_raw_width = width
        frame.default_raw_height = height
        frame.default_raw_offset = offset
        frame.default_little_endian = True
        frame.raw_import_params = None
        frame.raw_image = None
        frame._source_raw_image = None
        frame._working_source_raw_image = None
        frame._source_bright_pixel_mask = None
        frame._raw_bright_pixel_mask = None
        frame._source_bright_pixel_threshold = None
        frame._source_bright_pixels_smoothed = False
        frame._bright_pixel_source_checked = False
        frame._bright_pixel_notice_pending = False
        frame.processed_image = None
        frame._processed_image_saved = False
        frame.current_file = None
        frame._source_roi = None
        frame._sdb_image_info = None
        frame._sdb_showing_saved_crop = False
        frame._setting_detected_import_params = False
        frame._crop_contours = None
        frame._crop_oct_layout = None
        frame._source_crop_contours = None
        frame._source_crop_oct_layout = None
        frame.image_canvas = _Canvas()
        frame.sdb_preview_prompt = Mock()
        frame.sdb_preview_prompt_title = Mock()
        frame.sdb_preview_prompt_message = Mock()
        frame.sdb_preview_prompt_details = Mock()
        frame.sdb_preview_scan_var = _Variable("1")
        frame.sdb_preview_scan_picker = Mock()
        frame.sdb_preview_scan_row = Mock()
        frame.sdb_preview_open_btn = Mock()
        frame.sdb_preview_continue_btn = Mock()
        frame.view_mode_var = _Variable("source")
        frame.sdb_params_summary_var = _Variable("")
        frame.bright_pixel_status_var = _Variable("")
        frame.width_var = _Variable(str(width), frame._on_width_changed)
        frame.height_var = _Variable(str(height), frame._on_import_param_changed)
        frame.offset_var = _Variable(str(offset), frame._on_import_param_changed)
        frame.endian_var = _Variable(True, frame._on_import_param_changed)
        frame._sdb_directory_files = {}
        frame._sdb_directories = []
        frame._cropped_sdb_files = set()
        frame._saved_crop_previews = {}
        frame._saved_output_directories = set()
        frame._on_processed_image = None
        frame._on_batch_segment_folders = None
        frame._update_zoom_label = lambda: None
        frame._update_image_status = lambda: None
        frame._update_processing_controls = lambda: None
        frame._update_batch_handoff_button_state = lambda: None
        frame._update_queue_controls = lambda: None
        frame._set_sdb_parameters_enabled = lambda _enabled: None
        frame._set_roi_controls_enabled = lambda _enabled: None
        frame._render_sdb_directories = lambda: None
        frame._refresh_sdb_progress_colors = lambda: None
        frame._show_crop_notification = lambda *_args, **_kwargs: None

        def default_roi():
            height, width = frame.raw_image.shape
            frame._source_roi = (0, 0, width, height)

        frame._set_default_roi = default_roi
        frame._set_initial_roi = default_roi
        return frame

    def _form_values(self, frame):
        return tuple(
            variable.get()
            for variable in (
                frame.width_var, frame.height_var, frame.offset_var, frame.endian_var
            )
        )

    def _full_pixels(self, frame, source):
        if frame._sdb_image_info is not None:
            return read_sdb_view(source, frame._sdb_image_info).pixels
        return read_raw_oct(source, **frame.raw_import_params)

    def _assert_native_words_in_full_view(self, frame, words):
        info = frame._sdb_image_info
        start, width, height = frame._crop_oct_layout
        self.assertEqual((width, height), (info.width, info.height))
        view_width = frame.raw_image.shape[1]
        row, column = divmod(start, view_width)
        self.assertEqual(column, 0)
        np.testing.assert_array_equal(
            frame.raw_image[row:row + height, :width],
            words,
        )

    def _legacy_source(self, name="legacy"):
        words = (np.arange(48, dtype=np.uint16) * 257).reshape(6, 8)
        source = self.folder / f"{name}.sdb"
        source.write_bytes(words.astype("<u2").tobytes())
        return source, words

    def _native_source(
        self, name="native", *, width=8, height=6, frames=1, edb="match", words=None
    ):
        # Preserve every stored word, including the full unsigned range. Vary
        # rows so an incorrect offset cannot accidentally match the source.
        samples = np.array(
            [0, 1, 0x1234, 0x7FFF, 0x8000, 0xBEEF, 0xFFFE, 0xFFFF], dtype=np.uint16
        )
        if words is None:
            words = np.resize(samples, (height, width))
            words ^= np.arange(height, dtype=np.uint16)[:, None]
        else:
            words = np.asarray(words, dtype=np.uint16)
        chunks = [ir_chunk(3, 4)] + [
            oct_chunk(width, height, words, slice_id=index)
            for index in range(frames)
        ]
        source = self.folder / f"{name}.sdb"
        source.write_bytes(build_cmdb(chunks))
        if edb is not None:
            metadata_width = width if edb == "match" else width + 1
            source.with_suffix(".edb").write_bytes(build_cmdb([
                metadata_chunk(metadata_width, height),
                {"kind": 9, "payload": b"private fixture patient"},
            ]))
        return source, words

    def _positioned_retina(self, position):
        height, width = 496, 320
        if position in {"center", "left", "right"}:
            retina, _top, _bottom = curved_retina(height=height, width=200, wrapped=True)
            words = np.full((height, width), 65535 if position == "left" else 0, dtype=np.uint16)
            left = {"left": 0, "center": 60, "right": 120}[position]
            words[:, left:left + retina.shape[1]] = retina
        else:
            retina, _top, _bottom = curved_retina(height=height, width=width, wrapped=True)
            if position == "top":
                words = np.vstack((retina[65:], np.resize(retina[-45:], (65, width))))
            else:
                words = np.vstack((np.resize(retina[:45], (260, width)), retina[:-260]))
        return self._native_source(position, width=width, height=height, edb=None, words=words)

    def _wrap_retina(self, shift):
        height, width = 496, 320
        retina, _top, _bottom = curved_retina(height=height, width=width, wrapped=True)
        rows = np.arange(height)[:, None] - np.arange(width) // 3
        words = np.take_along_axis(retina, np.clip(rows, 0, height - 1), axis=0)
        words[:, -2:] = 65535
        words = np.roll(words, shift)
        return self._native_source(f"wrap-{shift}", width=width, height=height, edb=None, words=words)

    def test_native_file_uses_image_header_and_unchanged_raw_pixels(self):
        source, words = self._native_source()
        frame = self._frame(width=768, height=1200, offset=1050)

        self.assertTrue(frame._open_raw(str(source)))

        self.errors.assert_not_called()
        info = frame._sdb_image_info
        self.assertEqual((info.width, info.height), (8, 6))
        self.assertGreater(info.offset, 140)
        expected = self._full_pixels(frame, source)
        self.assertEqual(frame.raw_import_params, {
            "width": 8, "height": expected.shape[0], "offset": 0,
            "bit_depth": 16, "little_endian": True,
        })
        self.assertEqual(self._form_values(frame), ("8", str(expected.shape[0]), "0", True))
        np.testing.assert_array_equal(frame.raw_image, expected)
        self._assert_native_words_in_full_view(frame, words)
        self.assertEqual(frame.raw_image.dtype, np.dtype("uint16"))
        np.testing.assert_array_equal(frame.image_canvas.image, expected)
        summary = frame.sdb_params_summary_var.get()
        self.assertIn("Auto-detected OCT: 8 × 6", summary)
        self.assertIn("1 scan", summary)
        self.assertIn("SDB/EDB confirmed", summary)

    def test_native_full_view_ignores_legacy_geometry_defaults(self):
        source, words = self._native_source()
        for configured_height in (6, 80):
            with self.subTest(configured_height=configured_height):
                frame = self._frame(width=768, height=configured_height, offset=2)
                self.assertTrue(frame._open_raw(str(source)))
                expected = self._full_pixels(frame, source)
                self.assertEqual(frame.raw_import_params, {
                    "width": 8, "height": expected.shape[0],
                    "offset": 0, "bit_depth": 16, "little_endian": True,
                })
                np.testing.assert_array_equal(frame.raw_image, expected)
                self._assert_native_words_in_full_view(frame, words)
                self.assertGreaterEqual(frame.raw_image.nbytes, source.stat().st_size)
                self.assertEqual(frame.offset_var.get(), "0")
        self.errors.assert_not_called()

    def test_aligned_native_preview_normalization_preserves_saved_pixels(self):
        source, words = self._native_source()
        original_bytes = source.read_bytes()
        frame = self._frame(width=768, height=1200, offset=1050)
        self.assertTrue(frame._open_raw(str(source)))
        expected = self._full_pixels(frame, source)
        self.assertEqual(frame.raw_image.dtype, np.dtype("uint16"))
        np.testing.assert_array_equal(frame.raw_image, expected)
        np.testing.assert_array_equal(frame._source_raw_image, expected)
        self.assertFalse(frame._source_bright_pixels_smoothed)

        # The 8-bit display must not replace any stored 16-bit samples.
        np.testing.assert_array_equal(
            ImageCanvas._to_display(None, frame.image_canvas.get_image()),
            (expected.astype(np.float64) * (255.0 / 65535)).astype(np.uint8),
        )
        np.testing.assert_array_equal(frame.raw_image, expected)
        self._assert_native_words_in_full_view(frame, words)
        start, width, height = frame._crop_oct_layout
        frame._source_roi = (0, start // width, width, height)
        self.assertTrue(frame._crop_and_scale())
        signed = np.repeat(words.astype(np.int16), 3, axis=1)
        stack = np.stack([signed, signed])
        saved_bytes = np.stack([np.flipud(signed)] * 2).astype(">i2").tobytes()
        np.testing.assert_array_equal(read_analyze(self.folder / "light"), stack)
        self.assertEqual((self.folder / "light.img").read_bytes(), saved_bytes)
        self.assertEqual(source.read_bytes(), original_bytes)
        self.errors.assert_not_called()

    def test_oct_first_native_file_displays_eye_data_above_exactly_aligned_oct(self):
        source = self.folder / "oct-first.sdb"
        words = (np.arange(48, dtype=np.uint16) + 30000).reshape(6, 8)
        infrared = np.arange(32, 64, dtype=np.uint8).reshape(4, 8)
        strip = b"distinct strip data!"
        original = build_cmdb([
            oct_chunk(8, 6, words),
            ir_chunk(8, 4, infrared),
            {"kind": 0x40002710, "ind": 0, "payload": strip},
        ])
        source.write_bytes(original)
        # Fixture payloads appear in OCT, IR, strip order in the actual file.
        oct_bytes = words.astype("<u2", copy=False).tobytes()
        self.assertLess(original.index(oct_bytes), original.index(infrared.tobytes()))
        frame = self._frame(offset=2, height=1200)

        self.assertTrue(frame._open_raw(str(source)))

        self.assertTrue(frame.image_canvas.roi_enabled)
        self.assertFalse(frame._is_read_only_preview())
        frame.sdb_preview_prompt.place.assert_not_called()
        self.assertEqual(frame.raw_import_params["offset"], 0)
        display_bytes = frame.image_canvas.get_image().astype("<u2", copy=False).tobytes()
        ir_start = display_bytes.index(infrared.tobytes())
        strip_start = display_bytes.index(strip)
        start, width, height = frame._crop_oct_layout
        self.assertEqual(ir_start % (2 * width), 0)
        self.assertLess(ir_start, strip_start)
        self.assertLess(strip_start, start * 2)
        self.assertEqual(start + width * height, frame.raw_image.size)
        self._assert_native_words_in_full_view(frame, words)
        frame._source_roi = (0, start // width, width, height)
        self.assertTrue(frame._crop_and_scale())
        signed = np.repeat(words.astype(np.int16), 3, axis=1)
        np.testing.assert_array_equal(read_analyze(self.folder / "light"), np.stack([signed, signed]))
        self.assertEqual(source.read_bytes(), original)

    def test_native_open_uses_file_byte_order_instead_of_legacy_setting(self):
        source, words = self._native_source()
        frame = self._frame(width=768, height=1200, offset=1050)
        frame.endian_var.set(False)

        self.assertTrue(frame._open_raw(str(source)))

        self.assertTrue(frame.endian_var.get())
        self.assertTrue(frame.raw_import_params["little_endian"])
        np.testing.assert_array_equal(
            frame.raw_image,
            self._full_pixels(frame, source),
        )
        self._assert_native_words_in_full_view(frame, words)
        self.errors.assert_not_called()

    def test_auto_import_keeps_manual_bright_pixel_decision_and_source_bits(self):
        signed = np.linspace(-12500, -8000, 64 * 64).reshape(64, 64).astype(np.int16)
        signed[-2:] = 0
        signed[20, 31] = 32005
        signed[40, 17] = 32555
        source, words = self._native_source(width=64, height=64, words=signed)
        auto = self._frame()
        manual = self._frame()

        with patch.object(auto, "_ask_bright_pixel_action", return_value=False) as auto_prompt, patch(
            f"{STEP1}.smooth_bright_pixels"
        ) as smooth:
            self.assertTrue(auto._open_raw(str(source)))
            pixels = self._full_pixels(auto, source)
            with patch.object(manual, "_ask_bright_pixel_action", return_value=False) as manual_prompt:
                self.assertTrue(manual._load_image(pixels, str(source)))

        smooth.assert_not_called()
        auto_prompt.assert_called_once()
        manual_prompt.assert_called_once()
        auto_detection, auto_preview = auto_prompt.call_args.args
        manual_detection, manual_preview = manual_prompt.call_args.args
        self.assertGreaterEqual(auto_detection.count, 2)
        start = auto._crop_oct_layout[0]
        native_mask = auto_detection.mask.ravel()[start:start + words.size].reshape(words.shape)
        self.assertTrue(native_mask[20, 31])
        self.assertTrue(native_mask[40, 17])
        self.assertEqual(np.count_nonzero(native_mask), 2)
        self.assertEqual(auto_detection.threshold, manual_detection.threshold)
        np.testing.assert_array_equal(auto_detection.mask, manual_detection.mask)
        self.assertEqual(auto_prompt.call_args.kwargs, manual_prompt.call_args.kwargs)
        np.testing.assert_array_equal(auto_preview, manual_preview)
        for frame in (auto, manual):
            self.assertEqual(frame.raw_image.dtype, np.dtype("uint16"))
            np.testing.assert_array_equal(frame.raw_image, pixels)
            np.testing.assert_array_equal(
                frame.raw_image.ravel()[start:start + words.size].reshape(words.shape).astype(np.int16),
                signed,
            )
            self.assertFalse(frame._source_bright_pixels_smoothed)
            self.assertIn(f"kept {auto_detection.count}", frame.bright_pixel_status_var.get().lower())
        self.errors.assert_not_called()

    def test_short_scan_keeps_legacy_default_roi_as_an_explicit_preset(self):
        frame = self._frame()
        frame.raw_image = np.zeros((496, 8), dtype=np.uint16)
        frame._set_default_roi = Step1Frame._set_default_roi.__get__(frame, Step1Frame)
        selected = []
        frame._set_roi_and_entries = lambda *roi: selected.append(roi)

        frame._set_default_roi()

        self.errors.assert_not_called()
        self.assertEqual(selected[-1], (0, 495, 8, 1))

    def test_navigation_between_dimensions_does_not_reload_previous_source(self):
        first, _expected_first = self._native_source("first")
        second, words_second = self._native_source("second", width=5, height=4)
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(first)))

        with (
            patch(f"{STEP1}.detect_sdb_image", wraps=detect_sdb_image) as detect,
            patch(f"{STEP1}.read_sdb_view", wraps=read_sdb_view) as read_native,
            patch(f"{STEP1}.read_raw_oct") as read_raw,
        ):
            self.assertTrue(frame._open_raw(str(second)))

        self.errors.assert_not_called()
        detect.assert_called_once_with(str(second))
        read_native.assert_called_once_with(str(second), frame._sdb_image_info)
        read_raw.assert_not_called()
        self.assertEqual(frame.current_file, str(second))
        self.assertEqual(self._form_values(frame)[0], "5")
        expected_height = self._full_pixels(frame, second).shape[0]
        self.assertEqual(self._form_values(frame)[1], str(expected_height))
        np.testing.assert_array_equal(frame.raw_image, self._full_pixels(frame, second))
        self._assert_native_words_in_full_view(frame, words_second)
        self.assertIn("1 scan", frame.sdb_params_summary_var.get())

    def test_cancelling_multiple_scans_restores_the_open_image_and_skips_saved_crop(self):
        first, _words = self._native_source("first")
        multiple, _words = self._native_source("multiple", frames=2)
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(first)))
        previous_image = frame.image_canvas.get_image()
        previous_raw = frame.raw_image
        previous_roi = frame._source_roi
        previous_form = self._form_values(frame)
        frame.image_canvas.set_roi((1, 2, 3, 4))
        frame.image_canvas.set_zoom(2.0)
        frame.image_canvas.canvas.xview.return_value = (0.2, 0.6)
        frame.image_canvas.canvas.yview.return_value = (0.1, 0.5)
        saved = np.arange(12, dtype=np.int16).reshape(3, 4)
        write_analyze(self.folder / "light", np.stack([saved, saved]))

        with (
            patch(f"{STEP1}.messagebox.askyesno") as modal,
            patch.object(frame, "_load_saved_crop") as load_saved,
            patch(f"{STEP1}.read_sdb_view", wraps=read_sdb_view) as read_preview,
            patch(f"{STEP1}.read_raw_oct") as read_raw,
        ):
            self.assertFalse(frame._open_raw(str(multiple)))
            self.assertIsNotNone(frame._sdb_preview)
            self.assertTrue(frame._is_read_only_preview())
            frame.sdb_preview_prompt.place.assert_called_once()
            self.assertIsNot(frame.image_canvas.get_image(), previous_image)
            self.assertEqual(frame.current_file, str(first))
            self.assertFalse(frame.image_canvas.roi_enabled)
            self.assertFalse(frame._resolve_sdb_preview(False))

        modal.assert_not_called()
        load_saved.assert_not_called()
        read_preview.assert_called_once()
        read_raw.assert_not_called()
        frame.sdb_preview_prompt.place_forget.assert_called()
        self.assertIsNone(frame._sdb_preview)
        self.assertFalse(frame._is_read_only_preview())
        self.assertEqual(frame.current_file, str(first))
        self.assertIs(frame.raw_image, previous_raw)
        self.assertIs(frame.image_canvas.get_image(), previous_image)
        self.assertEqual(frame._source_roi, previous_roi)
        self.assertEqual(self._form_values(frame), previous_form)
        self.assertTrue(frame.image_canvas.roi_enabled)
        self.assertEqual(frame.image_canvas.get_roi(), (1, 2, 3, 4))
        self.assertEqual(frame.image_canvas.get_zoom(), 2.0)
        frame.image_canvas.canvas.xview_moveto.assert_called_with(0.2)
        frame.image_canvas.canvas.yview_moveto.assert_called_with(0.1)
        frame.image_canvas._render_visible_image.assert_called()

    def test_inline_prompt_warns_about_an_unsaved_crop_and_cancel_keeps_it(self):
        single, _words = self._native_source("single")
        multiple, _words = self._native_source("multiple", frames=2)
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(single)))
        crop = np.arange(12, dtype=np.int16).reshape(3, 4)
        frame.processed_image = crop
        frame.image_canvas.set_image(crop)
        frame.image_canvas.enable_roi(False)

        with patch(f"{STEP1}.messagebox.askyesno") as modal:
            self.assertFalse(frame._open_raw(str(multiple)))
            message = frame.sdb_preview_prompt_message.configure.call_args.kwargs["text"]
            self.assertIn("unsaved crop", message.casefold())
            self.assertFalse(frame._resolve_sdb_preview(False))
            modal.assert_not_called()

        self.assertEqual(frame.current_file, str(single))
        self.assertIs(frame.processed_image, crop)
        self.assertFalse(frame._processed_image_saved)
        self.assertIs(frame.image_canvas.get_image(), crop)
        self.assertFalse(frame.image_canvas.roi_enabled)

    def test_multiple_scans_preview_preserves_raw_layout_with_ordered_oct_scans(self):
        multiple = self.folder / "multiple.sdb"
        words = np.arange(12, dtype=np.uint16).reshape(2, 6)
        infrared = np.arange(24, dtype=np.uint8).reshape(4, 6)
        chunks = [
            oct_chunk(6, 2, words + 3000, ids=(1, 2, 4), slice_id=0),
            oct_chunk(6, 2, words + 2000, slice_id=7),
            ir_chunk(6, 4, infrared, slice_id=0),
            {"kind": 0x40002710, "ind": 0, "payload": b"strip data"},
            oct_chunk(6, 2, words + 1000, slice_id=1),
        ]
        trailer = b"\xaa\x55" * 3
        original = build_cmdb(chunks) + trailer
        multiple.write_bytes(original)
        single, single_words = self._native_source("single")
        frame = self._frame(height=1200, offset=2)
        frame.read_only_warning = Mock()
        directory_end = 140 + 44 * len(chunks)
        boundaries = list(accumulate(
            (60 + len(chunk["payload"]) for chunk in chunks), initial=directory_end,
        ))
        third_scan, second_scan, localizer, strip, first_scan = (
            original[start:end] for start, end in zip(boundaries, boundaries[1:])
        )
        # The localizer starts after its 80-byte chunk/image header. Four
        # padding bytes put that payload at the start of a 12-byte row.
        raw_prefix = original[:directory_end] + bytes(4) + localizer + strip + trailer
        # At six words per row, each 104-byte OCT chunk needs four bytes
        # before the next chunk to keep the same starting column.
        raw_preview = raw_prefix + bytes(4).join((first_scan, second_scan, third_scan))
        displayed = raw_preview + bytes(-len(raw_preview) % 12)
        preview_pixels = np.frombuffer(displayed, dtype="<u2").reshape(-1, 6)

        with (
            patch(f"{STEP1}.messagebox.askyesno") as modal,
            patch.object(frame, "_offer_bright_pixel_removal") as bright_pixels,
            patch.object(frame, "_set_sdb_parameters_enabled") as import_controls,
        ):
            self.assertFalse(frame._open_raw(str(multiple)))
            frame.sdb_preview_prompt.place.assert_called_once()
            self.assertIsNotNone(frame._sdb_preview)
            self.assertTrue(frame._is_read_only_preview())
            self.assertFalse(frame.image_canvas.roi_enabled)
            self.assertEqual(frame.image_canvas.get_image().dtype, np.uint16)
            np.testing.assert_array_equal(frame.image_canvas.get_image(), preview_pixels)
            self.assertFalse(frame._crop_and_scale())
            self.assertTrue(frame._resolve_sdb_preview(True))

            modal.assert_not_called()
            self.warnings.assert_not_called()
            frame.sdb_preview_prompt.place_forget.assert_called()
            bright_pixels.assert_not_called()
            import_controls.assert_called_with(False)
            self.assertIsNone(frame._sdb_preview)
            self.assertTrue(frame._is_read_only_preview())
            self.assertEqual(frame.current_file, str(multiple))
            warning_widget = frame.read_only_warning
            warning_widget.place.assert_called_once()
            warning = warning_widget.configure.call_args.kwargs["text"].casefold()
            self.assertRegex(warning, r"read[ -]only")
            self.assertRegex(warning, r"(?:multiple|\b3\b).*(?:scan|retin)")
            np.testing.assert_array_equal(frame.image_canvas.get_image(), preview_pixels)
            self.assertFalse(frame.image_canvas.roi_enabled)
            self.assertIsNone(frame._source_roi)

            frame.view_mode_var.set("target")
            self.assertFalse(frame._on_view_mode_changed())
            with patch(f"{STEP1}.read_raw_oct") as read_raw:
                self.assertFalse(frame._apply_import_params())
                read_raw.assert_not_called()
            np.testing.assert_array_equal(frame.image_canvas.get_image(), preview_pixels)

            with patch(f"{STEP1}.write_analyze") as write:
                self.assertFalse(frame._crop_and_scale())
                frame.processed_image = np.zeros((3, 4), dtype=np.int16)
                self.assertFalse(frame._save_processed_image())
                write.assert_not_called()
            frame.processed_image = None

        warning_widget.place_forget.reset_mock()
        self.assertTrue(frame._open_raw(str(single)))
        self.assertFalse(frame._is_read_only_preview())
        warning_widget.place_forget.assert_called()
        self.assertTrue(frame.image_canvas.roi_enabled)
        self._assert_native_words_in_full_view(frame, single_words)

    def test_continue_shows_all_scans_and_only_crops_the_selected_scan(self):
        first = np.full((5, 10), 1111, dtype=np.uint16)
        second = np.arange(48, dtype=np.uint16).reshape(6, 8) + 3000
        path = self.folder / "two-scans.sdb"
        path.write_bytes(build_cmdb([
            ir_chunk(8, 4), oct_chunk(10, 5, first, slice_id=0), oct_chunk(8, 6, second, slice_id=1),
        ]))
        original_bytes = path.read_bytes()
        saved = np.full((2, 6, 8), 555, dtype=np.int16)
        write_analyze(self.folder / "light", saved)
        frame = self._frame()
        directory = str(self.folder)
        frame._sdb_directory_files[directory] = [str(path)]
        frame._saved_output_directories.add(frame._path_key(directory))
        frame._on_batch_segment_folders = Mock()

        self.assertFalse(frame._open_raw(str(path)))
        overview = frame.image_canvas.get_image().copy()
        warning = frame.sdb_preview_prompt_message.configure.call_args.kwargs["text"]
        self.assertIn("This SDB contains 2 OCT scans", warning)
        self.assertIsNone(frame._accepted_sdb_scan(str(path)))
        frame.sdb_preview_continue_btn.pack.assert_called_once()
        frame.sdb_preview_scan_picker.configure.assert_called_with(values=["1", "2"])
        frame.sdb_preview_scan_var.set("2")
        self.assertTrue(frame._continue_sdb_preview())

        self.assertEqual(frame._accepted_sdb_scan(str(path)), 1)
        self.assertFalse(frame._is_read_only_preview())
        self.assertTrue(frame.image_canvas.roi_enabled)
        self._assert_native_words_in_full_view(frame, second)
        np.testing.assert_array_equal(frame.image_canvas.get_image(), overview)
        self.assertEqual(np.count_nonzero(np.all(frame.raw_image == 1111, axis=1)), 5)
        first_layout, second_layout = frame._sdb_crop_selection.layouts
        first_row = first_layout[0] // overview.shape[1]
        self.assertTrue(frame._on_sdb_roi_start(1, first_row + 1))
        self.assertEqual(frame._accepted_sdb_scan(str(path)), 0)
        self._assert_native_words_in_full_view(frame, first)

        frame.sdb_crop_picker = Mock()
        frame.sdb_crop_picker.cget.return_value = ["Scan 1", "Scan 2"]
        frame.image_canvas.fit_image_region = Mock()
        frame._on_sdb_crop_scan_selected("Scan 2")
        self.assertEqual(frame._accepted_sdb_scan(str(path)), 1)
        frame.image_canvas.fit_image_region.assert_called_once_with(frame._sdb_scan_rectangle(second_layout))
        np.testing.assert_array_equal(frame.image_canvas.get_image(), overview)
        self.assertFalse(frame._all_sdb_images_saved())
        np.testing.assert_array_equal(read_analyze(self.folder / "light"), saved)
        start, width, height = frame._crop_oct_layout
        frame._source_roi = (0, 0, frame.raw_image.shape[1], frame.raw_image.shape[0])
        self.assertFalse(frame._crop_and_scale())
        self.warnings.assert_called_once_with(
            "Crop outside selected scan", "Place the crop box within the selected OCT scan.",
        )
        self.assertEqual(frame._clamp_source_roi(*frame._source_roi), (0, start // 10, width, height))
        frame._source_roi = (0, start // 10, width, height)
        self.assertTrue(frame._crop_and_scale())
        np.testing.assert_array_equal(read_analyze(self.folder / "light")[0], np.repeat(second, 3, axis=1))
        self.assertTrue(frame._all_sdb_images_saved())
        frame._send_cropped_folders_to_step2()
        frame._on_batch_segment_folders.assert_called_once_with([directory])
        self.assertEqual(path.read_bytes(), original_bytes)
        self.assertTrue(frame._reset())
        np.testing.assert_array_equal(frame.image_canvas.get_image(), overview)
        self.assertEqual(frame._source_roi_bounds(), (0, start // 10, width, start // 10 + height))

    def test_continue_rechecks_horizontal_shift_in_the_chosen_scan(self):
        _source, shifted = self._positioned_retina("right")
        height, width = shifted.shape
        flat = np.full_like(shifted, 2000)
        path = self.folder / "two-scans.sdb"
        path.write_bytes(build_cmdb([
            oct_chunk(width, height, flat, slice_id=0), oct_chunk(width, height, shifted, slice_id=1),
        ]))
        frame = self._frame()
        self.assertFalse(frame._open_raw(str(path)))
        self.assertIs(frame._rejected_sdbs[frame._path_key(path)], _SdbProblem.MULTIPLE_SHIFTED)
        warning = frame.sdb_preview_prompt_message.configure.call_args.kwargs["text"]
        self.assertIn("This SDB contains 2 OCT scans", warning)
        self.assertIn("In scan 2, the OCT pixels are shifted to the right", warning)
        frame.sdb_preview_scan_var.set("2")

        self.assertFalse(frame._continue_sdb_preview())

        self.assertIsNone(frame._accepted_sdb_scan(str(path)))
        self.assertFalse(frame.image_canvas.roi_enabled)
        self.assertFalse(frame._crop_and_scale())
        self.assertFalse((self.folder / "light.img").exists())
        message = frame.sdb_preview_prompt_message.configure.call_args.kwargs["text"]
        self.assertIn("This SDB contains 2 OCT scans", message)
        self.assertIn("In scan 2, the OCT pixels are shifted to the right", message)
        frame.sdb_preview_scan_var.set("1")
        self.assertTrue(frame._continue_sdb_preview())
        self._assert_native_words_in_full_view(frame, flat)
        shifted_layout = frame._sdb_crop_selection.layouts[1]
        shifted_top = shifted_layout[0] // frame.raw_image.shape[1]
        frame.sdb_crop_picker_notice = Mock()
        self.assertFalse(frame._on_sdb_roi_start(1, shifted_top + 1))
        self.assertEqual(frame._accepted_sdb_scan(str(path)), 0)
        frame.sdb_crop_picker_notice.configure.assert_called_once_with(
            text="Scan 2 is shifted and can only be viewed.",
        )

    def test_multiscan_with_every_scan_shifted_only_offers_read_only(self):
        _source, shifted = self._positioned_retina("right")
        height, width = shifted.shape
        path = self.folder / "both-shifted.sdb"
        path.write_bytes(build_cmdb([
            oct_chunk(width, height, shifted, slice_id=0), oct_chunk(width, height, shifted, slice_id=1),
        ]))
        frame = self._frame()
        frame.read_only_warning = Mock()
        self.assertFalse(frame._open_raw(str(path)))
        frame.sdb_preview_continue_btn.pack.assert_not_called()
        message = frame.sdb_preview_prompt_message.configure.call_args.kwargs["text"]
        self.assertIn("horizontal shift was detected in 2 of those scans", message)
        self.assertTrue(frame._resolve_sdb_preview(True))
        banner = frame.read_only_warning.configure.call_args.kwargs["text"]
        self.assertIn("2 OCT scans · Horizontal shift detected", banner)

    def test_intact_vertical_positions_and_centered_padding_stay_editable(self):
        for direction in ("top", "bottom", "center"):
            with self.subTest(direction=direction):
                source, words = self._positioned_retina(direction)
                frame = self._frame()

                self.assertTrue(frame._open_raw(str(source)))

                self.errors.assert_not_called()
                self.assertFalse(frame._is_read_only_preview())
                self.assertTrue(frame.image_canvas.roi_enabled)
                frame.sdb_preview_prompt.place.assert_not_called()
                self._assert_native_words_in_full_view(frame, words)

    def test_read_only_file_is_skipped_and_does_not_block_step2(self):
        problem, _words = self._positioned_retina("right")
        good_dir = self.folder / "good"
        good_dir.mkdir()
        good, _words = self._legacy_source()
        good = good.rename(good_dir / good.name)
        saved = np.ones((2, 3, 4), dtype=np.int16)
        write_analyze(self.folder / "light", saved)
        write_analyze(good_dir / "light", saved)
        frame = self._frame()
        frame._sdb_directory_files = {str(self.folder): [str(problem)], str(good_dir): [str(good)]}
        frame._saved_output_directories.update(frame._path_key(d) for d in frame._sdb_directory_files)
        frame._on_batch_segment_folders = Mock()
        self.assertFalse(frame._open_raw(str(problem)))
        self.assertTrue(frame._resolve_sdb_preview(True))

        self.assertEqual(frame._sdb_queue_progress(), (1, 1))
        self.assertTrue(frame._all_sdb_images_saved())
        frame._send_cropped_folders_to_step2()
        frame._on_batch_segment_folders.assert_called_once_with([str(good_dir)])
        np.testing.assert_array_equal(read_analyze(self.folder / "light"), saved)

    def test_mixed_folder_needs_a_crop_from_the_retained_file_before_handoff(self):
        good, _words = self._native_source("good")
        bad = self.folder / "damaged.sdb"
        bad.write_bytes(b"CMDb")
        write_analyze(self.folder / "light", np.zeros((2, 3, 4), dtype=np.int16))
        directory = str(self.folder)
        frame = self._frame()
        frame._sdb_directory_files[directory] = [str(bad), str(good)]
        frame._saved_output_directories.add(frame._path_key(directory))
        frame._on_batch_segment_folders = Mock()
        self.assertFalse(frame._open_raw(str(bad)))
        self.assertIn(frame._path_key(bad), frame._rejected_sdbs)

        self.assertEqual(frame._sdb_queue_progress(), (0, 1))
        frame._send_cropped_folders_to_step2()
        frame._on_batch_segment_folders.assert_not_called()
        self.assertTrue(frame._open_raw(str(good)))
        self.assertIsNotNone(frame.raw_image)
        self.assertTrue(frame._crop_and_scale())
        frame._send_cropped_folders_to_step2()
        frame._on_batch_segment_folders.assert_called_once_with([directory])

    def test_handoff_preserves_both_healthy_crops_from_one_folder_with_a_skipped_file(self):
        first, _words = self._native_source("first", words=np.full((6, 8), 1100, dtype=np.uint16))
        second, _words = self._native_source("second", words=np.full((6, 8), 2200, dtype=np.uint16))
        bad = self.folder / "broken.sdb"
        bad.write_bytes(b"CMDb")
        directory = str(self.folder)
        frame = self._frame()
        frame._sdb_directory_files[directory] = [str(bad), str(first), str(second)]
        frame._on_batch_segment_folders = Mock()
        for source in (first, second):
            self.assertTrue(frame._open_raw(str(source)))
            start, width, height = frame._crop_oct_layout
            frame._source_roi = (0, start // width, width, height)
            self.assertTrue(frame._crop_and_scale())

        self.assertFalse(frame._open_raw(str(bad)))
        self.assertEqual(frame._sdb_queue_progress(), (2, 2))
        self.assertTrue(frame._all_sdb_images_saved())
        frame._send_cropped_folders_to_step2()

        frame._on_batch_segment_folders.assert_called_once()
        folders, = frame._on_batch_segment_folders.call_args.args
        self.assertEqual(len(set(folders)), 2)
        crops = [read_analyze(Path(folder) / "light")[0] for folder in folders]
        crops.sort(key=lambda crop: int(crop[0, 0]))
        for crop, value in zip(crops, (1100, 2200)):
            np.testing.assert_array_equal(crop, np.full((6, 24), value, dtype=np.int16))
        marked = Path(folders[0]) / "Light_MARKED.img"
        marked.write_bytes(b"existing segmentation")
        frame._send_cropped_folders_to_step2()
        self.assertEqual(frame._on_batch_segment_folders.call_count, 2)
        self.assertEqual(frame._on_batch_segment_folders.call_args.args, (folders,))
        self.assertEqual(marked.read_bytes(), b"existing segmentation")

    def test_native_edge_marker_does_not_make_intact_scan_read_only(self):
        source, words = self._wrap_retina(0)
        frame = self._frame()

        self.assertTrue(frame._open_raw(str(source)))

        self.assertFalse(frame._is_read_only_preview())
        frame.sdb_preview_prompt.place.assert_not_called()
        self._assert_native_words_in_full_view(frame, words)

    def test_lateral_padding_and_payload_wrap_open_only_as_read_only(self):
        left, _words = self._positioned_retina("left")
        right, _words = self._positioned_retina("right")
        wrapped_left, _words = self._wrap_retina(-61)
        wrapped_right, _words = self._wrap_retina(61)
        saved = np.arange(12, dtype=np.int16).reshape(3, 4)
        write_analyze(self.folder / "light", np.stack([saved, saved]))

        cases = ((left, "left"), (right, "right"), (wrapped_left, "left"), (wrapped_right, "right"))
        for source, direction in cases:
            with self.subTest(source=source.name):
                frame = self._frame()
                frame.read_only_warning = Mock()
                frame._on_batch_segment_folders = Mock()
                expected = read_sdb_view(source, detect_sdb_image(source)).pixels
                with (
                    patch(f"{STEP1}.messagebox.askyesno") as modal,
                    patch.object(frame, "_load_saved_crop") as load_saved,
                    patch(f"{STEP1}.write_analyze") as write,
                ):
                    self.assertFalse(frame._open_raw(str(source)))
                    self.assertIsNotNone(frame._sdb_preview)
                    frame.sdb_preview_prompt.place.assert_called_once()
                    title = frame.sdb_preview_prompt_title.configure.call_args.kwargs["text"]
                    self.assertIn("horizontal", title.casefold())
                    message = frame.sdb_preview_prompt_message.configure.call_args.kwargs["text"]
                    self.assertIn(f"shifted to the {direction}", message)
                    frame.sdb_preview_continue_btn.pack.assert_not_called()
                    self.assertFalse(frame._continue_sdb_preview())
                    np.testing.assert_array_equal(frame.image_canvas.get_image(), expected)
                    self.assertTrue(frame._resolve_sdb_preview(True))
                    np.testing.assert_array_equal(frame.image_canvas.get_image(), expected)
                    self.assertTrue(frame._is_read_only_preview())
                    self.assertFalse(frame.image_canvas.roi_enabled)
                    self.assertFalse(frame._crop_and_scale())
                    self.assertFalse(frame._save_processed_image())
                    frame._send_cropped_folders_to_step2()
                    frame._on_batch_segment_folders.assert_not_called()
                    self.warnings.assert_not_called()
                    modal.assert_not_called()
                    load_saved.assert_not_called()
                    write.assert_not_called()

                warning = frame.read_only_warning.configure.call_args.kwargs["text"].casefold()
                self.assertRegex(warning, r"read[ -]only")
                self.assertIn(f"shifted to the {direction}", warning)

    def test_cancelling_lateral_shift_preview_restores_editable_vertical_scan(self):
        low, _words = self._positioned_retina("bottom")
        wrapped, _words = self._wrap_retina(61)
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(low)))
        previous_image = frame.image_canvas.get_image()
        previous_roi = frame._source_roi

        self.assertFalse(frame._open_raw(str(wrapped)))
        self.assertFalse(frame.image_canvas.roi_enabled)
        self.assertFalse(frame._resolve_sdb_preview(False))

        self.assertEqual(frame.current_file, str(low))
        self.assertIs(frame.image_canvas.get_image(), previous_image)
        self.assertEqual(frame._source_roi, previous_roi)
        self.assertTrue(frame.image_canvas.roi_enabled)

    def test_flat_native_frame_still_allows_manual_crop(self):
        words = np.zeros((496, 320), dtype=np.uint16)
        source, _words = self._native_source("uncertain", width=320, height=496, words=words)
        frame = self._frame()

        self.assertTrue(frame._open_raw(str(source)))

        self.assertFalse(frame._is_read_only_preview())
        self.assertTrue(frame.image_canvas.roi_enabled)
        frame.sdb_preview_prompt.place.assert_not_called()

    def test_intact_off_center_native_retina_can_reopen_its_saved_crop(self):
        source, _words = self._positioned_retina("bottom")
        frame = self._frame()
        saved = np.arange(12, dtype=np.int16).reshape(3, 4)
        write_analyze(self.folder / "light", np.stack([saved, saved]))

        self.assertTrue(frame._open_raw(str(source)))

        self.assertTrue(frame._processed_image_saved)
        np.testing.assert_array_equal(frame.image_canvas.get_image(), saved)
        self.assertFalse(frame._is_read_only_preview())
        frame.sdb_preview_prompt.place.assert_not_called()

    def test_undo_prompts_if_the_saved_crop_source_has_been_replaced_with_a_shifted_scan(self):
        source, _words = self._wrap_retina(0)
        replacement, _words = self._wrap_retina(61)
        saved = np.arange(12, dtype=np.int16).reshape(3, 4)
        write_analyze(self.folder / "light", np.stack([saved, saved]))
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        source.write_bytes(replacement.read_bytes())

        self.assertFalse(frame._reset())

        self.assertIsNotNone(frame._sdb_preview)
        frame.sdb_preview_prompt.place.assert_called_once()
        self.assertTrue((self.folder / "light.hdr").exists())
        self.assertTrue((self.folder / "light.img").exists())
        self.assertFalse(frame._resolve_sdb_preview(False))
        np.testing.assert_array_equal(frame.image_canvas.get_image(), saved)

    def test_existing_saved_output_cannot_send_an_unopened_rejected_file_to_step2(self):
        multiple, _words = self._native_source("multiple", frames=2)
        padded, _words = self._positioned_retina("right")
        wrapped, _words = self._wrap_retina(61)
        saved = np.arange(12, dtype=np.int16).reshape(3, 4)
        write_analyze(self.folder / "light", np.stack([saved, saved]))
        directory = str(self.folder)
        for source in (multiple, padded, wrapped):
            with self.subTest(source=source.name):
                frame = self._frame()
                frame._sdb_directory_files[directory] = [str(source)]
                frame._saved_output_directories.add(frame._path_key(directory))
                frame._on_batch_segment_folders = Mock()
                self.warnings.reset_mock()

                frame._send_cropped_folders_to_step2()

                frame._on_batch_segment_folders.assert_not_called()
                self.warnings.assert_called_once()
                frame.sdb_preview_prompt.place.assert_not_called()
                self.assertIn(frame._path_key(source), frame._rejected_sdbs)
                self.assertEqual(frame._sdb_queue_progress(), (0, 0))

    def test_native_to_legacy_navigation_uses_configured_raw_defaults(self):
        native, _expected_native = self._native_source()
        legacy = self.folder / "legacy.sdb"
        expected = np.arange(48, dtype=np.uint16).reshape(6, 8)
        legacy.write_bytes(expected.astype("<u2").tobytes())
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(native)))
        self.assertGreater(frame.raw_import_params["height"], 6)

        self.assertTrue(frame._open_raw(str(legacy)))

        self.errors.assert_not_called()
        self.assertIsNone(frame._sdb_image_info)
        self.assertEqual(self._form_values(frame), ("8", "6", "0", True))
        np.testing.assert_array_equal(frame.raw_image, expected)
        self.assertNotIn("Auto-detected", frame.sdb_params_summary_var.get())

    def test_cancelled_native_open_preserves_previous_parameters_and_image(self):
        first, _expected_first = self._native_source("first")
        second, _expected_second = self._native_source("second", width=5, height=4)
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(first)))
        previous = (
            frame.raw_image, frame._source_raw_image, frame._working_source_raw_image,
            frame._sdb_image_info, frame.image_canvas.image,
        )
        previous_params = dict(frame.raw_import_params)
        previous_form = self._form_values(frame)
        previous_summary = frame.sdb_params_summary_var.get()
        previous_roi = frame._source_roi
        previous_layout = frame._crop_oct_layout
        previous_contours = frame._crop_contours

        with patch.object(frame, "_offer_bright_pixel_removal", return_value=None):
            self.assertFalse(frame._open_raw(str(second)))

        self.errors.assert_not_called()
        actual = (
            frame.raw_image, frame._source_raw_image, frame._working_source_raw_image,
            frame._sdb_image_info, frame.image_canvas.image,
        )
        for before, after in zip(previous, actual):
            self.assertIs(before, after)
        self.assertEqual(frame.current_file, str(first))
        self.assertEqual(frame.raw_import_params, previous_params)
        self.assertEqual(self._form_values(frame), previous_form)
        self.assertEqual(frame.sdb_params_summary_var.get(), previous_summary)
        self.assertEqual(frame._source_roi, previous_roi)
        self.assertEqual(frame._crop_oct_layout, previous_layout)
        self.assertIs(frame._crop_contours, previous_contours)

    def test_legacy_width_controls_crop_and_pad_without_rereading(self):
        source, _words = self._legacy_source()
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        expected = self._full_pixels(frame, source)
        with patch(f"{STEP1}.read_raw_oct") as raw, patch(f"{STEP1}.detect_sdb_image") as detect:
            frame.width_var.set("4")
            np.testing.assert_array_equal(frame.raw_image, expected[:, 2:6])
            self.assertIsNone(frame._crop_oct_layout)
            frame.width_var.set("12")
            np.testing.assert_array_equal(frame.raw_image, np.pad(expected, ((0, 0), (2, 2))))
            frame.width_var.set("8")
            np.testing.assert_array_equal(frame.raw_image, expected)
            self.assertIsNone(frame._crop_oct_layout)

        self.errors.assert_not_called()
        raw.assert_not_called()
        detect.assert_not_called()
        np.testing.assert_array_equal(frame._source_raw_image, expected)

    def test_legacy_height_offset_and_endian_edits_preserve_manual_pixel_reading(self):
        source, words = self._legacy_source()
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        original = self._full_pixels(frame, source)

        with patch(f"{STEP1}.detect_sdb_image", wraps=detect_sdb_image) as detect, patch(
            f"{STEP1}.read_raw_oct", wraps=read_raw_oct
        ) as raw:
            frame.height_var.set("4")
            np.testing.assert_array_equal(frame.raw_image, original[:4])
            frame.offset_var.set("16")
            np.testing.assert_array_equal(frame.raw_image, words[1:5])
            self.assertIsNone(frame._crop_oct_layout)
            frame.endian_var.set(False)
            self.assertEqual(frame.raw_image.shape, (4, 8))
            self.assertEqual(frame.raw_image.dtype, np.dtype("uint16"))
            np.testing.assert_array_equal(frame.raw_image, words[1:5].byteswap())

        self.errors.assert_not_called()
        detect.assert_not_called()
        self.assertEqual(raw.call_count, 3)
        self.assertIsNone(frame._sdb_image_info)

    def test_legacy_height_reload_after_width_preview_matches_manual_reshape(self):
        source, _words = self._legacy_source()
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        offset = frame.raw_import_params["offset"]
        expected = self._full_pixels(frame, source)
        frame.width_var.set("4")
        np.testing.assert_array_equal(frame.raw_image, expected[:, 2:6])

        frame.height_var.set("4")

        manual = read_raw_oct(source, width=4, height=4, offset=offset)
        np.testing.assert_array_equal(frame.raw_image, manual)
        np.testing.assert_array_equal(frame._source_raw_image, manual)
        self.assertEqual(frame.raw_import_params["width"], 4)
        self.assertEqual(frame.raw_import_params["height"], 4)
        self.assertEqual(frame.raw_image.dtype, np.dtype("uint16"))
        self.errors.assert_not_called()

    def test_cancelled_legacy_parameter_reload_restores_controls_and_source_geometry(self):
        source, _words = self._legacy_source()
        for name in ("height", "offset", "endian"):
            with self.subTest(parameter=name):
                frame = self._frame()
                self.assertTrue(frame._open_raw(str(source)))
                if name == "offset":
                    frame.height_var.set("4")
                previous_image = frame.raw_image
                previous_source = frame._source_raw_image
                previous_working = frame._working_source_raw_image
                previous_params = dict(frame.raw_import_params)
                expected = self._full_pixels(frame, source)
                previous_form = self._form_values(frame)
                previous_summary = frame.sdb_params_summary_var.get()
                previous_layout = frame._crop_oct_layout
                previous_contours = frame._crop_contours
                original_apply = frame._apply_import_params
                outcomes = []

                def record_reload(*args, **kwargs):
                    result = original_apply(*args, **kwargs)
                    outcomes.append(result)
                    return result

                with patch.object(frame, "_offer_bright_pixel_removal", return_value=None), patch.object(
                    frame, "_apply_import_params", side_effect=record_reload
                ):
                    if name == "height":
                        frame.height_var.set("4")
                    elif name == "offset":
                        frame.offset_var.set("16")
                    else:
                        frame.endian_var.set(False)

                self.assertEqual(outcomes, [False], "Restoring the controls must suppress their traces.")
                self.assertEqual(self._form_values(frame), previous_form)
                self.assertEqual(frame.raw_import_params, previous_params)
                self.assertEqual(frame.sdb_params_summary_var.get(), previous_summary)
                self.assertIs(frame.raw_image, previous_image)
                self.assertIs(frame._source_raw_image, previous_source)
                self.assertIs(frame._working_source_raw_image, previous_working)
                self.assertIsNone(frame._sdb_image_info)
                self.assertEqual(frame._crop_oct_layout, previous_layout)
                self.assertIs(frame._crop_contours, previous_contours)
                self.assertFalse(frame._setting_detected_import_params)
                frame.width_var.set("4")
                height = previous_params["height"]
                np.testing.assert_array_equal(frame.raw_image, expected[:height, 2:6])
                self.assertEqual(frame.raw_import_params["height"], height)
                self.assertEqual(frame.raw_import_params["offset"], previous_params["offset"])
                self.assertTrue(frame.raw_import_params["little_endian"])
        self.errors.assert_not_called()

    def test_native_raw_controls_cannot_change_the_aligned_view(self):
        source, words = self._native_source()
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        initial_form = self._form_values(frame)
        initial_params = dict(frame.raw_import_params)
        initial_image = frame.raw_image
        initial_layout = frame._crop_oct_layout

        with (
            patch(f"{STEP1}.read_raw_oct") as read_raw,
            patch(f"{STEP1}.read_sdb_view") as read_native,
        ):
            for variable, value in (
                (frame.width_var, "4"), (frame.height_var, "4"),
                (frame.offset_var, "12"), (frame.endian_var, False),
            ):
                variable.set(value)
                self.assertEqual(self._form_values(frame), initial_form)
            read_raw.assert_not_called()
            read_native.assert_not_called()

        self.errors.assert_not_called()
        self.assertIs(frame.raw_image, initial_image)
        self.assertEqual(frame.raw_import_params, initial_params)
        self.assertEqual(frame._crop_oct_layout, initial_layout)
        self._assert_native_words_in_full_view(frame, words)

    def test_reset_defaults_keeps_native_view_and_detected_width(self):
        source, words = self._native_source()
        frame = self._frame(width=768, height=1200, offset=1050)
        self.assertTrue(frame._open_raw(str(source)))
        previous_params = dict(frame.raw_import_params)
        expected = frame.raw_image

        self.assertTrue(frame._set_default_import_params())

        self.errors.assert_not_called()
        self.assertEqual(self._form_values(frame), ("8", str(expected.shape[0]), "0", True))
        self.assertEqual(frame.raw_import_params, previous_params)
        self.assertIs(frame.raw_image, expected)
        self._assert_native_words_in_full_view(frame, words)

    def test_cancelled_legacy_reset_retains_manual_controls_and_accepted_source(self):
        source, _words = self._legacy_source()
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        frame.height_var.set("4")
        frame.offset_var.set("16")
        expected = self._full_pixels(frame, source)
        frame.width_var.set("4")
        previous_image = frame.raw_image
        previous_source = frame._source_raw_image
        previous_working = frame._working_source_raw_image
        previous_params = dict(frame.raw_import_params)
        previous_form = self._form_values(frame)
        previous_summary = frame.sdb_params_summary_var.get()

        with patch.object(frame, "_offer_bright_pixel_removal", return_value=None):
            self.assertFalse(frame._set_default_import_params())

        self.errors.assert_not_called()
        self.assertEqual(self._form_values(frame), previous_form)
        self.assertEqual(frame.raw_import_params, previous_params)
        self.assertEqual(frame.sdb_params_summary_var.get(), previous_summary)
        self.assertIs(frame.raw_image, previous_image)
        self.assertIs(frame._source_raw_image, previous_source)
        self.assertIs(frame._working_source_raw_image, previous_working)
        frame.width_var.set("8")
        np.testing.assert_array_equal(frame.raw_image, expected)

    def test_malformed_recognized_container_does_not_fall_back_to_raw_guesses(self):
        source, _expected = self._native_source()
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        broken = self.folder / "broken.sdb"
        broken.write_bytes(b"CMDb" + b"\0" * 32)
        previous_image = frame.raw_image
        previous_form = self._form_values(frame)

        with patch(f"{STEP1}.read_raw_oct") as raw:
            self.assertFalse(frame._open_raw(str(broken)))

        self.errors.assert_called_once()
        raw.assert_not_called()
        self.assertIs(frame.raw_image, previous_image)
        self.assertEqual(frame.current_file, str(source))
        self.assertEqual(self._form_values(frame), previous_form)

    def test_companion_disagreement_is_visible_without_patient_text(self):
        source, words = self._native_source(edb="mismatch")
        frame = self._frame()

        self.assertTrue(frame._open_raw(str(source)))

        self.errors.assert_not_called()
        np.testing.assert_array_equal(frame.raw_image, self._full_pixels(frame, source))
        self._assert_native_words_in_full_view(frame, words)
        summary = frame.sdb_params_summary_var.get()
        self.assertIn("8 × 6", summary)
        self.assertIn("EDB mismatch", summary)
        self.assertNotIn("confirmed", summary)
        self.assertNotIn("private fixture patient", summary)

    def test_saved_crop_preview_is_preserved_then_undo_detects_original_before_deletion(self):
        source, words = self._native_source()
        saved = np.full((3, 7), 11135, dtype=np.int16)
        write_analyze(self.folder / "light", np.stack([saved, saved]))
        old_image_bytes = (self.folder / "light.img").read_bytes()
        frame = self._frame()

        with (
            patch(f"{STEP1}.detect_sdb_image", wraps=detect_sdb_image) as detect,
            patch(f"{STEP1}.read_sdb_view", wraps=read_sdb_view) as read_native,
            patch(f"{STEP1}.read_raw_oct", wraps=read_raw_oct) as read_raw,
        ):
            self.assertTrue(frame._open_raw(str(source)))
            detect.assert_called_once_with(str(source))
            read_native.assert_not_called()
            read_raw.assert_not_called()

        np.testing.assert_array_equal(frame.processed_image, saved)
        self.assertIsNone(frame.raw_image)
        self.assertIsNone(frame._sdb_image_info)
        self.assertFalse(frame.image_canvas.roi_enabled)
        self.assertIn("Saved crop", frame.sdb_params_summary_var.get())
        self.assertEqual((self.folder / "light.img").read_bytes(), old_image_bytes)
        np.testing.assert_array_equal(read_analyze(self.folder / "light")[0], saved)

        original_remove = os.remove
        read_before_delete = []

        def remove_after_detection(path):
            read_before_delete.append(detect.called and read_native.called)
            original_remove(path)

        with patch(f"{STEP1}.detect_sdb_image", wraps=detect_sdb_image) as detect, patch(
            f"{STEP1}.read_sdb_view", wraps=read_sdb_view
        ) as read_native, patch(f"{STEP1}.os.remove", side_effect=remove_after_detection):
            self.assertTrue(frame._reset())

        self.errors.assert_not_called()
        self.assertEqual(read_before_delete, [True, True])
        self.assertFalse((self.folder / "light.img").exists())
        self.assertFalse((self.folder / "light.hdr").exists())
        np.testing.assert_array_equal(frame.raw_image, self._full_pixels(frame, source))
        self._assert_native_words_in_full_view(frame, words)
        self.assertTrue(frame.image_canvas.roi_enabled)
        self.assertIsNone(frame.processed_image)
        self.assertIn("Auto-detected OCT: 8 × 6", frame.sdb_params_summary_var.get())

    def test_undo_cancellation_preserves_saved_crop_and_parameters(self):
        source, _expected = self._native_source()
        saved = np.full((3, 7), 11135, dtype=np.int16)
        write_analyze(self.folder / "light", np.stack([saved, saved]))
        old_image_bytes = (self.folder / "light.img").read_bytes()
        old_header_bytes = (self.folder / "light.hdr").read_bytes()
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        previous_form = self._form_values(frame)
        previous_summary = frame.sdb_params_summary_var.get()
        previous_image = frame.processed_image

        with patch.object(frame, "_offer_bright_pixel_removal", return_value=None), patch(
            f"{STEP1}.os.remove"
        ) as remove:
            self.assertFalse(frame._reset())

        self.errors.assert_not_called()
        remove.assert_not_called()
        self.assertIs(frame.processed_image, previous_image)
        self.assertIsNone(frame.raw_image)
        self.assertIsNone(frame._sdb_image_info)
        self.assertEqual(self._form_values(frame), previous_form)
        self.assertEqual(frame.sdb_params_summary_var.get(), previous_summary)
        self.assertEqual((self.folder / "light.img").read_bytes(), old_image_bytes)
        self.assertEqual((self.folder / "light.hdr").read_bytes(), old_header_bytes)

    def test_undo_saved_legacy_file_after_native_uses_legacy_defaults(self):
        native, _expected_native = self._native_source()
        legacy_folder = self.folder / "legacy"
        legacy_folder.mkdir()
        legacy = legacy_folder / "legacy.sdb"
        expected = np.arange(48, dtype=np.uint16).reshape(6, 8)
        legacy.write_bytes(expected.astype("<u2").tobytes())
        saved = np.full((3, 7), 11135, dtype=np.int16)
        write_analyze(legacy_folder / "light", np.stack([saved, saved]))
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(native)))
        self.assertTrue(frame._open_raw(str(legacy)))
        np.testing.assert_array_equal(frame.processed_image, saved)

        self.assertTrue(frame._reset())

        self.errors.assert_not_called()
        np.testing.assert_array_equal(frame.raw_image, expected)
        self.assertEqual(self._form_values(frame), ("8", "6", "0", True))
        self.assertFalse((legacy_folder / "light.img").exists())
        self.assertFalse((legacy_folder / "light.hdr").exists())

    def test_cancelled_legacy_open_preserves_saved_crop_summary_and_controls(self):
        source = self.folder / "legacy.sdb"
        raw = np.arange(48, dtype=np.uint16).reshape(6, 8)
        source.write_bytes(raw.astype("<u2").tobytes())
        saved = np.full((3, 7), 11135, dtype=np.int16)
        write_analyze(self.folder / "light", np.stack([saved, saved]))
        incoming_folder = self.folder / "incoming"
        incoming_folder.mkdir()
        incoming = incoming_folder / "next.sdb"
        incoming.write_bytes(raw.astype("<u2").tobytes())
        frame = self._frame()
        self.assertTrue(frame._open_raw(str(source)))
        previous_summary = frame.sdb_params_summary_var.get()
        previous_form = self._form_values(frame)
        previous_image = frame.processed_image

        with patch.object(frame, "_offer_bright_pixel_removal", return_value=None):
            self.assertFalse(frame._open_raw(str(incoming)))

        self.errors.assert_not_called()
        self.assertIs(frame.processed_image, previous_image)
        self.assertEqual(frame.current_file, str(source))
        self.assertEqual(frame.sdb_params_summary_var.get(), previous_summary)
        self.assertEqual(self._form_values(frame), previous_form)
        self.assertTrue(frame._sdb_showing_saved_crop)

    def test_legacy_raw_file_keeps_manual_parameters_and_pixels(self):
        source = self.folder / "legacy.sdb"
        expected = np.arange(48, dtype=np.uint16).reshape(6, 8)
        source.write_bytes(expected.astype("<u2").tobytes())
        frame = self._frame()

        self.assertTrue(frame._open_raw(str(source)))

        self.errors.assert_not_called()
        self.assertEqual(frame.current_file, str(source))
        self.assertIsNone(frame._sdb_image_info)
        self.assertEqual(self._form_values(frame), ("8", "6", "0", True))
        np.testing.assert_array_equal(frame.raw_image, expected)
        self.assertTrue(frame.image_canvas.roi_enabled)
        self.assertNotIn("Auto-detected", frame.sdb_params_summary_var.get())


if __name__ == "__main__":
    unittest.main()
