"""Regression checks for Step 1 folder reuse and Step 2's disk reads."""

import hashlib
import json
import os
from pathlib import Path
import stat
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aidas import __version__
from aidas.steps.step1_resize_raw import Step1Frame
from aidas.steps.step2_annotate import Step2Frame
from aidas.utils.crop_metadata import METADATA_NAME, LegacyCropRecord, require_current_light, verified_crop
from aidas.utils.io_utils import write_analyze
from tests.support.sdb_fixture import build_cmdb, oct_chunk
from tests.steps.step1 import test_step1_sdb_auto_import as fixtures


class CropMetadataTests(unittest.TestCase):
    setUp = fixtures.Step1SdbAutoImportTests.setUp
    _frame = fixtures.Step1SdbAutoImportTests._frame
    _native_source = fixtures.Step1SdbAutoImportTests._native_source

    def _scan(self, frame):
        files, saved, errors, problems = Step1Frame._scan_sdb_directory(self.folder, threading.Event())
        self.assertFalse(errors or problems)
        frame._sdb_directory_files = files
        frame._sdb_directories = list(files)
        frame._revalidate_saved_crop_directories(saved_directories=saved)
        frame._on_batch_segment_folders = Mock()

    def _saved(self, name="first"):
        source, _ = self._native_source(name, edb=None)
        frame = self._frame()
        self._scan(frame)
        self.assertTrue(frame._open_raw(str(source)))
        self.assertTrue(frame._crop_and_scale())
        self.assertTrue(frame._all_sdb_images_saved())
        return frame, source

    def test_scan_checks_complete_light_pairs_even_without_a_record(self):
        _, source = self._saved()
        for name, contents in (
            ("raw", ()),
            ("untracked", ("light.hdr", "light.img")),
            ("incomplete", (METADATA_NAME, "light.hdr")),
        ):
            folder = self.folder / name
            folder.mkdir()
            (folder / source.name).write_bytes(source.read_bytes())
            for filename in contents:
                (folder / filename).touch()

        with patch("aidas.steps.step1_resize_raw.verified_crop", wraps=verified_crop) as verify:
            files, saved, errors, problems = Step1Frame._scan_sdb_directory(self.folder, threading.Event())
        self.assertFalse(errors or problems)
        self.assertEqual(len(files), 4)
        self.assertCountEqual([c.args[0] for c in verify.call_args_list],
                              [str(self.folder), str(self.folder / "untracked")])
        self.assertEqual(list(saved), [Step1Frame._path_key(self.folder)])

    def test_uncropped_folder_skips_opening_missing_metadata(self):
        self._native_source("first", edb=None)
        with patch.object(Path, "open", side_effect=FileNotFoundError) as opened:
            self.assertIsNone(verified_crop(self.folder))
        opened.assert_not_called()

    def test_missing_crop_files_skip_hashing(self):
        _, source = self._saved()
        for path in (source, self.folder / "light.hdr", self.folder / "light.img"):
            with self.subTest(missing=path.name):
                moved = path.rename(self.folder / "moved")
                with patch("aidas.utils.crop_metadata.file_sha256") as digest:
                    self.assertIsNone(verified_crop(self.folder))
                moved.rename(path)
                digest.assert_not_called()

    def test_metadata_removed_between_check_and_open_is_unverified(self):
        (self.folder / METADATA_NAME).touch()
        with patch.object(Path, "open", side_effect=FileNotFoundError) as opened:
            self.assertIsNone(verified_crop(self.folder))
        opened.assert_called_once()

    def test_same_image_after_restart_preserves_every_image_byte(self):
        frame, source = self._saved("original")
        metadata = self.folder / METADATA_NAME
        record = json.loads(metadata.read_text(encoding="utf-8"))
        self.assertEqual(record["source"], source.name)
        self.assertEqual(record["version"], __version__)
        if os.name == "nt":
            self.assertTrue(metadata.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN)
        original = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        for field, name in (("source", source.name), ("image", "light.img"), ("header", "light.hdr")):
            self.assertEqual(record[field + "_sha256"], hashlib.sha256(original[name]).hexdigest())
        fresh = self._frame()
        self._scan(fresh)
        self.assertTrue(fresh._open_raw(str(source)))
        self.assertTrue(fresh._sdb_showing_saved_crop)
        np.testing.assert_array_equal(fresh.processed_image, frame.processed_image)
        fresh._send_cropped_folders_to_step2()
        fresh._on_batch_segment_folders.assert_called_once_with([str(self.folder)])
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_deleted_source_and_new_export_never_open_previous_crop(self):
        _, source = self._saved()
        source.unlink()
        replacement, _ = self._native_source("second", edb=None, words=np.full((6, 8), 1490))
        old = (self.folder / "light.img").read_bytes()
        for show_saved in (False, True):  # Pre Analysis handoff, then restart
            fresh = self._frame()
            fresh.sdb_warning = Mock()
            self._scan(fresh)
            self.assertTrue(fresh._open_raw(str(replacement), show_saved=show_saved))
            self.assertIsNone(fresh.processed_image)
            self.assertTrue(fresh.image_canvas.roi_enabled)
            title, message = fresh.sdb_warning.show.call_args.args
            self.assertIn("not verified for this SDB", title)
            self.assertIn("Crop & Scale", message)
            self.assertIn("replace the saved crop", message)
            self.assertEqual(fresh._sdb_queue_progress(), (0, 1))
            fresh._send_cropped_folders_to_step2()
            fresh._on_batch_segment_folders.assert_not_called()
            self.assertEqual(old, (self.folder / "light.img").read_bytes())
        fresh.sdb_warning.place_forget.reset_mock()
        self.assertTrue(fresh._crop_and_scale())
        fresh.sdb_warning.place_forget.assert_called_once()
        fresh._send_cropped_folders_to_step2()
        fresh._on_batch_segment_folders.assert_called_once()
        shown = Step2Frame._read_image_for_annotation(self.folder / "light.img")[0]
        np.testing.assert_array_equal(shown, fresh.processed_image)
        self.assertNotEqual(old, (self.folder / "light.img").read_bytes())
        self.assertEqual(verified_crop(self.folder).source, replacement.name)

    def test_filename_and_contents_are_both_required_even_with_unchanged_timestamps(self):
        frame, source = self._saved()
        renamed = source.rename(self.folder / "renamed.sdb")
        self.assertIsNone(verified_crop(self.folder))
        renamed.rename(source)
        for path in (source, self.folder / "light.hdr", self.folder / "light.img"):
            with self.subTest(file=path.name):
                content, info = path.read_bytes(), path.stat()
                path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
                os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
                frame._send_cropped_folders_to_step2()
                frame._on_batch_segment_folders.assert_not_called()
                self.assertFalse(frame._all_sdb_images_saved())
                self.assertIsNone(frame.processed_image)
                self.assertIsNone(verified_crop(self.folder))
                path.write_bytes(content)
                self.assertTrue(frame._open_raw(str(source)))
                self.assertTrue(frame._all_sdb_images_saved())

    def test_invalid_metadata_does_not_fall_back_to_even_an_exact_pixel_match(self):
        _, source = self._saved()
        step2 = Step2Frame.__new__(Step2Frame)
        metadata = self.folder / METADATA_NAME
        self.assertTrue(step2._step2_batch_segmentation_row(self.folder)["include"])
        original = json.loads(metadata.read_text(encoding="utf-8"))
        for replacement in ("{", "[]", json.dumps(dict(original, source="../first.sdb")),
                            json.dumps(dict(original, image_sha256="0" * 64))):
            with self.subTest(replacement=replacement):
                metadata.unlink(missing_ok=True)
                metadata.write_text(replacement, encoding="utf-8")
                fresh = self._frame()
                self._scan(fresh)
                self.assertTrue(fresh._open_raw(str(source)))
                self.assertIsNone(fresh.processed_image)
                self.assertFalse(fresh._all_sdb_images_saved())
                row = step2._step2_batch_segmentation_row(self.folder)
                self.assertTrue(row["locked"])
                self.assertFalse(row["include"])
                self.assertEqual(step2._step2_override_rows([row]), [])
                with self.assertRaisesRegex(ValueError, "Crop & Scale"):
                    step2._load_image_from_path(self.folder / "light.img")
        standalone = self.folder / "standalone"
        standalone.mkdir()
        pixels = np.arange(12, dtype=np.int16).reshape(3, 4)
        write_analyze(standalone / "light", pixels)
        np.testing.assert_array_equal(step2._load_image_from_path(standalone / "light.img"), pixels)

    def test_legacy_whole_image_survives_restart_and_handoff_without_writes(self):
        frame, source = self._saved()
        (self.folder / METADATA_NAME).unlink()
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        fresh = self._frame()
        self._scan(fresh)
        self.assertEqual(fresh._sdb_queue_progress(), (1, 1))
        self.assertTrue(fresh._open_raw(str(source)))
        self.assertTrue(fresh._sdb_showing_saved_crop)
        np.testing.assert_array_equal(fresh.processed_image, frame.processed_image)
        fresh._send_cropped_folders_to_step2()
        fresh._on_batch_segment_folders.assert_called_once_with([str(self.folder)])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_legacy_exact_rectangle_verifies_in_both_steps_and_rechecks_on_read(self):
        source, words = self._native_source(edb=None)
        pixels = np.repeat(words[2:, 2:].view(np.int16), 3, axis=1)
        write_analyze(self.folder / "light", np.stack([pixels, pixels]))
        frame = self._frame()
        self._scan(frame)
        self.assertTrue(frame._open_raw(str(source)))
        np.testing.assert_array_equal(frame.processed_image, pixels)
        self.assertEqual(frame._sdb_image_status(str(self.folder), str(source), None), "success")
        step2 = Step2Frame.__new__(Step2Frame)
        row = step2._step2_batch_segmentation_row(self.folder)
        self.assertTrue(row["include"])
        self.assertEqual(row["source_sdb"], source.name)
        self.assertEqual(frame.ready_crop_batch(), {row["crop_key"]})
        path = self.folder / "light.img"
        np.testing.assert_array_equal(step2._load_image_from_path(path, expected_key=row["crop_key"]), pixels)
        self.assertFalse((self.folder / METADATA_NAME).exists())
        # A different but valid crop at the same path cannot replace the one queued.
        replacement = np.repeat(words[:4, 1:7].view(np.int16), 3, axis=1)
        write_analyze(self.folder / "light", np.stack([replacement] * 2))
        self.assertIsInstance(verified_crop(self.folder), LegacyCropRecord)
        with self.assertRaisesRegex(ValueError, "Crop & Scale"):
            step2._load_image_from_path(path, expected_key=row["crop_key"])

    def test_legacy_mismatch_keeps_light_intact_and_blocks_automatic_and_manual_handoff(self):
        source, words = self._native_source(edb=None)
        exact = np.repeat(words[1:5, 2:7].view(np.int16), 3, axis=1)
        for change in ("both slices", "one slice", "one repeated column", "misaligned rows"):
            with self.subTest(change=change):
                pair = np.stack([exact, exact])
                if change == "both slices":
                    pair[:, -1, 6:9] ^= 1
                elif change == "one slice":
                    pair[1, 0, :3] ^= 1
                elif change == "one repeated column":
                    pair[:, 1, 4] ^= 1
                else:
                    pair[:, 1] = np.roll(pair[:, 1], 3, axis=1)
                write_analyze(self.folder / "light", pair)
                before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
                frame = self._frame()
                frame.sdb_warning = Mock()
                self._scan(frame)
                self.assertTrue(frame._open_raw(str(source)))
                self.assertIsNone(frame.processed_image)
                self.assertIn("not verified", frame.sdb_warning.show.call_args.args[0])
                self.assertFalse(frame._all_sdb_images_saved())
                step2 = Step2Frame.__new__(Step2Frame)
                row = step2._step2_batch_segmentation_row(self.folder)
                self.assertTrue(row["locked"])
                self.assertFalse(row["include"])
                self.assertEqual(step2._step2_override_rows([row]), [])
                with self.assertRaisesRegex(ValueError, "Crop & Scale"):
                    require_current_light(self.folder / "light.img")
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_restoring_a_matching_legacy_pair_clears_the_warning_on_refresh(self):
        source, words = self._native_source(edb=None)
        crop = words[2:5, 1:6].view(np.int16)
        write_analyze(self.folder / "light", np.full(crop.shape, 551, np.int16))
        frame = self._frame()
        frame.sdb_warning = Mock()
        self._scan(frame)
        self.assertTrue(frame._open_raw(str(source)))
        self.assertTrue(frame._crop_mismatch)
        write_analyze(self.folder / "light", crop)
        frame.on_show()
        self.assertFalse(frame._crop_mismatch)
        np.testing.assert_array_equal(frame.processed_image, crop)
        self.assertEqual(frame._sdb_queue_progress(), (1, 1))

    def test_legacy_rejects_row_wrap_malformed_header_truncation_and_trailing_data(self):
        _, words = self._native_source(edb=None)
        wrapped = np.stack([words.ravel()[i:i + 4] for i in (6, 14, 22)])
        write_analyze(self.folder / "light", wrapped)
        self.assertIsNone(verified_crop(self.folder))
        write_analyze(self.folder / "light", words[:3, :4])
        self.assertIsNotNone(verified_crop(self.folder))
        for filename in ("light.hdr", "light.img"):
            path = self.folder / filename
            original = path.read_bytes()
            damaged_files = [original[:-1], original + b"x", b""]
            if filename == "light.hdr":
                for index in (71, 73):
                    damaged_files.append(original[:index] + b"\xff" + original[index + 1:])
            for damaged in damaged_files:
                path.write_bytes(damaged)
                self.assertIsNone(verified_crop(self.folder))
            path.write_bytes(original)

    def test_legacy_bright_pixels_are_detected_but_auto_fix_cannot_rewrite_saved_files(self):
        words = np.full((64, 64), 45000, dtype=np.uint16)
        words[20, 17] = 32005
        source, _ = self._native_source(width=64, height=64, edb=None, words=words)
        crop = np.repeat(words[10:40, 6:56].view(np.int16), 3, axis=1)
        write_analyze(self.folder / "light", np.stack([crop, crop]))
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        frame = self._frame()
        frame.preferences = {"step1_auto_fix_bright_pixels": True, "step1_bright_pixel_choice": "fix"}
        with patch.object(frame, "_ask_bright_pixel_action", return_value=True) as question:
            self.assertTrue(frame._open_raw(str(source)))
        question.assert_not_called()
        self.assertIn("3 bright pixels", frame.bright_pixel_status_var.get())
        np.testing.assert_array_equal(frame.processed_image, crop)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_legacy_headerless_sdb_uses_configured_word_order_and_excludes_padding(self):
        source = self.folder / "legacy.sdb"
        words = np.arange(48, dtype=np.uint16).reshape(6, 8) + 36000
        source.write_bytes(b"offset" + words.astype(">u2").tobytes())
        layout = dict(sdb_raw_width=8, sdb_raw_height=20, sdb_raw_offset=6, sdb_little_endian=False)
        with patch("aidas.core.config.Config.peek", side_effect=layout.get):
            write_analyze(self.folder / "light", words[-2:, -4:])
            self.assertEqual(verified_crop(self.folder).source, source.name)
            layout["sdb_little_endian"] = True
            self.assertIsNone(verified_crop(self.folder))
            layout["sdb_little_endian"] = False
            write_analyze(self.folder / "light", np.zeros((3, 8), np.int16))
            self.assertIsNone(verified_crop(self.folder))

    def test_individual_legacy_folder_is_bound_to_the_named_parent_sdb(self):
        source, words = self._native_source(edb=None)
        folder = self.folder / (source.name + ".crop-2")
        folder.mkdir()
        write_analyze(folder / "light", words[1:4, 2:6])
        self.assertIsNone(verified_crop(folder))
        record = require_current_light(folder / "light.img")
        self.assertTrue(record.source_in_parent)
        self.assertEqual(record.crop_key(folder)[0], Step1Frame._path_key(source))
        source.rename(self.folder / "another.sdb")
        with self.assertRaisesRegex(ValueError, "Crop & Scale"):
            require_current_light(folder / "light.img")

    def test_legacy_requires_a_unique_source_and_preserves_the_original_layout_for_siblings(self):
        source, words = self._native_source("one", edb=None)
        pair = self.folder / "light"
        write_analyze(pair, words[1:5, 1:7])
        header = bytearray(pair.with_suffix(".hdr").read_bytes())
        header[148:154] = b"legacy"
        pair.with_suffix(".hdr").write_bytes(header)
        original = pair.with_suffix(".img").read_bytes()
        duplicate = self.folder / "duplicate.sdb"
        duplicate.write_bytes(source.read_bytes())
        self.assertIsNone(verified_crop(self.folder))
        duplicate.unlink()
        other, _ = self._native_source("two", edb=None, words=np.full((6, 8), 720))
        fresh = self._frame()
        self._scan(fresh)
        self.assertEqual(fresh._sdb_queue_progress(), (1, 2))
        self.assertEqual(verified_crop(self.folder).source, source.name)
        self.assertTrue(fresh._open_raw(str(other)))
        self.assertTrue(fresh._crop_and_scale())
        folders = fresh.verified_step2_folders()
        self.assertEqual(len(folders), 2)
        self.assertEqual((Path(folders[0]) / "light.img").read_bytes(), original)
        self.assertEqual((Path(folders[0]) / "light.hdr").read_bytes(), header)
        self.assertEqual(fresh.ready_crop_batch(),
                         {verified_crop(f, allow_parent=True).crop_key(f) for f in folders})

    def test_legacy_multi_scan_requires_confirmation_and_restores_only_matching_scan(self):
        source = self.folder / "multi.sdb"
        words = np.arange(48, dtype=np.uint16).reshape(6, 8)
        source.write_bytes(build_cmdb([oct_chunk(8, 6, words + 100, slice_id=0),
                                       oct_chunk(8, 6, words, slice_id=2)]))
        crop = words[1:4, 2:6].view(np.int16)
        write_analyze(self.folder / "light", crop)
        frame = self._frame()
        directory = str(self.folder)
        frame._sdb_directory_files[directory] = [str(source)]
        self.assertFalse(frame._open_raw(str(source)))
        self.assertIsNone(frame._accepted_sdb_scan(str(source)))
        self.assertEqual(frame.sdb_preview_scan_var.get(), "2")
        self.assertTrue(frame._continue_sdb_preview())
        self.assertEqual(frame._accepted_sdb_scan(str(source)), 1)
        np.testing.assert_array_equal(frame.processed_image, crop)
        self.assertEqual(frame._sdb_queue_progress(), (1, 1))
        self.assertEqual(frame.verified_step2_folders(), [directory])
        self.assertFalse((self.folder / METADATA_NAME).exists())

    def test_legacy_rejects_ambiguous_shifted_and_cross_scan_pixels(self):
        source = self.folder / "multi.sdb"
        words = np.arange(80 * 100, dtype=np.uint16).reshape(80, 100) + 300
        other = words + 9000
        shifted = words.copy()
        shifted[:, :24] = 65535
        for scans, crop in (
            ([words, words], words[20:60, 28:75]),
            ([shifted, other], words[20:60, 28:75]),
            ([words, other], np.vstack((words[-2:], other[:2]))),
        ):
            source.write_bytes(build_cmdb([oct_chunk(100, 80, scan, slice_id=i)
                                           for i, scan in enumerate(scans)]))
            write_analyze(self.folder / "light", crop)
            self.assertIsNone(verified_crop(self.folder))
            self.assertFalse(Step2Frame.__new__(Step2Frame)._step2_batch_segmentation_row(self.folder)["include"])

    def test_legacy_explicit_undo_removes_only_the_verified_pair(self):
        source, words = self._native_source(edb=None)
        write_analyze(self.folder / "light", words[1:4, 2:6])
        frame = self._frame()
        self._scan(frame)
        self.assertTrue(frame._open_raw(str(source)))
        self.assertTrue(frame._reset())
        self.assertEqual(list(self.folder.iterdir()), [source])
        self.assertEqual(frame._sdb_queue_progress(), (0, 1))

    def test_source_change_between_open_and_save_does_not_certify_old_pixels(self):
        frame, source = self._saved()
        self.assertTrue(frame._open_raw(str(source), show_saved=False))
        source.write_bytes(source.read_bytes() + b"changed")
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        self.assertFalse(frame._crop_and_scale())
        self.assertFalse(frame._all_sdb_images_saved())
        self.assertTrue(frame._reset())
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_replacing_the_sdb_during_review_prevents_saving_old_annotations(self):
        _, source = self._saved()
        step2 = Step2Frame.__new__(Step2Frame)
        step2.current_file = str(self.folder / "light.img")
        step2._current_source_snapshot = step2._source_file_snapshot(step2.current_file)
        step2._ensure_current_source_unchanged()
        source.write_bytes(source.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "Crop & Scale"):
            step2._ensure_current_source_unchanged()

    def test_metadata_write_failure_preserves_earlier_output(self):
        frame, source = self._saved()
        self.assertTrue(frame._open_raw(str(source), show_saved=False))
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        with patch.object(Path, "write_text", side_effect=OSError("disk full")):
            self.assertFalse(frame._crop_and_scale())
        self.assertFalse(frame._all_sdb_images_saved())
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_two_healthy_sources_restore_only_the_owner_and_keep_crops_separate(self):
        frame, first = self._saved()
        previous = frame.processed_image.copy()
        second, _ = self._native_source("second", edb=None, words=np.full((6, 8), 520))
        fresh = self._frame()
        self._scan(fresh)
        self.assertEqual(fresh._sdb_queue_progress(), (1, 2))
        self.assertFalse(fresh.ready_crop_batch())
        self.assertTrue(fresh._open_raw(str(second)))
        self.assertIsNone(fresh.processed_image)
        self.assertTrue(fresh._crop_and_scale())
        fresh._send_cropped_folders_to_step2()
        folders, = fresh._on_batch_segment_folders.call_args.args
        self.assertEqual(len(folders), 2)
        self.assertEqual(
            fresh.ready_crop_batch(),
            {verified_crop(folder, allow_parent=True).crop_key(folder) for folder in folders},
        )
        for folder, source, expected in zip(folders, (first, second), (previous, fresh.processed_image)):
            self.assertEqual(verified_crop(folder, allow_parent=True).source, source.name)
            np.testing.assert_array_equal(Step2Frame._read_image_for_annotation(Path(folder) / "light.img")[0], expected)
        first.write_bytes(first.read_bytes() + b"changed")
        fresh._send_cropped_folders_to_step2()
        self.assertEqual(fresh._on_batch_segment_folders.call_count, 1)
        self.assertEqual(fresh._sdb_queue_progress(), (1, 2))
        self.assertFalse(fresh.ready_crop_batch())
        self.assertIsNone(verified_crop(folders[0], allow_parent=True))

    def test_undo_cached_sibling_preserves_the_disk_owners_crop(self):
        frame, first = self._saved()
        second, _ = self._native_source("second", edb=None, words=np.full((6, 8), 520))
        self._scan(frame)
        self.assertTrue(frame._open_raw(str(second)))
        self.assertTrue(frame._crop_and_scale())
        record = verified_crop(self.folder)
        self.assertEqual(record.source, second.name)
        self.assertTrue(frame._open_raw(str(first)))
        self.assertTrue(frame._reset())
        self.assertEqual(frame._sdb_queue_progress(), (1, 2))
        self.assertEqual(verified_crop(self.folder), record)
