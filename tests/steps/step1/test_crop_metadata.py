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
from aidas.utils.crop_metadata import METADATA_NAME, verified_crop
from aidas.utils.io_utils import write_analyze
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
            fresh.read_only_warning = Mock()
            self._scan(fresh)
            self.assertTrue(fresh._open_raw(str(replacement), show_saved=show_saved))
            self.assertIsNone(fresh.processed_image)
            self.assertTrue(fresh.image_canvas.roi_enabled)
            self.assertIn("Saved Crop Mismatch", fresh.read_only_warning.configure.call_args.kwargs["text"])
            self.assertEqual(fresh._sdb_queue_progress(), (0, 1))
            fresh._send_cropped_folders_to_step2()
            fresh._on_batch_segment_folders.assert_not_called()
            self.assertEqual(old, (self.folder / "light.img").read_bytes())
        self.assertTrue(fresh._crop_and_scale())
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

    def test_unverified_pairs_are_blocked_in_direct_picker_override_and_late_reads(self):
        _, source = self._saved()
        step2 = Step2Frame.__new__(Step2Frame)
        metadata = self.folder / METADATA_NAME
        self.assertTrue(step2._step2_batch_segmentation_row(self.folder)["include"])
        original = json.loads(metadata.read_text(encoding="utf-8"))
        for replacement in (None, "{", "[]", json.dumps(dict(original, source="../first.sdb"))):
            with self.subTest(replacement=replacement):
                metadata.unlink(missing_ok=True)
                if replacement is not None:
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
