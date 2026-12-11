"""Step 3 hands Step 4 the saved counterpart of a newly flattened side."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from aidas.steps.step3_flatten import Step3Frame


class Step3BatchSidePairingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.frame = Step3Frame.__new__(Step3Frame)

    def _flattened(self, relative, *, saved=False):
        folder = self.root / relative
        folder.mkdir(parents=True)
        (folder / "_flat_LIGHT.hdr").touch()
        (folder / "_flat_LIGHT.img").touch()
        if saved:
            (folder / "_flat_LIGHT.RData").touch()
        return folder

    def test_descriptive_nasal_pairs_in_both_directions_within_each_subject(self):
        first_nasal = self._flattened("A/Subject/Mito490 OD- bad nasal", saved=True)
        first_temporal = self._flattened("A/Subject/Temporal")
        second_nasal = self._flattened("B/Subject/renamed nasal")
        second_temporal = self._flattened("B/Subject/temporal", saved=True)

        folders = self.frame._step4_folders_after_batch(
            [first_temporal, second_nasal / "_flat_LIGHT.hdr", second_nasal],
            [second_temporal, first_nasal, first_nasal / "_flat_LIGHT.img"],
        )

        self.assertEqual(folders, [first_nasal, first_temporal, second_nasal, second_temporal])

    def test_competing_siblings_on_either_list_prevent_an_inferred_pair(self):
        temporal = self._flattened("eye/Temporal", saved=True)
        first = self._flattened("eye/first nasal", saved=True)
        second = self._flattened("eye/second nasal", saved=True)
        second_temporal = self._flattened("eye/ temporal", saved=True)

        for successful, saved in (
            ([temporal], [first, second]),
            ([first, second], [temporal]),
            ([first], [temporal, second]),
            ([first], [second]),
            ([first], [temporal, second_temporal]),
        ):
            with self.subTest(successful=successful, saved=saved):
                self.assertEqual(self.frame._step4_folders_after_batch(successful, saved), successful)

    def test_exact_pair_takes_precedence_and_two_new_sides_keep_batch_order(self):
        temporal = self._flattened("eye/Temporal", saved=True)
        nasal = self._flattened("eye/Nasal", saved=True)
        extra = self._flattened("eye/another nasal", saved=True)

        handoff = self.frame._step4_folders_after_batch
        self.assertEqual(handoff([temporal], [extra, nasal]), [nasal, temporal])
        self.assertEqual(handoff([nasal], [extra, temporal]), [nasal, temporal])
        self.assertEqual(handoff([extra], [nasal, temporal]), [extra])
        self.assertEqual(handoff([temporal, nasal], [extra]), [temporal, nasal])
        (nasal / "_flat_LIGHT.img").unlink()
        self.assertEqual(handoff([temporal], [extra, nasal]), [temporal])

    def test_saved_side_requires_a_success_in_the_same_subject_and_batch(self):
        temporal = self._flattened("A/eye/Temporal")
        self._flattened("A/eye/renamed nasal", saved=True)
        other = self._flattened("B/eye/renamed nasal", saved=True)

        handoff = self.frame._step4_folders_after_batch
        self.assertEqual(handoff([temporal], [other]), [temporal])
        self.assertEqual(handoff([], [other]), [])
        (temporal / "_flat_LIGHT.hdr").unlink()
        self.assertEqual(handoff([temporal], [temporal.parent / "renamed nasal"]), [])

    def test_incomplete_or_failed_named_side_cannot_be_replaced_by_a_guess(self):
        temporal = self._flattened("eye/Temporal")
        nasal = self._flattened("eye/nasal")
        alternate = self._flattened("eye/previous scan", saved=True)
        (nasal / "_flat_LIGHT.img").unlink()
        self.assertEqual(
            self.frame._step4_folders_after_batch([temporal, nasal], [alternate]),
            [temporal],
        )

        frame = self.frame
        frame.r_batch_run_panel = frame._pending_batch_restart = frame._pending_batch_folders = None
        frame.progress_text_var = frame.status_var = frame.info_var = mock.Mock()
        frame._set_process_buttons = mock.Mock()
        frame._update_continue_to_step4_button_state = mock.Mock()
        frame._open_batch_r_result_tabs = mock.Mock()
        # A failed or cancelled rerun can leave an older, apparently complete pair on disk.
        (nasal / "_flat_LIGHT.img").touch()
        (nasal / "_flat_LIGHT.RData").touch()
        for outcome, scanned in (("failed", (alternate,)), ("cancelled", (alternate, nasal))):
            with self.subTest(outcome=outcome):
                frame._step4_existing_batch_folders = scanned
                frame._on_batch_r_done([
                    {"folder": temporal, "returncode": 0, "outcome": "completed"},
                    {"folder": nasal, "returncode": 1, "outcome": outcome},
                ])
                self.assertEqual(frame.step4_result_folders, [temporal])

    def test_saved_descriptive_side_requires_current_rdata_and_a_complete_pair(self):
        nasal = self._flattened("eye/Mito490 OD- bad nasal")
        temporal = self._flattened("eye/Temporal")
        handoff = self.frame._step4_folders_after_batch
        self.assertEqual(handoff([temporal], [nasal]), [temporal])
        rdata = nasal / "_flat_LIGHT.RData"
        rdata.touch()
        self.assertEqual(handoff([temporal], [nasal]), [nasal, temporal])

        for suffix in (".hdr", ".img"):
            with self.subTest(missing=suffix):
                output = nasal / ("_flat_LIGHT" + suffix)
                output.unlink()
                self.assertEqual(handoff([temporal], [nasal]), [temporal])
                output.touch()
        with mock.patch.object(self.frame, "_folder_has_r_data", side_effect=PermissionError):
            self.assertEqual(handoff([temporal], [nasal]), [temporal])

        for name in ("Light.hdr", "Light.img"):
            (nasal / name).touch()
        os.utime(rdata, (1, 1))
        self.assertEqual(handoff([temporal], [nasal]), [temporal])
