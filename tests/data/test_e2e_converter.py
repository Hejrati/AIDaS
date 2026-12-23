"""Single-scan export tests using synthetic CMDb records and optional local pairs."""

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from aidas.utils.e2e_converter import export_sdb, match_reference, open_e2e, read_e2e_preview
from aidas.utils.sdb_reader import detect_sdb_image, read_sdb_image
from tests.support.paths import PROJECT_ROOT
from tests.support.sdb_fixture import build_cmdb, ir_chunk, oct_chunk


def _images(ids, slice_id, value):
    return [
        ir_chunk(5, 3, np.full((3, 5), value), ids=ids, slice_id=slice_id, kind=kind)
        for kind in (0x40000000, 0x40002710, 0x40002711, 0x40002712)
    ]


def _source():
    ids = (3, 7, 70001)
    other = (3, 8, 70001)
    return [
        oct_chunk(3, 2, [[7, 8, 9], [10, 11, 12]], ids=ids, slice_id=4),
        *_images(other, -1, 51),
        oct_chunk(3, 2, [[1, 2, 3], [4, 5, 6]], ids=ids, slice_id=2),
        *_images(ids, -1, 23), *_images(ids, 4, 93),
        oct_chunk(4, 1, ids=other),
    ]


def _payloads(path):
    """Follow the active CMDb entry offsets independently of the app reader."""
    raw = path.read_bytes()
    result = []
    for index in range(5):
        pos = 140 + 44 * index
        pointer, start, size = struct.unpack_from("<3I", raw, pos)
        if pointer != pos or raw[start:start + 7] != b"MDbData":
            raise AssertionError("Invalid image directory entry.")
        result.append(raw[start + 60:start + 60 + size])
    return result


class E2EConversionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "source.E2E"
        self.dest = self.root / "export.sdb"
        self.chunks = _source()
        self.path.write_bytes(build_cmdb(self.chunks))
        self.archive = open_e2e(self.path)
        self.scans = self.archive.series[0].scans

    def test_series_order_and_slice_specific_or_shared_infrared(self):
        self.assertEqual(len(self.archive.series), 2)
        self.assertEqual([scan.slice_id for scan in self.scans], [2, 4])
        for scan, first, ir in [(self.scans[0], 1, 23), (self.scans[1], 7, 93)]:
            oct_image, infrared = read_e2e_preview(self.archive, scan)
            np.testing.assert_array_equal(oct_image, np.arange(first, first + 6).reshape(2, 3))
            self.assertEqual(oct_image.dtype, np.dtype("<u2"))
            np.testing.assert_array_equal(infrared, np.full((3, 5), ir))

    def test_native_export_reopens_in_step1_and_preserves_all_five_records(self):
        for i, scan in enumerate(self.scans):
            dest = self.root / f"scan{i}.sdb"
            export_sdb(self.archive, scan, dest)
            info = detect_sdb_image(dest)
            self.assertEqual((info.frame_count, info.width, info.height), (1, 3, 2))
            self.assertEqual(info._identity, (3, 7, 70001, 0, 1))
            np.testing.assert_array_equal(read_sdb_image(dest, info), read_e2e_preview(self.archive, scan)[0])
            indices = [5, 6, 7, 8, 9] if i == 0 else [0, 10, 11, 12, 13]
            self.assertEqual(_payloads(dest), [self.chunks[n]["payload"] for n in indices])
        self.assertEqual(self.path.read_bytes(), build_cmdb(self.chunks))

    def test_reference_uses_only_export_ids_and_reserved_bytes(self):
        # Simulate a separate destination database assigning different IDs.
        second = self.root / "second.E2E"
        second.write_bytes(build_cmdb([dict(c, ids=(14, 15, 16))
                                      for c in (self.chunks[0], *self.chunks[10:14])]))
        other = open_e2e(second)
        ref = export_sdb(other, other.series[0].scans[0], self.root / "reference.sdb")
        data = bytearray(ref.read_bytes())
        for n in range(512):
            struct.pack_into("<H", data, 140 + 44 * n + 34, n + 1000)
        ref.write_bytes(data)
        self.assertEqual(match_reference(self.archive, ref), (0, 1))
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            export_sdb(self.archive, self.scans[0], self.dest, reference=ref)
        self.assertFalse(self.dest.exists())
        export_sdb(self.archive, self.scans[1], self.dest, reference=ref)
        self.assertEqual(self.dest.read_bytes(), ref.read_bytes())

    def test_comparison_rejects_any_different_image_or_nonpadding_header_byte(self):
        ref = export_sdb(self.archive, self.scans[0], self.root / "reference.sdb")
        original = ref.read_bytes()
        offsets = [84, 22668 + 60 + 20, len(original) - 1]
        for offset in offsets:
            with self.subTest(offset=offset):
                data = bytearray(original)
                data[offset] ^= 1
                ref.write_bytes(data)
                with self.assertRaises(ValueError):
                    match_reference(self.archive, ref)
                with self.assertRaises(ValueError):
                    export_sdb(self.archive, self.scans[0], self.dest, reference=ref)
                self.assertFalse(self.dest.exists())

    def test_incomplete_and_ambiguous_companions_never_use_another_series(self):
        for chunks in (self.chunks[:9] + self.chunks[10:], self.chunks + [self.chunks[9]]):
            self.path.write_bytes(build_cmdb(chunks))
            archive = open_e2e(self.path)
            scan = archive.series[0].scans[0]
            self.assertFalse(scan.exportable)
            self.assertIsNotNone(read_e2e_preview(archive, scan)[0])
            with self.assertRaises(ValueError):
                export_sdb(archive, scan, self.dest)
            self.assertFalse(self.dest.exists())

    def test_existing_destination_is_untouched(self):
        self.dest.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            export_sdb(self.archive, self.scans[0], self.dest)
        self.assertEqual(self.dest.read_bytes(), b"keep")

    def test_selection_cannot_be_reused_for_a_different_archive(self):
        other = self.root / "other.E2E"
        other.write_bytes(build_cmdb(self.chunks))
        archive = open_e2e(other)
        with self.assertRaisesRegex(ValueError, "current E2E"):
            read_e2e_preview(archive, self.scans[0])
        with self.assertRaisesRegex(ValueError, "current E2E"):
            export_sdb(archive, self.scans[0], self.dest)
        self.assertFalse(self.dest.exists())

    def test_duplicate_scan_is_not_selected_arbitrarily(self):
        original = self.scans[0]
        ref = export_sdb(self.archive, original, self.root / "reference.sdb")
        self.path.write_bytes(build_cmdb(self.chunks + [dict(self.chunks[5], slice_id=6)]))
        with self.assertRaisesRegex(ValueError, "Several scans"):
            match_reference(open_e2e(self.path), ref)

    def test_source_change_truncation_and_bad_stored_image_sum_are_rejected(self):
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            open_e2e(self.path)
        with self.assertRaisesRegex(ValueError, "changed"):
            export_sdb(self.archive, self.scans[0], self.dest)
        data = bytearray(build_cmdb(self.chunks))
        struct.pack_into("<I", data, self.scans[0].oct_record.start + 12, 1)
        self.path.write_bytes(data)
        archive = open_e2e(self.path)
        with self.assertRaisesRegex(ValueError, "checksum"):
            export_sdb(archive, archive.series[0].scans[0], self.dest)
        self.assertFalse(self.dest.exists())

    def test_no_supported_oct_is_rejected(self):
        for raw in (b"not an archive", build_cmdb([ir_chunk(4, 4)])):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                open_e2e(self.path)


_EXAMPLES = PROJECT_ROOT / "Examples" / "E2Es and sdbs"


@unittest.skipUnless(_EXAMPLES.is_dir(), "Local Heidelberg example pairs are unavailable")
class E2EExampleTests(unittest.TestCase):
    def test_whole_file_and_independent_image_record_verification(self):
        cases = (("Macaque 3-2", "00000204", 27704, 33), ("Macaque 5-2", "00000240", 67563, 31),
                 ("Macaque 6-1", "00000132", 28628, 31), ("Macaque 3-1", "00000190", 27689, 31))
        for source, target, series, number in cases:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as temp:
                path, = _EXAMPLES.glob(f"*/{source}.E2E")
                reference = path.with_name(target + ".sdb")
                archive = open_e2e(path)
                group, index = match_reference(archive, reference)
                self.assertEqual((archive.series[group].ids[2], index + 1), (series, number))
                scan = archive.series[group].scans[index]
                exact = export_sdb(archive, scan, Path(temp) / "exact.sdb", reference=reference)
                self.assertEqual(exact.read_bytes(), reference.read_bytes())
                native = export_sdb(archive, scan, Path(temp) / "standalone.sdb")
                self.assertEqual(_payloads(native), _payloads(reference))
                self.assertEqual(detect_sdb_image(native).frame_count, 1)
