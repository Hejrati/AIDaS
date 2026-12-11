"""Step 4 preserves the historical ImageJ measurement schema through compilation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from openpyxl import Workbook, load_workbook
from PIL import Image

from aidas.services.step4_compiler import compile_step4_results, get_rrmcpar_values
from aidas.services.step4_results import (
    encode_step4_measurements,
    has_step4_measurements,
    read_step4_measurements,
    write_step4_measurement_workbook,
)


# ImageJ's index header is one space. The rrMCP/AR display label corresponds to column G.
IMAGEJ_HEADERS = (" ", "Major", "Minor", "Angle", "Circ.", "AR", "Round", "Solidity")
ROI_A_VALUES = (228.364, 34.072, 71.276, .227, 6.702, .149, .939)
ROI_B_VALUES = (130.295, 27.441, 58.563, .357, 4.748, .211, .978)


class Step4ResultMetadataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ROI_to_move_stck.tif"
        self.measurements = [
            dict(zip(IMAGEJ_HEADERS[1:], ROI_A_VALUES)),
            dict(zip(IMAGEJ_HEADERS[1:], ROI_B_VALUES)),
        ]

    def _write(self, description=None):
        image = Image.new("L", (16, 12), 71)
        try:
            if description is None:
                image.save(self.path)
            else:
                image.save(self.path, description=description)
        finally:
            image.close()

    def _saved_metadata(self):
        with Image.open(self.path) as stack:
            return json.loads(stack.tag_v2[270])["aidas_step4_measurements"]

    def test_measurements_round_trip_in_original_column_order(self):
        self._write(encode_step4_measurements(self.measurements))
        expected = [[1, *ROI_A_VALUES], [2, *ROI_B_VALUES]]

        metadata = self._saved_metadata()
        self.assertEqual(metadata["version"], 1)
        self.assertEqual(metadata["columns"], list(IMAGEJ_HEADERS))
        self.assertEqual(metadata["rows"], expected)
        self.assertNotIn("excluded_rois", metadata)
        self.assertEqual(read_step4_measurements(self.path), expected)
        self.assertTrue(has_step4_measurements(self.path))
        # Windows cannot rename a TIFF that a reader left open.
        self.path.rename(self.path.with_name("moved.tif"))

    def test_reading_metadata_never_loads_the_plot_pixels(self):
        self._write(json.dumps({"aidas_step4_measurements": {
            "version": 1, "columns": IMAGEJ_HEADERS, "rows": [[1, *ROI_A_VALUES]],
        }}))
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("Decoded TIFF pixels")):
            self.assertEqual(read_step4_measurements(self.path)[0][6], .149)

    def test_ordinary_tiff_and_missing_file_are_not_measurement_sources(self):
        for description in (None, "ImageJ=1.54\nimages=2\n", "not JSON", "[]"):
            with self.subTest(description=description):
                self._write(description)
                self.assertIsNone(read_step4_measurements(self.path))
        self.path.unlink()
        self.assertIsNone(read_step4_measurements(self.path))

    def test_invalid_measurement_records_are_rejected(self):
        valid = json.loads(encode_step4_measurements(self.measurements))
        for update in (
            {"version": 2},
            {"version": True},
            {"columns": ["Round"]},
            {"columns": [*IMAGEJ_HEADERS[:6], "rrMCP/AR", "Solidity"]},
            {"rows": []},
            {"rows": [[1, .149]]},
            {"rows": [[2, 228.364, 34.072, 71.276, .227, 6.702, .149, .939]]},
            {"rows": [[1, 228.364, 34.072, 71.276, .227, 6.702, float("nan"), .939]]},
            {"rows": [[1, 228.364, 34.072, 71.276, .227, 6.702, True, .939]]},
        ):
            with self.subTest(update=update):
                payload = {"aidas_step4_measurements": {**valid["aidas_step4_measurements"], **update}}
                self._write(json.dumps(payload))
                self.assertFalse(has_step4_measurements(self.path))

    def test_writer_rejects_empty_or_nonfinite_measurements(self):
        with self.assertRaises(ValueError):
            encode_step4_measurements([])
        self.measurements[0]["Round"] = float("inf")
        with self.assertRaises(ValueError):
            encode_step4_measurements(self.measurements)

    def test_excluded_rows_round_trip_as_blanks_without_shifting_the_next_roi(self):
        rows = [None, self.measurements[0], None, self.measurements[1], None]
        self._write(encode_step4_measurements(rows, excluded_roi_indices=(1, 3, 5)))
        blanks = [None] * 7
        expected = [[1, *blanks], [2, *ROI_A_VALUES], [3, *blanks], [4, *ROI_B_VALUES], [5, *blanks]]

        metadata = self._saved_metadata()
        self.assertEqual(metadata["version"], 2)
        self.assertEqual(metadata["columns"], list(IMAGEJ_HEADERS))
        self.assertEqual(metadata["excluded_rois"], [1, 3, 5])
        self.assertEqual(metadata["rows"], expected)
        self.assertEqual(read_step4_measurements(self.path), expected)
        self.assertEqual(get_rrmcpar_values(self.path), [None, .149, None, .211, None])
        self.assertTrue(has_step4_measurements(self.path))

    def test_exclusion_marker_overrides_original_numeric_measurements(self):
        metadata = json.loads(encode_step4_measurements(self.measurements))
        metadata["aidas_step4_measurements"].update(version=2, excluded_rois=[1])
        self._write(json.dumps(metadata))

        self.assertEqual(read_step4_measurements(self.path)[0], [1] + [None] * 7)
        self.assertEqual(read_step4_measurements(self.path)[1][6], .211)

    def test_all_excluded_measurements_are_valid_even_without_measured_rows(self):
        self._write(encode_step4_measurements([None] * 21, excluded_roi_indices=range(1, 22)))

        self.assertEqual(
            read_step4_measurements(self.path),
            [[index] + [None] * 7 for index in range(1, 22)],
        )

    def test_writer_rejects_invalid_exclusion_indices(self):
        for excluded in ((0,), (-1,), (3,), (True,), (1.0,), ("1",), (1, 1)):
            with self.subTest(excluded=excluded), self.assertRaises(ValueError):
                encode_step4_measurements(self.measurements, excluded_roi_indices=excluded)

    def test_null_measurements_require_an_explicit_exclusion(self):
        valid = json.loads(encode_step4_measurements(self.measurements))["aidas_step4_measurements"]
        for version, exclusions in ((1, {}), (2, {"excluded_rois": []}), (2, {"excluded_rois": [2]})):
            with self.subTest(version=version, exclusions=exclusions):
                rows = [[1] + [None] * 7, valid["rows"][1]]
                self._write(json.dumps({"aidas_step4_measurements": {
                    **valid, "version": version, "rows": rows, **exclusions,
                }}))
                self.assertIsNone(read_step4_measurements(self.path))
        with self.assertRaises((TypeError, ValueError)):
            encode_step4_measurements([None, self.measurements[1]], excluded_roi_indices=(2,))

    def test_reader_rejects_invalid_exclusion_markers_and_unsupported_versions(self):
        valid = json.loads(encode_step4_measurements(self.measurements))["aidas_step4_measurements"]
        for update in (
            {"version": 2},
            {"version": 2, "excluded_rois": None},
            {"version": 2, "excluded_rois": "1"},
            {"version": 2, "excluded_rois": [0]},
            {"version": 2, "excluded_rois": [3]},
            {"version": 2, "excluded_rois": [True]},
            {"version": 2, "excluded_rois": [1.0]},
            {"version": 2, "excluded_rois": [1, 1]},
            {"version": 2, "excluded_rois": [[]]},
            {"version": 1, "excluded_rois": [1]},
            {"version": 3, "excluded_rois": [1]},
        ):
            with self.subTest(update=update):
                self._write(json.dumps({"aidas_step4_measurements": {**valid, **update}}))
                self.assertIsNone(read_step4_measurements(self.path))


class Step4MeasurementWorkbookTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "rr_MCPAR.xlsx"
        self.measurement = dict(zip(IMAGEJ_HEADERS[1:], ROI_A_VALUES))

    def _read(self):
        workbook = load_workbook(self.path, read_only=True, data_only=True)
        try:
            self.assertEqual(workbook.sheetnames, ["in"])
            return list(workbook.active.iter_rows(values_only=True))
        finally:
            workbook.close()

    def _assert_only_output_remains(self):
        self.assertEqual(list(self.directory.iterdir()), [self.path])

    def test_restores_historical_layout_and_exact_tiff_measurements(self):
        precise = {name: self.measurement[name] / 7 for name in reversed(self.measurement)}
        rows = [self.measurement, precise]
        expected = [(1, *ROI_A_VALUES), (2, *(value / 7 for value in ROI_A_VALUES))]

        write_step4_measurement_workbook(self.path, rows)

        self.assertEqual(self._read(), [IMAGEJ_HEADERS, *expected])
        encoded_rows = json.loads(encode_step4_measurements(rows))["aidas_step4_measurements"]["rows"]
        self.assertEqual(encoded_rows, [list(row) for row in expected])
        self._assert_only_output_remains()
        # No writer or reader may retain a Windows handle to the final file.
        self.path.rename(self.directory / "renamed.xlsx")

    def test_excluded_first_middle_and_foveola_slots_stay_in_place(self):
        rows = [{**self.measurement, "Round": index / 100} for index in range(1, 22)]
        excluded = (1, 10, 21)
        for index in excluded:
            rows[index - 1] = None

        write_step4_measurement_workbook(self.path, rows, excluded_roi_indices=excluded)

        saved = self._read()
        self.assertEqual(saved[0], IMAGEJ_HEADERS)
        self.assertEqual(len(saved), 22)
        self.assertEqual([row[0] for row in saved[1:]], list(range(1, 22)))
        for index in excluded:
            self.assertEqual(saved[index], (index, *([None] * 7)))
        expected_round = [None if i in excluded else i / 100 for i in range(1, 22)]
        self.assertEqual([row[6] for row in saved[1:]], expected_round)
        self.assertEqual(get_rrmcpar_values(self.path), expected_round)

    def test_compiler_reads_historical_round_values_from_tiff_and_workbook_by_roi(self):
        subject = self.directory / "Control" / "Subject_1"
        nasal, temporal = subject / "nasal", subject / "temporal"
        nasal.mkdir(parents=True)
        temporal.mkdir()
        roi_numbers = range(1, 22)
        nasal_excluded, temporal_excluded = (1, 10, 21), (2, 11, 21)

        # Author both inputs independently of the current Step 4 writers.
        # A v2 exclusion marker also masks numeric values left in an old stack.
        record = {
            "version": 2, "columns": IMAGEJ_HEADERS, "excluded_rois": nasal_excluded,
            "rows": [[i, 120, 60, 30, .42, 2, i / 100, .93] for i in roi_numbers],
        }
        with Image.new("L", (2, 2)) as image:
            image.save(nasal / "ROI_to_move_stck.tif", tiffinfo={
                270: json.dumps({"aidas_step4_measurements": record}),
            })
        source = Workbook()
        try:
            sheet = source.active
            sheet.title = "in"
            sheet.append(IMAGEJ_HEADERS)
            for i in roi_numbers:
                if i in temporal_excluded:
                    sheet.append((i,))
                else:
                    sheet.append((i, 72, 12, 45, .3, 6, (i - 1) / 100, .86))
            source.save(temporal / "rr_MCPAR.xlsx")
        finally:
            source.close()

        output = self.directory / "compiled.xlsx"
        compile_step4_results(self.directory, output)
        workbook = load_workbook(output, read_only=True, data_only=True)
        try:
            rows = list(workbook["rrMCP-AR"].values)
        finally:
            workbook.close()
        self.assertEqual(rows[1], ("ID", "Row", "Nasal", "Temporal"))
        self.assertEqual([row[1:] for row in rows[2:]], [
            (i, None if i in nasal_excluded else i / 100,
             None if i in temporal_excluded else (i - 1) / 100)
            for i in roi_numbers
        ])

    def test_excluded_existing_measurements_are_omitted_and_all_excluded_is_valid(self):
        for rows in ([dict(self.measurement) for _ in range(21)], [None] * 21):
            with self.subTest(rows=rows):
                write_step4_measurement_workbook(self.path, rows, excluded_roi_indices=range(1, 22))
                self.assertEqual(
                    self._read(),
                    [IMAGEJ_HEADERS, *((index, *([None] * 7)) for index in range(1, 22))],
                )
                self._assert_only_output_remains()

    def test_rebuild_replaces_existing_workbook_including_old_exclusion_slots(self):
        write_step4_measurement_workbook(self.path, [None, self.measurement], excluded_roi_indices=(1,))
        changed = {**self.measurement, "Round": .211}

        write_step4_measurement_workbook(self.path, [changed])

        self.assertEqual(self._read(), [IMAGEJ_HEADERS, (1, *changed.values())])
        self._assert_only_output_remains()

    def test_failed_serialization_preserves_old_file_closes_writer_and_removes_temporary(self):
        write_step4_measurement_workbook(self.path, [self.measurement])
        original = self.path.read_bytes()
        workbook = Workbook()

        def fail_after_partial_write(stream):
            stream.write(b"partial workbook")
            raise OSError("The disk is full")

        with mock.patch("openpyxl.Workbook", return_value=workbook), \
                mock.patch.object(workbook, "save", side_effect=fail_after_partial_write), \
                mock.patch.object(workbook, "close", wraps=workbook.close) as close:
            with self.assertRaisesRegex(OSError, "disk is full"):
                write_step4_measurement_workbook(self.path, [self.measurement])

        close.assert_called_once_with()
        self.assertEqual(self.path.read_bytes(), original)
        self._assert_only_output_remains()

    def test_locked_destination_preserves_old_file_and_removes_temporary(self):
        write_step4_measurement_workbook(self.path, [self.measurement])
        original = self.path.read_bytes()
        replacement = {**self.measurement, "Round": .211}

        with mock.patch("aidas.services.step4_results.os.replace", side_effect=PermissionError("Excel has the file open")):
            with self.assertRaisesRegex(PermissionError, "Excel has the file open"):
                write_step4_measurement_workbook(self.path, [replacement])

        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self._read()[1][6], .149)
        self._assert_only_output_remains()

    def test_new_output_failure_leaves_no_partial_workbook(self):
        with mock.patch("aidas.services.step4_results.os.replace", side_effect=OSError("Cannot replace output")):
            with self.assertRaisesRegex(OSError, "Cannot replace output"):
                write_step4_measurement_workbook(self.path, [self.measurement])

        self.assertEqual(list(self.directory.iterdir()), [])

    def test_invalid_input_cannot_replace_existing_workbook(self):
        write_step4_measurement_workbook(self.path, [self.measurement])
        original = self.path.read_bytes()
        for rows, exclusions in (
            ([], ()),
            ([None], ()),
            ([self.measurement], (0,)),
            ([{**self.measurement, "Round": float("inf")}], ()),
        ):
            with self.subTest(rows=rows, exclusions=exclusions), self.assertRaises((TypeError, ValueError)):
                write_step4_measurement_workbook(self.path, rows, excluded_roi_indices=exclusions)
            self.assertEqual(self.path.read_bytes(), original)
            self._assert_only_output_remains()


if __name__ == "__main__":
    unittest.main()
