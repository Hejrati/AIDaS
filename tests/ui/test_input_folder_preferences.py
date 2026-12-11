from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from aidas.core.config import Config
from aidas.steps.step1_resize_raw import Step1Frame
from aidas.steps.step2_annotate import Step2Frame


class InputFolderPreferencesTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.original = self.directory / "default"
        self.selected = self.directory / "last selected"
        self.original.mkdir()
        self.selected.mkdir()
        config_dir = self.directory / "config"
        self.enterContext(mock.patch.object(Config, "CONFIG_DIR", config_dir))
        self.enterContext(mock.patch.object(Config, "CONFIG_FILE", config_dir / "preferences.json"))

    def test_step1_restores_its_saved_search_root_and_handles_missing_folders(self):
        self.enterContext(mock.patch("aidas.steps.step1_resize_raw.SDB_DEFAULT_DIR", str(self.original)))
        frame = Step1Frame.__new__(Step1Frame)
        frame.preferences = Config()
        frame.sdb_dir_var = mock.Mock()
        frame.refresh_sdb_list = mock.Mock()
        self.assertEqual(frame._initial_sdb_dir(), str(self.original))
        frame.sdb_dir_var.get.return_value = frame._initial_sdb_dir()

        with mock.patch("aidas.steps.step1_resize_raw.filedialog.askdirectory", return_value=str(self.selected)):
            frame._browse_sdb_dir()
        frame.refresh_sdb_list.assert_called_once_with(preview_first=True)

        reopened = Step1Frame.__new__(Step1Frame)
        reopened.preferences = Config()
        self.assertEqual(reopened._initial_sdb_dir(), str(self.selected))
        self.selected.rmdir()
        self.assertEqual(reopened._initial_sdb_dir(), str(self.original))

    def test_step2_restores_its_last_selection_and_keeps_it_on_cancel(self):
        frame = Step2Frame.__new__(Step2Frame)
        frame._segmenter_running = False
        frame.aidas_model_path = str(self.directory / "model.onnx")
        Path(frame.aidas_model_path).touch()
        frame._default_batch_initial_dir = lambda: str(self.original)
        frame._open_step2_batch_segmentation_panel = mock.Mock()
        frame.preferences = Config()

        with mock.patch("aidas.steps.step2_annotate.filedialog.askdirectory") as picker:
            picker.return_value = str(self.selected)
            frame._open_batch_segmentation_scanner()
            self.assertEqual(picker.call_args.kwargs["initialdir"], str(self.original))
            frame._open_step2_batch_segmentation_panel.assert_called_once_with(str(self.selected))

            frame.preferences = Config()
            picker.return_value = ""
            frame._open_step2_batch_segmentation_panel.reset_mock()
            frame._open_batch_segmentation_scanner()
            self.assertEqual(picker.call_args.kwargs["initialdir"], str(self.selected))
            frame._open_step2_batch_segmentation_panel.assert_not_called()
            self.assertEqual(Config().get("step2_last_segmentation_folder"), str(self.selected))
            self.assertIsNone(Config().get("sdb_dir"))

            self.selected.rmdir()
            frame._open_batch_segmentation_scanner()
            self.assertEqual(picker.call_args.kwargs["initialdir"], str(self.original))
