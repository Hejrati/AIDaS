"""Local import policy for Windows Cloud Files and offline placeholders."""

from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aidas.utils import cloud_storage
from aidas.utils.filesystem import find_sdb_directories


class CloudStorageTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.synced = self.folder / "Research"
        self.synced.mkdir()
        self.local = self.folder / "Research archive"
        self.local.mkdir()

    def test_only_configured_sync_roots_match_including_nested_paths(self):
        with patch.dict(os.environ, {"OneDriveCommercial": str(self.synced)}):
            self.assertTrue(cloud_storage.is_cloud_path(self.synced))
            self.assertTrue(cloud_storage.is_cloud_path(self.synced / "Desktop" / "test.E2E"))
            self.assertFalse(cloud_storage.is_cloud_path(self.local))
            for name in ("Desktop", "OneDrive", "Dropbox", "iCloud Drive"):
                folder = self.local / name
                folder.mkdir()
                self.assertFalse(cloud_storage.is_cloud_path(folder))

    @unittest.skipUnless(os.name == "nt", "Windows 8.3 paths")
    def test_short_and_long_names_identify_the_same_sync_folder(self):
        import ctypes
        from ctypes import wintypes

        folder = self.folder.resolve() / "Synced folder with spaces"
        folder.mkdir()
        get_short_path = ctypes.WinDLL("kernel32").GetShortPathNameW
        get_short_path.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        get_short_path.restype = wintypes.DWORD
        buffer = ctypes.create_unicode_buffer(32768)
        length = get_short_path(str(folder), buffer, len(buffer))
        if not 0 < length < len(buffer) or Path(buffer.value) == folder:
            self.skipTest("Short-name generation is unavailable for this folder")
        short = Path(buffer.value)
        (folder / "scan.sdb").touch()
        for root, selected in ((short, folder), (folder, short)):
            with self.subTest(root=root), patch.dict(os.environ, {"OneDrive": str(root)}):
                self.assertTrue(cloud_storage.is_cloud_path(selected))
                self.assertTrue(cloud_storage.is_cloud_path(selected / "scan.sdb"))
                self.assertFalse(cloud_storage.is_cloud_path(self.local))

    @unittest.skipUnless(os.name == "nt", "Windows Cloud Files")
    def test_registration_and_offline_attributes_are_independent_evidence(self):
        source = self.local / "image.e2e"
        info = SimpleNamespace(st_file_attributes=32, st_reparse_tag=0)
        with (patch.object(Path, "stat", return_value=info),
              patch.object(cloud_storage, "_sync_root_query") as api):
            query = api.return_value
            query.return_value = 0
            self.assertTrue(cloud_storage.is_cloud_path(source))
            self.assertEqual(query.call_args.args[:2], (str(source), 0))
            query.return_value = -1
            self.assertFalse(cloud_storage.is_cloud_path(source))
            api.return_value = None
            for attrs, tag, expected in (
                (0x1000, 0, True), (0x400000, 0, True),
                (32, 0x9000001A, True), (32, 0x9000F01A, True),
                (0x40000, 0, False), (0x400, 0xA0000003, False), (32, 0, False),
            ):
                with self.subTest(attrs=attrs, tag=tag):
                    info.st_file_attributes = attrs
                    info.st_reparse_tag = tag
                    self.assertEqual(cloud_storage.is_cloud_path(source), expected)

    def test_access_denied_is_distinct_from_a_cloud_provider_error(self):
        self.assertFalse(cloud_storage.cloud_read_error(PermissionError("Access denied")))
        error = OSError("Cloud provider stopped")
        error.winerror = 362
        self.assertTrue(cloud_storage.cloud_read_error(error))

    def test_scan_prunes_cloud_folders_and_keeps_local_siblings(self):
        (self.synced / "remote.sdb").touch()
        source = self.local / "scan.sdb"
        source.touch()
        with patch.dict(os.environ, {"OneDrive": str(self.synced)}):
            folders, errors = find_sdb_directories(self.folder)
            self.assertEqual(folders, {self.local: [source]})
            self.assertEqual(errors[0][0], self.synced)
            with patch("aidas.utils.filesystem.os.walk") as walk:
                folders, errors = find_sdb_directories(self.synced)
                self.assertFalse(folders)
                self.assertIn("local disk", errors[0][1])
                walk.assert_not_called()
