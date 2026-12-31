"""Recognize Windows cloud locations without reading or downloading image data."""

from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import stat


# Windows SDK winnt.h. RECALL_ON_OPEN shares its bit with FILE_ATTRIBUTE_EA
# outside directory enumeration, so do not treat that bit alone as proof.
_OFFLINE_OR_PARTIAL = stat.FILE_ATTRIBUTE_OFFLINE | 0x00400000  # RECALL_ON_DATA_ACCESS
_CLOUD_TAG = 0x9000001A
_CLOUD_TAG_MASK = 0x0000F000


def cloud_read_error(error: BaseException) -> bool:
    """Recognize provider errors even when Windows cannot return file attributes."""
    # winerror.h: provider stopped, unavailable, access failed, or timed out.
    return getattr(error, "winerror", None) in {
        362, 377, 383, 386, 387, 388, 389, 393, 395, 398, 404, 426, 475, 4350,
    }


@lru_cache(maxsize=1)
def _sync_root_query():
    """Load the optional Cloud Files API once, without caching any file state."""
    if os.name != "nt":
        return None
    try:
        query = ctypes.WinDLL("CldApi.dll", winmode=0x800).CfGetSyncRootInfoByPath
    except (OSError, AttributeError):
        return None
    query.argtypes = (ctypes.c_wchar_p, ctypes.c_int, ctypes.c_void_p,
                      ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32))
    query.restype = ctypes.c_int32
    return query


def is_cloud_path(path: str | os.PathLike) -> bool:
    """Require positive evidence, including for a fully downloaded synced file."""
    path = Path(os.path.abspath(path))
    for variable in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(variable)
        if not root:
            continue
        if path.is_relative_to(root):
            return True
        # Windows may give the picker and OneDrive different names for the
        # same folder, e.g. a short 8.3 profile name and its expanded spelling.
        if os.name == "nt" and ("~" in root or "~" in str(path)):
            try:
                if path.resolve().is_relative_to(Path(root).resolve()):
                    return True
            except (OSError, RuntimeError, ValueError):
                # Still check the offline attributes and cloud registration.
                continue
    if os.name != "nt":
        return False
    try:
        info = path.stat()
    except (OSError, ValueError) as error:
        return cloud_read_error(error)
    if (info.st_file_attributes & _OFFLINE_OR_PARTIAL
            or (info.st_reparse_tag & ~_CLOUD_TAG_MASK) == _CLOUD_TAG):
        return True

    # CfGetSyncRootInfoByPath succeeds only inside a registered sync root.
    # CF_SYNC_ROOT_INFO_BASIC (0) returns one LARGE_INTEGER, the root file ID.
    # https://learn.microsoft.com/windows/win32/api/cfapi/nf-cfapi-cfgetsyncrootinfobypath
    query = _sync_root_query()
    if query is None:
        return False
    root_id = ctypes.c_int64()
    return query(str(path), 0, ctypes.byref(root_id), ctypes.sizeof(root_id), None) == 0
