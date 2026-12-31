"""Filesystem helpers shared by batch directory scanners."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Callable

from aidas.utils.cloud_storage import is_cloud_path


DirectoryScanError = tuple[Path, str]
MAX_SCAN_SUBFOLDERS = 500


class DirectoryScanLimitExceeded(ValueError):
    """A complete batch scan exceeded its accepted subfolder budget."""

    def __init__(self, limit: int | None = None):
        self.limit = MAX_SCAN_SUBFOLDERS if limit is None else limit
        super().__init__(
            "The selected folder contains too many subfolders and exceeds the "
            f"limit of {self.limit}. Please select another folder."
        )


def walk_unique_directories(
    root: str | os.PathLike,
    *,
    onerror: Callable[[OSError], None] | None = None,
    followlinks: bool = False,
    cancel_event=None,
):
    """Walk each physical directory once, including across Windows junctions.

    Keep ``os.walk``'s mutable, top-down directory list so callers can sort or
    prune branches. Canonical paths and file IDs prevent linked folders from
    revisiting an ancestor or duplicating a previously scanned branch, without
    limiting the depth of legitimate nested results.
    """
    seen_paths = set()
    seen_ids = set()
    identities = {}

    def cancelled():
        return cancel_event is not None and cancel_event.is_set()

    def identity(path):
        key = os.fspath(path)
        if key in identities:
            return identities[key]
        try:
            canonical = os.path.normcase(os.path.realpath(path))
        except (OSError, RuntimeError):
            canonical = os.path.normcase(os.path.abspath(path))
        try:
            status = os.stat(path)
        except OSError:
            file_id = None
        else:
            # Some filesystems do not supply a usable inode/file ID.
            file_id = (status.st_dev, status.st_ino) if status.st_ino else None
        identities[key] = canonical, file_id
        return identities[key]

    def visited(path):
        canonical, file_id = identity(path)
        return canonical in seen_paths or (file_id is not None and file_id in seen_ids)

    def prune_visited(directory, subdirectories):
        remaining = []
        for name in subdirectories:
            if cancelled():
                return False
            if not visited(os.path.join(directory, name)):
                remaining.append(name)
        subdirectories[:] = remaining
        return True

    if cancelled():
        return
    options = {"followlinks": True} if followlinks else {}
    for directory, subdirectories, filenames in os.walk(root, topdown=True, onerror=onerror, **options):
        if cancelled():
            return
        canonical, file_id = identity(directory)
        if canonical in seen_paths or (file_id is not None and file_id in seen_ids):
            subdirectories.clear()
            continue
        seen_paths.add(canonical)
        if file_id is not None:
            seen_ids.add(file_id)
        if not prune_visited(directory, subdirectories):
            return
        yield directory, subdirectories, filenames
        # A caller may have changed the branch list while consuming this row.
        if cancelled() or not prune_visited(directory, subdirectories):
            return


def walk_bounded_directories(
    root: str | os.PathLike,
    *,
    onerror: Callable[[OSError], None] | None = None,
    followlinks: bool = False,
    cancel_event=None,
    max_subfolders: int | None = None,
):
    """Walk a complete batch tree, rejecting more than 500 unique subfolders.

    The selected root is free. Physical aliases and cycles count once; nested
    descendants have no separate depth cap. Cancellation stops without raising.
    Consumers must finish this walk before accepting its collected batch rows.
    """
    limit = MAX_SCAN_SUBFOLDERS if max_subfolders is None else max_subfolders
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("The subfolder limit must be a nonnegative integer.")
    for subfolders, row in enumerate(walk_unique_directories(
        root, onerror=onerror, followlinks=followlinks, cancel_event=cancel_event,
    )):
        if cancel_event is not None and cancel_event.is_set():
            return
        if subfolders > limit:
            raise DirectoryScanLimitExceeded(limit)
        yield row


def normalize_path_input(value: str | os.PathLike) -> str:
    """Accept paths typed or pasted from a file manager's Copy as path action."""
    text = os.fspath(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    return os.path.expandvars(os.path.expanduser(text))


def existing_directory(value: str | os.PathLike | None) -> Path | None:
    """Resolve a folder address without accepting an empty path as cwd."""
    if value is None:
        return None
    try:
        text = normalize_path_input(value)
        if text:
            path = Path(text)
            if path.is_dir():
                return path.resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        pass
    return None


def find_candidate_directories(
    root: str | os.PathLike,
    required_name_groups: Iterable[Iterable[str]],
    *,
    cancel_event=None,
) -> tuple[list[Path], int, list[DirectoryScanError]]:
    """Prefilter batch inputs using filenames already returned by os.walk.

    Each group contains alternative filenames; every group must match. Callers
    retain their existing file/type, pair, and freshness checks. No results are
    cached between scans. Oversized trees are rejected before rows are returned.
    """
    root = Path(root)
    groups = tuple({name.lower() for name in group} for group in required_name_groups)
    candidates = []
    errors = []
    scanned = 0

    def record_error(exc):
        errors.append((Path(exc.filename) if exc.filename else root, str(exc)))

    for folder, dirnames, filenames in walk_bounded_directories(
        root, onerror=record_error, cancel_event=cancel_event,
    ):
        dirnames.sort(key=str.lower)
        scanned += 1
        names = {name.lower() for name in filenames}
        if all(names.intersection(group) for group in groups):
            candidates.append(Path(folder))
    return ([] if cancel_event is not None and cancel_event.is_set() else candidates), scanned, errors


def find_sdb_directories(
    root: str | os.PathLike,
    *,
    cancel_event=None,
    on_match: Callable[[Path, list[str]], None] | None = None,
) -> tuple[dict[Path, list[Path]], list[DirectoryScanError]]:
    """Return folders below *root* that directly contain ``.sdb`` files.

    The selected root is included when it contains SDB files itself. File and
    directory ordering is deterministic and case-insensitive so the result can
    be used directly by the Step 1 work-queue browser. If supplied, on_match
    receives the folder and all filenames from the same walk for prefiltering.
    """

    root = Path(root)
    matches: dict[Path, list[Path]] = {}
    errors: list[DirectoryScanError] = []

    def record_error(exc: OSError) -> None:
        path = Path(exc.filename) if exc.filename else root
        errors.append((path, str(exc)))

    def local_folder(path: Path) -> bool:
        if is_cloud_path(path):
            errors.append((path, "Cloud storage. Copy this folder to a local disk outside synced folders."))
            return False
        return True

    if cancel_event is not None and cancel_event.is_set():
        return {}, []
    if not local_folder(root):
        return {}, errors
    for folder, dirnames, filenames in walk_bounded_directories(
        root, onerror=record_error, cancel_event=cancel_event,
    ):
        # Prune nested sync roots before os.walk lists their contents.
        local = []
        for name in dirnames:
            if cancel_event is not None and cancel_event.is_set():
                return {}, []
            if local_folder(Path(folder) / name):
                local.append(name)
        dirnames[:] = sorted(local, key=str.lower)
        sdb_names = sorted(
            (name for name in filenames if name.lower().endswith(".sdb")),
            key=str.lower,
        )
        if sdb_names:
            directory = Path(folder)
            matches[directory] = [directory / name for name in sdb_names]
            if on_match is not None:
                on_match(directory, filenames)

    return ({} if cancel_event is not None and cancel_event.is_set() else matches), errors


def walk_accessible_directories(
    root: str | os.PathLike,
    *,
    cancel_event=None,
) -> tuple[list[Path], list[DirectoryScanError]]:
    """Return readable directories below *root* while recording skipped branches.

    ``os.walk`` continues with sibling directories after its ``onerror``
    callback runs.  Keeping the errors as data lets background scanners finish
    normally and lets the Tk UI display one warning on the main thread.
    """

    root = Path(root)
    directories: list[Path] = []
    errors: list[DirectoryScanError] = []

    def record_error(exc: OSError) -> None:
        path = Path(exc.filename) if exc.filename else root
        errors.append((path, str(exc)))

    for folder, dirnames, _filenames in walk_bounded_directories(
        root, onerror=record_error, cancel_event=cancel_event,
    ):
        dirnames.sort(key=str.lower)
        directories.append(Path(folder))

    return ([] if cancel_event is not None and cancel_event.is_set() else directories), errors


def skipped_directories_warning(errors: list[DirectoryScanError], *, limit: int = 5) -> str:
    """Format a concise warning for directories omitted from a scan."""

    unique: list[DirectoryScanError] = []
    seen: set[str] = set()
    for path, reason in errors:
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        unique.append((Path(path), reason))

    lines = [
        f"Skipped {len(unique)} folder(s) that could not be opened. The rest of the scan completed.",
        "",
    ]
    lines.extend(f"- {path}: {reason}" for path, reason in unique[:limit])
    if len(unique) > limit:
        lines.append(f"- ...and {len(unique) - limit} more")
    return "\n".join(lines)
