"""R library selection and expressions shared by Step 3 setup and processing."""

from __future__ import annotations

import os
from pathlib import Path


def package_library(configured: str | Path | None) -> Path:
    """Preserve custom paths and migrate the old AppData default without writing."""
    if configured:
        configured_path = Path(configured)
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            return configured_path
        legacy_path = Path(local_app_data) / "AIDaS" / "R-packages"
        try:
            if configured_path.resolve() != legacy_path.resolve():
                return configured_path
        except OSError:
            return configured_path

    home = Path.home()
    documents = home / "Documents"
    if documents.is_dir():
        return documents / "AIDaS" / "R-packages"
    return home / "AIDaS_R_packages"


def r_string(value: str | Path) -> str:
    """Quote a package name or file path using R's forward-slash convention."""
    return "'" + str(value).replace("\\", "/").replace("'", "\\'") + "'"


def package_check_expression(library: Path, package_name: str) -> str:
    """Return the standalone availability check used around a package install."""
    return (
        f".libPaths(c({r_string(library.resolve())}, .libPaths())); "
        f"if (requireNamespace({r_string(package_name)}, quietly=TRUE)) "
        "quit(status=0) else quit(status=1)"
    )
