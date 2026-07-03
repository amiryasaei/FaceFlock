"""Application base paths for development vs PyInstaller frozen bundles."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    """
    Root directory for bundled resources (models, package data).

    - Frozen (PyInstaller): ``sys._MEIPASS`` (onefile temp or onedir ``_internal``).
    - Development: parent of the ``faceflock`` package (repository root).
    """
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    # faceflock/paths.py -> faceflock -> repo root
    return Path(__file__).resolve().parent.parent


def packaged_models_dir() -> Path:
    """Default bundled InsightFace root inside the frozen tree or repo."""
    return bundle_root() / "faceflock" / "models"


def default_model_root_for_runtime() -> Path:
    """Prefer bundled or dev package ``models`` dir if present and writable; else app support."""
    from faceflock.user_paths import app_support_dir

    dev_pkg_models = Path(__file__).resolve().parent / "models"
    for candidate in (packaged_models_dir(), dev_pkg_models):
        if candidate.is_dir():
            try:
                if os_access_writable(candidate):
                    return candidate
            except OSError:
                continue
    root = app_support_dir() / "models"
    root.mkdir(parents=True, exist_ok=True)
    return root


def os_access_writable(path: Path) -> bool:
    return os.access(path, os.W_OK)


def default_user_data_subdir(name: str) -> Path:
    """Writable defaults under Application Support / APPDATA when frozen."""
    from faceflock.user_paths import app_support_dir

    p = app_support_dir() / name
    p.mkdir(parents=True, exist_ok=True)
    return p
