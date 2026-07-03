"""Persist events / registration / index paths for non-technical users (GUI)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def app_support_dir() -> Path:
    """Per-user folder for Church Vision data (no admin rights)."""
    if sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support" / "FaceFlock"
    elif os.name == "nt":
        appdata = os.environ.get("APPDATA")
        root = Path(appdata) / "FaceFlock" if appdata else Path.home() / "AppData" / "Roaming" / "FaceFlock"
    else:
        root = Path.home() / ".config" / "FaceFlock"
    root.mkdir(parents=True, exist_ok=True)
    return root


def paths_json_path() -> Path:
    return app_support_dir() / "folders.json"


def load_folder_settings() -> dict[str, str]:
    path = paths_json_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("events_dir", "registration_dir", "lancedb_dir", "model_root"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    return out


def save_folder_settings(settings: dict[str, str]) -> None:
    path = paths_json_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: str(Path(v).expanduser().resolve()) for k, v in settings.items() if v and str(v).strip()}
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def setup_complete_marker_path() -> Path:
    return app_support_dir() / "setup_complete"


def is_setup_complete() -> bool:
    if setup_complete_marker_path().is_file():
        return True
    # Older installs may have saved folders before the wizard marker existed.
    if load_folder_settings().get("events_dir"):
        mark_setup_complete()
        return True
    return False


def mark_setup_complete() -> None:
    setup_complete_marker_path().write_text("1", encoding="utf-8")
