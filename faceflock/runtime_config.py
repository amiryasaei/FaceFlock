"""Merge environment-based CONFIG with GUI-saved folder paths."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from faceflock.settings import CONFIG, AppConfig
from faceflock.user_paths import load_folder_settings


def resolved_config() -> AppConfig:
    """
    Effective config: FACEFLOCK_* env wins; otherwise JSON from Application Support;
    otherwise package defaults.
    """
    saved = load_folder_settings()
    if not saved:
        return CONFIG

    kw: dict = {}
    if not os.environ.get("FACEFLOCK_EVENTS") and saved.get("events_dir"):
        kw["events_dir"] = Path(saved["events_dir"]).expanduser()
    if not os.environ.get("FACEFLOCK_REGISTRATION") and saved.get("registration_dir"):
        kw["registration_dir"] = Path(saved["registration_dir"]).expanduser()
    if not os.environ.get("FACEFLOCK_LANCEDB") and saved.get("lancedb_dir"):
        kw["lancedb_dir"] = Path(saved["lancedb_dir"]).expanduser()
    if not os.environ.get("FACEFLOCK_MODEL_ROOT") and saved.get("model_root"):
        kw["model_root"] = Path(saved["model_root"]).expanduser()

    return replace(CONFIG, **kw) if kw else CONFIG
