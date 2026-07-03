"""Root-level re-export so `from config import CONFIG` works from the repo root."""

from faceflock.settings import AppConfig, CONFIG

__all__ = ["AppConfig", "CONFIG"]
