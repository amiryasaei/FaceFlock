"""Parse capture-like dates from filenames; fall back to filesystem time."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


# Order matters: first match wins.
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(20\d{2})(\d{2})(\d{2})"), "%Y%m%d"),  # 20240214
    (re.compile(r"(20\d{2})[-_/](\d{1,2})[-_/](\d{1,2})"), "ymd_parts"),
    (re.compile(r"(\d{1,2})[-_/](\d{1,2})[-_/](20\d{2})"), "mdy_parts"),
]


def parse_date_from_filename(path: Path) -> datetime | None:
    """Best-effort date from filename stem or full name."""
    for text in (path.stem, path.name):
        for rx, kind in _PATTERNS:
            m = rx.search(text)
            if not m:
                continue
            try:
                if kind == "%Y%m%d":
                    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    return datetime(y, mo, d)
                if kind == "ymd_parts":
                    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    return datetime(y, mo, d)
                if kind == "mdy_parts":
                    mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    return datetime(y, mo, d)
            except ValueError:
                continue
    return None


def sort_timestamp_for_path(path: Path) -> float:
    """Seconds since epoch for sorting: parsed date at midnight, else mtime."""
    dt = parse_date_from_filename(path)
    if dt is not None:
        return dt.timestamp()
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0
