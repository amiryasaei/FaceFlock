"""Sorting search hits for GUI and CLI."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from faceflock.database_manager import SearchHit
from faceflock.filename_dates import sort_timestamp_for_path


class HitSortMode(str, Enum):
    match_desc = "match_desc"
    det_score_desc = "det_score_desc"
    date_desc = "date_desc"
    date_asc = "date_asc"
    filename_asc = "filename_asc"


def sort_hits(hits: list[SearchHit], mode: HitSortMode) -> list[SearchHit]:
    if mode == HitSortMode.match_desc:
        return sorted(
            hits,
            key=lambda h: (-h.similarity, -h.det_score, Path(h.image_path).name.lower()),
        )
    if mode == HitSortMode.det_score_desc:
        return sorted(
            hits,
            key=lambda h: (-h.det_score, -h.similarity, Path(h.image_path).name.lower()),
        )
    if mode == HitSortMode.date_desc:
        return sorted(
            hits,
            key=lambda h: (-sort_timestamp_for_path(Path(h.image_path)), -h.similarity),
        )
    if mode == HitSortMode.date_asc:
        return sorted(
            hits,
            key=lambda h: (sort_timestamp_for_path(Path(h.image_path)), -h.similarity),
        )
    if mode == HitSortMode.filename_asc:
        return sorted(hits, key=lambda h: Path(h.image_path).name.lower())
    return list(hits)
