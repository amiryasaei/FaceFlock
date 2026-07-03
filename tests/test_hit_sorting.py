import numpy as np

from faceflock.database_manager import SearchHit
from faceflock.hit_sorting import HitSortMode, sort_hits


def _hit(path: str, sim: float, det: float) -> SearchHit:
    return SearchHit(
        image_path=path,
        similarity=sim,
        cosine_distance=0.1,
        det_score=det,
        bbox=(0, 0, 10, 10),
        face_index=0,
    )


def test_sort_by_match():
    hits = [_hit("b.jpg", 0.5, 0.9), _hit("a.jpg", 0.9, 0.5)]
    ordered = sort_hits(hits, HitSortMode.match_desc)
    assert ordered[0].similarity == 0.9
