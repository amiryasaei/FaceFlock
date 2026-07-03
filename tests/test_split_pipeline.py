"""Tests for the detect-once/embed-once pipeline and adaptive tiling.

Verifies the optimization contract: every unique face is embedded exactly
once (not once per detection pass), small images skip tile passes, and the
legacy path still works when InsightFace internals are unavailable.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import faceflock.face_engine as fe
from faceflock.settings import CONFIG


# ---------------------------------------------------------------------------
# Fakes: a detector that "finds" one face everywhere, and a recognizer that
# counts how many times it is asked to embed.
# ---------------------------------------------------------------------------

class _FakeDetModel:
    """Reports one face near the top-left of whatever ROI it is given."""

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, roi, max_num=0, metric="default"):
        self.calls += 1
        h, w = roi.shape[:2]
        size = min(80.0, w / 4.0, h / 4.0)
        bbox = np.array([[10.0, 10.0, 10.0 + size, 10.0 + size, 0.9]])
        kps = np.array(
            [[[20.0, 30.0], [40.0, 30.0], [30.0, 45.0], [22.0, 60.0], [38.0, 60.0]]]
        )
        return bbox, kps


class _FakeRecModel:
    def __init__(self) -> None:
        self.embed_calls = 0

    def get(self, img, face):
        self.embed_calls += 1
        face.embedding = np.ones(512, dtype=np.float32)
        return face.embedding


def _make_engine(det_size=(640, 640)):
    """A FaceEngine with fake internals, bypassing real model loading."""
    engine = fe.FaceEngine.__new__(fe.FaceEngine)
    engine._det_size = det_size
    engine._providers = ["CPUExecutionProvider"]
    engine._bound_providers = ["CPUExecutionProvider"]
    engine.fallback_note = ""
    det = _FakeDetModel()
    rec = _FakeRecModel()
    app = types.SimpleNamespace(det_model=det, models={"recognition": rec})
    engine._app = app
    return engine, det, rec


@pytest.fixture(autouse=True)
def _fake_insightface_common(monkeypatch):
    """Provide insightface.app.common.Face when running against stubs."""
    try:
        from insightface.app.common import Face  # noqa: F401
        yield
        return
    except ImportError:
        pass

    class Face(dict):  # minimal stand-in: attribute <-> key access
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

    mod = types.ModuleType("insightface.app.common")
    mod.Face = Face
    monkeypatch.setitem(sys.modules, "insightface.app.common", mod)
    yield


# ---------------------------------------------------------------------------
# Embed-once contract
# ---------------------------------------------------------------------------

def test_large_image_runs_tiles_but_embeds_once() -> None:
    engine, det, rec = _make_engine()
    # Large image → full frame + 4 tiles = 5 detection passes. The same
    # (overlapping) face from multiple passes must collapse to ONE embedding.
    big = np.zeros((2000, 3000, 3), dtype=np.uint8)
    faces = engine.detect_faces_from_bgr(big, CONFIG)
    assert det.calls == 5
    assert rec.embed_calls == len(faces)
    assert rec.embed_calls < 5  # strictly fewer embeddings than detections


def test_small_image_skips_tiles() -> None:
    engine, det, rec = _make_engine()
    small = np.zeros((700, 900, 3), dtype=np.uint8)  # ≤ 640 × 1.7 = 1088
    faces = engine.detect_faces_from_bgr(small, CONFIG)
    assert det.calls == 1  # full frame only — no tile passes
    assert len(faces) == 1
    assert rec.embed_calls == 1


def test_tile_threshold_scales_with_det_size() -> None:
    engine, det, _ = _make_engine(det_size=(1280, 1280))
    img = np.zeros((1500, 2000, 3), dtype=np.uint8)  # ≤ 1280 × 1.7 = 2176
    engine.detect_faces_from_bgr(img, CONFIG)
    assert det.calls == 1  # bigger window → tiling kicks in later


def test_bboxes_returned_in_original_coordinates() -> None:
    engine, _, _ = _make_engine()
    img = np.zeros((700, 900, 3), dtype=np.uint8)
    faces = engine.detect_faces_from_bgr(img, CONFIG)
    x1, y1, x2, y2 = faces[0].bbox_xyxy
    assert 0 <= x1 < x2 <= 900
    assert 0 <= y1 < y2 <= 700


# ---------------------------------------------------------------------------
# Legacy fallback
# ---------------------------------------------------------------------------

def test_falls_back_to_legacy_without_split_support() -> None:
    engine, _, _ = _make_engine()

    class _LegacyOnlyApp:
        def get(self, bgr):
            return []  # legacy path runs but finds nothing

    engine._app = _LegacyOnlyApp()  # no det_model / models dict
    img = np.zeros((700, 900, 3), dtype=np.uint8)
    assert engine.detect_faces_from_bgr(img, CONFIG) == []


def test_falls_back_to_legacy_when_detector_has_no_landmarks() -> None:
    engine, det, rec = _make_engine()

    def detect_no_kps(roi, max_num=0, metric="default"):
        bbox = np.array([[10.0, 10.0, 60.0, 60.0, 0.9]])
        return bbox, None

    det.detect = detect_no_kps
    legacy_used = {"n": 0}

    def fake_legacy(resized, scale, cfg):
        legacy_used["n"] += 1
        return []

    engine._detect_faces_legacy = fake_legacy
    img = np.zeros((700, 900, 3), dtype=np.uint8)
    assert engine.detect_faces_from_bgr(img, CONFIG) == []
    assert legacy_used["n"] == 1
    assert rec.embed_calls == 0
