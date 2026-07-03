"""FaceEngine config-ladder tests: GPU op failures must degrade, not error out.

Reproduces the June 2026 field failure: DirectML binds fine but SCRFD's
Reshape op raises at a 1280×1280 detection window ("80070057 The parameter is
incorrect"), while 640×640 works. The engine must fall back automatically.
"""

from __future__ import annotations

import numpy as np
import pytest

import faceflock.face_engine as fe
from faceflock.settings import CONFIG


class _FakeSession:
    def __init__(self, providers: list[str]) -> None:
        self._providers = list(providers)

    def get_providers(self) -> list[str]:
        return list(self._providers)


class _FakeModel:
    def __init__(self, providers: list[str]) -> None:
        self.session = _FakeSession(providers)


def _make_fake_face_analysis(fail_when):
    """FaceAnalysis double whose get() raises when fail_when(providers, det) is True."""

    class _FakeFaceAnalysis:
        get_calls: list[tuple[str, tuple[int, int]]] = []

        def __init__(self, name, root, providers, allowed_modules=None) -> None:
            self._providers = list(providers)
            self._det_size = None
            self.det_model = _FakeModel(self._providers)

        def prepare(self, ctx_id, det_size=None, **kwargs) -> None:
            # Mirror real InsightFace: ctx_id < 0 demotes to CPU.
            if ctx_id < 0:
                self._providers = ["CPUExecutionProvider"]
                self.det_model = _FakeModel(self._providers)
            self._det_size = tuple(det_size) if det_size else None

        def get(self, bgr) -> list:
            _FakeFaceAnalysis.get_calls.append((self._providers[0], self._det_size))
            if fail_when(self._providers, self._det_size):
                raise RuntimeError("80070057 The parameter is incorrect (fake DML Reshape)")
            return []

    return _FakeFaceAnalysis


@pytest.fixture
def _no_real_models(tmp_path):
    # CONFIG is a frozen dataclass; the engine accepts model_root directly.
    return tmp_path


def test_dml_large_det_falls_back_to_mid_rung(monkeypatch, _no_real_models) -> None:
    fake = _make_fake_face_analysis(
        lambda providers, det: providers[0] == "DmlExecutionProvider"
        and det == tuple(CONFIG.det_size_gpu)
    )
    monkeypatch.setattr(fe, "FaceAnalysis", fake)
    engine = fe.FaceEngine(
        _no_real_models,
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert engine.using_gpu is True
    # Ladder: 1280 (fails) → 960 (works) — stays on GPU at the mid rung.
    assert tuple(engine._det_size) == tuple(CONFIG.det_size_gpu_mid)
    assert engine.fallback_note  # records what happened, for diagnostics


def test_dml_all_large_dets_fall_back_to_small_det(monkeypatch, _no_real_models) -> None:
    fake = _make_fake_face_analysis(
        lambda providers, det: providers[0] == "DmlExecutionProvider"
        and det in (tuple(CONFIG.det_size_gpu), tuple(CONFIG.det_size_gpu_mid))
    )
    monkeypatch.setattr(fe, "FaceAnalysis", fake)
    engine = fe.FaceEngine(
        _no_real_models,
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert engine.using_gpu is True
    assert tuple(engine._det_size) == tuple(CONFIG.det_size_cpu)
    assert engine.fallback_note


def test_dml_total_failure_falls_back_to_cpu(monkeypatch, _no_real_models) -> None:
    fake = _make_fake_face_analysis(
        lambda providers, det: providers[0] == "DmlExecutionProvider"
    )
    monkeypatch.setattr(fe, "FaceAnalysis", fake)
    engine = fe.FaceEngine(
        _no_real_models,
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert engine.using_gpu is False
    assert "CPUExecutionProvider" in engine.fallback_note


def test_healthy_gpu_keeps_large_det_no_fallback(monkeypatch, _no_real_models) -> None:
    fake = _make_fake_face_analysis(lambda providers, det: False)
    monkeypatch.setattr(fe, "FaceAnalysis", fake)
    engine = fe.FaceEngine(
        _no_real_models,
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert engine.using_gpu is True
    assert tuple(engine._det_size) == tuple(CONFIG.det_size_gpu)
    assert engine.fallback_note == ""


def test_cpu_workers_skip_warmup(monkeypatch, _no_real_models) -> None:
    fake = _make_fake_face_analysis(lambda providers, det: False)
    fake.get_calls = []
    monkeypatch.setattr(fe, "FaceAnalysis", fake)
    engine = fe.FaceEngine(_no_real_models, providers=["CPUExecutionProvider"])
    assert engine.using_gpu is False
    # No warmup inference for CPU configs — keeps worker startup fast.
    assert fake.get_calls == []
