"""Tests for InsightFace model bootstrap helpers."""

from __future__ import annotations

from pathlib import Path

from faceflock.model_bootstrap import (
    EXPECTED_BUFFALO_FILES,
    MIN_ONNX_FILE_BYTES,
    buffalo_model_dir,
    models_present,
)


def _write_plausible_pack(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in EXPECTED_BUFFALO_FILES:
        (model_dir / name).write_bytes(b"\0" * MIN_ONNX_FILE_BYTES)


def test_models_present_false_when_missing(tmp_path: Path) -> None:
    assert models_present(tmp_path) is False


def test_models_present_true_when_complete_pack_exists(tmp_path: Path) -> None:
    _write_plausible_pack(buffalo_model_dir(tmp_path))
    assert models_present(tmp_path) is True


def test_models_present_false_when_one_file_missing(tmp_path: Path) -> None:
    model_dir = buffalo_model_dir(tmp_path)
    _write_plausible_pack(model_dir)
    (model_dir / EXPECTED_BUFFALO_FILES[-1]).unlink()
    assert models_present(tmp_path) is False


def test_models_present_false_when_file_truncated(tmp_path: Path) -> None:
    model_dir = buffalo_model_dir(tmp_path)
    _write_plausible_pack(model_dir)
    # Simulate an interrupted download: file exists but is suspiciously small.
    (model_dir / EXPECTED_BUFFALO_FILES[0]).write_bytes(b"x")
    assert models_present(tmp_path) is False


def test_buffalo_model_dir_layout(tmp_path: Path) -> None:
    assert buffalo_model_dir(tmp_path) == tmp_path / "models" / "buffalo_l"
