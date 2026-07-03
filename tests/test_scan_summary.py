"""Tests for scan summary formatting."""

from __future__ import annotations

from faceflock.gui.scan_summary import format_scan_summary


def test_format_scan_summary_groups_errors() -> None:
    text = format_scan_summary(
        {
            "images_processed_this_run": 3,
            "face_rows_written": 0,
            "elapsed_s": 1.5,
            "warnings": ["a.jpg: no_faces"],
            "errors": [
                "b.jpg: RuntimeError('onnx fail')",
                "c.jpg: RuntimeError('onnx fail')",
            ],
            "workers": 4,
        }
    )
    assert "Stored faces: 0" in text
    assert "RuntimeError('onnx fail') (×2)" in text
    assert "Workers used: 4" in text
