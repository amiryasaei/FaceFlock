"""Tests for PyInstaller frozen-process bootstrap."""

from __future__ import annotations

import sys
from pathlib import Path

from faceflock.frozen_runtime import bootstrap_frozen_process, frozen_bundle_dll_dirs


def test_frozen_bundle_dll_dirs_empty_when_not_frozen(monkeypatch) -> None:
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert frozen_bundle_dll_dirs() == []


def test_frozen_bundle_dll_dirs_includes_meipass_and_internal(monkeypatch, tmp_path: Path) -> None:
    internal = tmp_path / "_internal"
    internal.mkdir()
    fake_exe = tmp_path / "FaceFlock.exe"
    fake_exe.write_bytes(b"")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe), raising=False)

    dirs = frozen_bundle_dll_dirs()
    assert internal in dirs
    assert tmp_path in dirs


def test_bootstrap_is_idempotent(monkeypatch) -> None:
    monkeypatch.delattr(sys, "frozen", raising=False)
    bootstrap_frozen_process()
    bootstrap_frozen_process()
