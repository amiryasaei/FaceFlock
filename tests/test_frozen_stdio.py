"""Tests for frozen-app stdout/stderr shim."""

from __future__ import annotations

import sys

from faceflock.frozen_stdio import fix_frozen_stdio


def test_fix_frozen_stdio_replaces_none_streams(monkeypatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    fix_frozen_stdio()
    assert sys.stdout is not None
    assert sys.stderr is not None
    assert sys.stdout.write("ok") == 2
    assert sys.stderr.write("") == 0
