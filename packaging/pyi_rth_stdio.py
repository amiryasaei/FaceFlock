"""PyInstaller runtime hook: run before application imports (console=False builds)."""

from __future__ import annotations

import io
import os
import sys


class _NullWriter(io.TextIOBase):
    def write(self, s: str) -> int:  # type: ignore[override]
        return len(s) if s else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def _fix_stdio() -> None:
    if sys.stdout is None:
        try:
            sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
        except OSError:
            sys.stdout = _NullWriter()  # type: ignore[assignment]
    if sys.stderr is None:
        try:
            sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")
        except OSError:
            sys.stderr = _NullWriter()  # type: ignore[assignment]


_fix_stdio()
