"""Fix None stdout/stderr in PyInstaller windowed (console=False) builds on Windows."""

from __future__ import annotations

import io
import sys
from typing import TextIO

_devnull_out: TextIO | None = None
_devnull_err: TextIO | None = None


class _NullWriter(io.TextIOBase):
    """Minimal text stream for libraries (e.g. tqdm) that call write/flush on stderr."""

    def write(self, s: str) -> int:  # type: ignore[override]
        return len(s) if s else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def fix_frozen_stdio() -> None:
    """
    PyInstaller GUI builds set sys.stdout/stderr to None. InsightFace downloads use
    tqdm and print(), which crash with ``'NoneType' object has no attribute 'write'``.
    """
    global _devnull_out, _devnull_err

    if sys.stdout is None:
        try:
            import os

            _devnull_out = open(os.devnull, "w", encoding="utf-8", errors="replace")
            sys.stdout = _devnull_out
        except OSError:
            sys.stdout = _NullWriter()  # type: ignore[assignment]

    if sys.stderr is None:
        try:
            import os

            _devnull_err = open(os.devnull, "w", encoding="utf-8", errors="replace")
            sys.stderr = _devnull_err
        except OSError:
            sys.stderr = _NullWriter()  # type: ignore[assignment]
