"""PyInstaller runtime hook: Windows DLL search path for ONNX/OpenCV in all processes."""

from __future__ import annotations

import os
import sys
from pathlib import Path

if getattr(sys, "frozen", False) and sys.platform == "win32":
    _dirs: list[str] = []
    _meipass = getattr(sys, "_MEIPASS", None)
    if _meipass:
        _dirs.append(_meipass)
    _exe_dir = Path(sys.executable).resolve().parent
    _dirs.append(str(_exe_dir))
    _internal = _exe_dir / "_internal"
    if _internal.is_dir():
        _dirs.append(str(_internal))

    _prefix: list[str] = []
    for _d in _dirs:
        if os.path.isdir(_d):
            _prefix.append(_d)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(_d)
                except OSError:
                    pass
    if _prefix:
        os.environ["PATH"] = os.pathsep.join(_prefix) + os.pathsep + os.environ.get("PATH", "")
