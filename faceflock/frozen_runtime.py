"""Bootstrap PyInstaller windowed builds: stdio, DLL paths, multiprocessing."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
from pathlib import Path

from faceflock.frozen_stdio import fix_frozen_stdio

_bootstrapped = False


def frozen_bundle_dll_dirs() -> list[Path]:
    """Directories that contain ONNX/OpenCV/Qt DLLs in a PyInstaller onedir bundle."""
    if not getattr(sys, "frozen", False):
        return []

    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass))

    exe_dir = Path(sys.executable).resolve().parent
    candidates.append(exe_dir)

    internal = exe_dir / "_internal"
    if internal.is_dir():
        candidates.append(internal)

    seen: set[str] = set()
    out: list[Path] = []
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def bootstrap_frozen_process() -> None:
    """
    Prepare a PyInstaller GUI process (main or spawned worker) for ONNX/multiprocessing.

    Windowed builds need:
    - non-None stdout/stderr (InsightFace/tqdm downloads)
    - Windows DLL search path for ONNX Runtime in child processes
    - multiprocessing.set_executable so spawn re-launches the bundled exe
    """
    global _bootstrapped
    if _bootstrapped:
        return
    _bootstrapped = True

    fix_frozen_stdio()

    if not getattr(sys, "frozen", False):
        return

    if sys.platform == "win32":
        mp.set_executable(sys.executable)
        path_prefix: list[str] = []
        for directory in frozen_bundle_dll_dirs():
            if not directory.is_dir():
                continue
            text = str(directory)
            path_prefix.append(text)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(text)
                except OSError:
                    pass
        if path_prefix:
            os.environ["PATH"] = os.pathsep.join(path_prefix) + os.pathsep + os.environ.get("PATH", "")
