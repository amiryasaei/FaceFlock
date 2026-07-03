# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller packaging for FaceFlock (Windows + macOS).

Generate the Windows icon before building::

    python scripts/png_to_ico.py

Build (from repo root, on the OS you target)::

    pip install -r requirements-dev.txt
    python scripts/png_to_ico.py   # Windows only
    pyinstaller pyinstaller.spec

For a full Windows volunteer installer, use ``scripts/build_windows_release.ps1``.

``Analysis``, ``PYZ``, ``EXE``, ``COLLECT``, and ``BUNDLE`` are provided by PyInstaller when this spec runs.
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

block_cipher = None

_ROOT = Path(SPECPATH).resolve()  # type: ignore[name-defined]
_GUI_ASSETS = _ROOT / "faceflock" / "gui" / "assets"
_ICON = _ROOT / "packaging" / "FaceFlock.ico"

extra_datas = []
if _GUI_ASSETS.is_dir() and any(_GUI_ASSETS.iterdir()):
    extra_datas.append((str(_GUI_ASSETS), "faceflock/gui/assets"))

# ---------------------------------------------------------------------------
# Bundle ONNX Runtime's native execution-provider DLLs.
#
# onnxruntime ships its providers as native libraries in onnxruntime/capi/
# (e.g. DirectML.dll, onnxruntime_providers_shared.dll,
# onnxruntime_providers_directml.dll / _cuda.dll). A plain "onnxruntime"
# hiddenimport does NOT copy these, so the frozen app would only expose
# CPUExecutionProvider — and the GPU badge would read "CPU only" even on a real
# GPU machine. Collecting them explicitly is what makes GPU acceleration work
# in the packaged build (DirectML on Windows, etc.).
# ---------------------------------------------------------------------------
_ort_binaries = collect_dynamic_libs("onnxruntime")
extra_datas += collect_data_files("onnxruntime")

_exe_icon = str(_ICON) if _ICON.is_file() else None

a = Analysis(
    ["faceflock/__main__.py"],
    pathex=[str(_ROOT)],
    binaries=_ort_binaries,
    datas=extra_datas,
    hiddenimports=[
        "insightface",
        "insightface.app",
        "insightface.data",
        "insightface.model_zoo",
        "insightface.utils.download",
        "onnxruntime",
        "lancedb",
        "pandas",
        "pyarrow",
        "cv2",
        "PIL",
        "pillow_heif",
        "requests",
        "multiprocessing.spawn",
        "multiprocessing.popen_spawn_win32",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[
        str(_ROOT / "packaging" / "pyi_rth_stdio.py"),
        str(_ROOT / "packaging" / "pyi_rth_win32_dll.py"),
    ],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FaceFlock",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=_exe_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="FaceFlock",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="FaceFlock.app",
        bundle_identifier="org.ehicvision.desktop",
        icon=str(_ROOT / "faceflock" / "gui" / "assets" / "church_logo.png")
        if (_ROOT / "faceflock" / "gui" / "assets" / "church_logo.png").is_file()
        else None,
    )
