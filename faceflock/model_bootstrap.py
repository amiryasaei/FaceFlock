"""Ensure InsightFace buffalo_l models are present (download on first use)."""

from __future__ import annotations

import shutil
from pathlib import Path

BUFFALO_PACK = "buffalo_l"

# We only load detection + recognition out of the buffalo_l pack.
# Requiring these two on disk is enough to know the app can scan.
EXPECTED_BUFFALO_FILES: tuple[str, ...] = (
    "det_10g.onnx",      # detection
    "w600k_r50.onnx",    # recognition
)

# A healthy buffalo_l pack is ~280 MB. Any individual file under this threshold
# is almost certainly a truncated download.
MIN_ONNX_FILE_BYTES = 256 * 1024  # 256 KiB


def buffalo_model_dir(model_root: Path) -> Path:
    """Directory where InsightFace stores buffalo_l ONNX files."""
    return Path(model_root).expanduser().resolve() / "models" / BUFFALO_PACK


def _missing_or_truncated(model_dir: Path) -> list[str]:
    issues: list[str] = []
    if not model_dir.is_dir():
        return [f"missing directory: {model_dir}"]
    for name in EXPECTED_BUFFALO_FILES:
        f = model_dir / name
        if not f.is_file():
            issues.append(f"missing: {name}")
            continue
        try:
            size = f.stat().st_size
        except OSError as exc:
            issues.append(f"unreadable: {name} ({exc})")
            continue
        if size < MIN_ONNX_FILE_BYTES:
            issues.append(f"truncated: {name} ({size} bytes)")
    return issues


def models_present(model_root: Path) -> bool:
    """True only when all five buffalo_l ONNX files exist and look complete."""
    return not _missing_or_truncated(buffalo_model_dir(model_root))


def ensure_models(model_root: Path) -> None:
    """
    Load FaceAnalysis once; InsightFace downloads buffalo_l into model_root if missing.

    A partial pack on disk is deleted and re-downloaded — otherwise InsightFace
    happily loads a broken pipeline that fails at first inference with a
    NoneType error that's nearly impossible to diagnose.

    Raises on network, disk, or configuration errors.
    """
    from faceflock.frozen_runtime import bootstrap_frozen_process

    bootstrap_frozen_process()

    root = Path(model_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    model_dir = buffalo_model_dir(root)
    issues = _missing_or_truncated(model_dir)
    if issues and model_dir.is_dir():
        # If files exist at all but the set is incomplete, wipe and redownload.
        if any(not issue.startswith("missing directory") for issue in issues):
            shutil.rmtree(model_dir, ignore_errors=True)

    from insightface.app import FaceAnalysis

    # Match FaceEngine: only load the modules we use, so prepare() never
    # touches the 3D-landmark model that crashes on some Windows builds.
    app = FaceAnalysis(
        name=BUFFALO_PACK,
        root=str(root),
        providers=["CPUExecutionProvider"],
        allowed_modules=["detection", "recognition"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))

    remaining = _missing_or_truncated(buffalo_model_dir(root))
    if remaining:
        details = "; ".join(remaining)
        raise RuntimeError(
            "AI face models could not be downloaded or saved.\n"
            f"Issues: {details}\n"
            f"Model folder: {buffalo_model_dir(root)}\n"
            "Delete that folder and run the app again on a stable internet "
            "connection to retry the download."
        )
