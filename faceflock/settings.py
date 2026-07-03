"""Application configuration: thresholds, folders, indexing limits."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser() if raw else default


def _runtime_default_paths() -> tuple[Path, Path, Path, Path]:
    """
    Default folder layout: repository ``data/*`` in development; per-user
    Application Support when running from a PyInstaller build.
    """
    from faceflock.paths import (
        default_model_root_for_runtime,
        default_user_data_subdir,
        is_frozen,
    )

    here_pkg = Path(__file__).resolve().parent
    repo_root = here_pkg.parent
    if is_frozen():
        return (
            default_user_data_subdir("events"),
            default_user_data_subdir("registration"),
            default_user_data_subdir("lancedb"),
            default_model_root_for_runtime(),
        )
    return (
        repo_root / "data" / "events",
        repo_root / "data" / "registration",
        repo_root / "data" / "lancedb",
        here_pkg / "models",
    )


def _defaults() -> tuple[Path, Path, Path, Path]:
    """Lazily evaluated defaults so ``paths`` can import without cycles."""
    return _runtime_default_paths()


_DEV_EVENTS, _DEV_REG, _DEV_LANCE, _DEV_MODEL = _defaults()


@dataclass(frozen=True)
class AppConfig:
    """Bulletproof defaults; override via optional environment variables."""

    similarity_threshold: float = float(os.environ.get("FACEFLOCK_SIM_THRESHOLD", "0.45"))
    events_dir: Path = _env_path("FACEFLOCK_EVENTS", _DEV_EVENTS)
    registration_dir: Path = _env_path("FACEFLOCK_REGISTRATION", _DEV_REG)
    lancedb_dir: Path = _env_path("FACEFLOCK_LANCEDB", _DEV_LANCE)
    # InsightFace model root (contains `models/` with buffalo_*); bundle here for offline.
    model_root: Path = _env_path("FACEFLOCK_MODEL_ROOT", _DEV_MODEL)
    embedding_dim: int = 512

    max_image_dimension: int = int(os.environ.get("FACEFLOCK_MAX_IMAGE_DIM", "8192"))

    tile_rows: int = int(os.environ.get("FACEFLOCK_TILE_ROWS", "2"))
    tile_cols: int = int(os.environ.get("FACEFLOCK_TILE_COLS", "2"))
    tile_overlap_fraction: float = float(os.environ.get("FACEFLOCK_TILE_OVERLAP", "0.12"))

    min_det_score: float = float(os.environ.get("FACEFLOCK_MIN_DET_SCORE", "0.45"))
    nms_iou_threshold: float = float(os.environ.get("FACEFLOCK_NMS_IOU", "0.55"))

    index_workers: int = int(os.environ.get("FACEFLOCK_WORKERS", "0"))  # 0 → auto

    face_table_name: str = "faceflock_faces"
    manifest_path_rel: Path = Path("indexed_files.json")

    image_extensions: tuple[str, ...] = (
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".heic",
        ".heif",
        ".avif",
        ".jxl",
    )

    # ---------------------------------------------------------------------------
    # GPU / acceleration settings (Phase 1)
    # ---------------------------------------------------------------------------

    # Detection window size fed to InsightFace.
    # Larger = catches smaller faces in dense group photos.
    # GPU can handle 1280×1280 comfortably; CPU benefits from the smaller window.
    det_size_gpu: tuple[int, int] = (1280, 1280)
    # Middle rung of the GPU warmup ladder: DirectML fails SCRFD reshapes at
    # 1280 on some GPUs but may handle 960; tried automatically before 640.
    det_size_gpu_mid: tuple[int, int] = (960, 960)
    det_size_cpu: tuple[int, int] = (640, 640)

    # Adaptive tiling: skip the 2×2 tile passes when the image's longest side
    # is at most this multiple of the detection window — at that size the
    # full-frame pass already sees faces at near-native resolution and tiles
    # would just re-detect blurry upscales (4 wasted inferences per photo).
    tile_skip_factor: float = float(os.environ.get("FACEFLOCK_TILE_SKIP_FACTOR", "1.7"))

    # How many decoded images the I/O prefetch threads may buffer ahead of the
    # GPU (a hard count cap). The real memory limiter is the byte budget below.
    index_prefetch_queue_size: int = int(os.environ.get("FACEFLOCK_PREFETCH", "8"))

    # Number of background decode threads that feed the GPU during indexing.
    # A single decode thread cannot keep a fast GPU saturated because JPEG
    # decode is CPU-bound; 2-3 threads overlap disk reads + decode + inference.
    index_io_threads: int = int(os.environ.get("FACEFLOCK_IO_THREADS", "3"))

    # Hard ceiling on the total bytes of decoded images held in flight (queued
    # or being processed) during the GPU pipeline. Bounds peak memory no matter
    # how large individual photos are, so the app stays safe on 8 GB laptops.
    index_prefetch_budget_mb: int = int(os.environ.get("FACEFLOCK_PREFETCH_MB", "1024"))

    # Minimum rows in the face table before an ANN vector index is worthwhile.
    # Below this threshold LanceDB brute-force is already sub-millisecond.
    min_rows_for_ann_index: int = 256

    # Vector index type. IVF_HNSW_SQ gives high recall and fast search; unlike
    # the previous default (IVF_PQ) it does not aggressively compress vectors,
    # so a member's photos are far less likely to be silently missed.
    ann_index_type: str = os.environ.get("FACEFLOCK_INDEX_TYPE", "IVF_HNSW_SQ")

    # Search-time recall controls. nprobes = how many index partitions to scan;
    # refine_factor = re-rank this many ANN candidates with exact distances.
    # Higher = better recall, slightly slower (still well under 100 ms here).
    search_nprobes: int = int(os.environ.get("FACEFLOCK_NPROBES", "32"))
    search_refine_factor: int = int(os.environ.get("FACEFLOCK_REFINE", "10"))

    # Only rebuild the (expensive) full ANN index when the table has grown by at
    # least this fraction since the last build. A normal Sunday adds a few
    # hundred faces to a 600k table — far below this — so quick scans stay fast;
    # newly added rows are still found via LanceDB's automatic unindexed scan.
    index_rebuild_growth: float = float(os.environ.get("FACEFLOCK_REBUILD_GROWTH", "0.5"))

    def resolved_manifest_path(self) -> Path:
        return (self.lancedb_dir / self.manifest_path_rel).resolve()


CONFIG = AppConfig()
