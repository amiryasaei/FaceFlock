"""Serialize AppConfig for multiprocessing workers (spawn)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from faceflock.settings import AppConfig


def app_config_to_worker_dict(cfg: AppConfig) -> dict[str, Any]:
    return {
        "similarity_threshold": cfg.similarity_threshold,
        "events_dir": str(cfg.events_dir),
        "registration_dir": str(cfg.registration_dir),
        "lancedb_dir": str(cfg.lancedb_dir),
        "model_root": str(cfg.model_root),
        "embedding_dim": cfg.embedding_dim,
        "max_image_dimension": cfg.max_image_dimension,
        "tile_rows": cfg.tile_rows,
        "tile_cols": cfg.tile_cols,
        "tile_overlap_fraction": cfg.tile_overlap_fraction,
        "min_det_score": cfg.min_det_score,
        "nms_iou_threshold": cfg.nms_iou_threshold,
        "tile_skip_factor": cfg.tile_skip_factor,
        "index_workers": cfg.index_workers,
        "face_table_name": cfg.face_table_name,
        "manifest_path_rel": str(cfg.manifest_path_rel),
        "image_extensions": list(cfg.image_extensions),
    }


def app_config_from_worker_dict(d: dict[str, Any]) -> AppConfig:
    return AppConfig(
        similarity_threshold=float(d["similarity_threshold"]),
        events_dir=Path(d["events_dir"]),
        registration_dir=Path(d["registration_dir"]),
        lancedb_dir=Path(d["lancedb_dir"]),
        model_root=Path(d["model_root"]),
        embedding_dim=int(d["embedding_dim"]),
        max_image_dimension=int(d["max_image_dimension"]),
        tile_rows=int(d["tile_rows"]),
        tile_cols=int(d["tile_cols"]),
        tile_overlap_fraction=float(d["tile_overlap_fraction"]),
        min_det_score=float(d["min_det_score"]),
        nms_iou_threshold=float(d["nms_iou_threshold"]),
        tile_skip_factor=float(d.get("tile_skip_factor", 1.7)),
        index_workers=int(d["index_workers"]),
        face_table_name=str(d["face_table_name"]),
        manifest_path_rel=Path(d["manifest_path_rel"]),
        image_extensions=tuple(str(x) for x in d["image_extensions"]),
    )
