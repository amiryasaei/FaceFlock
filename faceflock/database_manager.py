"""LanceDB persistence: face embeddings, incremental updates, cosine search."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import lancedb as ldb
import numpy as np
import pandas as pd

from faceflock.face_engine import cosine_similarity_from_lance_distance
from faceflock.settings import CONFIG, AppConfig


def _sql_str(value: str) -> str:
    """Escape a string literal for LanceDB filter expressions."""
    return "'" + value.replace("'", "''") + "'"


@dataclass(frozen=True)
class SearchHit:
    image_path: str
    similarity: float
    cosine_distance: float
    det_score: float
    bbox: tuple[float, float, float, float]
    face_index: int


class DatabaseManager:
    """Local LanceDB table for event face embeddings (offline only)."""

    def __init__(self, cfg: AppConfig = CONFIG) -> None:
        self._cfg = cfg
        self._db_dir = cfg.lancedb_dir.expanduser().resolve()
        self._db_dir.mkdir(parents=True, exist_ok=True)
        self._db = ldb.connect(str(self._db_dir))
        self._table = cfg.face_table_name

    def table_exists(self) -> bool:
        lister = getattr(self._db, "list_tables", None)
        if callable(lister):
            page = lister()
            name_list = getattr(page, "tables", page)
            if not isinstance(name_list, (list, tuple, set)):
                name_list = []
        else:
            name_list = self._db.table_names()
        return self._table in name_list

    def open_table(self):
        if not self.table_exists():
            raise FileNotFoundError(f"Lance table {self._table!r} not found under {self._db_dir}")
        return self._db.open_table(self._table)

    def create_table_from_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            raise ValueError("Cannot create an empty table without a schema seed row")
        if self.table_exists():
            raise RuntimeError(f"Table {self._table!r} already exists")
        df = pd.DataFrame(rows)
        self._db.create_table(self._table, data=df, mode="create")

    def drop_face_table(self) -> None:
        """Remove the embeddings table entirely (full rebuild)."""
        if not self.table_exists():
            return
        dropper = getattr(self._db, "drop_table", None)
        if callable(dropper):
            dropper(self._table)
            return
        raise RuntimeError("Cannot drop Lance table on this LanceDB version; delete the catalogue folder instead.")

    def delete_image_rows(self, image_path_resolved: str) -> None:
        if not self.table_exists():
            return
        tbl = self._db.open_table(self._table)
        tbl.delete(f"image_path = {_sql_str(image_path_resolved)}")

    def add_rows(self, rows: Iterable[dict[str, Any]]) -> int:
        batch = list(rows)
        if not batch:
            return 0
        df = pd.DataFrame(batch)
        if not self.table_exists():
            self._db.create_table(self._table, data=df, mode="create")
            return len(batch)
        tbl = self._db.open_table(self._table)
        tbl.add(df)
        return len(batch)

    def replace_image(self, image_path_resolved: str, rows: list[dict[str, Any]]) -> int:
        """Remove any prior embeddings for this file, then insert fresh rows."""
        self.delete_image_rows(image_path_resolved)
        return self.add_rows(rows)

    def row_count(self) -> int:
        """Return total number of face embedding rows in the table."""
        if not self.table_exists():
            return 0
        try:
            return self.open_table().count_rows()
        except Exception:
            return 0

    def build_index(self) -> bool:
        """
        Build (or replace) an ANN vector index for fast cosine similarity search.

        Without this index every search does a brute-force scan over all rows
        (slow at 100k+ faces). With it, search latency drops to <100 ms regardless
        of catalogue size.

        LanceDB's IVF_PQ index requires at least ``min_rows_for_ann_index`` rows
        (default 256). For smaller tables the brute-force path is already fast
        enough; this method skips silently in that case.

        Returns True if the index was created, False if skipped or failed.
        """
        if not self.table_exists():
            return False

        count = self.row_count()
        if count < self._cfg.min_rows_for_ann_index:
            return False  # Table too small; brute-force is already sub-ms

        index_type = getattr(self._cfg, "ann_index_type", "IVF_HNSW_SQ")
        try:
            tbl = self.open_table()
            # replace=True overwrites any existing index so incremental scans
            # always have a fresh, accurate index. index_type defaults to a
            # high-recall HNSW + scalar-quantization index rather than the lossy
            # IVF_PQ default, so true matches are not silently dropped.
            try:
                tbl.create_index(metric="cosine", index_type=index_type, replace=True)
            except TypeError:
                # Older LanceDB without the index_type kwarg.
                tbl.create_index(metric="cosine", replace=True)
            return True
        except Exception:
            # Index creation is non-fatal: search still works via brute-force.
            return False

    def _run_search(self, tbl, vec: np.ndarray, limit: int) -> list[dict]:
        """
        Execute the vector query with recall controls applied when possible.

        nprobes / refine_factor only apply when an ANN index exists; on a small
        brute-force table they are unnecessary and some LanceDB builds reject
        them, so we degrade gracefully to a plain query.
        """
        nprobes = int(getattr(self._cfg, "search_nprobes", 0) or 0)
        refine = int(getattr(self._cfg, "search_refine_factor", 0) or 0)
        q = tbl.search(vec).distance_type("cosine")
        try:
            tuned = q
            if nprobes > 0:
                tuned = tuned.nprobes(nprobes)
            if refine > 0:
                tuned = tuned.refine_factor(refine)
            return tuned.limit(limit).to_list()
        except Exception:
            # Fall back to an untuned query (e.g. brute-force / unindexed table).
            return tbl.search(vec).distance_type("cosine").limit(limit).to_list()

    def search_cosine(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 50,
        min_similarity: float | None = None,
        overfetch: int = 5,
    ) -> list[SearchHit]:
        if not self.table_exists():
            return []
        tbl = self._db.open_table(self._table)
        vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        limit = max(top_k * overfetch, top_k)
        raw = self._run_search(tbl, vec, int(limit))

        thresh = float(self._cfg.similarity_threshold if min_similarity is None else min_similarity)

        hits: list[SearchHit] = []
        for row in raw:
            dist = float(row["_distance"])
            sim = cosine_similarity_from_lance_distance(dist)
            if sim < thresh:
                continue
            bbox = (
                float(row["bbox_x1"]),
                float(row["bbox_y1"]),
                float(row["bbox_x2"]),
                float(row["bbox_y2"]),
            )
            hits.append(
                SearchHit(
                    image_path=str(row["image_path"]),
                    similarity=sim,
                    cosine_distance=dist,
                    det_score=float(row["det_score"]),
                    bbox=bbox,
                    face_index=int(row["face_index"]),
                )
            )
            if len(hits) >= top_k:
                break

        return hits


def detected_faces_to_rows(image_path: Path, faces) -> list[dict[str, Any]]:
    """Convert detections into LanceDB-compatible dict rows."""
    ps = str(image_path.resolve())
    rows: list[dict[str, Any]] = []
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face.bbox_xyxy
        rows.append(
            {
                "image_path": ps,
                "bbox_x1": float(x1),
                "bbox_y1": float(y1),
                "bbox_x2": float(x2),
                "bbox_y2": float(y2),
                "det_score": float(face.det_score),
                "face_index": int(i),
                "vector": face.embedding.astype(np.float32).tolist(),
            }
        )
    return rows
