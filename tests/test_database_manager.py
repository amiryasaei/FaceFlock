import tempfile
from pathlib import Path

import numpy as np

from faceflock.database_manager import DatabaseManager, detected_faces_to_rows
from faceflock.settings import AppConfig
from faceflock.types import DetectedFace


def _fake_cfg(root: Path) -> AppConfig:
    return AppConfig(
        similarity_threshold=0.2,
        events_dir=Path("."),
        registration_dir=Path("."),
        lancedb_dir=root,
        model_root=root / "models",
        embedding_dim=512,
        max_image_dimension=8192,
        tile_rows=2,
        tile_cols=2,
        tile_overlap_fraction=0.1,
        min_det_score=0.0,
        nms_iou_threshold=0.55,
        index_workers=1,
        face_table_name="faces_test",
        manifest_path_rel=Path("m.json"),
        image_extensions=(".png",),
    )


def test_replace_and_search_cosine():
    tmp = Path(tempfile.mkdtemp())
    cfg = _fake_cfg(tmp)
    db = DatabaseManager(cfg)
    v_self = np.ones(512, dtype=np.float32)
    v_self /= np.linalg.norm(v_self)
    faces = [
        DetectedFace(bbox_xyxy=(0, 0, 10, 10), embedding=v_self.copy(), det_score=0.99),
    ]
    img = Path(tmp / "sample.jpg")
    img.write_bytes(b"")
    rows = detected_faces_to_rows(img, faces)
    assert db.replace_image(str(img.resolve()), rows) == 1

    hits = db.search_cosine(v_self * 0.999, top_k=5, min_similarity=0.05)
    assert hits
    assert hits[0].similarity > 0.98


def test_drop_face_table_allows_recreate():
    tmp = Path(tempfile.mkdtemp())
    cfg = _fake_cfg(tmp)
    db = DatabaseManager(cfg)
    v = np.ones(512, dtype=np.float32)
    v /= np.linalg.norm(v)
    faces = [DetectedFace(bbox_xyxy=(0, 0, 10, 10), embedding=v.copy(), det_score=0.99)]
    img = tmp / "sample.jpg"
    img.write_bytes(b"")
    rows = detected_faces_to_rows(img, faces)
    assert db.replace_image(str(img.resolve()), rows) == 1
    assert db.table_exists()
    db.drop_face_table()
    assert not db.table_exists()
    assert db.replace_image(str(img.resolve()), rows) == 1
    assert db.table_exists()
