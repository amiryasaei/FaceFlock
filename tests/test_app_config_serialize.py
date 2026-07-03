from pathlib import Path

from faceflock.app_config_serialize import app_config_from_worker_dict, app_config_to_worker_dict
from faceflock.settings import AppConfig


def test_app_config_roundtrip():
    cfg = AppConfig(
        similarity_threshold=0.33,
        events_dir=Path("/tmp/ev"),
        registration_dir=Path("/tmp/rg"),
        lancedb_dir=Path("/tmp/lb"),
        model_root=Path("/tmp/m"),
        embedding_dim=512,
        max_image_dimension=4096,
        tile_rows=2,
        tile_cols=2,
        tile_overlap_fraction=0.11,
        min_det_score=0.4,
        nms_iou_threshold=0.5,
        index_workers=3,
        face_table_name="t",
        manifest_path_rel=Path("x.json"),
        image_extensions=(".jpg", ".heic"),
    )
    restored = app_config_from_worker_dict(app_config_to_worker_dict(cfg))
    assert restored == cfg

