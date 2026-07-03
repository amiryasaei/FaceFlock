import numpy as np

from faceflock.face_engine import cosine_similarity_from_lance_distance
from faceflock.image_pipeline import TileSpec, bbox_translate_to_full_image, iou_xyxy, iter_tiles, nms_xyxy


def test_iou_overlap():
    a = np.array([0, 0, 2, 2], dtype=np.float64)
    b = np.array([1, 1, 3, 3], dtype=np.float64)
    inter = 1.0
    union = 4 + 4 - 1
    assert abs(iou_xyxy(a, b) - inter / union) < 1e-9


def test_nms_keeps_highest():
    boxes = np.array(
        [
            [0, 0, 10, 10],
            [1, 1, 11, 11],
            [50, 50, 60, 60],
        ],
        dtype=np.float64,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float64)
    keep = nms_xyxy(boxes, scores, 0.5)
    assert 0 in keep
    assert 2 in keep


def test_tile_grid_count():
    tiles = list(iter_tiles(400, 600, 2, 2, 0.12))
    assert len(tiles) == 4


def test_bbox_translate_scales_back():
    tile = TileSpec(y0=10, x0=20, y1=110, x1=120)
    box = (5.0, 5.0, 15.0, 15.0)
    scale = 0.5  # image was downscaled to half size
    fx1, fy1, fx2, fy2 = bbox_translate_to_full_image(box, tile, scale)
    assert abs(fx1 - (20 + 5) / scale) < 1e-6
    assert abs(fy1 - (10 + 5) / scale) < 1e-6


def test_cosine_distance_to_similarity_bounds():
    assert cosine_similarity_from_lance_distance(0.0) == 1.0
    assert cosine_similarity_from_lance_distance(1.0) == 0.0
    assert 0.0 <= cosine_similarity_from_lance_distance(-0.05) <= 1.0
