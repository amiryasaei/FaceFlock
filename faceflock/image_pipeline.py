"""Image load, resize, tiling, and NMS for crowded high-resolution photos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterable

import cv2
import numpy as np


def _imread_pillow_bgr(path: Path) -> np.ndarray | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)
        if arr.size == 0:
            return None
        # cv2.cvtColor can return None or raise cv2.error on a broken OpenCV
        # install (missing image-codec DLLs on Windows). Fall back to a manual
        # channel swap which uses only NumPy.
        try:
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except cv2.error:
            bgr = None
        if bgr is None and arr.ndim == 3 and arr.shape[2] == 3:
            bgr = np.ascontiguousarray(arr[:, :, ::-1])
        return bgr
    except Exception:
        return None


def imread_unicode(path: Path) -> np.ndarray | None:
    """Load BGR image; works with non-ASCII paths (notably Windows).

    Returns a contiguous uint8 HxWx3 BGR array, or None if the file cannot
    be decoded by either OpenCV or Pillow.
    """
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if raw.size == 0:
        return None
    img: np.ndarray | None
    try:
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        img = _imread_pillow_bgr(path)
    if img is None:
        return None
    # Defend against unexpected shapes/dtypes — downstream code assumes
    # uint8 HxWx3 BGR. Grayscale and RGBA inputs are coerced to BGR.
    if img.dtype != np.uint8:
        try:
            img = img.astype(np.uint8, copy=False)
        except (TypeError, ValueError):
            return None
    if img.ndim == 2:
        try:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        except cv2.error:
            img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 4:
        try:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        except cv2.error:
            img = np.ascontiguousarray(img[:, :, :3])
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        return None
    return np.ascontiguousarray(img)


def clamp_max_dimension(bgr: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """
    Downscale keeping aspect ratio if the longest edge exceeds max_side.
    Returns (maybe_resized_bgr, scale) where coordinates in the returned image
    map to original / scale on the longest dimension (uniform scale factor).
    """
    if bgr is None or not hasattr(bgr, "shape") or bgr.ndim < 2:
        raise ValueError("clamp_max_dimension received an invalid image array")
    h, w = bgr.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return bgr, 1.0

    scale = max_side / float(side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    try:
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    except cv2.error as exc:
        raise RuntimeError(f"cv2.resize failed ({new_w}x{new_h}): {exc}") from exc
    if resized is None:
        raise RuntimeError(
            "cv2.resize returned None (broken OpenCV install or missing DLLs)"
        )
    return resized, scale


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """IoU for two boxes in xyxy format. a, b shape (4,)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Greedy NMS over xyxy boxes; returns original indices kept (score desc)."""
    if boxes.shape[0] == 0:
        return []
    idxs = np.argsort(scores.astype(np.float64))[::-1]
    keep: list[int] = []
    while idxs.size > 0:
        i = int(idxs[0])
        keep.append(i)
        if idxs.size == 1:
            break
        rest = idxs[1:]
        base = boxes[i]
        ious = np.array([iou_xyxy(base, boxes[j]) for j in rest], dtype=np.float64)
        idxs = rest[ious <= iou_thresh]
    return keep


@dataclass(frozen=True)
class TileSpec:
    y0: int
    x0: int
    y1: int
    x1: int


def iter_tiles(
    height: int,
    width: int,
    rows: int,
    cols: int,
    overlap_fraction: float,
) -> Generator[TileSpec, None, None]:
    """
    Overlapping grid crops. overlap_fraction grows each tile inward so faces on
    boundaries are duplicated then merged via NMS.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError("rows/cols must be positive")
    of = float(np.clip(overlap_fraction, 0.0, 0.49))

    row_h = height / rows
    col_w = width / cols
    pad_y = int(round(of * row_h))
    pad_x = int(round(of * col_w))

    for r in range(rows):
        for c in range(cols):
            y0 = max(0, int(r * row_h) - (pad_y if r > 0 else 0))
            y1 = min(height, int((r + 1) * row_h) + (pad_y if r < rows - 1 else 0))
            x0 = max(0, int(c * col_w) - (pad_x if c > 0 else 0))
            x1 = min(width, int((c + 1) * col_w) + (pad_x if c < cols - 1 else 0))
            if y1 <= y0 or x1 <= x0:
                continue
            yield TileSpec(y0=y0, x0=x0, y1=y1, x1=x1)


def bbox_translate_to_full_image(
    bbox_xyxy: Iterable[float],
    tile: TileSpec,
    scale_before_tiles: float,
) -> tuple[float, float, float, float]:
    """Map detection box from a tile crop back into original-pixel coordinates."""
    s = scale_before_tiles
    tx0, ty0 = tile.x0 / s, tile.y0 / s
    x1, y1, x2, y2 = bbox_xyxy
    return (
        tx0 + float(x1) / s,
        ty0 + float(y1) / s,
        tx0 + float(x2) / s,
        ty0 + float(y2) / s,
    )
