"""Qt helpers to preview OpenCV BGR images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QSizePolicy

from faceflock.image_pipeline import imread_unicode


class AspectFitLabel(QLabel):
    """QLabel that rescales its pixmap to the current widget size.

    Keeps the original pixmap around so resizing the window up or down stays
    crisp without re-decoding the source image. Used for the member portrait,
    event photo, and detected-face-crop panes — on short laptop screens the
    panes need to shrink without their pixmaps overflowing into each other.
    """

    def __init__(self, *args, min_side: int = 80, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._source: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setScaledContents(False)
        self.setMinimumSize(min_side, min_side)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def setSourcePixmap(self, pixmap: QPixmap | None) -> None:
        self._source = None if pixmap is None or pixmap.isNull() else pixmap
        self._refresh()

    def clear(self) -> None:  # type: ignore[override]
        self._source = None
        super().clear()

    def hasHeightForWidth(self) -> bool:  # type: ignore[override]
        return self._source is not None and not self._source.isNull()

    def heightForWidth(self, width: int) -> int:  # type: ignore[override]
        if self._source is None or self._source.isNull() or self._source.width() <= 0:
            return super().heightForWidth(width)
        return int(width * self._source.height() / self._source.width())

    def sizeHint(self) -> QSize:  # type: ignore[override]
        if self._source is None or self._source.isNull():
            return super().sizeHint()
        return QSize(self._source.width(), self._source.height())

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._source is None or self._source.isNull():
            super().clear()
            return
        target = self.size()
        if target.width() <= 1 or target.height() <= 1:
            return
        scaled = self._source.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        super().setPixmap(scaled)


def bgr_to_pixmap(bgr: np.ndarray, max_side: int = 520) -> QPixmap:
    if bgr is None or bgr.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    side = max(h, w)
    if side > max_side and side > 0:
        scale = max_side / float(side)
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
    contiguous = np.ascontiguousarray(rgb)
    qimg = QImage(contiguous.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def load_preview_pixmap(path: Path, *, max_side: int = 520) -> QPixmap:
    bgr = imread_unicode(path)
    if bgr is None:
        return QPixmap()
    return bgr_to_pixmap(bgr, max_side=max_side)


def crop_face_bgr(bgr: np.ndarray, bbox: tuple[float, float, float, float], *, pad_frac: float = 0.12) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_frac
    py = bh * pad_frac
    ix1 = int(max(0, np.floor(x1 - px)))
    iy1 = int(max(0, np.floor(y1 - py)))
    ix2 = int(min(w, np.ceil(x2 + px)))
    iy2 = int(min(h, np.ceil(y2 + py)))
    if iy2 <= iy1 or ix2 <= ix1:
        return bgr
    return bgr[iy1:iy2, ix1:ix2]
