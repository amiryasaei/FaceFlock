"""Shared types for detection and indexing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectedFace:
    """Single face extracted from an event photo."""

    bbox_xyxy: tuple[float, float, float, float]
    embedding: np.ndarray  # shape (512,) float32, L2-normalized
    det_score: float
