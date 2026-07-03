#!/usr/bin/env python3
"""
Smoke-test Buffalo_L detection + tiling on a single image (offline).

Usage (from repo root):
  PYTHONPATH=. python scripts/verify_face_sample.py --image path/to/photo.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from faceflock.face_engine import FaceEngine
from faceflock.settings import CONFIG


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify InsightFace detection on one image")
    parser.add_argument("--image", type=Path, required=True, help="Path to a JPEG/PNG event photo")
    parser.add_argument("--model-root", type=Path, default=None, help="Override CONFIG.model_root")
    args = parser.parse_args()

    image = args.image.expanduser().resolve()
    if not image.is_file():
        print(f"Image not found: {image}", file=sys.stderr)
        return 1

    root = args.model_root or CONFIG.model_root
    print(f"Loading FaceEngine (buffalo_l, CPU) from {root.resolve()} …")
    t0 = time.perf_counter()
    engine = FaceEngine(root)
    faces = engine.detect_faces_in_image(image, CONFIG)
    dt = time.perf_counter() - t0

    print(f"Faces detected: {len(faces)} in {dt:.2f}s")
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face.bbox_xyxy
        emb = face.embedding
        print(
            f"  #{i}: score={face.det_score:.3f} bbox=({x1:.1f},{y1:.1f})-({x2:.1f},{y2:.1f}) "
            f"emb_norm={float((emb * emb).sum() ** 0.5):.4f}"
        )

    if not faces:
        print(
            "No faces found. Try a brighter photo, lower FACEFLOCK_MIN_DET_SCORE, "
            "or confirm models downloaded under the model root.",
            file=sys.stderr,
        )
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
