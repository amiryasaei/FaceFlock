"""Map member IDs to registration portraits (several file types)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from faceflock.face_engine import FaceEngine
from faceflock.settings import CONFIG, AppConfig
from faceflock.user_messages import registration_not_found_message

REGISTRATION_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".heic",
    ".heif",
    ".avif",
)


class MemberPhotoError(RuntimeError):
    """Registration photo missing or unusable."""

    pass


def _bbox_area(face) -> float:
    x1, y1, x2, y2 = face.bbox_xyxy
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


class MemberStore:
    """Source of truth: one portrait per member ID (first matching extension)."""

    def __init__(self, engine: FaceEngine, cfg: AppConfig = CONFIG) -> None:
        self._engine = engine
        self._cfg = cfg

    def registration_path(self, member_id: str) -> Path:
        safe = member_id.strip()
        if not safe:
            raise ValueError("member_id must not be empty")
        base = self._cfg.registration_dir.expanduser()
        for ext in REGISTRATION_EXTENSIONS:
            candidate = (base / f"{safe}{ext}").expanduser()
            if candidate.is_file():
                return candidate
        return (base / f"{safe}.png").expanduser()

    def embedding_for_member(self, member_id: str) -> np.ndarray:
        path = self.registration_path(member_id)
        if not path.is_file():
            raise MemberPhotoError(registration_not_found_message(member_id, path))
        faces = self._engine.detect_faces_in_image(path, self._cfg)
        if not faces:
            raise MemberPhotoError(
                f"No detectable faces in registration photo for ID {member_id!r}: {path}. "
                "Try a tighter head-and-shoulders crop or brighter lighting."
            )
        faces_sorted = sorted(faces, key=_bbox_area, reverse=True)
        return faces_sorted[0].embedding.astype(np.float32, copy=True)
