"""Copy and export helpers shared by GUI and CLI."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class CollisionPolicy(str, Enum):
    skip = "skip"
    overwrite = "overwrite"
    rename = "rename"


@dataclass(frozen=True)
class CopyResult:
    source: Path
    destination: Path | None
    status: str  # copied, skipped, overwritten


def unique_destination(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    n = 1
    while True:
        candidate = parent / f"{stem}_{n}{suffix}"
        if not candidate.exists():
            return candidate
        n += 1


def copy_file_to_dir(src: Path, dest_dir: Path, policy: CollisionPolicy) -> CopyResult:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    existed = dest.exists()
    if existed:
        if policy == CollisionPolicy.skip:
            return CopyResult(source=src, destination=None, status="skipped_exists")
        if policy == CollisionPolicy.rename:
            dest = unique_destination(dest)
        elif policy == CollisionPolicy.overwrite:
            pass
    shutil.copy2(src, dest)
    if existed and policy == CollisionPolicy.overwrite and dest.name == src.name:
        return CopyResult(source=src, destination=dest, status="overwritten")
    return CopyResult(source=src, destination=dest, status="copied")
