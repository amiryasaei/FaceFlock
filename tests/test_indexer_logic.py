"""Pure-logic tests for indexer.py — no GUI, GPU, or model downloads needed."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from faceflock.indexer import (
    _MANIFEST_CHECKPOINT_EVERY,
    _PrefetchBudget,
    _checkpoint_manifest,
    _index_worker_count,
    _should_rebuild_index,
    list_event_images,
    load_manifest,
)
from faceflock.settings import CONFIG


# ---------------------------------------------------------------------------
# Manifest checkpointing (crash/interruption resilience)
# ---------------------------------------------------------------------------

def test_checkpoint_saves_on_interval(tmp_path: Path) -> None:
    manifest_path = tmp_path / "indexed_files.json"
    manifest = {"a.jpg": {"mtime_ns": 1, "size": 2}}
    _checkpoint_manifest(manifest_path, manifest, _MANIFEST_CHECKPOINT_EVERY)
    assert load_manifest(manifest_path) == manifest


def test_checkpoint_skips_off_interval(tmp_path: Path) -> None:
    manifest_path = tmp_path / "indexed_files.json"
    _checkpoint_manifest(manifest_path, {"a": {"mtime_ns": 1, "size": 1}}, 1)
    assert not manifest_path.exists()


def test_checkpoint_never_raises_on_bad_path() -> None:
    # A checkpoint failure must not kill a multi-hour scan.
    bad = Path("/nonexistent-root-dir-hopefully/manifest.json")
    _checkpoint_manifest(bad, {}, _MANIFEST_CHECKPOINT_EVERY)  # no exception


# ---------------------------------------------------------------------------
# ANN index rebuild gating
# ---------------------------------------------------------------------------

def test_no_rebuild_below_min_rows() -> None:
    assert _should_rebuild_index(CONFIG.min_rows_for_ann_index - 1, 0, CONFIG) is False


def test_rebuild_when_never_indexed() -> None:
    assert _should_rebuild_index(CONFIG.min_rows_for_ann_index, 0, CONFIG) is True


def test_no_rebuild_on_small_delta() -> None:
    # 600k rows indexed; a Sunday adds 500 — far below 50% growth.
    assert _should_rebuild_index(600_500, 600_000, CONFIG) is False


def test_rebuild_on_material_growth() -> None:
    assert _should_rebuild_index(900_001, 600_000, CONFIG) is True


# ---------------------------------------------------------------------------
# Prefetch byte budget
# ---------------------------------------------------------------------------

def test_budget_allows_single_oversized_item() -> None:
    budget = _PrefetchBudget(100)
    done = threading.Event()

    def worker() -> None:
        budget.acquire(10_000)  # larger than the whole budget
        done.set()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    assert done.wait(timeout=5), "oversized item deadlocked the pipeline"
    budget.release(10_000)


def test_budget_blocks_then_releases() -> None:
    budget = _PrefetchBudget(100)
    budget.acquire(80)
    acquired_second = threading.Event()

    def worker() -> None:
        budget.acquire(80)  # must wait until the first 80 is released
        acquired_second.set()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    assert not acquired_second.wait(timeout=0.3)
    budget.release(80)
    assert acquired_second.wait(timeout=5)
    budget.release(80)


# ---------------------------------------------------------------------------
# Defensive drive walk
# ---------------------------------------------------------------------------

def test_list_event_images_filters_non_images(tmp_path: Path) -> None:
    (tmp_path / "photo.JPG").write_bytes(b"x")
    (tmp_path / "doc.pdf").write_bytes(b"x")
    (tmp_path / "video.mp4").write_bytes(b"x")
    (tmp_path / "Thumbs.db").write_bytes(b"x")
    (tmp_path / "._sidecar.jpg").write_bytes(b"x")
    hidden = tmp_path / ".hiddendir"
    hidden.mkdir()
    (hidden / "secret.jpg").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "group.png").write_bytes(b"x")

    found = list_event_images(tmp_path, CONFIG.image_extensions)
    names = sorted(p.name for p in found)
    assert names == ["group.png", "photo.JPG"]


def test_list_event_images_missing_dir_returns_empty(tmp_path: Path) -> None:
    assert list_event_images(tmp_path / "nope", CONFIG.image_extensions) == []


# ---------------------------------------------------------------------------
# Worker count safety cap
# ---------------------------------------------------------------------------

def test_worker_count_capped(monkeypatch) -> None:
    monkeypatch.delenv("FACEFLOCK_WORKERS", raising=False)
    assert _index_worker_count(CONFIG) <= 2


def test_worker_count_user_value_capped_at_4(monkeypatch) -> None:
    monkeypatch.setenv("FACEFLOCK_WORKERS", "16")
    assert _index_worker_count(CONFIG) <= 4
