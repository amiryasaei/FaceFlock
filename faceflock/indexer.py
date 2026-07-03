"""Recursive event scan, GPU pipeline, manifest-backed incremental indexing."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from queue import Queue
from typing import Any

from tqdm import tqdm

from faceflock.app_config_serialize import app_config_from_worker_dict, app_config_to_worker_dict
from faceflock.database_manager import DatabaseManager, detected_faces_to_rows
from faceflock.face_engine import FaceEngine, best_providers, is_gpu_available
from faceflock.settings import AppConfig, CONFIG

# ---------------------------------------------------------------------------
# Multiprocessing worker state (CPU-only path)
# ---------------------------------------------------------------------------

_WORKER_ENGINE: FaceEngine | None = None
_WORKER_CFG: AppConfig | None = None

# Sentinel object used to signal the I/O thread is finished
_IO_DONE = object()

# Save the incremental manifest every N processed images so an interrupted
# long scan (power loss, app closed mid-scan) resumes from near where it
# stopped instead of starting over. Writing the manifest is a small JSON dump —
# negligible next to per-image inference cost.
_MANIFEST_CHECKPOINT_EVERY = 250


def _checkpoint_manifest(manifest_path: Path, manifest: dict, processed: int) -> None:
    """Periodically persist scan progress; never let a checkpoint kill a scan."""
    if processed % _MANIFEST_CHECKPOINT_EVERY != 0:
        return
    try:
        save_manifest(manifest_path, manifest)
    except OSError:
        pass  # transient write failure — the final save at scan end will retry


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def _is_junk_filename(name: str) -> bool:
    """Skip OS sidecar files that look like images but aren't."""
    if name.startswith("._"):
        return True
    lowered = name.lower()
    return lowered in {"thumbs.db", "desktop.ini", ".ds_store"}


def list_event_images(events_dir: Path, extensions: tuple[str, ...]) -> list[Path]:
    """
    Recursively find image files under ``events_dir`` and ignore everything else.

    Built to point at a whole drive or a sprawling folder that mixes images
    with PDFs, Office docs, videos, archives and system files. Only files whose
    extension is in ``extensions`` are returned; every other file type is
    skipped. The walk is defensive: unreadable folders (permission denied),
    vanished files, and broken/looping symlinks are skipped rather than allowed
    to crash the scan.
    """
    paths: list[Path] = []
    root = events_dir.expanduser()
    try:
        root = root.resolve()
    except OSError:
        pass
    if not root.is_dir():
        return paths

    exts = tuple(e.lower() for e in extensions)

    def _on_walk_error(_err: OSError) -> None:
        # A directory could not be listed (permissions, transient I/O on a
        # network/external drive). Skip it and keep going.
        return None

    # followlinks=False avoids infinite loops on self-referential symlinks,
    # which are common on mounted drives and network shares.
    for dirpath, dirnames, filenames in os.walk(
        str(root), onerror=_on_walk_error, followlinks=False
    ):
        # Skip hidden/system directories in place (don't descend into them).
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if _is_junk_filename(name):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in exts:
                continue
            candidate = Path(dirpath) / name
            try:
                if not candidate.is_file():
                    continue
            except OSError:
                # e.g. broken symlink or a path we cannot stat — skip it.
                continue
            paths.append(candidate)

    paths.sort(key=lambda q: str(q).lower())
    return paths


def file_fingerprint(path: Path) -> dict[str, int]:
    st = path.stat()
    return {"mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size)}


def load_manifest(manifest_path: Path) -> dict[str, dict[str, int]]:
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        casted: dict[str, dict[str, int]] = {}
        for key, fp in data.items():
            if not isinstance(fp, dict):
                continue
            casted[str(key)] = {"mtime_ns": int(fp["mtime_ns"]), "size": int(fp["size"])}
        return casted
    except (OSError, ValueError, KeyError):
        return {}


def save_manifest(manifest_path: Path, data: dict[str, dict[str, int]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _load_index_state(state_path: Path) -> dict[str, Any]:
    """Small sidecar recording how many rows were present at the last index build."""
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_index_state(state_path: Path, data: dict[str, Any]) -> None:
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def _should_rebuild_index(row_count: int, last_indexed: int, cfg: AppConfig) -> bool:
    """
    Decide whether to (re)build the ANN index after a scan.

    Build when the table is large enough to benefit AND either it has never
    been indexed or it has grown by at least ``index_rebuild_growth`` since the
    last build. Otherwise the small unindexed delta is served by LanceDB's
    automatic brute-force pass, keeping quick scans fast.
    """
    if row_count < cfg.min_rows_for_ann_index:
        return False
    if last_indexed <= 0:
        return True  # never indexed yet
    growth = float(getattr(cfg, "index_rebuild_growth", 0.5) or 0.0)
    threshold = max(cfg.min_rows_for_ann_index, int(last_indexed * growth))
    return (row_count - last_indexed) >= threshold


# ---------------------------------------------------------------------------
# CPU multiprocessing worker (fallback when no GPU is available)
# ---------------------------------------------------------------------------

def _index_worker_count(cfg: AppConfig) -> int:
    env_raw = os.environ.get("FACEFLOCK_WORKERS")
    requested = int(env_raw if env_raw is not None else (cfg.index_workers or 0))
    if requested <= 0:
        cpu = os.cpu_count() or 1
        # Hard cap at 2 workers.
        #
        # Each worker process loads the full buffalo_l model pack (~316 MB of
        # ONNX weights) plus Python runtime overhead (~500 MB), so spawning one
        # worker per logical CPU causes catastrophic memory pressure on machines
        # with 8+ cores.  Two workers = ~1.6 GB model memory, which is safe on
        # any machine with 8 GB+ RAM and still provides meaningful parallelism
        # for I/O-bound images.
        return min(2, max(1, cpu))
    # User-supplied value: still cap at 4 as a safety net.
    return min(int(requested), 4)


def _pool_initializer(model_root_str: str, cfg_dict: dict[str, Any]) -> None:
    from faceflock.frozen_runtime import bootstrap_frozen_process

    bootstrap_frozen_process()
    global _WORKER_ENGINE, _WORKER_CFG
    _WORKER_CFG = app_config_from_worker_dict(cfg_dict)
    # CPU-only multiprocessing workers always use CPUExecutionProvider.
    _WORKER_ENGINE = FaceEngine(Path(model_root_str), providers=["CPUExecutionProvider"])


def _worker_process_image(path_str: str) -> tuple[str, Any, str | None, float]:
    assert _WORKER_ENGINE is not None and _WORKER_CFG is not None
    started = time.perf_counter()
    try:
        faces = _WORKER_ENGINE.detect_faces_in_image(Path(path_str), _WORKER_CFG)
        elapsed = time.perf_counter() - started
        if not faces:
            return path_str, faces, "no_faces", elapsed
        return path_str, faces, None, elapsed
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - started
        tb = traceback.format_exc(limit=6)
        return path_str, [], f"{exc!r}\n{tb}", elapsed


# ---------------------------------------------------------------------------
# GPU pipeline (preferred when CUDA or DirectML is available)
# ---------------------------------------------------------------------------

class _PrefetchBudget:
    """
    Caps the total bytes of decoded images held in memory at once.

    Decode threads ``acquire`` their image's byte size before handing it to the
    GPU consumer and the consumer ``release``s it after processing. This bounds
    peak memory regardless of how large individual photos are, while still
    letting several images sit ready for the GPU. A single oversized image is
    always allowed through when nothing else is in flight, so the pipeline can
    never deadlock on one huge file.
    """

    def __init__(self, max_bytes: int) -> None:
        self._max = max(1, int(max_bytes))
        self._in_flight = 0
        self._cond = threading.Condition()

    def acquire(self, nbytes: int) -> None:
        nbytes = max(0, int(nbytes))
        with self._cond:
            while self._in_flight > 0 and self._in_flight + nbytes > self._max:
                self._cond.wait()
            self._in_flight += nbytes

    def release(self, nbytes: int) -> None:
        nbytes = max(0, int(nbytes))
        with self._cond:
            self._in_flight = max(0, self._in_flight - nbytes)
            self._cond.notify_all()


def _io_loader_thread(
    path_queue: Queue,
    out_queue: Queue,
    budget: _PrefetchBudget,
) -> None:
    """
    One of several background decode threads.

    Pulls file paths from ``path_queue`` (a ``None`` sentinel signals "no more
    work"), decodes each image, reserves its memory against the shared budget,
    and pushes ``(path, bgr, nbytes)`` to the consumer. Decode failures are
    forwarded as ``bgr=None`` so the consumer records them as errors.
    """
    from faceflock.image_pipeline import imread_unicode

    while True:
        path = path_queue.get()
        if path is None:  # sentinel: this loader is done
            return
        try:
            bgr = imread_unicode(path)
        except Exception:
            bgr = None  # Consumer will record this as an error
        nbytes = int(getattr(bgr, "nbytes", 0)) if bgr is not None else 0
        budget.acquire(nbytes)
        out_queue.put((path, bgr, nbytes))


def _index_with_gpu_pipeline(
    pending: list[Path],
    engine: FaceEngine,
    db: DatabaseManager,
    manifest: dict,
    cfg: AppConfig,
    *,
    progress: bool,
    on_image_done: Callable[[str, int, float], None] | None,
    manifest_path: Path | None = None,
) -> tuple[int, int, list[str], list[str]]:
    """
    Single-process GPU indexing pipeline.

    Architecture:
      [N decode threads]  imread_unicode → out_queue (memory-budgeted)
      [Main thread]       detect_faces_from_bgr (GPU) → replace_image (LanceDB)

    Several decode threads overlap disk reads + JPEG decode with GPU inference
    so the GPU stays saturated, while a shared byte budget caps peak memory.

    Returns (processed_count, faces_written, warnings, errors).
    """
    n_threads = max(1, int(getattr(cfg, "index_io_threads", 3) or 1))
    out_queue: Queue = Queue(maxsize=max(1, cfg.index_prefetch_queue_size))
    path_queue: Queue = Queue()
    budget = _PrefetchBudget(int(getattr(cfg, "index_prefetch_budget_mb", 1024)) * 1024 * 1024)

    for path in pending:
        path_queue.put(path)
    for _ in range(n_threads):
        path_queue.put(None)  # one stop sentinel per loader

    loaders = [
        threading.Thread(
            target=_io_loader_thread,
            args=(path_queue, out_queue, budget),
            daemon=True,
            name=f"ehic-io-prefetch-{i}",
        )
        for i in range(n_threads)
    ]
    for t in loaders:
        t.start()

    # A small coordinator joins the loaders and then emits a single _IO_DONE so
    # the consumer loop has exactly one termination signal to wait for.
    def _await_loaders() -> None:
        for t in loaders:
            t.join()
        out_queue.put(_IO_DONE)

    coordinator = threading.Thread(target=_await_loaders, daemon=True, name="ehic-io-join")
    coordinator.start()

    processed = 0
    faces_written = 0
    warnings: list[str] = []
    errors: list[str] = []

    bar = tqdm(total=len(pending), disable=not progress, unit="img")

    while True:
        item = out_queue.get()
        if item is _IO_DONE:
            break

        path, bgr, nbytes = item
        ps = str(path.resolve())
        started = time.perf_counter()

        if bgr is None:
            budget.release(nbytes)
            errors.append(f"{ps}: could not load image")
            bar.update(1)
            continue

        try:
            faces = engine.detect_faces_from_bgr(bgr, cfg)
            elapsed = time.perf_counter() - started

            if not faces:
                warnings.append(f"{ps}: no_faces")

            n = db.replace_image(ps, detected_faces_to_rows(path, faces))
            faces_written += n
            manifest[ps] = file_fingerprint(path)
            processed += 1
            if manifest_path is not None:
                _checkpoint_manifest(manifest_path, manifest, processed)

            if on_image_done is not None:
                on_image_done(ps, len(faces), elapsed)

        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - started
            tb = traceback.format_exc(limit=6)
            errors.append(f"{ps}: {exc!r}\n{tb}")
            # Mark attempted so re-runs don't skip silently
            manifest[ps] = {}
        finally:
            # Free the image's reserved memory so a decode thread can proceed.
            budget.release(nbytes)

        bar.update(1)

    bar.close()
    coordinator.join(timeout=10)

    return processed, faces_written, warnings, errors


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def index_events(
    cfg: AppConfig = CONFIG,
    *,
    force_rescan: bool = False,
    progress: bool = True,
    on_image_done: Callable[[str, int, float], None] | None = None,
) -> dict[str, Any]:
    """
    Index images under cfg.events_dir into LanceDB with an on-disk incremental
    manifest.

    Execution strategy (auto-selected):
    • GPU available (CUDA/DirectML) → single-process GPU pipeline with I/O
      prefetch thread.  The GPU handles all inference; multiprocessing is
      avoided because CUDA contexts cannot safely cross process boundaries.
    • CPU only → multiprocessing pool capped at 2 workers to prevent the
      memory explosion that occurs when each worker loads its own model copy.

    After indexing, a high-recall ANN vector index (IVF_HNSW_SQ cosine) is
    (re)built on the LanceDB table when it has grown materially, so subsequent
    searches stay fast (<100 ms) without re-indexing on every quick scan.
    """
    events_dir = cfg.events_dir.expanduser().resolve()
    db = DatabaseManager(cfg)
    manifest_path = cfg.resolved_manifest_path()

    if force_rescan:
        db.drop_face_table()
        manifest: dict = {}
    else:
        manifest = load_manifest(manifest_path)

    images = list_event_images(events_dir, cfg.image_extensions)
    pending: list[Path] = []
    for path in images:
        key = str(path.resolve())
        fp = file_fingerprint(path)
        if force_rescan or manifest.get(key) != fp:
            pending.append(path)

    t0 = time.perf_counter()
    processed = 0
    faces_written_total = 0
    warnings: list[str] = []
    errors: list[str] = []
    active_provider = "CPU"
    index_built = False

    model_root = str(cfg.model_root.expanduser().resolve())

    # ----------------------------------------------------------------
    # Choose execution strategy
    #
    # We only trust a GPU once we've confirmed it actually *bound*. ONNX
    # Runtime lists CUDA whenever onnxruntime-gpu is installed, but a broken or
    # mismatched CUDA/cuDNN runtime silently falls back to CPU at session
    # creation. If we naively trusted the listing we'd run the single-process
    # GPU pipeline on the CPU — a 40k-photo crawl. So we build the engine,
    # check engine.using_gpu (the real bound provider), and fall back to the
    # capped CPU multiprocessing path if the GPU did not truly come up.
    # ----------------------------------------------------------------
    cap_gpu = is_gpu_available()
    workers_used = 1
    engine: FaceEngine | None = None
    used_gpu_pipeline = False

    if cap_gpu or len(pending) <= 1:
        engine = FaceEngine(cfg.model_root, providers=best_providers())
        # Use the GPU pipeline if a GPU genuinely bound, or for a trivially
        # small scan where spinning up worker processes isn't worth it.
        used_gpu_pipeline = engine.using_gpu or len(pending) <= 1

    if used_gpu_pipeline:
        # --- GPU (or trivially small) single-process pipeline ---
        active_provider = engine.active_provider  # real bound provider label
        processed, faces_written_total, warnings, errors = _index_with_gpu_pipeline(
            pending, engine, db, manifest, cfg,
            progress=progress,
            on_image_done=on_image_done,
            manifest_path=manifest_path,
        )

    else:
        # --- CPU multiprocessing fallback ---
        # Reached when no GPU is present, or when CUDA was listed but failed to
        # bind (engine is a CPU engine in that case).
        workers = _index_worker_count(cfg)
        workers_used = workers
        active_provider = f"CPU ({workers} workers)"
        worker_cfg = app_config_to_worker_dict(cfg)

        def consume(path_obj: Path, faces: Any, status: str | None, elapsed: float) -> None:
            nonlocal processed, faces_written_total
            processed += 1
            ps = str(path_obj.resolve())
            if status == "no_faces":
                warnings.append(f"{ps}: no_faces")
            elif status:
                errors.append(f"{ps}: {status}")
            faces_written_total += db.replace_image(ps, detected_faces_to_rows(path_obj, faces))
            manifest[str(path_obj.resolve())] = file_fingerprint(path_obj)
            _checkpoint_manifest(manifest_path, manifest, processed)
            if on_image_done is not None:
                on_image_done(ps, len(faces), elapsed)

        if workers == 1:
            # Reuse an engine already loaded above (CUDA-listed-but-CPU-bound
            # fallback); otherwise load a fresh CPU engine.
            if engine is None:
                engine = FaceEngine(cfg.model_root, providers=["CPUExecutionProvider"])
            for path in tqdm(pending, disable=not progress, unit="img"):
                started = time.perf_counter()
                try:
                    faces = engine.detect_faces_in_image(path, cfg)
                    status = None if faces else "no_faces"
                    consume(path, faces, status, time.perf_counter() - started)
                except Exception as exc:  # noqa: BLE001
                    tb = traceback.format_exc(limit=6)
                    consume(path, [], f"{exc!r}\n{tb}", time.perf_counter() - started)
        else:
            # Drop the main-process engine (if any) before spawning workers so
            # we don't hold a redundant model copy alongside the pool.
            engine = None
            paths_str = [str(p.resolve()) for p in pending]
            chunksize = max(1, len(paths_str) // (workers * 8) or 1)
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                processes=workers,
                initializer=_pool_initializer,
                initargs=(model_root, worker_cfg),
            ) as pool:
                iterator = pool.imap_unordered(_worker_process_image, paths_str, chunksize=chunksize)
                for path_str, faces, status, elapsed in tqdm(
                    iterator,
                    total=len(paths_str),
                    disable=not progress,
                    unit="img",
                ):
                    consume(Path(path_str), faces, status, elapsed)

    # ----------------------------------------------------------------
    # Prune stale manifest keys (photos deleted since last scan)
    # ----------------------------------------------------------------
    current_keys = {str(p.resolve()) for p in images}
    for stale_key in list(manifest.keys()):
        if stale_key not in current_keys:
            db.delete_image_rows(stale_key)
            manifest.pop(stale_key, None)

    cfg.lancedb_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest_path, manifest)

    # ----------------------------------------------------------------
    # Build / refresh ANN vector index for fast search
    #
    # Rebuilding the index over the whole table is expensive, so we only do it
    # when the catalogue has grown materially since the last build (or has
    # never been indexed). A normal Sunday adds a few hundred faces to a 600k
    # table — well below the growth threshold — so quick scans stay fast.
    # Rows added since the last build are still found: LanceDB searches the
    # index plus an automatic brute-force pass over the unindexed remainder.
    # ----------------------------------------------------------------
    index_state_path = (cfg.lancedb_dir / "index_state.json").resolve()
    try:
        row_count_now = db.row_count()
        state = _load_index_state(index_state_path)
        last_indexed = int(state.get("indexed_rows", 0))
        if force_rescan:
            last_indexed = 0  # full rebuild always re-indexes
        if _should_rebuild_index(row_count_now, last_indexed, cfg):
            index_built = db.build_index()
            if index_built:
                _save_index_state(index_state_path, {"indexed_rows": row_count_now})
        else:
            index_built = False
    except Exception:
        index_built = False

    # ----------------------------------------------------------------
    # Error log
    # ----------------------------------------------------------------
    elapsed_wall = time.perf_counter() - t0
    error_log_path = (cfg.lancedb_dir / "last_scan_errors.log").resolve()
    try:
        if errors:
            error_log_path.write_text(
                "FaceFlock — last scan error log\n"
                f"Provider: {active_provider}  Processed: {processed}  Errors: {len(errors)}\n\n"
                + "\n\n".join(errors),
                encoding="utf-8",
            )
        elif error_log_path.exists():
            error_log_path.unlink()
    except OSError:
        pass

    return {
        "elapsed_s": elapsed_wall,
        "images_total": len(images),
        "images_pending_start": len(pending),
        "images_processed_this_run": processed,
        "face_rows_written": faces_written_total,
        "warnings": warnings,
        "errors": errors,
        "active_provider": active_provider,
        "search_index_built": index_built,
        "error_log_path": str(error_log_path) if errors else "",
        # Keep "workers" key for backward compat with scan_summary.py
        "workers": workers_used,
    }
