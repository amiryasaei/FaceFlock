"""InsightFace Buffalo_L wrapper — auto-selects CUDA > DirectML > CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from insightface.app import FaceAnalysis

from faceflock.image_pipeline import (
    TileSpec,
    bbox_translate_to_full_image,
    clamp_max_dimension,
    imread_unicode,
    iter_tiles,
    nms_xyxy,
)
from faceflock.settings import AppConfig, CONFIG
from faceflock.types import DetectedFace


# ---------------------------------------------------------------------------
# Provider helpers
# ---------------------------------------------------------------------------

def get_available_providers() -> list[str]:
    """Return all ONNX Runtime execution providers available on this machine."""
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]


def is_gpu_available() -> bool:
    """True if CUDA or DirectML GPU acceleration is detected on this machine."""
    providers = get_available_providers()
    return (
        "CUDAExecutionProvider" in providers
        or "DmlExecutionProvider" in providers
    )


def best_providers() -> list[str]:
    """
    Auto-select the optimal execution provider chain.

    Priority: NVIDIA CUDA → Intel/AMD DirectML → CPU.
    The chain always ends with CPUExecutionProvider as a guaranteed fallback
    so ONNX Runtime never raises on missing hardware.
    """
    providers = get_available_providers()
    if "CUDAExecutionProvider" in providers:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "DmlExecutionProvider" in providers:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def gpu_diagnostics_report(engine: "FaceEngine | None" = None) -> str:
    """
    Plain-text diagnostics for the support workflow ("read me what it says").

    Lists the ONNX Runtime version, every provider it reports as available,
    and — when a FaceEngine has been loaded — the provider the live session
    actually bound to. If the packaged app shows CPU-only on a GPU machine,
    this tells us over the phone whether the GPU provider is missing from the
    install (packaging problem) or present but failing to bind (driver
    problem), without a rebuild.
    """
    lines: list[str] = []
    try:
        import onnxruntime as ort
        lines.append(f"ONNX Runtime version: {ort.__version__}")
        lines.append(f"ONNX Runtime location: {Path(ort.__file__).parent}")
    except Exception as exc:
        lines.append(f"ONNX Runtime FAILED TO IMPORT: {exc!r}")

    available = get_available_providers()
    lines.append("Available providers:")
    for p in available:
        lines.append(f"  - {p}")
    if not any(p in available for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
        lines.append(
            "No GPU provider is installed in this copy of the app. "
            "On a GPU machine this means the installer was built without "
            "GPU support — reinstall from a build that passed the "
            "DirectML check."
        )

    if engine is not None:
        lines.append(f"Active (bound) provider: {engine.active_provider}")
        det = getattr(engine, "_det_size", None)
        if det:
            lines.append(f"Detection window: {det[0]}×{det[1]}")
        note = getattr(engine, "fallback_note", "")
        if note:
            lines.append(f"Note: engine fell back — {note}")
    else:
        lines.append(
            "Active provider: not loaded yet — run a scan or search first."
        )
    return "\n".join(lines)


def provider_display_name(providers: list[str]) -> str:
    """Human-readable label for the first (active) execution provider."""
    first = providers[0] if providers else "CPUExecutionProvider"
    return {
        "CUDAExecutionProvider": "NVIDIA CUDA (GPU)",
        "DmlExecutionProvider":  "DirectML (GPU)",
        "CPUExecutionProvider":  "CPU only",
    }.get(first, first)


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _l2_normalize(embedding: np.ndarray) -> np.ndarray:
    emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(emb) + np.float32(1e-12)
    return emb / n


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class FaceEngine:
    """
    Face detection + recognition using Buffalo_L.

    Automatically selects the best available execution provider
    (CUDA > DirectML > CPU) and scales the detection window accordingly.
    A single instance should be created at app startup and reused across
    all searches and scans — model loading takes 1–3 s and should not
    happen on every operation.
    """

    def __init__(
        self,
        model_root: Path | None = None,
        providers: list[str] | None = None,
        det_size: tuple[int, int] | None = None,
    ) -> None:
        root = Path(model_root or CONFIG.model_root).resolve()
        root.mkdir(parents=True, exist_ok=True)

        requested = providers if providers is not None else best_providers()
        requested_gpu = requested[0] != "CPUExecutionProvider"
        self.fallback_note: str = ""

        # Candidate (providers, det_size) configurations, best first.
        #
        # Why a ladder instead of a single config: a GPU provider can *bind*
        # successfully and still fail at inference time on specific ops.
        # Real example (June 2026, Intel Arc + DirectML): SCRFD's Reshape_223
        # fails with DML at a 1280×1280 detection window ("80070057 The
        # parameter is incorrect") but works at 640×640 — a known
        # InsightFace-on-DirectML limitation. Without this ladder, every image
        # in a scan errors out. The warmup inference below proves each config
        # end-to-end before we commit to it; tiling (2×2) compensates for the
        # smaller detection window, so recall stays high.
        candidates: list[tuple[list[str], tuple[int, int]]] = []
        if det_size is not None:
            candidates.append((list(requested), det_size))
        elif requested_gpu:
            seen: set[tuple[int, int]] = set()
            for ds in (CONFIG.det_size_gpu, CONFIG.det_size_gpu_mid, CONFIG.det_size_cpu):
                t = (int(ds[0]), int(ds[1]))
                if t not in seen:
                    seen.add(t)
                    candidates.append((list(requested), t))
        else:
            candidates.append((list(requested), CONFIG.det_size_cpu))
        # Final safety net: plain CPU. Slow but always works.
        if requested_gpu:
            candidates.append((["CPUExecutionProvider"], CONFIG.det_size_cpu))

        last_error: Exception | None = None
        for i, (cand_providers, cand_det) in enumerate(candidates):
            try:
                self._app = self._load_app(root, cand_providers, cand_det)
                # Only GPU configs need a warmup proof: CPU inference of the
                # buffalo models has no known op failures, and skipping warmup
                # keeps CPU worker startup fast.
                if cand_providers[0] != "CPUExecutionProvider":
                    self._warmup(cand_det)
                self._providers = cand_providers
                self._det_size = cand_det
                if i > 0:
                    first = candidates[0]
                    self.fallback_note = (
                        f"requested {first[0][0]} @ {first[1][0]}×{first[1][1]} failed "
                        f"({last_error!r}); using {cand_providers[0]} @ "
                        f"{cand_det[0]}×{cand_det[1]}"
                    )
                break
            except Exception as exc:  # noqa: BLE001 — try the next rung
                last_error = exc
        else:
            raise RuntimeError(
                "could not initialise the AI face engine with any provider "
                f"configuration (last error: {last_error!r})"
            )

        # The providers we *requested* are not necessarily the ones ONNX Runtime
        # actually bound. onnxruntime-gpu lists CUDAExecutionProvider whenever
        # the package imports, but if the CUDA/cuDNN runtime is missing or a
        # mismatched version, ORT silently falls back to CPU at session
        # creation. We read the providers the live session is *really* using so
        # the rest of the app (pipeline choice, status badge) reflects reality
        # rather than a hopeful guess.
        self._bound_providers = self._read_bound_providers()

    def _load_app(
        self,
        root: Path,
        providers: list[str],
        det_size: tuple[int, int],
    ) -> FaceAnalysis:
        """Build a FaceAnalysis bound to ``providers`` at ``det_size``."""
        using_gpu = providers[0] != "CPUExecutionProvider"
        # Load ONLY detection + recognition.
        # The buffalo_l pack also ships 3D landmark, 2D landmark, and gender/age
        # models — none used here. The 3D landmark is known to crash on some
        # Windows builds. Limiting modules avoids it and makes inference faster.
        app = FaceAnalysis(
            name="buffalo_l",
            root=str(root),
            providers=list(providers),
            allowed_modules=["detection", "recognition"],
        )
        # ctx_id semantics in InsightFace (scrfd.py / arcface_onnx.py):
        #   ctx_id < 0  → prepare() calls session.set_providers(['CPUExecutionProvider']),
        #                 ACTIVELY DEMOTING an already-bound GPU session to CPU.
        #   ctx_id >= 0 → prepare() leaves the session's providers exactly as
        #                 constructed (the value is only meaningful for CUDA
        #                 device selection, where 0 = first GPU).
        # So we must pass 0 whenever we requested a GPU provider, and -1 only
        # when we intend CPU. Passing -1 unconditionally was the bug that made
        # the app silently run every scan on CPU despite a working DirectML
        # install (badge showed GPU at startup, then "CPU only" after the
        # session's real binding was read post-demotion).
        app.prepare(ctx_id=0 if using_gpu else -1, det_size=det_size)
        return app

    def _warmup(self, det_size: tuple[int, int]) -> None:
        """
        Prove the loaded pipeline can actually run inference.

        A blank frame exercises the detection model end-to-end (the op that
        breaks on DirectML at large det sizes lives in detection). Raises the
        underlying ORT exception on failure so __init__ falls back to the
        next configuration rung.
        """
        dummy = np.zeros((int(det_size[1]), int(det_size[0]), 3), dtype=np.uint8)
        self._app.get(dummy)

        # Also prove the recognition model: a blank frame yields no detections,
        # so app.get() above never touches it. Embed one synthetic face (the
        # standard ArcFace 112×112 landmark template) so a GPU op failure in
        # recognition also triggers the fallback ladder instead of erroring on
        # every real face mid-scan.
        rec = None
        models = getattr(self._app, "models", None)
        if isinstance(models, dict):
            rec = models.get("recognition")
        if rec is not None:
            try:
                from insightface.app.common import Face
            except ImportError:
                return  # test stubs / very old insightface — skip rec warmup
            template_kps = np.array(
                [
                    [38.2946, 51.6963],
                    [73.5318, 51.5014],
                    [56.0252, 71.7366],
                    [41.5493, 92.3655],
                    [70.7299, 92.2041],
                ],
                dtype=np.float32,
            )
            face = Face(
                bbox=np.array([0.0, 0.0, 112.0, 112.0], dtype=np.float32),
                kps=template_kps,
                det_score=0.99,
            )
            rec.get(dummy, face)  # raises on a broken GPU rec session

    def _read_bound_providers(self) -> list[str]:
        """Providers the loaded ONNX session is actually running on."""
        try:
            model = getattr(self._app, "det_model", None)
            session = getattr(model, "session", None)
            if session is not None:
                bound = list(session.get_providers())
                if bound:
                    return bound
        except Exception:
            pass
        return list(self._providers)

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def embedding_dim(self) -> int:
        return CONFIG.embedding_dim

    @property
    def active_provider(self) -> str:
        """Human-readable label for the provider actually in use."""
        return provider_display_name(self._bound_providers)

    @property
    def using_gpu(self) -> bool:
        """True only if a GPU provider actually bound (not merely listed)."""
        first = self._bound_providers[0] if self._bound_providers else "CPUExecutionProvider"
        return first != "CPUExecutionProvider"

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def embed_from_bgr(self, bgr: np.ndarray) -> list:
        """Raw InsightFace results for a single BGR image array."""
        if bgr is None or bgr.size == 0:
            return []
        try:
            return self._app.get(bgr)
        except AttributeError as exc:
            raise RuntimeError(
                "InsightFace inference failed — the AI model pack looks "
                "incomplete or corrupt. Close the app, delete the "
                "buffalo_l folder under your model directory, and run a "
                f"scan again to re-download it. (underlying error: {exc!r})"
            ) from exc

    # -- split pipeline (fast path) ------------------------------------

    def _supports_split_pipeline(self) -> bool:
        """
        True when detection and recognition can be driven separately.

        The split pipeline (detect everywhere → NMS → embed each unique face
        once) avoids InsightFace's get() embedding the same face in every
        pass it appears in (full frame + 1-2 tiles → 2-3 embeddings thrown
        away per face). Recognition dominates the cost on group photos, so
        deduplicating before embedding roughly halves per-image time.
        """
        det = getattr(self._app, "det_model", None)
        models = getattr(self._app, "models", None)
        rec = models.get("recognition") if isinstance(models, dict) else None
        return callable(getattr(det, "detect", None)) and rec is not None

    def _should_tile(self, resized: np.ndarray, cfg: AppConfig) -> bool:
        """
        Adaptive tiling: tiles only pay off when the image is meaningfully
        larger than the detection window. Below the threshold the full-frame
        pass already sees faces at near-native resolution, and the 4 tile
        passes would just re-detect upscaled blur.
        """
        longest = max(resized.shape[:2])
        factor = float(getattr(cfg, "tile_skip_factor", 1.7) or 0.0)
        if factor <= 0.0:
            return True  # feature disabled — always tile (old behavior)
        return longest > int(self._det_size[0] * factor)

    def detect_faces_from_bgr(
        self,
        bgr: np.ndarray,
        cfg: AppConfig = CONFIG,
    ) -> list[DetectedFace]:
        """
        Run full-frame (+ tiled, when worthwhile) detection on a decoded BGR
        array, then embed each unique face exactly once.

        Falls back to the legacy detect+embed-per-pass flow when the
        InsightFace internals needed for the split pipeline aren't available.
        """
        if bgr is None or bgr.size == 0:
            return []

        resized, scale = clamp_max_dimension(bgr, cfg.max_image_dimension)

        if not self._supports_split_pipeline():
            return self._detect_faces_legacy(resized, scale, cfg)

        # ---- pass 1..n: detection only, coords in *resized-image* space ----
        det_model = self._app.det_model
        cand_boxes: list[np.ndarray] = []   # xyxy in resized coords
        cand_kps: list[np.ndarray] = []     # 5×2 landmarks in resized coords
        cand_scores: list[float] = []
        kps_missing = False

        def collect(roi: np.ndarray, dx: float, dy: float) -> None:
            nonlocal kps_missing
            bboxes, kpss = det_model.detect(roi, max_num=0, metric="default")
            if bboxes is None:
                return
            for k in range(bboxes.shape[0]):
                score = float(bboxes[k, 4])
                if score < cfg.min_det_score:
                    continue
                bb = bboxes[k, :4].astype(np.float64).copy()
                bb[0] += dx
                bb[2] += dx
                bb[1] += dy
                bb[3] += dy
                if kpss is None:
                    kps_missing = True
                    return
                kp = kpss[k].astype(np.float64).copy()
                kp[:, 0] += dx
                kp[:, 1] += dy
                cand_boxes.append(bb)
                cand_kps.append(kp)
                cand_scores.append(score)

        collect(resized, 0.0, 0.0)
        if not kps_missing and self._should_tile(resized, cfg):
            h, w = resized.shape[:2]
            for tile in iter_tiles(h, w, cfg.tile_rows, cfg.tile_cols, cfg.tile_overlap_fraction):
                roi = resized[tile.y0 : tile.y1, tile.x0 : tile.x1]
                if roi.size == 0:
                    continue
                collect(roi, float(tile.x0), float(tile.y0))
                if kps_missing:
                    break

        if kps_missing:
            # Detector returned no landmarks (unexpected for det_10g) — the
            # recognizer needs them for alignment, so use the legacy flow.
            return self._detect_faces_legacy(resized, scale, cfg)

        if not cand_boxes:
            return []

        # ---- NMS in resized coords, then embed each survivor ONCE ----
        bx = np.stack(cand_boxes, axis=0)
        sc = np.asarray(cand_scores, dtype=np.float64)
        keep = nms_xyxy(bx, sc, cfg.nms_iou_threshold)

        rec_model = self._app.models["recognition"]
        from insightface.app.common import Face

        out: list[DetectedFace] = []
        for idx in keep:
            face = Face(
                bbox=bx[idx].astype(np.float32),
                kps=cand_kps[idx].astype(np.float32),
                det_score=np.float32(sc[idx]),
            )
            rec_model.get(resized, face)  # aligns via kps, sets face.embedding
            out.append(
                DetectedFace(
                    # map back to original-image coordinates for previews/crops
                    bbox_xyxy=tuple(bx[idx].astype(np.float64) / scale),
                    embedding=_l2_normalize(face.embedding).astype(np.float32, copy=False),
                    det_score=float(sc[idx]),
                )
            )
        return out

    # -- legacy pipeline (fallback) ------------------------------------

    def _detect_faces_legacy(
        self,
        resized: np.ndarray,
        scale: float,
        cfg: AppConfig,
    ) -> list[DetectedFace]:
        """Original flow: detection+recognition per pass, dedupe afterwards."""
        boxes: list[np.ndarray] = []
        scores: list[float] = []
        embs: list[np.ndarray] = []

        def add_faces(bgr_roi: np.ndarray, mapper) -> None:
            for face in self.embed_from_bgr(bgr_roi):
                if float(face.det_score) < cfg.min_det_score:
                    continue
                bx = mapper(np.asarray(face.bbox, dtype=np.float64).reshape(-1))
                boxes.append(np.asarray(bx, dtype=np.float64))
                scores.append(float(face.det_score))
                embs.append(_l2_normalize(face.embedding))

        def map_full(xyxy: np.ndarray) -> np.ndarray:
            return xyxy.astype(np.float64) / scale

        add_faces(resized, map_full)

        if self._should_tile(resized, cfg):
            h, w = resized.shape[:2]
            for tile in iter_tiles(h, w, cfg.tile_rows, cfg.tile_cols, cfg.tile_overlap_fraction):
                roi = resized[tile.y0 : tile.y1, tile.x0 : tile.x1]
                if roi.size == 0:
                    continue

                def map_tile(xyxy: np.ndarray, tt: TileSpec = tile) -> np.ndarray:
                    bb = bbox_translate_to_full_image(xyxy.flatten().tolist(), tt, scale)
                    return np.asarray(bb, dtype=np.float64)

                add_faces(roi, map_tile)

        if not boxes:
            return []

        bx = np.stack(boxes, axis=0)
        sc = np.asarray(scores, dtype=np.float64)
        keep = nms_xyxy(bx, sc, cfg.nms_iou_threshold)
        out: list[DetectedFace] = []
        for idx in keep:
            out.append(
                DetectedFace(
                    bbox_xyxy=tuple(np.asarray(bx[idx], dtype=np.float64)),
                    embedding=embs[idx].astype(np.float32, copy=False),
                    det_score=float(sc[idx]),
                )
            )
        return out

    def detect_faces_in_image(
        self,
        image_path: Path,
        cfg: AppConfig = CONFIG,
    ) -> list[DetectedFace]:
        """
        Load an event photo from disk, then run detect_faces_from_bgr.

        For bulk indexing, prefer the GPU pipeline in indexer.py which
        overlaps I/O and inference. This method is kept for single-image
        use cases (registration portrait embedding, tests).
        """
        bgr = imread_unicode(image_path)
        if bgr is None:
            raise RuntimeError(f"could not decode image: {image_path.name}")
        return self.detect_faces_from_bgr(bgr, cfg)


# ---------------------------------------------------------------------------
# Similarity helper
# ---------------------------------------------------------------------------

def cosine_similarity_from_lance_distance(cosine_distance: float) -> float:
    """
    Lance cosine distance = 1 − cos_similarity for L2-normalised vectors.
    Clamped defensively against tiny numeric drift outside [0, 1].
    """
    sim = float(1.0 - cosine_distance)
    if sim < 0.0:
        return 0.0
    if sim > 1.0:
        return 1.0
    return sim
