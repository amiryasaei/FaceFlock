# FaceFlock — Developer Codebase Reference

> **Audience:** Me (the AI technical lead) and any future developer contributor.  
> **Purpose:** A living reference so I can re-orient instantly after any context gap.  
> **Last updated:** 2026-05-28 (auto-generated from full parallel codebase read)

---

## 1. Project Overview

**Problem being solved:** Church volunteers take hundreds of group photos at Sunday services and events. When a member asks "which photos am I in?", the pastor would have to manually scroll through thousands of images. FaceFlock automates this: it indexes every event photo into a local vector database of face embeddings, then lets a volunteer enter a member ID to instantly retrieve all photos that person appears in.

**Architecture in one sentence:** A PyQt6 desktop app wrapping InsightFace + LanceDB, distributed as a Windows installer and macOS app bundle, intended for non-technical users on local hardware with no cloud dependency.

**Privacy guarantee:** All processing is local. The database stores only 512-dimensional face embeddings and file paths — no copies of photos, no network uploads.

---

## 2. Repository Layout

```
FaceFlock/
├── faceflock/           # Main Python package
│   ├── __init__.py          # Version: 0.2.0
│   ├── __main__.py          # Entry point for `python -m faceflock`
│   ├── app.py               # CLI dispatcher (gui / index / search commands)
│   ├── settings.py          # AppConfig dataclass + CONFIG singleton
│   ├── runtime_config.py    # Merges env vars + folders.json + defaults → AppConfig
│   ├── types.py             # DetectedFace dataclass
│   ├── image_pipeline.py    # Image I/O, tiling, NMS, coordinate translation
│   ├── face_engine.py       # InsightFace buffalo_l wrapper
│   ├── indexer.py           # Bulk indexing orchestrator (multiprocessing)
│   ├── member_store.py      # Portrait → embedding resolver
│   ├── database_manager.py  # LanceDB CRUD + cosine search
│   ├── hit_sorting.py       # SearchHit sort modes
│   ├── file_ops.py          # File copy utilities (CollisionPolicy)
│   ├── filename_dates.py    # Date extraction from filenames
│   ├── model_bootstrap.py   # InsightFace one-time model download
│   ├── app_config_serialize.py  # AppConfig ↔ dict for multiprocessing
│   ├── paths.py             # Dev vs frozen path resolution
│   ├── user_paths.py        # Application Support + folders.json
│   ├── user_messages.py     # Human-readable error messages for volunteers
│   ├── frozen_runtime.py    # PyInstaller bootstrap (DLLs, spawn exe)
│   ├── frozen_stdio.py      # NullWriter shim for windowed builds
│   └── gui/
│       ├── __init__.py      # Exports run_gui
│       ├── launch.py        # QApplication setup + entry
│       ├── main_window.py   # Primary 3-tab UI (Setup / Scan / Find)
│       ├── setup_wizard.py  # First-run folder wizard (QWizard)
│       ├── workers.py       # QObject workers for scan + model download
│       ├── model_bootstrap_dialog.py  # Progress dialog for model download
│       ├── path_fields.py   # FolderFields reusable widget
│       ├── scan_summary.py  # Format indexer summary dict → string
│       ├── preview_utils.py # OpenCV → QPixmap + face crop helpers
│       ├── desktop_open.py  # OS file/folder opener
│       ├── theme.py         # Forces light/Fusion theme
│       ├── branding.py      # APP_NAME, LOGO_PATH constants
│       └── assets/
│           └── church_logo.png
├── tests/                   # pytest unit + integration tests
├── packaging/               # Windows installer assets
│   ├── FaceFlock.iss       # Inno Setup 6 script
│   ├── version.txt          # Authoritative installer version (1.0.3)
│   ├── WINDOWS_RELEASE_CHECKLIST.md
│   └── redist/.gitkeep      # vc_redist.x64.exe goes here for build
├── scripts/
│   ├── build_windows_release.ps1
│   ├── png_to_ico.py
│   └── verify_face_sample.py
├── data/                    # Local dev data (gitignored in production)
│   └── lancedb/             # LanceDB vector DB + indexed_files.json
├── config.py                # Re-export shim: `from config import CONFIG`
├── pyinstaller.spec         # PyInstaller build spec
├── requirements.txt         # Runtime dependencies
├── requirements-dev.txt     # + pytest + pyinstaller
├── run_faceflock.sh     # Dev launcher (macOS/Linux)
└── README.md
```

---

## 3. Technology Stack

| Layer | Library | Version |
|---|---|---|
| Face detection + embedding | `insightface` (buffalo_l, ONNX) | ≥ 0.7.3 |
| ONNX inference | `onnxruntime` | ≥ 1.17.0 |
| Image I/O | `opencv-python-headless`, `Pillow`, `pillow-heif` | various |
| Vector database | `lancedb` | ≥ 0.10.0 |
| Columnar storage | `pyarrow`, `pandas` | ≥ 15 / ≥ 2.2 |
| GUI | `PyQt6` | ≥ 6.7.0 |
| Progress bars (CLI) | `tqdm` | ≥ 4.66 |
| Packaging | `pyinstaller` + Inno Setup 6 | ≥ 6.10 |
| Tests | `pytest` | ≥ 8.0 |

**Model:** InsightFace `buffalo_l` — 5 ONNX files under `models/models/buffalo_l/`:
- `det_10g.onnx` — face detector (RetinaFace)
- `w600k_r50.onnx` — face recognizer / embedding (ArcFace, ResNet50, 512-d)
- `2d106det.onnx` — 2D 106-point landmark detector
- `1k3d68.onnx` — 3D 68-point landmark detector
- `genderage.onnx` — gender + age estimator (not used by the app directly)

---

## 4. Module Dependency Graph

Dependencies flow strictly downward; no circular imports.

```
settings / types / paths / user_paths
         ↓
   image_pipeline      ← pure geometry, no ML
         ↓
     face_engine        ← InsightFace wrapper
       ↙     ↘
member_store  model_bootstrap
       ↓
database_manager       ← LanceDB
       ↓
    indexer             ← multiprocessing orchestration
    hit_sorting         ← sort SearchHit lists (peers with database_manager)
    file_ops            ← copy utility
         ↓
      app.py            ← CLI dispatcher
         ↓
    gui/launch.py → main_window.py → (all gui modules)
```

`runtime_config.py` sits above `settings` and `user_paths`, merging their outputs. `app_config_serialize.py` is a utility used only by `indexer.py` to cross the multiprocessing spawn boundary.

---

## 5. Configuration System

### AppConfig fields (all fields are frozen)

| Field | Type | Default | Env override |
|---|---|---|---|
| `similarity_threshold` | float | 0.45 | `FACEFLOCK_SIM_THRESHOLD` |
| `events_dir` | Path | `data/events` (dev) / App Support `events/` (frozen) | `FACEFLOCK_EVENTS` |
| `registration_dir` | Path | `data/registration` / App Support `registration/` | `FACEFLOCK_REGISTRATION` |
| `lancedb_dir` | Path | `data/lancedb` / App Support `lancedb/` | `FACEFLOCK_LANCEDB` |
| `model_root` | Path | `faceflock/models` / App Support `models/` | `FACEFLOCK_MODEL_ROOT` |
| `embedding_dim` | int | 512 | — (hardcoded) |
| `max_image_dimension` | int | 8192 | `FACEFLOCK_MAX_IMAGE_DIM` |
| `tile_rows` | int | 2 | `FACEFLOCK_TILE_ROWS` |
| `tile_cols` | int | 2 | `FACEFLOCK_TILE_COLS` |
| `tile_overlap_fraction` | float | 0.12 | `FACEFLOCK_TILE_OVERLAP` |
| `min_det_score` | float | 0.45 | `FACEFLOCK_MIN_DET_SCORE` |
| `nms_iou_threshold` | float | 0.55 | `FACEFLOCK_NMS_IOU` |
| `index_workers` | int | 0 (→ cpu_count) | `FACEFLOCK_WORKERS` |
| `face_table_name` | str | `"faceflock_faces"` | — |
| `manifest_path_rel` | Path | `indexed_files.json` | — |
| `image_extensions` | tuple[str] | .jpg .jpeg .png .webp .bmp .tif .tiff .heic .heif .avif .jxl | — |

### Config resolution priority (highest → lowest)

1. `FACEFLOCK_*` environment variables
2. `folders.json` in Application Support (GUI wizard saves here)
3. Package defaults (dev: repo `data/`; frozen: per-user Application Support)

**Assembly point:** `runtime_config.resolved_config()` — call this at startup to get the effective `AppConfig`. Only path fields are overridable via `folders.json`; all numeric thresholds are env-var only.

### Per-user storage

| OS | Application Support path |
|---|---|
| macOS | `~/Library/Application Support/FaceFlock/` |
| Windows | `%APPDATA%/FaceFlock/` |
| Linux | `~/.config/FaceFlock/` |

Files stored there: `folders.json` (custom paths), `setup_complete` (first-run marker), `lancedb/` (vector DB), `events/`, `registration/`, `models/` (when using default locations).

---

## 6. Core Data Structures

### `DetectedFace` (types.py)
```python
@dataclass(frozen=True)
class DetectedFace:
    bbox_xyxy: tuple[float, float, float, float]  # (x1, y1, x2, y2) original pixels
    embedding: np.ndarray  # shape (512,) float32, L2-normalized
    det_score: float
```

### `SearchHit` (database_manager.py)
```python
@dataclass(frozen=True)
class SearchHit:
    image_path: str          # absolute path to the event photo
    similarity: float        # cosine similarity in [0, 1]
    cosine_distance: float   # raw LanceDB distance
    det_score: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    face_index: int          # index of this face among all faces in the image
```

### LanceDB row schema (per face)

| Column | Type | Description |
|---|---|---|
| `image_path` | str | Absolute resolved path to event photo |
| `bbox_x1/y1/x2/y2` | float | Bounding box coordinates |
| `det_score` | float | Detector confidence |
| `face_index` | int | 0-based position within that image's detections |
| `vector` | float32[512] | ANN search target (L2-normalized ArcFace embedding) |

### Manifest file (`lancedb_dir/indexed_files.json`)
```json
{
  "/abs/path/to/image.jpg": {"mtime_ns": 1234567890, "size": 102400},
  ...
}
```
Keyed by resolved absolute path string. Used for incremental indexing (skip unchanged files).

---

## 7. Key Workflows

### 7.1 Application Startup

```
__main__.py
  → bootstrap_frozen_process()   # fix DLLs + spawn exe (Windows frozen)
  → mp.freeze_support()          # required for spawn multiprocessing on Windows frozen
  → main()  (app.py)
      → if empty argv: run_gui()
      → else: parse subcommand → gui / index / search
```

**GUI startup:**
```
launch.run_gui()
  → QApplication + light theme
  → if not is_setup_complete(): SetupWizard.exec()
  → MainWindow.show()
  → app.exec()
```

### 7.2 Event Photo Indexing

```
indexer.index_events(cfg, force_rescan, ...)
  1. Optional: drop LanceDB table + clear manifest (force_rescan)
  2. list_event_images() → all image paths under events_dir
  3. diff vs manifest → pending list (changed fingerprint or new file)
  4. if workers==1: in-process FaceEngine loop with tqdm
     else: spawn Pool → imap_unordered(_worker_process_image)
  5. Per image:
       FaceEngine.detect_faces_in_image()
         → imread_unicode → clamp_max_dimension
         → full-frame InsightFace inference
         → tiled inference (2×2 grid, 12% overlap)
         → pool all detections → nms_xyxy → DetectedFace list
       DatabaseManager.replace_image() → delete old rows + add new rows
       update manifest in-memory
  6. Prune stale manifest keys (deleted files → delete DB rows)
  7. Save manifest JSON
  8. Return summary dict
```

**multiprocessing note:** Workers use `mp.get_context("spawn")` to avoid ONNX Runtime fork-safety issues. Each worker process calls `bootstrap_frozen_process()` (via `_pool_initializer`) and holds a module-global `_WORKER_ENGINE` to avoid model reload per image.

### 7.3 Member Search

```
main_window._find_member()  (or app._cmd_search for CLI)
  1. baked_config() → resolved AppConfig
  2. ensure_models_with_progress() → download buffalo_l if missing (blocking modal)
  3. MemberStore(FaceEngine, cfg).embedding_for_member(member_id)
       → find registration portrait: <registration_dir>/<member_id>.<ext>
       → detect faces → pick largest face → return L2-normalized embedding
  4. DatabaseManager.search_cosine(embedding, top_k, min_similarity)
       → fetch top_k × 5 candidates from LanceDB ANN
       → convert cosine_distance → similarity
       → filter by min_similarity threshold
       → return up to top_k SearchHit objects
  5. sort_hits(hits, mode) → display or export
```

### 7.4 Model Download (one-time, first launch)

```
model_bootstrap_dialog.ensure_models_with_progress()
  → models_present(model_root)? → return True immediately
  → QProgressDialog (indeterminate, modal, no cancel)
  → QThread + ModelBootstrapWorker
      → ensure_models(model_root)
          → FaceAnalysis.prepare() → InsightFace auto-downloads buffalo_l
          → verify models_present()
  → on success: return True; on failure: show friendly error, return False
```

---

## 8. Face Detection Algorithm

### Detection pipeline per image

1. **Load:** `imread_unicode` — uses `np.fromfile` + `cv2.imdecode` (handles Windows non-ASCII paths). Falls back to Pillow + `pillow_heif` for HEIC/AVIF.
2. **Downscale:** `clamp_max_dimension(bgr, 8192)` — scales by `max_side / longest_edge`. Stores the `scale` factor for coordinate recovery.
3. **Full-frame pass:** `FaceEngine._app.get(bgr)` on the downscaled image. Map boxes back: `bbox / scale`.
4. **Tile passes:** `iter_tiles(h, w, rows=2, cols=2, overlap=0.12)` generates 4 overlapping `TileSpec`s. For each tile: crop → InsightFace inference → `bbox_translate_to_full_image(bbox, tile, scale)`.
5. **Merge:** All candidate boxes from full-frame + 4 tiles pooled together.
6. **Filter:** Drop detections with `det_score < min_det_score (0.45)`.
7. **NMS:** `nms_xyxy(boxes, scores, iou_thresh=0.55)` — greedy, O(n²), n is small.
8. **Normalize:** `_l2_normalize(embedding)` on each kept face.
9. **Return:** `list[DetectedFace]` in original-pixel coordinates.

### Similarity scoring

- LanceDB stores L2-normalized vectors and returns **cosine distance** (0 = identical, 2 = opposite).
- Conversion: `similarity = 1.0 - cosine_distance`, clamped to [0.0, 1.0].
- Default match threshold: **0.45** similarity (configurable per search).

---

## 9. GUI Architecture

### Tab structure (MainWindow)

```
MainWindow (QWidget)
├── Tab 1: Setup
│   └── FolderFields — two visible Browse rows + two hidden QLineEdits (catalogue, models)
│       → Save → FolderFields.persist() → save_folder_settings(folders.json)
├── Tab 2: Scan pictures
│   ├── Quick scan → index_events(force_rescan=False)
│   ├── Rebuild all → index_events(force_rescan=True)
│   ├── QLabel (per-image status)
│   └── QPlainTextEdit (log, grows unbounded)
└── Tab 3: Find someone
    ├── Controls: member_id QLineEdit, hits QSpinBox(5-400), similarity QDoubleSpinBox
    ├── Sort QComboBox (5 HitSortMode options) + filter QLineEdit
    ├── QTableWidget (5 cols: Match, Picture, Face#, Det., Date)
    ├── Action buttons: Open photo | Show in folder | Copy to…
    └── Right QSplitter pane: member preview | event photo | face crop
```

### Threading model

- **Indexing** runs in a `QThread` via `spawn_index_worker`. Emits `progress(path, face_count, elapsed)`, `finished(summary_dict)`, `failed(str)`. No cancel mechanism.
- **Model download** runs in a `QThread` via `ModelBootstrapWorker` wrapped in `QEventLoop` for synchronous return semantics.
- **Search** (`_find_member`) and **preview loading** (`_on_row_changed`) run on the **main thread** — this can briefly freeze the UI for large HEIC images or slow disks. Known issue, not yet fixed with a worker thread.
- `FaceEngine` and `MemberStore` are instantiated fresh on every search (no caching).

### Worker signal flow

```
IndexWorker
  progress → _pulse(path, faces, sec)   → updates status label + log
  finished → _finish_scan(summary)       → shows summary dialog
  failed   → _fail_scan(txt)             → shows critical error dialog
  finished → thread.quit
  thread.finished → _clear_scan_thread()
```

---

## 10. File Module Reference

### `faceflock/face_engine.py`

**`FaceEngine`**
- `__init__(model_root, providers=["CPUExecutionProvider"], det_size=(640,640))` — loads buffalo_l
- `embed_from_bgr(bgr)` → raw InsightFace face objects
- `detect_faces_in_image(image_path, cfg)` → `list[DetectedFace]`

**Module functions**
- `_l2_normalize(embedding)` → float32 ndarray
- `cosine_similarity_from_lance_distance(distance)` → float in [0, 1]

---

### `faceflock/indexer.py`

- `list_event_images(events_dir, extensions)` → sorted `list[Path]`
- `file_fingerprint(path)` → `{"mtime_ns": int, "size": int}`
- `load_manifest(path)` / `save_manifest(path, data)` — JSON dict (silent error tolerance)
- `index_events(cfg, force_rescan, progress, on_image_done)` → summary dict

---

### `faceflock/image_pipeline.py`

- `imread_unicode(path)` → BGR ndarray | None
- `clamp_max_dimension(bgr, max_side)` → `(bgr, scale_float)`
- `iou_xyxy(a, b)` → float
- `nms_xyxy(boxes, scores, iou_thresh)` → `list[int]` (kept indices)
- `iter_tiles(h, w, rows, cols, overlap_fraction)` → generator of `TileSpec`
- `bbox_translate_to_full_image(bbox, tile, scale)` → `tuple[float,float,float,float]`
- `TileSpec` — frozen dataclass: `y0, x0, y1, x1` (int)

---

### `faceflock/database_manager.py`

**`DatabaseManager`**
- `table_exists()` → bool
- `open_table()` — raises `FileNotFoundError` if absent
- `create_table_from_rows(rows)`, `drop_face_table()`
- `delete_image_rows(image_path_resolved)`, `add_rows(rows)` → int, `replace_image(path, rows)` → int
- `search_cosine(query_embedding, *, top_k, min_similarity, overfetch=5)` → `list[SearchHit]`

**Module function**
- `detected_faces_to_rows(image_path, faces)` → `list[dict]`

---

### `faceflock/member_store.py`

**`MemberStore`**
- `registration_path(member_id)` → Path (first matched extension, or non-existent .png)
- `embedding_for_member(member_id)` → float32 ndarray | raises `MemberPhotoError`

**`MemberPhotoError(RuntimeError)`** — portrait missing or no face found

---

### `faceflock/hit_sorting.py`

- `HitSortMode(str, Enum)` — `match_desc`, `det_score_desc`, `date_desc`, `date_asc`, `filename_asc`
- `sort_hits(hits, mode)` → `list[SearchHit]`

---

### `faceflock/file_ops.py`

- `CollisionPolicy(str, Enum)` — `skip`, `overwrite`, `rename`
- `CopyResult(frozen)` — `source`, `destination`, `status`
- `copy_file_to_dir(src, dest_dir, policy)` → `CopyResult`

---

### `faceflock/filename_dates.py`

- `parse_date_from_filename(path)` → `datetime | None`
  - Tries `YYYYMMDD`, `YYYY-MM-DD`/`YYYY_MM_DD`, `MM-DD-YYYY`/`MM/DD/YYYY` patterns
  - Years 2000–2099 only
- `sort_timestamp_for_path(path)` → float (epoch seconds; fallback to mtime; fallback to 0.0)

---

### `faceflock/model_bootstrap.py`

- `BUFFALO_PACK = "buffalo_l"`
- `buffalo_model_dir(model_root)` → `model_root/models/buffalo_l`
- `models_present(model_root)` → bool (checks for any `.onnx` file)
- `ensure_models(model_root)` — triggers InsightFace download if needed; raises `RuntimeError` if still absent

---

### `faceflock/app_config_serialize.py`

- `app_config_to_worker_dict(cfg)` → `dict[str, Any]` (Path → str, tuple → list)
- `app_config_from_worker_dict(d)` → `AppConfig`

---

### `faceflock/frozen_runtime.py`

- `bootstrap_frozen_process()` — idempotent; fixes Windows DLL path + `mp.set_executable`; must be called first in every process entry point
- `frozen_bundle_dll_dirs()` → `list[Path]`

---

### `faceflock/frozen_stdio.py`

- `fix_frozen_stdio()` — replaces `None` stdout/stderr with devnull or `_NullWriter`
- `_NullWriter` — minimal TextIOBase; `write()` returns `len(s)`

---

### `faceflock/user_messages.py`

Human-readable messages for non-technical users. Key functions:
- `friendly_scan_error(exc)`, `friendly_face_read_error(exc)`, `friendly_model_download_error(exc)`
- `registration_not_found_message(member_id, path)`
- `no_search_index_message()`, `no_matches_message()`
- `_friendly_exception(exc, *, default)` — classifies by keyword (network, no space, permissions, CUDA, etc.)

---

## 11. GUI Module Reference

### `gui/launch.py` — `run_gui() -> int`
QApplication creation, theme, optional wizard, MainWindow.show(), app.exec().

### `gui/main_window.py` — `MainWindow(QWidget)`
Three-tab primary window. See §9 for detail. Key internal state: `_hits_raw`, `_hits_view`, `_current_member_id`, `_thr`, `_wrk`.

### `gui/setup_wizard.py` — `SetupWizard(QWizard)`
Two pages: `IntroPage` (welcome text) + `FoldersPage` (embeds `FolderFields`, calls `persist()` + `mark_setup_complete()` on Finish).

### `gui/workers.py`
- `ModelBootstrapWorker(QObject)` — signals: `finished`, `failed(str)`
- `IndexWorker(QObject)` — signals: `finished(dict)`, `progress(str, int, float)`, `failed(str)`
- `spawn_index_worker(cfg, *, force_rescan)` → `(QThread, IndexWorker)`

### `gui/model_bootstrap_dialog.py` — `ensure_models_with_progress(parent, model_root) -> bool`
Synchronous-feeling modal (uses QEventLoop internally). Fast path: immediate True if already present. Shows progress dialog + runs ModelBootstrapWorker. Returns False on failure.

### `gui/path_fields.py` — `FolderFields(QWidget)`
Shows two Browse rows (events, registration). Hides two more QLineEdits (catalogue, models). `persist(parent) -> bool` — validates + saves. `baked_config() -> AppConfig | None` — returns fused config from live fields.

### `gui/scan_summary.py` — `format_scan_summary(summary, *, max_error_lines=8) -> str`
Zero Qt dependencies — safe to unit test. Deduplicates errors with Counter.

### `gui/preview_utils.py`
- `bgr_to_pixmap(bgr, max_side=520)` → QPixmap (note: calls `.copy()` on QImage to avoid dangling pointer)
- `load_preview_pixmap(path, *, max_side=520)` → QPixmap
- `crop_face_bgr(bgr, bbox, *, pad_frac=0.12)` → ndarray

### `gui/desktop_open.py`
- `open_local_file(photo_path, parent)` → bool
- `open_photo_directory(photo_path, parent)` → None

### `gui/theme.py` — `apply_light_theme(app)`
Forces Fusion style + explicit white QPalette. Accent: `#0078d4`.

### `gui/branding.py`
- `APP_NAME = "FaceFlock"`
- `LOGO_PATH` — absolute Path to `assets/church_logo.png`

---

## 12. Packaging & Distribution

### Windows

**Build command:**
```powershell
.\scripts\build_windows_release.ps1
```
Produces `dist\FaceFlock-Windows-<version>.zip` containing the Inno Setup installer.

**Steps internally:**
1. Read version from `packaging/version.txt`
2. Run `pyinstaller pyinstaller.spec`
3. Run `ISCC /DMyAppVersion=<ver> packaging\FaceFlock.iss`
4. Zip the resulting installer

**PyInstaller spec highlights:**
- `console=False` (windowed, no terminal)
- `upx=False` (avoids antivirus false positives)
- `onedir` build (not `onefile`, for faster startup)
- Runtime hooks: `pyi_rth_stdio.py` + `pyi_rth_win32_dll.py`
- Hidden imports for InsightFace, ONNX Runtime, LanceDB, PyArrow, multiprocessing spawn

**Inno Setup config:**
- Fixed `AppId` GUID
- Installs to `{autopf}\FaceFlock`
- Bundles and auto-runs `vc_redist.x64.exe` if VC++ 14.0 not found
- Desktop icon optional (unchecked by default)
- `PrivilegesRequired=admin`, `ArchitecturesAllowed=x64compatible`

**AI models:** NOT bundled in the installer. Downloaded automatically on first scan (InsightFace pulls from CDN). Requires internet connection on first use; subsequent use is fully offline.

### macOS

Run `pyinstaller pyinstaller.spec` on a Mac to produce a `.app` bundle with `bundle_identifier = "org.ehicvision.desktop"`. Code signing and notarization are required for distribution to machines outside the developer's Apple account.

---

## 13. Known Issues & Technical Debt

| Area | Issue | Severity |
|---|---|---|
| Version skew | `__init__.py` says `0.2.0`; `packaging/version.txt` says `1.0.3` — not synchronized | Low |
| GUI threading | `_find_member` and `_on_row_changed` run on main thread; can freeze UI for large HEIC files | Medium |
| No search worker | FaceEngine + MemberStore instantiated fresh per search, on main thread | Medium |
| Log size | `_log` QPlainTextEdit grows unbounded during scan | Low |
| No cancel for scan | IndexWorker has no stop/cancel mechanism | Medium |
| Model download timeout | No timeout on the model download progress dialog | Low |
| Partial download | `models_present()` checks for any `.onnx`, not all 5 — partial downloads won't be detected | Low |
| Copy collision | "Copy selected photos to…" always uses `CollisionPolicy.rename`; no UI option | Low |
| `folders.json` schema | No version field; future migrations need heuristic handling | Low |
| Side-effect in read path | `is_setup_complete()` calls `mark_setup_complete()` as a side effect for older installs | Low |
| Test coverage | GUI code, `runtime_config`, `member_store`, `file_ops`, multi-worker indexer path are not tested | Medium |
| CPU-only inference | GPU/CUDA path exists in FaceEngine constructor but is never used; only `CPUExecutionProvider` | Info |

---

## 14. Registration Portrait Conventions

Member portraits must be placed in `registration_dir` (default: `data/registration/` or App Support `registration/`) with the filename equal to the **member ID**:

```
registration/
├── 742.jpg
├── John_Smith.png
├── member-001.heic
...
```

Supported extensions (tried in order): `.png`, `.jpg`, `.jpeg`, `.webp`, `.heic`, `.heif`, `.avif`

If multiple faces are detected in a portrait, the **largest by bounding-box area** is used (silent selection — no warning logged).

---

## 15. Tests

Tests live in `tests/`. Run with:
```bash
pytest
```

| Test file | What it covers |
|---|---|
| `test_app_config_serialize.py` | Full `AppConfig` ↔ dict round-trip (all 16 fields) |
| `test_database_manager.py` | Real LanceDB insert + cosine search; drop + recreate table |
| `test_filename_dates.py` | `YYYYMMDD` pattern + no-match fallback |
| `test_frozen_runtime.py` | DLL dir detection when frozen; idempotency of bootstrap |
| `test_frozen_stdio.py` | NullWriter write/flush contract |
| `test_hit_sorting.py` | `match_desc` sort order |
| `test_image_pipeline.py` | IoU, NMS, tile count, coordinate translation, cosine distance conversion |
| `test_model_bootstrap.py` | `models_present` true/false; directory layout |
| `test_scan_summary.py` | Error deduplication, workers line, face count |

**Coverage gaps:** GUI code, `runtime_config`, `member_store`, `file_ops`, multi-worker indexer path, `filename_dates` (ISO/US patterns + `sort_timestamp_for_path`).

---

## 16. Development Setup

```bash
# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
./run_faceflock.sh         # or: python -m faceflock

# Run tests
pytest

# CLI indexing
python -m faceflock index
python -m faceflock index --force   # full rebuild

# CLI search
python -m faceflock search --member-id 742
python -m faceflock search --member-id 742 --copy-to ./shortlist
```

---

*This document was generated by reading every source file in the repository. Update it whenever significant architectural changes are made.*
