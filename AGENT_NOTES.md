# FaceFlock — Engineering Notes & Agent Handoff

> Purpose: give the next engineer/agent the context they need fast — what went
> wrong, why, and how it was fixed. Read this before changing the indexing
> pipeline, the GPU/provider logic, or the Windows packaging.

Last updated: June 2026.

---

## 1. What the app is

A **fully offline** Windows desktop app (PyQt6) that helps church volunteers
find event photos containing a specific person, using local AI face
recognition (InsightFace `buffalo_l` + LanceDB vector search). Nothing leaves
the machine — this is a hard requirement (the congregation includes refugees
whose biometric data must stay local).

Two operations:
- **Scan / index**: walk a folder (or whole drive) of photos, detect faces,
  store 512-d embeddings in LanceDB.
- **Find someone**: embed a member's registration portrait, cosine-search the
  index, return the event photos they appear in.

Target users are **non-technical** (pastor + volunteers) on ordinary Windows
laptops. The production machine is the pastor's: NVIDIA RTX 2070, 32 GB RAM.
A second test machine is a dev laptop with an **Intel Arc 140T** iGPU, 16 GB.

---

## 2. Problems encountered and how they were fixed

### 2.1 App crashed on the pastor's 40,000-photo library (original Phase 1 issue)
**Root cause:** the indexer spawned one worker process per logical CPU core
(`os.cpu_count()` → 16), and each process loaded its own full `buffalo_l` model
(~800 MB), so ~14 GB was consumed before the OS — the machine swapped and died.

**Fix (already in place before this round):** hard-cap CPU workers at 2
(`_index_worker_count` in `indexer.py`). This is the single most important
crash fix. Do **not** raise this cap without re-checking memory math.

### 2.2 "GPU detected" was not the same as "GPU actually working"
**Root cause:** `is_gpu_available()` only checks whether a GPU provider is
*listed* by ONNX Runtime. `onnxruntime-gpu`/`onnxruntime-directml` list their
provider even when the underlying runtime fails to initialize, in which case
ORT silently falls back to CPU **at session creation**. The old code committed
to the single-process "GPU pipeline" based on the listing, so a failed GPU
bind meant a 40k-photo scan crawling single-threaded on CPU (worse than the
crash, because it looks like it's "working").

**Fix:** `FaceEngine` now reads the provider the live ONNX session *actually
bound to* (`_read_bound_providers()` → `det_model.session.get_providers()`).
`using_gpu` / `active_provider` are derived from the real binding.
`index_events()` builds the engine, checks `engine.using_gpu`, and only uses
the GPU pipeline if a GPU genuinely came up; otherwise it falls back to the
capped CPU multiprocessing path. The footer badge is corrected to the real
provider once a model loads or a scan finishes (`_set_gpu_badge`).
Files: `face_engine.py`, `indexer.py`, `gui/main_window.py`.

### 2.3 Search could silently miss a person (low recall)
**Root cause:** the ANN index was built with LanceDB's default `create_index()`,
which is **IVF_PQ** — a lossy, product-quantized index. For a "find my photos"
tool, a false negative (a member's photo never shows up) is the expensive
error. Search also set no `nprobes`/`refine_factor`, compounding recall loss.

**Fix:** build a high-recall **IVF_HNSW_SQ** index (`ann_index_type` in config),
and apply `nprobes` + `refine_factor` on search (`_run_search` in
`database_manager.py`, guarded so it degrades gracefully on small/unindexed
tables). Re-rank with exact distances recovers most quantization loss.
Files: `database_manager.py`, `settings.py`.

### 2.4 Full index rebuilt on every scan (slow Sundays)
**Root cause:** `build_index()` ran `create_index(replace=True)` over the whole
table after **every** scan, even a 200-photo Sunday delta — expensive at 600k+
vectors.

**Fix:** only rebuild when the table has grown materially (default +50%,
`index_rebuild_growth`). Last-indexed row count is tracked in
`data/lancedb/index_state.json` (`_should_rebuild_index`,
`_load/_save_index_state` in `indexer.py`). Newly added rows are still found
between rebuilds via LanceDB's automatic brute-force pass over the unindexed
remainder.

### 2.5 GPU could sit idle / memory could balloon during indexing
**Root cause:** a single I/O thread decoded images for the GPU (JPEG decode is
CPU-bound, so the GPU starved), and the prefetch queue's memory estimate was
optimistic for very large photos.

**Fix:** the GPU pipeline now uses several decode threads (`index_io_threads`,
default 3) feeding a queue, plus a hard **byte budget** (`_PrefetchBudget`,
`index_prefetch_budget_mb`, default 1024 MB) that caps decoded bytes in flight
regardless of image size — with a guard so one huge image can never deadlock.
**Important contract:** detection bboxes must stay in *original-image*
coordinates (the preview crop re-reads the full-res file). Don't pre-downscale
images in the I/O thread — `detect_faces_from_bgr` does its own clamping and
maps boxes back; pre-scaling there would break the crop preview.
File: `indexer.py`, `settings.py`.

### 2.6 Scanning a whole drive of mixed files
**Requirement:** point the app at a drive containing images **plus** PDFs,
Office docs, videos, system files — find only the images, never crash.

**Fix:** `list_event_images` was rewritten from `Path.rglob` to a defensive
`os.walk`: only image extensions are kept (PDFs/docs/etc. ignored at the file
level — we do **not** extract images embedded inside PDFs/docs, by design),
`followlinks=False` avoids symlink loops, an `onerror` handler skips
permission-denied folders, hidden/system dirs aren't descended into, and each
file is `is_file()`-checked in a try/except so broken symlinks don't crash the
scan. File: `indexer.py`.

### 2.7 `onnxruntime-gpu` won't install on macOS (dev machine)
**Symptom:** `ERROR: Could not find a version that satisfies onnxruntime-gpu`
on the dev iMac.
**Root cause:** there is no macOS build of `onnxruntime-gpu` (nor of
`onnxruntime-directml`).
**Fix:** platform-conditional requirements (PEP 508 markers) — see §2.8.

### 2.8 GPU backend strategy: standardized on DirectML for Windows
**Decision:** rather than CUDA (`onnxruntime-gpu`), the Windows build uses
**`onnxruntime-directml`**. Rationale: DirectML works on **any** DirectX-12 GPU
(the pastor's NVIDIA, the dev Arc, AMD) and needs **no CUDA toolkit** (a common
"falls back to CPU" trap for non-technical installs), with automatic CPU
fallback. Slightly slower than native CUDA on NVIDIA, but far more reliable to
deploy. The app's provider chain already prefers CUDA > DirectML > CPU, so if a
future build wants CUDA it still works.

`requirements.txt` now installs exactly one ORT per platform:
```
onnxruntime-directml>=1.17.0; sys_platform == "win32"
onnxruntime>=1.17.0;            sys_platform != "win32"   # macOS/Linux (CPU)
```

### 2.9 Packaged app showed "Acceleration: CPU only" on a real GPU machine
**This was a packaging bug, not hardware.** The badge was telling the truth:
the frozen app genuinely had no GPU provider inside it.
**Root causes:**
1. `pyinstaller.spec` listed `"onnxruntime"` as a hidden import but never
   bundled ONNX Runtime's **native provider DLLs** (`DirectML.dll`,
   `onnxruntime_providers_*.dll` in `onnxruntime/capi/`). A hidden import does
   not copy those, so `get_available_providers()` returned CPU only.
2. The build venv could carry a conflicting ORT variant from an earlier build.

**Fix:**
- `pyinstaller.spec`: `collect_dynamic_libs("onnxruntime")` →
  `Analysis(binaries=...)`, and `collect_data_files("onnxruntime")` → datas.
- `scripts/build_windows_release.ps1`: uninstalls `onnxruntime` /
  `onnxruntime-gpu` / `onnxruntime-directml` before installing, then **verifies
  `DmlExecutionProvider` is available** and aborts the build if not — so we can
  never again ship a silently-CPU-only installer.

> **June 2026 postmortem — why the pastor STILL saw "CPU only":** the build
> script guard described above was documented here but **never actually
> committed to `build_windows_release.ps1`** — the script only ran
> `pip install -q -r requirements-dev.txt`. Because `onnxruntime` and
> `onnxruntime-directml` unpack into the *same* `onnxruntime/` package
> directory, any venv that ever held the plain CPU wheel produced a merged,
> DML-less package, and every installer built from it shipped CPU-only with
> no error. The guard is now really in the script, plus: a
> `--force-reinstall` of `onnxruntime-directml`, removal of any plain
> `onnxruntime` pulled in transitively, and a **post-PyInstaller check that
> `DirectML.dll` exists inside `dist\FaceFlock\`** (a correct venv alone
> doesn't prove the spec collected the DLLs). A completed build now
> guarantees GPU support is inside the installer.
> Lesson: when notes claim a script does X, verify the script actually does X.

> An installer is a frozen snapshot. Source fixes don't reach the pastor until
> the installer is **rebuilt on Windows** and reinstalled.

### 2.10 `prepare(ctx_id=-1)` silently demoted every GPU session to CPU
**Symptom (caught by Amiru, June 2026):** badge shows GPU at app start, flips
to "CPU only" after the first scan/search, and resets to GPU on relaunch.
**Root cause:** `FaceEngine` created the ONNX sessions with the right provider
chain (DirectML bound successfully!) but then called
`FaceAnalysis.prepare(ctx_id=-1, ...)`. In InsightFace's model classes
(`scrfd.py`, `arcface_onnx.py`), `prepare()` with `ctx_id < 0` executes
`session.set_providers(['CPUExecutionProvider'])` — actively demoting the
live session to CPU. The old comment claiming "-1 means use the providers
list" was wrong. Net effect: **all inference ran on CPU even with a perfect
DirectML install**, on every machine, in every prior build. The startup badge
(capability guess) showed GPU; the post-scan badge (real binding) showed the
truth.
**Fix:** `self._app.prepare(ctx_id=0 if _using_gpu else -1, ...)`. With
`ctx_id >= 0`, InsightFace leaves the session's providers exactly as
constructed (the value only selects a CUDA device index; harmless for DML).
`model_bootstrap.py` keeps `ctx_id=-1` deliberately — it's a CPU-only
download trigger. File: `face_engine.py`.

### 2.10b DirectML ran but every image errored: SCRFD Reshape fails at 1280×1280
**Symptom (Arc 140T, June 2026):** after the ctx_id fix, DML truly bound and
the badge read "DirectML (GPU)" — but the scan produced 0 processed / 41
errors, all `Reshape_223 ... 80070057 The parameter is incorrect` from
`DmlExecutionProvider`.
**Root cause:** a known InsightFace-on-DirectML limitation — SCRFD's reshape
ops fail on DML at large detection windows. Our `det_size_gpu` was 1280×1280;
DML handles 640×640.
**Fix:** `FaceEngine.__init__` now tries a config ladder — GPU @ 1280 → GPU @
640 → CPU @ 640 — and *proves* each rung with a warmup inference on a blank
frame before committing (binding alone is not proof; the op failure only
appears at run time). First rung that works wins; a `fallback_note` records
any downgrade and shows in the badge-click diagnostics. CPU-only engines skip
warmup (no known op failures; keeps worker startup fast). The 2×2 tiling
compensates for the smaller window, so recall stays high. Tests:
`tests/test_face_engine_fallback.py` (fake FaceAnalysis reproducing the
failure). File: `face_engine.py`.

### 2.11 Repo/transfer bloat (~4 GB)
**Findings:** three virtual environments (`.venv`, `.venv312`, and a stray
`path/to/venv` from a mistyped command) ≈ 3.5 GB; a duplicate
`buffalo_l.zip` (276 MB); and three model files the app never loads
(`1k3d68.onnx` 3D-landmark — also crash-prone on Windows, `2d106det.onnx`,
`genderage.onnx`) ≈ 143 MB.
**Fix:** deleted the stray venv, the zip, the unused models, and caches. The
app only needs `det_10g.onnx` + `w600k_r50.onnx` (per `model_bootstrap.py`).
**Never transfer venvs to another OS** — they're rebuilt on the target.
Clean transfer payload (no venvs) is ~190 MB, or ~7 MB without the bundled
model folder (see §2.12).

### 2.12 Models download on first run (intended behavior)
The installer does **not** bundle the AI models. On the first scan,
`ensure_models()` triggers InsightFace to download `buffalo_l` (~280 MB) into
the per-user app-data folder, with a progress dialog. Keep the machine online
for that one run. The bundled `faceflock/models/` folder is only used when
running from source. To pre-install for a fully offline machine, place the two
required ONNX files in the model root manually (or bundle them in the spec — a
future option).

---

## 3. Configuration knobs (env vars, all optional)

Defaults are safe; these exist for tuning/diagnosis. Defined in `settings.py`.

| Env var | Default | Meaning |
|---|---|---|
| `FACEFLOCK_WORKERS` | 0 (auto, capped 2) | CPU multiprocessing workers (hard cap 4) |
| `FACEFLOCK_IO_THREADS` | 3 | Decode threads feeding the GPU pipeline |
| `FACEFLOCK_PREFETCH` | 8 | Prefetch queue slot count |
| `FACEFLOCK_PREFETCH_MB` | 1024 | Hard cap on decoded bytes held in flight |
| `FACEFLOCK_INDEX_TYPE` | IVF_HNSW_SQ | LanceDB ANN index type |
| `FACEFLOCK_NPROBES` | 32 | Index partitions scanned per search |
| `FACEFLOCK_REFINE` | 10 | Exact re-rank factor for recall |
| `FACEFLOCK_REBUILD_GROWTH` | 0.5 | Table growth fraction that triggers an index rebuild |

---

## 4. How to build & ship the Windows installer

Run on a **Windows** machine (the dev Arc laptop works), from the repo root:
```powershell
py -3.12 -m venv .venv            # use 3.11/3.12 — 3.14 lacks some wheels
.\.venv\Scripts\Activate.ps1
.\scripts\build_windows_release.ps1
```
This clears old ORT packages, installs deps, verifies DirectML, runs
PyInstaller, and builds `dist\FaceFlockSetup.exe` (+ a customer zip).

**Always test the new installer on your own laptop first**: install, confirm
the footer badge reads **"Acceleration: DirectML (GPU)"**, run a small scan.
Then hand `FaceFlockSetup.exe` to the pastor: uninstall old → install new →
run **Rebuild all** once (downloads the model, builds the index with the new
pipeline). On NVIDIA the badge will read "DirectML (GPU)" — that's correct, not
CUDA.

---

## 5. Files changed in this round

- `requirements.txt` — platform-conditional ONNX Runtime.
- `faceflock/settings.py` — new tuning knobs (§3).
- `faceflock/face_engine.py` — real bound-provider detection.
- `faceflock/indexer.py` — robust drive walk; multi-thread decode +
  `_PrefetchBudget`; real-binding strategy selection + CPU fallback;
  index-rebuild gating.
- `faceflock/database_manager.py` — IVF_HNSW_SQ index; `_run_search` with
  `nprobes`/`refine_factor`.
- `faceflock/gui/main_window.py` — truthful GPU badge; UI restyle hooks.
- `faceflock/gui/theme.py` — navy-branded QSS restyle (visual only).
- `pyinstaller.spec` — bundle ONNX Runtime provider DLLs.
- `scripts/build_windows_release.ps1` — clean ORT install + DirectML check.

---

## 6. Verification notes / gotchas for the next agent

- The sandbox used for development **cannot run PyQt6, real InsightFace, or
  real LanceDB** (no display; the macOS `.venv` binaries don't run on Linux).
  Pure-logic was tested with stubbed `insightface`/`lancedb`/`tqdm`
  (robust walk, rebuild gating, `_PrefetchBudget`, worker-count cap, scan
  summary all pass). **GPU, UI, and end-to-end paths must be verified on a real
  Windows machine.**
- `_PrefetchBudget` invariant: the consumer must `release(nbytes)` for every
  item it pulls (including decode failures) or the pipeline will stall.
- Don't pre-downscale images in the I/O thread (breaks bbox→preview mapping; see §2.5).
- The startup badge is capability-based (best guess); the truthful value
  appears after the first engine load or scan.

## 6.5 Pre-ship hardening round (June 2026)

Final audit before handing the installer to the pastor. Fixed:
- **Scan ↔ search mutual exclusion** (`main_window.py`): previously both could
  run at once — two model copies in RAM, and "Rebuild all" could drop the
  table mid-search. Each now shows a friendly "busy" message instead.
- **Manifest checkpointing** (`indexer.py`): scan progress is saved every
  `_MANIFEST_CHECKPOINT_EVERY` (250) images, so an interrupted multi-hour
  first scan resumes from near where it stopped instead of restarting.
- **closeEvent guard** (`main_window.py`): closing mid-scan used to destroy a
  live QThread → hard crash. Now asks for confirmation and, if confirmed,
  exits via `os._exit(0)` (inference threads can't be safely interrupted;
  checkpointing bounds the loss). LanceDB tolerates this like power loss —
  uncommitted fragments are simply ignored.
- **Tests**: `tests/test_indexer_logic.py` added (checkpointing, rebuild
  gating, `_PrefetchBudget` no-deadlock, defensive walk, worker caps);
  `test_model_bootstrap.py` updated to the stricter two-file + min-size
  contract. 33 pass with stubbed insightface (PyQt6 tests need a real env).

## 6.6 Performance round (June 2026): detect-once/embed-once + adaptive tiling

Three optimizations, all in `face_engine.py` (+ knobs in `settings.py`):

1. **Split pipeline** (`detect_faces_from_bgr`): detection-only passes collect
   boxes + landmarks (via `det_model.detect`), NMS dedupes, then each unique
   face is embedded exactly once (`rec_model.get`). Previously InsightFace's
   `get()` embedded every face in every pass it appeared in (full frame +
   1–2 tiles ⇒ 2–3 embeddings discarded per face); recognition dominates on
   group shots, so this is ~2× there. Falls back to the legacy per-pass flow
   (`_detect_faces_legacy`) if InsightFace internals are missing or the
   detector returns no landmarks. Embeddings are bit-identical (same models,
   same alignment, same coordinates).
2. **Adaptive tiling** (`_should_tile`): tile passes are skipped when the
   longest image side ≤ `tile_skip_factor` (default 1.7) × detection window —
   tiles on small images only re-detect upscaled blur. Set
   `FACEFLOCK_TILE_SKIP_FACTOR=0` to force always-tile (old behavior).
3. **Warmup ladder gained a 960 rung** (`det_size_gpu_mid`): GPU @ 1280 →
   GPU @ 960 → GPU @ 640 → CPU. Warmup also now exercises the recognition
   model (synthetic ArcFace-template face), so a rec-op failure on GPU
   triggers fallback instead of erroring per-face mid-scan.

Tests: `tests/test_split_pipeline.py` (embed-once contract, adaptive tiling,
coord mapping, legacy fallbacks); fallback-ladder tests updated for the 960
rung. 44 pass. **Real-photo verification on Windows still required** (sandbox
has no models/GPU): scan a folder, confirm faces stored and search hits match
the previous build.

## 7. Open items / future work

- ~~**Diagnostics view**~~ DONE (June 2026): the footer acceleration badge is
  now clickable — it shows ORT version/location, all available providers, and
  the actually-bound provider (`gpu_diagnostics_report()` in `face_engine.py`).
  Phone script: "click the blue badge in the bottom-right corner and read me
  what it says."
- **Offline model bundling**: optionally bundle the two required ONNX files in
  the installer for machines with no internet.
- **Tests**: add pytest coverage for `list_event_images` (mixed-drive walk),
  `_should_rebuild_index`, and `_PrefetchBudget`. CI can't exercise CUDA/DML but
  can cover these and the CPU-fallback branch.
- **Phase 2** (from the original report): FastAPI + browser UI as a Windows
  service, scheduled auto-indexing. Kept local-only for privacy.
