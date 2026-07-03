# FaceFlock

Offline desktop app for finding likely photos of a registered member across a large set of event photo folders, using local face recognition. **PyQt6** GUI and optional CLI. Processing is **local-only**—plan your own consent and retention policy.

## Quick start (developers)

- Python **3.11+** recommended (test your exact version with InsightFace wheels).
- Create a venv and install:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m faceflock
```

First run opens a short **folder setup wizard**. Then:

1. **Where are folders?** — event photos, registration portraits, catalogue (LanceDB) directory.
2. **Scan pictures** — Quick scan (incremental) or Rebuild all (drops the face table and reindexes).
3. **Find someone** — enter member ID (same as portrait file name before the extension), search, preview, and copy matches to a folder.

### CLI

```bash
python -m faceflock index --force
python -m faceflock search --member-id 742 --copy-to ./shortlist
```

## Registration portraits

Place one portrait per member in the registration folder. Supported extensions include `.png`, `.jpg`, `.jpeg`, `.webp`, `.heic`, `.heif`, `.avif` (HEIC needs `pillow-heif`). Example: `742.png` or `742.jpg` for member ID `742`.

## Releasing for Windows (volunteer install)

Build on a **Windows 10+** PC (PyInstaller and Inno Setup cannot cross-compile from macOS).

**Prerequisites**

- Python 3.11+
- [Inno Setup 6](https://jrsoftware.org/isinfo.php)
- Logo at `faceflock/gui/assets/church_logo.png` (used for the app UI and Windows icons)

**One-command release**

```powershell
.\scripts\build_windows_release.ps1
```

This script:

1. Generates `packaging/FaceFlock.ico` from `church_logo.png`
2. Builds `dist/FaceFlock/FaceFlock.exe` with PyInstaller (no Python needed on volunteer PCs)
3. Compiles `dist/FaceFlockSetup.exe` with Inno Setup (Start Menu + optional desktop shortcut)
4. Zips `FaceFlockSetup.exe` + `INSTALL.txt` → `dist/FaceFlock-Windows-<version>.zip`

**Send customers** only the zip file. They extract it, run **FaceFlock Setup**, then open **FaceFlock** from the desktop or Start Menu.

- **AI models** download once on the first scan (internet required once; not bundled in the installer).
- **SmartScreen** may warn about an unsigned publisher; customers use “More info → Run anyway” unless you add code signing later.
- Version is read from [`packaging/version.txt`](packaging/version.txt).

See [`packaging/WINDOWS_RELEASE_CHECKLIST.md`](packaging/WINDOWS_RELEASE_CHECKLIST.md) before shipping.

## Packaging (PyInstaller, developers)

Build machines should match the target OS (separate builds for **Windows** and **macOS**).

```bash
pip install -r requirements-dev.txt
python scripts/png_to_ico.py   # Windows: before pyinstaller
pyinstaller pyinstaller.spec
```

- **Windows:** use `scripts/build_windows_release.ps1` for the full installer; or run PyInstaller alone for `dist/FaceFlock/`.
- **macOS:** open `dist/FaceFlock.app` if your spec produces a bundle; code signing and notarization are required for wide distribution.

## Privacy

The app stores **face embeddings** and **paths** in the catalogue directory. It does not send data to the cloud by default. Provide volunteers clear guidance that suggestions must be **human-reviewed** and are not proof of identity.

## Repository layout

- `faceflock/` — package (GUI, indexing, LanceDB, InsightFace wrapper)
- `packaging/` — Inno Setup script, customer INSTALL.txt, release checklist
- `scripts/` — Windows release build and PNG→ICO conversion
- `pyinstaller.spec` — frozen app build (FaceFlock)
- `tests/` — unit tests
