# Windows volunteer release checklist

Run on a **clean Windows VM** (no Python installed) before sending the customer zip.

## Build (developer machine, Windows)

```powershell
.\scripts\build_windows_release.ps1
```

Output: `dist\FaceFlock-Windows-<version>.zip`

The script **aborts** if `DmlExecutionProvider` is missing from the build venv,
or if `DirectML.dll` did not land in `dist\FaceFlock\`. A build that finishes
is therefore guaranteed to ship GPU support. If it aborts: delete `.venv`,
re-run the script (it recreates the venv cleanly).

## Pre-ship tests

| Step | Expected |
|------|----------|
| Extract customer zip | Contains `FaceFlockSetup.exe` and `INSTALL.txt` |
| Run Setup | Wizard completes; Start Menu entry created |
| Optional desktop icon | Matches in-app logo if task was selected |
| Desktop / Start Menu shortcut icon | Same logo as inside the app (not generic Python icon) |
| Launch app | First-time folder setup wizard appears |
| Taskbar icon while running | Matches `church_logo.png` |
| Footer badge after install (GPU machine) | Click badge → "Available providers" lists `DmlExecutionProvider` |
| First scan (online) | Download progress dialog, then scan proceeds |
| Footer badge after first scan (GPU machine) | Reads **"Acceleration: DirectML (GPU)"** |
| Second scan (offline) | Works without re-download |
| Find someone (after scan) | Search returns results for a known member ID |
| Uninstall via Settings → Apps | App and shortcuts removed |

## Also verify

- Non-ASCII characters in photo folder paths (Windows)
- Multiprocessing scan with default worker count
- SmartScreen: unsigned app shows "Run anyway" path documented in `INSTALL.txt`

## Customer deliverable

Send only: `dist\FaceFlock-Windows-<version>.zip`

Do not send the repo, source code, or `dist\FaceFlock\` folder directly.
