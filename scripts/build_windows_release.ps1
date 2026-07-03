# Build FaceFlock Windows installer (run on Windows from repo root).
# Requires: Python 3.11+, Inno Setup 6 (ISCC.exe)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Get-AppVersion {
    $raw = (Get-Content -Path "packaging\version.txt" -Raw).Trim()
    if (-not $raw) { throw "packaging\version.txt is empty" }
    return $raw
}

function Find-ISCC {
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
    )
    foreach ($path in $candidates) {
        if (Test-Path $path) { return $path }
    }
    throw "Inno Setup 6 not found. Install from https://jrsoftware.org/isinfo.php"
}

function Ensure-VCRedist {
    $dest = Join-Path $RepoRoot "packaging\redist\vc_redist.x64.exe"
    if (Test-Path $dest) { return }
    Write-Host "Downloading Microsoft VC++ Redistributable..."
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    $url = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
    Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing
}

function Ensure-Venv {
    $py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        Write-Host "Creating virtual environment..."
        python -m venv .venv
    }
    return $py
}

$Version = Get-AppVersion
Write-Host "Building FaceFlock $Version for Windows..."

$Python = Ensure-Venv

# ---------------------------------------------------------------------------
# ONNX Runtime hygiene — THE critical step for GPU acceleration.
#
# onnxruntime, onnxruntime-gpu and onnxruntime-directml all unpack into the
# SAME "onnxruntime" package directory. If a previous build (or a transitive
# dependency) ever installed a different variant into this venv, the files
# merge/overwrite and the DirectML provider silently disappears — PyInstaller
# then bundles a CPU-only runtime and the shipped app shows
# "Acceleration: CPU only" on real GPU machines. We therefore:
#   1. uninstall every variant,
#   2. install deps,
#   3. force-reinstall onnxruntime-directml so its files win unconditionally,
#   4. VERIFY DmlExecutionProvider is actually available, and abort if not.
# ---------------------------------------------------------------------------
Write-Host "Removing any existing ONNX Runtime variants from the build venv..."
# pip writes "not installed" warnings to stderr; under $ErrorActionPreference=Stop
# a stderr redirect would turn those into terminating errors, so relax it here.
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $Python -m pip uninstall -y -q onnxruntime onnxruntime-gpu onnxruntime-directml *> $null
$ErrorActionPreference = $prevEAP
# uninstall returns non-zero if nothing was installed; that's fine.

Write-Host "Installing build dependencies..."
& $Python -m pip install -q -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Write-Host "Force-reinstalling onnxruntime-directml (guards against merged/broken package dirs)..."
& $Python -m pip install -q --force-reinstall --no-cache-dir "onnxruntime-directml>=1.17.0"
if ($LASTEXITCODE -ne 0) { throw "onnxruntime-directml install failed" }

# Plain onnxruntime must NOT coexist with the directml build.
$ErrorActionPreference = "Continue"
& $Python -m pip show -q onnxruntime *> $null
$PlainOrtPresent = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prevEAP
if ($PlainOrtPresent) {
    Write-Host "Plain 'onnxruntime' was pulled in as a dependency; removing and re-asserting directml..."
    & $Python -m pip uninstall -y -q onnxruntime
    & $Python -m pip install -q --force-reinstall --no-cache-dir "onnxruntime-directml>=1.17.0"
    if ($LASTEXITCODE -ne 0) { throw "onnxruntime-directml reinstall failed" }
}

Write-Host "Verifying DirectML execution provider in the build venv..."
$ProviderCheck = & $Python -c "import onnxruntime as ort; ps = ort.get_available_providers(); print(','.join(ps)); raise SystemExit(0 if 'DmlExecutionProvider' in ps else 1)"
Write-Host "  ONNX Runtime providers: $ProviderCheck"
if ($LASTEXITCODE -ne 0) {
    throw ("DmlExecutionProvider is NOT available in the build venv - the installer " +
           "would ship CPU-only. Aborting. Fix the venv (delete .venv and rerun) " +
           "before building.")
}

Write-Host "Generating application icon from church_logo.png..."
& $Python scripts\png_to_ico.py
if ($LASTEXITCODE -ne 0) { throw "png_to_ico failed" }

Write-Host "Running PyInstaller..."
& $Python -m PyInstaller pyinstaller.spec --noconfirm
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$ExePath = Join-Path $RepoRoot "dist\FaceFlock\FaceFlock.exe"
if (-not (Test-Path $ExePath)) { throw "Expected $ExePath after PyInstaller build" }

# ---------------------------------------------------------------------------
# Verify the frozen bundle actually CONTAINS the GPU provider libraries.
# (A correct venv is not enough — the spec must also have collected the DLLs.)
# ---------------------------------------------------------------------------
Write-Host "Verifying GPU provider DLLs inside the frozen bundle..."
$DistRoot = Join-Path $RepoRoot "dist\FaceFlock"
$found = Get-ChildItem -Path $DistRoot -Recurse -Filter "DirectML.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $found) {
    throw ("DirectML.dll is missing from the PyInstaller output - the installer would " +
           "ship CPU-only. Check collect_dynamic_libs('onnxruntime') in pyinstaller.spec.")
}
Write-Host "  OK: $($found.FullName.Substring($RepoRoot.Length + 1))"

Ensure-VCRedist

$Iscc = Find-ISCC
Write-Host "Compiling installer with Inno Setup..."
& $Iscc "/DMyAppVersion=$Version" (Join-Path $RepoRoot "packaging\FaceFlock.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compile failed" }

$SetupExe = Join-Path $RepoRoot "dist\FaceFlockSetup.exe"
if (-not (Test-Path $SetupExe)) { throw "Expected $SetupExe after Inno Setup" }

$ZipName = "FaceFlock-Windows-$Version.zip"
$ZipPath = Join-Path $RepoRoot "dist\$ZipName"
$Staging = Join-Path $env:TEMP "ehic-vision-zip-$Version"
if (Test-Path $Staging) { Remove-Item -Recurse -Force $Staging }
New-Item -ItemType Directory -Path $Staging | Out-Null
Copy-Item $SetupExe (Join-Path $Staging "FaceFlockSetup.exe")
Copy-Item (Join-Path $RepoRoot "packaging\INSTALL.txt") (Join-Path $Staging "INSTALL.txt")
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path (Join-Path $Staging "*") -DestinationPath $ZipPath
Remove-Item -Recurse -Force $Staging

Write-Host ""
Write-Host "Done."
Write-Host "  Installer: dist\FaceFlockSetup.exe"
Write-Host "  Customer zip: dist\$ZipName"
Write-Host ""
Write-Host "Send the zip to your customer. See packaging\WINDOWS_RELEASE_CHECKLIST.md before shipping."
