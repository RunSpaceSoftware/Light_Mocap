# Windows PyInstaller one-folder build for the Light Mocap GUI.
#
# NOT required for normal use (the GUI runs with `python -m mocap.gui` or the
# `mocap-gui` entry point).  Run this only when you want a standalone
# dist\LightMocap\LightMocap.exe folder to copy to other PCs.
#
#   python -m pip install pyinstaller
#   pwsh scripts/build_gui_windows.ps1
#
# The build bundles Python, PySide6, onnxruntime, OpenVINO, OpenCV, mediapipe
# (package data + native mediapipe DLLs) and rtmlib.  The
# models are NOT bundled (models\ is not copied): on first launch the GUI
# offers the one-time download dialog ("Download now" fetches the MediaPipe
# pose / hand / face models into dist\LightMocap\models; afterwards the app
# runs offline).  You can also copy models\ next to LightMocap.exe yourself or
# run `python scripts\download_models.py` from a checkout.  The worker process
# is the same exe started with `--worker --job <json>`.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$icon = ""
$iconArgs = @()
if (Test-Path "docs\app.ico") { $iconArgs = @("--icon", "docs\app.ico") }

python -m PyInstaller --noconfirm --clean --windowed --name LightMocap `
    --paths $root `
    --collect-submodules mocap `
    --add-data "mocap\config.yaml;mocap" `
    --hidden-import PySide6.QtWidgets `
    --hidden-import PySide6.QtGui `
    --hidden-import PySide6.QtCore `
    --hidden-import cv2 `
    --hidden-import onnxruntime `
    --hidden-import mediapipe `
    --hidden-import scipy.interpolate `
    --hidden-import rtmlib `
    --collect-data mediapipe `
    --collect-submodules mediapipe.tasks `
    --collect-binaries mediapipe `
    --collect-data rtmlib `
    @iconArgs `
    scripts\gui_entry.py

# models are NOT bundled: a fresh copy must start with no models\ folder so the
# first-run download dialog is exercised (and the research-only lifter ONNX
# files are never redistributed inside the build).
if (Test-Path "dist\LightMocap\models") {
    Remove-Item -Recurse -Force "dist\LightMocap\models"
    Write-Host "Removed models\ from dist\LightMocap (models are not bundled)."
}
$bundled = Get-ChildItem "dist\LightMocap" -Recurse -Include *.task,*.onnx -ErrorAction SilentlyContinue
if ($bundled) {
    throw "model files found inside dist\LightMocap - the build must not bundle models: $($bundled.FullName -join ', ')"
}
$size = "{0:N0}" -f ((Get-ChildItem "dist\LightMocap" -Recurse | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "Built dist\LightMocap\LightMocap.exe (one-folder, $size MB, no models)."
Write-Host "First launch: download dialog -> models\ is created next to the exe."
