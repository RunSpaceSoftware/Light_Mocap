# Windows PyInstaller one-folder build for the Light Mocap GUI.
#
# NOT required for normal use (the GUI runs with `python -m mocap.gui` or the
# `mocap-gui` entry point).  Run this only when you want a standalone
# dist\LightMocap\LightMocap.exe folder to copy to other PCs.
#
#   python -m pip install pyinstaller
#   pwsh scripts/build_gui_windows.ps1
#
# The build bundles Python, PySide6, onnxruntime, OpenCV and mediapipe.  The
# models are NOT bundled: copy models\ next to LightMocap.exe (or keep the
# project folder layout: dist\LightMocap\models\*.task|*.onnx).  The worker
# process is the same exe started with `--worker --job <json>`.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path "models")) { throw "models\ missing - run scripts\download_models.py first" }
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
    @iconArgs `
    scripts\gui_entry.py

# copy models + config next to the exe so the folder is self-contained
New-Item -ItemType Directory -Force -Path "dist\LightMocap\models" | Out-Null
Copy-Item "models\*" "dist\LightMocap\models\" -Force
Copy-Item "mocap\config.yaml" "dist\LightMocap\mocap\config.yaml" -Force
Write-Host "Built dist\LightMocap\LightMocap.exe (one-folder). Copy the whole folder."
