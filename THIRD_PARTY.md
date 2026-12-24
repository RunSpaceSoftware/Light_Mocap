# Third-party components

Light Mocap's own code is licensed under the **Apache License 2.0** (see
`LICENSE`; chosen by the project owner in Step 9 Part F).  The project bundles
or depends on the following third-party components.  Model weights are listed
separately in `MODELS.md` (source, size, licence and usage restrictions).

## Python packages at runtime

| Package | Version tested | Licence | Used for |
| --- | --- | --- | --- |
| numpy | 2.4.4 | BSD-3-Clause | arrays everywhere |
| opencv-python | 5.1.0.95 | Apache-2.0 (OpenCV) | video decode, image ops, optical flow |
| PyYAML | 6.0.3 | MIT | `config.yaml` |
| psutil | 7.2.2 | BSD-3-Clause | memory guard, peak RAM |
| scipy | 1.17.1 | BSD-3-Clause | signal filters (Savitzky-Golay, interpolation) |
| onnxruntime | 1.32.0 | MIT | ONNX inference (CPU) |
| mediapipe | 1.4.0 | Apache-2.0 | pose / hand / face landmarker runtime (loads the `.task` models in `MODELS.md`) |
| rtmlib | 0.0.16 | Apache-2.0 | RTMPose / RTMW / YOLOX pre/post-processing wrapper (ONNX Runtime only; 68 kB wheel, ~0.5 MB installed). Declared dependency since 2026-12-25 (owner-approved). Its own requirements pull in `opencv-contrib-python` and `tqdm` (MPL-2.0/MIT) alongside the `opencv-python` above |
| PySide6-Essentials | 6.12.1 | LGPL-3.0 (Qt for Python; PySide6 is LGPLv3) | desktop GUI (optional extra `gui`) |

### Optional / development only

| Package | Version tested | Licence | Used for |
| --- | --- | --- | --- |
| openvino | 2026.5.1 | Apache-2.0 (Intel OpenVINO) | optional lifter provider (iGPU/CPU), `dev` extra |
| matplotlib | 3.11.2 | PSF-based (Matplotlib licence) | diagnostics plots (`mocap hands-diag`, compare/preview screenshots) |
| pytest | 9.2.0 | MIT | tests |
| pytest-qt | 4.5.0 | MIT | GUI tests |

## Not present (HARD RULES)

No PyTorch, CUDA, or TensorFlow anywhere in the project tree, runtime, tests,
scripts or build.  No network calls at runtime; `scripts/download_models.py`
is the only download step.

## Tools the docs mention (not bundled)

- FFmpeg on PATH is optional for H.264 MP4 previews (`mocap preview`);
  without it previews fall back to mp4v.
- Blender is not installed here and not bundled; `scripts/blender_check_bvh.py`
  and `scripts/blender_apply_face.py` run inside your Blender.
- PyInstaller (BSD-2-Clause, `pip install pyinstaller`) is needed only for
  `scripts/build_gui_windows.ps1`; the frozen build does NOT include model
  files (see README).
