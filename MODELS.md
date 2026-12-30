# Models

Every model used or planned, with source, license and usage restrictions.
Nothing is downloaded at runtime; the network is touched only by an explicit
model download: `scripts/download_models.py` (`--only mediapipe|rtmpose|lifter|hands|face`)
or the GUI first-run dialog (**Download now**), both calling
`mocap/model_download.py`.  In the Windows one-folder build
(`dist\LightMocap\`) **no models are bundled**: the first-run dialog downloads
the MediaPipe pose/hand/face models into `<exe folder>\models\` (the
research-only lifter ONNX files are not offered there).

## In use

| Model | Source | Size | License / restrictions |
| --- | --- | --- | --- |
| MediaPipe Pose Landmarker `heavy` (float16 `.task`) — **default since 2026-12-22** | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task | 29.2 MiB (measured 30,664,242 bytes) | MediaPipe is Apache-2.0. The pose landmarker weights are Google's; check the MediaPipe model card terms before commercial bundling. Training data is not publicly documented in detail (Google-collected + public datasets). A/B vs `full` on both real clips in `docs/DECISIONS.md` (provisional: 2 clips). Downloads via `scripts/download_models.py` / the GUI first-run dialog (29.2 MiB instead of `full`'s 9.4 MB). |
| MediaPipe Pose Landmarker `full` (float16 `.task`) — alternative | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task | 9.4 MB | Same terms as `heavy`. Previous default; selectable by setting `pose2d.mediapipe.model`/`model_url` in `mocap/config.yaml` and re-running the download script (~2.1x faster pose stage). |
| MediaPipe Pose Landmarker `lite` (float16 `.task`) | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task | ~5.5 MB (measured during M1, not in `models/` now; not downloaded by `scripts/download_models.py`) | Same terms as `full`. Measured 8.3 ms/frame vs 10.3 for `full`; not used by default. |
| RTMPose-m, Halpe-26 with feet, ONNX (256x192, SIMCC) | https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip | 55.7 MB | Code Apache-2.0 (rtmlib / MMPose). Weights trained on the body7 mixture (COCO + AIC + MPII + ...) with Halpe-26 targets; check dataset terms before commercial bundling. Mirror: https://huggingface.co/Tau-J/RTMPose |
| RTMPose-s, Halpe-26 with feet, ONNX (256x192) | https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.zip | 22.8 MB | Same terms as RTMPose-m. Fallback when the m model runs below 20 pose FPS (`pose2d.rtmpose.fallback_fps_below`). |
| YOLOX-tiny (human-art), ONNX 416x416 | https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip | 20.3 MB | Code Apache-2.0 (YOLOX). Person-only detector run every `det_every` frames (default 10) and on tracking loss; the box is predicted from the last keypoints in between. |
| MotionBERT-Lite (DSTformer, H36M-17, global-lite), ONNX | Code: https://github.com/Walter0807/MotionBERT (MIT). Weights: https://huggingface.co/walterzhu/MotionBERT `checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin` (64 MB). ONNX exported by `scripts/dev/export_motionbert.py` (opset 17) -> `models/motionbert_lite_h36m.onnx` (64.3 MB) | **RESEARCH ONLY**: weights trained on Human3.6M (Human3.6M terms of use: research / non-commercial). Code MIT. Used as the default M3 lifter; GUI About box shows the warning. |
| VideoPose3D (3-3-3-3-3, 1024 ch, causal=False, CPN 2D), ONNX | Code: https://github.com/facebookresearch/VideoPose3D (MIT). Weights: https://dl.fbaipublicfiles.com/video-pose-3d/pretrained_h36m_cpn.bin (68 MB, epoch 80). ONNX exported by `scripts/dev/export_videopose3d.py` (opset 17) -> `models/videopose3d_h36m.onnx` (67.8 MB) | **RESEARCH ONLY**: weights trained on Human3.6M. Code MIT. Optional M3 lifter (`pose2d.lifter.kind: videopose3d`); GUI About box shows the warning. |
| MediaPipe Hand Landmarker (float16 `.task`) | https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task | 7.8 MB | MediaPipe is Apache-2.0. Hand landmarker weights are Google's; check the MediaPipe model card terms before commercial bundling. Training data not documented in detail (Google-collected + public hand datasets). Used by `tracking.hands.backend: mediapipe` (default, provisional). One VIDEO-mode landmarker per hand (`tracking.hands.mode: per_hand_video`, or stateless IMAGE mode `per_hand_image`) plus a stateless IMAGE-mode pass for offline gap propagation (`tracking.hands.propagation`, same model file, no extra download). Outputs 21 2D + 21 world landmarks per hand; handedness label is recorded only, never used for side assignment. Detection/presence/tracking threshold 0.25 (`tracking.hands.min_confidence`); a hand-shape plausibility check flags/ rejects implausible outputs (`tracking.hands.plausibility`). |
| RTMPose-m hand5 (SimCC, AIC-COCO, 256x256), ONNX | https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip (mirror used: https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip); extracted to `models/rtmpose_m_hand.onnx` | 55.1 MB | Code Apache-2.0 (rtmlib / MMPose). Trained on AIC-COCO hand data; check dataset terms before commercial bundling. Optional `tracking.hands.backend: rtmpose`; evaluated against MediaPipe on `dance_street` and NOT kept as default (no confidence rejection — always returns a pose, 2.4x slower per crop, ~2x 2D jitter, no 3D landmarks; see `docs/DECISIONS.md`). |
| MediaPipe Face Landmarker (float16 `.task`) | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task | 3.8 MB | MediaPipe is Apache-2.0. Face landmarker weights are Google's; check the MediaPipe model card terms before commercial bundling. Training data not documented in detail. Used by `tracking.face.enabled: true` (optional, off by default): 478 landmarks (drawn as the face outline in the GUI), facial transformation matrix (3D head gizmo follows the head rotation) and 52 blendshapes (live panel + `.face.json`/`.face.csv` + `scripts/blender_apply_face.py`). |

| InstantHMR `medium-commercial` + `mhr-body`, ONNX (288x288 crop) — optional backend `instanthmr`, NOT default | https://huggingface.co/momolesang/InstantHMR (code https://github.com/Naturalpad-studio/InstantHMR, Apache-2.0) | 129.3 MB + 12.7 MB (measured 129,345,069 + 12,676,712 bytes) | Weights under Meta SAM License (trained on SAM 3D Body annotations; commercial use allowed under SAM License conditions incl. trade controls / no military use). `medium-commercial` trained only on commercially usable images (Harmony4D + CC BY / no-known-copyright COCO). MHR body model Apache-2.0. The plain `medium` weights are NON-COMMERCIAL (SA-1B/AI Challenger/NC Flickr images) and must never be the default; not downloaded by the setup script. Person boxes reuse YOLOX-tiny above. Download: `python scripts/download_models.py --only instanthmr`. |

RTMPose and YOLOX are distributed as zip archives; `scripts/download_models.py`
extracts the `.onnx` inside and writes it to `models/` under the name the
config expects (`rtmpose_m_halpe26.onnx`, `rtmpose_s_halpe26.onnx`,
`yolox_tiny.onnx`). The two M3 lifter ONNX graphs are **not** published by
their authors as ONNX; they were converted from the official checkpoints
once, outside this repository's runtime, and the `.onnx` files live in
`models/` — that is all the app loads. There is no PyTorch dependency in the
runtime, tests, scripts or build. `python scripts/download_models.py
--only lifter` only verifies both files are present.

Runtime sessions: MediaPipe/RTMPose/YOLOX through `onnxruntime` CPU with an
explicit thread count (`bench.threads`, default 4); the lifter through
`mocap/runtime/provider_bench.py` which benchmarks OpenVINO GPU (Intel iGPU
via the `openvino` Python runtime), OpenVINO CPU and ONNX Runtime CPU once
per model and caches the fastest choice in
`%APPDATA%\LightMocap\provider_cache.json` (measured on this machine: MotionBERT-Lite
380 ms on OpenVINO GPU vs 516 ms OpenVINO CPU vs 717 ms ORT CPU; VideoPose3D
42–56 ms on CPU vs 486 ms OpenVINO CPU vs 85 ms OpenVINO GPU). No PyTorch,
no CUDA.

Download URLs are in `mocap/config.yaml` (`pose2d.mediapipe.model_url`,
`pose2d.rtmpose.*_url`, `pose2d.lifter.model_url`,
`pose2d.lifter.videopose3d_model_url`, `tracking.hands.model_url`,
`tracking.hands.rtmpose_model_url`, `tracking.face.model_url`). The MediaPipe path maps 33 world
landmarks to the 24-joint skeleton and uses MediaPipe's world landmarks for
3D. RTMPose maps Halpe-26 keypoints to the same skeleton
(`skeleton.rtmpose_map`); its 3D comes from the M3 temporal lifter
(`mocap/skeleton/lifter.py`, Halpe-26 -> H36M-17, windowed, 50% overlap,
cosine blending) and, for the six joints H36M-17 lacks (hands, heels, toes),
from the pinhole lift in `mocap/skeleton/lifting.py`. The pinhole lift remains
as the fallback when the lifter is disabled or unavailable.

## Licence notes

- **Human3.6M weights (MotionBERT, VideoPose3D): research-only.** The
  Human3.6M dataset terms allow research / non-commercial use; commercial use
  of weights trained on it needs the user's own licence decision. Both
  models are flagged `research_only: true` in `mocap/config.yaml`
  (`pose2d.lifter.research_only`), in `mocap/licenses.py`, and in the GUI
  About box ("RESEARCH ONLY (Human3.6M)"). Do not bundle them in a product
  without confirming this.
- Avoid SMPL / SMPL-X: licenses restrict commercial use. The 24-joint humanoid
  skeleton in M5 is hand-defined for this reason.
- **MediaPipe Hand/Face Landmarker and RTMPose hand weights** are NOT
  research-only by themselves (Apache-2.0 code, Google/OpenMMLab weights), but
  they are distributed without a commercial warranty and their training data
  is only partly documented. Check the model cards before bundling; they are
  optional (`tracking.hands.enabled`, `tracking.face.enabled`, both default
  off).
- The project's own code is licensed **Apache License 2.0** (owner's
  decision, Step 9 Part F; `LICENSE`).  That licence covers the code only,
  not the **weights** trained on research datasets (see above).  Keep this
  table updated per model.
- Third-party sample footage (the old `walk_*.mp4` / `demo.mp4` clips) and
  real-footage screenshots were removed from the repository in Step 9 Part F;
  the only shipped test clip is the generated `samples/synthetic_walk.mp4`.
- No new model or dependency was added in Step 8: the glTF exporter, retarget
  maps, fist/curl geometry check, propagation and validation tooling are pure
  code (numpy, standard library; matplotlib for the validation plots, already
  used by `mocap preview`).
