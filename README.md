# Light Mocap

Offline, CPU-only markerless motion capture: pre-recorded single-camera video in,
3D skeleton animation (BVH) out. No GPU, no network at runtime.

**Status: M3 (Gate 2 lifter)** — streaming decode -> pose backend (MediaPipe
+ RTMPose via `rtmlib`/ONNX Runtime, same interface) -> 2D cleanup
(confidence gate, temporal outlier rejection, cubic gap fill, One Euro) ->
y-up world 3D joints -> bone-length outlier rejection + joint rotation fit
(median rest pose, twist from torso/shoulder/bend planes) + quaternion-space
rotation smoothing (with a per-frame step cap) -> BVH with animated rotation
channels and approximate root motion, memory guard, `mocap bench`,
`mocap preview`, `mocap compare`, and a **PySide6 desktop GUI**
(`mocap-gui` / `python -m mocap.gui`, see `docs/USER_GUIDE.md`). The GUI runs
the pipeline in a worker process, previews the exported BVH with 2D keypoints,
has a quality panel with problem frames, diagnostics zip, batch queue and
backend comparison.
The RTMPose path now uses an **M3 temporal 3D lifter** (MotionBERT-Lite or
VideoPose3D, ONNX graphs run through ONNX Runtime / OpenVINO runtime; no
PyTorch, no CUDA) with windowed inference (81–243 frames, 50% overlap, cosine
blending), automatic provider selection (OpenVINO GPU -> OpenVINO CPU ->
ORT CPU, benchmarked once and cached), and silent fallback to the old
pinhole lift if a model or provider is unavailable. The lifter weights are
trained on Human3.6M and are **RESEARCH ONLY** — the GUI About box and
`mocap/licenses.py` show this warning.
Not yet: foot-contact / ground-plane constraints (M4 — lifter feet/hands come
from the 2D pinhole lift), full M5 IK constraints, rigs, export to glTF/FBX.
See `docs/DECISIONS.md`, `MODELS.md`, `samples/` status below.

## Install

Requires Python 3.10+ (developed on 3.12), Windows/Linux/Mac.

```powershell
python -m pip install -e ".[dev,gui]"    # dev: pytest/pytest-qt/openvino; gui: PySide6-Essentials
python scripts/download_models.py        # one-time, needs internet; writes models/
python scripts/download_models.py --only rtmpose   # optional: RTMPose + YOLOX only
```

The model setup downloads the MediaPipe Pose Landmarker (`full`, float16,
~9 MB) and, for the RTMPose backend, RTMPose-m / RTMPose-s (Halpe-26) and
YOLOX-tiny (~100 MB total, zips are extracted to `models/`). After that
everything runs offline. No PyTorch, no CUDA: ONNX Runtime / OpenVINO runtime.

The M3 lifter models (`models/motionbert_lite_h36m.onnx` 64 MB,
`models/videopose3d_h36m.onnx` 68 MB) are ONNX graphs shipped with the
project; the app loads them only through ONNX Runtime / OpenVINO runtime.
There is no PyTorch dependency anywhere (runtime, tests, scripts or build).
`python scripts/download_models.py --only lifter` only checks that both ONNX
files exist. `openvino` is optional (`pip install -e ".[dev]"`); if it is
missing or fails, the lifter runs on ONNX Runtime CPU.

## Use

```powershell
mocap run walking.mp4 -o walking.bvh     # or: python -m mocap.cli run walking.mp4
mocap bench walking.mp4                  # per-stage timing + peak RAM
mocap preview walking.mp4 -o preview.mp4 # video | fitted skeleton, side by side
mocap compare walking.mp4 -o compare_report.md   # MediaPipe vs RTMPose + 3D lifter
mocap-gui                                # desktop GUI (or: python -m mocap.gui)
```

GUI (PySide6, software rendered, no OpenGL/GPU): drag a video or Open video,
settings panel mapped to `config.yaml` (backend, smoothness, root motion,
FOV, subject height, output fps/scale/axis, output folder, threads, memory
limit), Run with stage progress + ETA + Cancel (worker process), side-by-side
preview (video+2D keypoints | BVH skeleton, orbit/zoom, floor grid, root
trail), timeline with red problem-frame ticks, quality panel, Export BVH,
Compare backends table, Save diagnostics zip, batch queue, log pane. See
`docs/USER_GUIDE.md` and the screenshots in `docs/screenshots/`. Settings
live in `%APPDATA%\LightMocap\gui_settings.json`. No network, no telemetry.

`run` writes a BVH next to the video if `-o` is omitted and prints the fit
round-trip error (`Fit: FK round-trip error X cm mean, stretch ratio Y`).
Exit code 1 with a one-line `error:` for missing person / unsupported codec /
memory limit, exit code 2 for a missing input file. Warnings (person missing in
some frames, camera may be moving) print to stderr and the run still completes.

`compare` runs both backends (`mediapipe` and `rtmpose_lifter`) in subprocesses
on the same clip and writes a markdown report: detection rate, 2D and 3D
jitter (raw and after cleanup), bone-length variance (raw and after
cleanup+smooth), per-stage time, pose FPS, peak RAM, fit error, stretch ratio,
BVH rotation-step statistics, lifter provider, cleanup counts.

Backend is chosen by `pose2d.backend` in `mocap/config.yaml` (`mediapipe` by
default; `rtmpose` for the RTMPose path). `pose2d.lifter` selects the RTMPose
3D source: `enabled: true` + `kind: motionbert_lite | videopose3d` (default
MotionBERT-Lite), `provider: auto | openvino_gpu | openvino_cpu | cpu`, or
`enabled: false` for the legacy pinhole lift. `run_pipeline(video, cfg,
backend_name="rtmpose_lifter")` forces the lifter for one call; in the GUI the
"RTMPose + 3D lifter (M3)" entry maps to this, "RTMPose + pinhole lift
(legacy M2)" to the old approximation.

Config is a single file: `mocap/config.yaml` (video, backends, skeleton
mapping, cleanup, skeleton_fit cleanup/smooth, root_motion, world axes,
output, bench limits). Paths inside it resolve against the project root.

## What the output is right now

- 24-joint skeleton with feet (pelvis root, hips/knees/ankles/heels/toes,
  spine, thorax, neck, head, head_top, shoulders, elbows, wrists, hands),
  hierarchy and rest offsets in the BVH file from `mocap/config.yaml`.
- Positions: MediaPipe world landmarks, or (RTMPose, Halpe-26 2D) the M3
  temporal 3D lifter in `mocap/skeleton/lifter.py` (MotionBERT-Lite or
  VideoPose3D, H36M-17 2D input from the cleaned Halpe-26 stream, metric scale
  from the pinhole body height; feet/hands attached from the pinhole lift in
  `mocap/skeleton/lifting.py`), converted once to **y-up** world axes
  (`skeleton.world_axes: [0, -1, -2]`), metres, root at the origin. If the
  lifter is disabled or unavailable, the pinhole lift (horizontal FOV 60 deg,
  body height 1.6 m approximation, rest-length depth offsets) is used and a
  warning is added to `result.warnings`.
- **Approximate root motion** (default on, `output.root_motion: true`;
  `root_motion.mode: approx`): X/Z derived from the 2D hip position and
  apparent body scale (pinhole camera, FOV 60 deg, body height assumption),
  smoothed heavily (One Euro 0.4 Hz). Y is 0. This is **approximate**, not
  measured: it assumes a static camera and a known body height; it warns
  (`Camera may be moving...`) when the apparent body size drifts. Set
  `root_motion.mode: off` or `output.root_motion: false` to disable.
  MediaPipe world landmarks are hip-centred, so there the root path is the
  same 2D-scale approximation, not body-measured translation.
- BVH channel order **ZXY**, rotation channels per joint fitted from the 3D
  bone directions; rest pose uses median bone length over the clip so the
  skeleton does not stretch.
- Rotation glitches (Correction 2): before fitting, bone-length outliers are
  rejected (bone deviating > 25% from its clip median marks the joint missing
  and fills it from neighbours); after fitting, local rotations are smoothed
  in **quaternion space** (Savitzky-Golay window 5, polyorder 2 on world
  rotations, then back to local; never Euler), with a hard per-frame step cap
  (`max_step_deg: 59`).  The knee/elbow twist reference (bend-plane normal)
  is blended to the previous roll when the limb is nearly straight
  (`skeleton_fit.twist_plane_lo/hi` 0.1 / 0.4).  The BVH Euler channels are
  made continuous by `continuous_euler` (per joint Viterbi DP over the two
  equivalent Euler branches, then per-channel 2*pi unwrap); every triple
  encodes the same rotation, so a channel never jumps except one unavoidable
  frame at a gimbal crossing.
- Fit error on the synthetic clip: MediaPipe 1.29 cm mean FK error, stretch
  0.994; RTMPose + MotionBERT-Lite 2.15 cm, stretch 1.007 (pinhole lift was
  4.02 cm, stretch 1.071; VideoPose3D 4.85 cm, stretch 0.987). Fit error
  measures fidelity to the detector/lifter output, **not** accuracy against
  ground truth.
- Frames where no person is detected repeat the nearest detected pose, and a
  warning is printed (`Low confidence: ...`).

## Samples status

- `samples/synthetic_walk.mp4` — animated test clip (180 frames, a mannequin
  walking in place). Used for the motion regressions; generation script
  `scripts/make_synthetic_clip.py`.
- `samples/synthetic_walk.bvh` — BVH output of that clip (24 joints, 180
  frames, 30 fps; 60 of 72 rotation channels vary with std > 1 deg, max
  18.8 deg std; root X/Z path range 0.11 / 0.05 m from the approximate root
  motion).
- `samples/synthetic_walk_preview.mp4` — side-by-side video | fitted skeleton.
- `compare_report.md` — MediaPipe vs RTMPose + 3D lifter report on the real
  clip `samples/real/dance_street.mp4` (see table in Development below;
  the synthetic-clip numbers are kept in `docs/DECISIONS.md`).
- `samples/real/dance_street.mp4` — the first real moving-person clip
  (portrait 1080x1920, 25 fps, 381 source frames / 15.2 s, H.264; resampled
  to 30 fps -> 457 frames). Both backends detect the person in 457/457
  frames; root-motion warns that the camera may be moving (apparent body
  size drifts 14% for MediaPipe, 20% for RTMPose+lifter). `mocap compare`
  numbers measured on this clip are in Development below; they are based on
  a single clip, so treat the default recommendation as provisional until
  more real clips are checked.
- `samples/walk_6s.mp4`, `walk_18s.mp4`, `walk_6s_rot.mov`, `demo.mp4` — old
  samples: they are a looped still image (no motion); keep them for speed /
  memory measurements only, not as motion evidence. Their static exports are
  in `samples/static_for_speed_only/` (walk_6s.bvh, walk_6s_rot.bvh,
  walk_6s_preview_static.mp4).
- `samples/real/` is no longer empty, so the startup warning is gone; the
  synthetic-clip numbers in `docs/DECISIONS.md` remain the labelled
  PROVISIONAL baseline for the motion regressions.

## Blender import (Gate 1 check)

1. File > Import > Motion Capture (.bvh)... (add-on "Import-Export: Motion
   Capture" is enabled by default; if you drag the file into the viewport it
   uses the default settings).
2. Set Orientation = Y, Scale = 1.0, Frame Rate = 30, Start frame = 0, and
   clear the rotation field.
3. Press Space. The figure should stand upright (rotate the armature 90 deg
   about X if your scene is Z-up) and the limbs visibly swing; the root stays
   near the origin plus the approximate root path (see above).

## Recording tips (also the basis for the in-app help)

- Fixed camera on a tripod, 30 or 60 FPS, shutter fast enough to avoid blur.
- Full body in frame the whole time, with space around the feet.
- Even lighting, plain background, clothing that contrasts with the
  background and is not baggy.
- Camera at chest to waist height, 3 to 5 m away.
- Portrait or landscape both work; rotated phone videos are handled (OpenCV
  reports rotation metadata; we disable its auto-rotation and apply it).
- Keep orientation constant.

## Known limits (be honest about these)

- Monocular depth is ambiguous for forward/back motion. The **root motion is
  approximate** (2D hip position + body-scale pinhole model, Y = 0, assumed
  static camera and 1.6 m body height); it is not measured translation. The
  camera-motion warning is a body-size drift heuristic, not camera tracking.
- No ground-truth motion data exists here. Fit error is round-trip fidelity
  to the detector's own 3D (MediaPipe) or lifted 3D (RTMPose) target, **not**
  accuracy against ground truth. Do not read it as mocap accuracy.
- RTMPose is 2D only (`rtmlib` Halpe-26); its 3D comes from the M3 temporal
  lifter (MotionBERT-Lite by default, VideoPose3D optional) or the legacy
  pinhole lift (FOV 60 deg, body height 1.6 m). On the synthetic clip the
  lifter is far better than the pinhole lift for 3D consistency (bone-length
  CV 0.179 vs 0.320 raw, fit error 2.15 vs 4.02 cm, stretch 1.007 vs 1.071)
  and gives a cleaner BVH (max rotation step 26.3 vs 55.9 deg for MediaPipe),
  but RTMPose's 2D is still noisier than MediaPipe's (2D jitter 10.4 vs 2.9 %
  body height raw) and the lifter adds ~0.4 s per 180-frame clip. RTMPose-m
  runs at ~52-54 FPS here (well above the 20 FPS fallback threshold, so the s
  fallback did not trigger on this clip). **The lifter weights (MotionBERT,
  VideoPose3D) are trained on Human3.6M and are research-only** — see
  `MODELS.md`; use them for evaluation only.
- The lifter predicts H36M-17 only: heels, toes and hands are attached from
  the pinhole lift's parent→child offsets (scaled to the model's metric
  scale). Foot/hand bones are therefore the least reliable part (toe bone
  length CV ~0.5–0.6 raw, many bone-length outlier flags) until M4 adds
  foot-contact/ground-plane handling.
- The lifter's 3D is root-relative with a per-window crop-scale normalisation
  (MotionBERT); absolute metric scale comes from the pinhole body-height
  estimate (FOV 60 deg, 1.6 m), not from the model. Depth (z) is monocular
  and unverified against real motion capture; fast motion outside the
  training distribution (or unusual camera angles) may fail silently.
- VideoPose3D was measured on the same clip: fit 4.85 cm, stretch 0.987,
  lifter time ~0.56 s per 180 frames on OpenVINO CPU (vs 0.40 s for
  MotionBERT-Lite on OpenVINO GPU); it is selectable but MotionBERT-Lite is
  the default lifter.
- RTMPose's 2D landmarks are noisier and it occasionally mirrors the whole
  pose for a stretch of frames (left/right labels swapped). The backend
  detects the flip against the previous frame's hip-line side and mirrors the
  pose back; remaining per-limb swaps are caught by the cleanup outlier
  rejection and gap fill.
- 2D cleanup (confidence gate 0.3, temporal outlier rejection, cubic gap fill
  up to 8 frames, One Euro min_cutoff 1.0 / beta 0.05) reduces jitter but
  cannot recover detail hidden by the detector.
- Rotation smoothing is quaternion-space Savitzky-Golay on world rotations
  with a hard 59 deg/frame local step cap; fast motion above that cap is
  slowed at the clamp frames rather than preserved exactly.
- Twist (roll about each bone) is only defined where there is a twist
  reference (torso shoulder line, knee/elbow bend-plane normal); straight
  limbs are swing-only. Hands and head have no twist source.
- MediaPipe's tracking filter drops a few frames on some clips (e.g. the
  rotated sample: 31/180).
- Old `samples/walk_*.mp4` are a looped still (speed tests only).
- Real clip `samples/real/dance_street.mp4` (first real clip): both backends
  warn of camera motion / apparent body-size drift (14% MediaPipe, 20%
  RTMPose+lifter), so root motion on it is approximate and may be wrong;
  MediaPipe's bone-length max CV after cleanup+smooth is 0.818 (a few
  severe outlier frames).  Neither backend has a true rotation step > 50 deg
  (max 18.9 / 36.2 deg).  The Euler channel output can still show a
  single-frame jump > 60 deg at a gimbal crossing where no ZXY representation
  avoids it (mediapipe 2 frames, max 76.9 deg; rtmpose 1 frame, 99.4 deg —
  the DP is the brute-force optimum there).  RTMPose+lifter's feet/hands
  still come from the pinhole attachments and its weights are research-only.

## Development

```powershell
python -m pytest -q                       # unit + small integration tests
mocap bench samples/walk_18s.mp4          # sample numbers below
mocap compare samples/real/dance_street.mp4  # both backends, writes compare_report.md
```

Samples in `samples/` are test assets only (walk_*.mp4 cropped from the
OpenMMLab MMPose demo video; check its license before redistributing;
`synthetic_walk.mp4` is generated locally by `scripts/make_synthetic_clip.py`).

Measured on this machine (i5-12400, 4 intra-op threads, OFFLINE):

| Clip | Backend | Frames | Wall | Pose | Pose FPS | Peak RSS | Fit (FK round-trip) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dance_street.mp4 (real, 1080x1920 -> 540x960, 25->30 fps) | MediaPipe full | 457 | 6.7 s | 4.7 s | 97.6 | 305 MB | 2.46 cm mean |
| dance_street.mp4 (real, 1080x1920 -> 540x960, 25->30 fps) | RTMPose-m + YOLOX-tiny + MotionBERT-Lite (M3) | 457 | 13.3 s | 8.8 s (+1.2 s lifter) | 51.9 | 321 MB | 3.02 cm mean |
| synthetic_walk.mp4 (640x720, moving) | MediaPipe full | 180 | 3.8 s | 1.7 s | 104 | 215 MB | 1.29 cm mean |
| synthetic_walk.mp4 (640x720, moving) | RTMPose-m + YOLOX-tiny + MotionBERT-Lite (M3) | 180 | 6.9 s | 3.4 s (+0.4 s lifter) | 54 | 233 MB | 2.15 cm mean |
| synthetic_walk.mp4 (640x720, moving) | RTMPose-m + YOLOX-tiny + pinhole lift (legacy M2) | 180 | 4.6 s | 3.5 s | 52 | 233 MB | 4.02 cm mean |
| walk_6s.mp4 (540x694, static) | MediaPipe full | 180 | 3.5 s | 1.8 s | ~98-105 | 216 MB | 0.37 cm mean |
| walk_18s.mp4 (540x694, static) | MediaPipe full | 540 | 6.7 s | 5.1 s | ~107 | 217 MB | - |

Startup (import + model load) ~0.6 s per backend. Budget: pose >= 20 FPS,
RAM < 4 GB, peak stage < 1.5 GB - all met with a wide margin.

MediaPipe vs RTMPose + 3D lifter on the real clip
(`samples/real/dance_street.mp4`, `mocap compare`; full table in
`compare_report.md`):

| Metric | MediaPipe | RTMPose + MotionBERT-Lite |
| --- | --- | --- |
| Detection rate | 457/457 | 457/457 |
| 2D jitter raw (% body height / frame^2) | 1.279 | 1.617 |
| 2D jitter after cleanup | 0.611 | 0.647 |
| 3D jitter raw (% 3D body extent / frame^2) | 1.994 | 0.444 |
| 3D jitter after cleanup/smooth | 0.289 | 0.121 |
| Bone-length variance CV, raw 3D (mean / max) | 0.089 / 0.411 | 0.111 / 0.274 |
| Bone-length variance CV, after cleanup+smooth (mean / max) | 0.113 / 0.818 | 0.101 / 0.261 |
| Fit error (cm, FK round-trip, not accuracy) | 2.46 | 3.02 |
| Stretch ratio | 0.998 | 1.008 |
| Max BVH rotation step (deg/frame) | 18.9 | 36.2 |
| Frames with a rotation step > 50 deg | 0 | 0 |
| Frames with a rotation step > 60 deg | 0 | 0 |
| Pose FPS | 97.6 | 51.9 (+lifter 1.2 s, 3 windows) |
| Wall time (s) | 6.70 | 13.28 |
| Peak RAM (MB) | 305 | 321 |
| Lifter provider chosen (auto) | - | OpenVINO GPU |
| Warnings | camera may be moving (14% drift) | camera may be moving (20% drift) |

Synthetic-clip cross-check (`samples/synthetic_walk.mp4`, kept in
`docs/DECISIONS.md`): detection 180/180 both; 2D jitter 2.94 vs 10.42 raw;
3D jitter 0.44 vs 0.26 after cleanup; fit 1.29 vs 2.15 cm; pose FPS 102 vs
54; peak RAM 216 vs 234 MB.

**Default recommendation — PROVISIONAL (measured on one real clip +
synthetic): MediaPipe stays the default.** It is ~1.9x faster on the real
clip, uses less memory, has lower fit error and lower max rotation step
(18.9 vs 36.2 deg; neither backend has a frame > 50 deg now).  RTMPose +
MotionBERT-Lite has lower 3D temporal jitter (0.12 vs 0.29 after cleanup)
and bone-length mean CV (0.101 vs 0.113).  Fit error is a round-trip fidelity
to the detector output, not accuracy.  Both backends trigger the
approximate-root-motion camera-motion warning on this clip (14% / 20%
body-size drift), so the root path on this clip is not trustworthy (a
camera-motion diagnostic that separates camera movement from subject-size
change is the next step).  `docs/DECISIONS.md` has the worst-frame tables
(bone-length outliers and rotation steps per backend).  Re-measure on more
clips in `samples/real/` before choosing a production default.
