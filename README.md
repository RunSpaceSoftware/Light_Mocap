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
Step 3 camera-motion diagnostic is in: sparse Lucas-Kanade optical flow on
background points outside the person box reports per-frame camera pan, zoom
and roll (`mocap/camera_motion.py`, `camera_motion.*` in `config.yaml`),
shown in the GUI Quality tab as "Camera" and as a `mocap compare` row; when
the background is static the old "Camera may be moving" warning is replaced
by "Camera static ... the body-size change is the subject's own motion".
Step 4 M4 is in (`mocap/m4.py`, `m4.*` in `config.yaml`, GUI "Ground and
feet" checkbox, contact frames as green ticks on the timeline): ground plane
from the lowest foot points (floor Y=0), foot-contact detection, anti-skate
lock of planted feet (root path + two-bone leg IK; lock-frame foot speed
0.10-0.15 -> 0.000 m/s on the real clip with MediaPipe), joint limits
(knees 15-170, elbows 10-165, spine/torso upright 55 deg) and limb-flip
damping.  On the RTMPose+lifter targets of the same clip the anti-skate
target is NOT fully met (worst lock frame 0.242 m/s, conflict of two locked
feet at full leg extension) — see known limits.  Not yet: M5 IK constraints,
rigs, retargets, export to glTF/FBX.  See `docs/DECISIONS.md`, `MODELS.md`,
`samples/` status below.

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
mocap gui-bench walking.mp4              # GUI preview cost per frame (ms), single + compare view
mocap-gui                                # desktop GUI (or: python -m mocap.gui)
```

GUI (PySide6, software rendered, no OpenGL/GPU): drag a video or Open video,
settings panel in a fixed-width left column mapped to `config.yaml` (Basic:
backend, lifter provider, smoothness, root motion, ground and feet, hands
and fingers, head and face (optional, off by default), output
folder; collapsible
Advanced: FOV, subject height, output fps/scale/axis, threads, memory limit),
Run with stage progress + ETA + Cancel (worker process), centre preview
(video+2D keypoints with thin L cyan / R orange hand skeletons | BVH skeleton
with finger chains, orbit/zoom, floor grid, root trail; only
this splitter has a handle), playback at the clip rate from a background
frame stream over a one-time timeline-aligned preview proxy (see
`docs/DECISIONS.md` Gate A+B: 3.9 ms/frame single view, 5.1 ms compare),
timeline with red problem-frame ticks and green M4 foot-contact ticks,
right-hand tabs (Quality: detection, gaps, bone outliers, rotation step, fit
error, 2D cleanup, root motion, camera, feet/ground, anti-skate, joint limits,
hands (per-hand detection rate + confidence + landmark fit, NOT accuracy),
head/face (detection, hidden/turned-away frames, head twist);
Export & Compare with a stretch-column compare table, Batch, Log), compare
view with two panes (video+2D over 3D per backend, synced timeline,
worst-frame highlights), Save diagnostics zip. See `docs/USER_GUIDE.md` and
the screenshots in `docs/screenshots/`. Settings live in
`%APPDATA%\LightMocap\gui_settings.json`. No network, no telemetry.

`run` writes a BVH next to the video if `-o` is omitted and prints the fit
round-trip error (`Fit: FK round-trip error X cm mean, stretch ratio Y`).
Exit code 1 with a one-line `error:` for missing person / unsupported codec /
memory limit, exit code 2 for a missing input file. Warnings (person missing in
some frames, camera may be moving) print to stderr and the run still completes.

`compare` runs both backends (`mediapipe` and `rtmpose_lifter`) in subprocesses
on the same clip and writes a markdown report: detection rate, camera motion,
M4 ground / foot contact / anti-skate speed / joint limits, 2D and 3D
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
  smoothed heavily (One Euro 0.4 Hz). The estimate itself leaves Y at 0; M4
  (below) adds the floor offset, so with M4 on the exported root Y is the
  pelvis height above the floor (0.82 m on the real clip) and the floor is
  Y = 0; with M4 off root Y is 0. This is **approximate**, not
  measured: it assumes a static camera and a known body height; it warns
  when the apparent body size drifts, and the camera-motion diagnostic below
  decides whether that warning stays. Set `root_motion.mode: off` or
  `output.root_motion: false` to disable.
- **M4 ground, feet and limits** (`mocap/m4.py`, `m4.*`; default on;
  GUI "Ground and feet" checkbox -> `m4.enabled`): runs on the root-relative
  3D targets before the rotation fit.  (1) Ground plane: floor = 1st
  percentile of the per-frame lowest foot point (heel/toe), body shifted so
  floor Y = 0, then the body is pulled vertically down while a foot is within
  `near_floor_m` 0.12 m of the floor (max `max_crouch_m` 0.15 m).  (2) Foot
  contact: clearance above the floor <= 0.06 m AND 3D speed <= 0.15 m/s
  (`contact.height_m`, `contact.max_speed_ms`); shown as green ticks on the
  GUI timeline and counted in the Quality tab / compare report.  (3)
  Anti-skate: runs of >= 3 contact frames on a foot point are locked at their
  median position; the horizontal correction goes to the whole body (= root
  path, added to the root translation) and the two-bone leg IK removes what
  two conflicting locks leave (knee bend plane kept, reach clamped).  (4)
  Joint limits: knees 15-170 deg, elbows 10-165 deg (clamped by moving the
  child joint on its sphere, bone lengths kept), torso tilt from +Y limited
  to 55 deg (`limits.spine`), limb bend-plane flips (> 70 deg/frame) damped.
  Measured on `samples/real/dance_street.mp4` (MediaPipe): floor shift
  -0.871 m, crouch 11.2 cm, 177 contact point-frames (toes only; heels never
  reach the floor), 28 plants, lock-frame foot speed 0.099/0.149 -> 0.000/
  0.000 m/s (median/max; target < 0.02 m/s met), 0 joint-limit clamps on this
  clip, fit error unchanged at 2.46 cm.  RTMPose+lifter on the same clip:
  37 plants, lock-frame speed median 0.000 / p90 0.023 / max 0.242 m/s —
  target NOT fully met (two locked feet at full leg extension), and its
  joint limits clamp a lot (knee 170 deg on 388 frames, elbow on 154).
- **Camera-motion diagnostic** (`mocap/camera_motion.py`, `camera_motion.*`):
  sparse Lucas-Kanade optical flow on background corner points outside the
  person box (keypoint bounding box padded by 8%), forward-backward checked,
  per-frame translation (median displacement), zoom and roll (least-squares
  similarity, only when the tracked points span >= 15% of the frame);
  cumulative pan/zoom/roll per frame.  Verdict `camera_moved` when pan >= 5%
  of the frame width, |zoom - 1| >= 4% or |roll| >= 1.5 deg; a flat backdrop
  (< 5% textured background pixels) makes it **inconclusive**.  A moving
  camera keeps the "Camera moving: ... root motion is approximate" warning;
  a static camera replaces it with "Camera static (...): the X% body-size
  change over the clip is the subject's own motion, not camera zoom."
  Measured on `dance_street.mp4`: camera static, pan 3.9% of width (21 px),
  zoom 0.4%, roll 0.38 deg (457/457 frames, 2.4 s); a synthetically warped
  copy with a known 60 px pan + 8% zoom is detected as moving (8.5% pan,
  6.3% zoom).  Shown in the Quality tab ("Camera") and in `mocap compare`.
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
- **Hands and fingers** (`tracking.hands.*`, default off; GUI "Hands and
  fingers"): each body wrist/elbow places a square crop cut from the
  **full-resolution** source frame, axis-aligned (side = `crop_scale` 2.5 x
  estimated hand length = `hand_size_forearm_ratio` 0.75 x forearm,
  body-height fallback).  One MediaPipe HandLandmarker in VIDEO mode **per
  hand** (`mode: per_hand_video`, each with strictly increasing timestamps;
  `per_hand_image` = stateless IMAGE mode; `baseline` = the old single shared
  landmarker) on the crop; optional 1.6x retry crop on loss
  (`redetect_scale`); optional upright rotation of the crop
  (`rotate_upright: false` by default — measured worse, see
  `docs/DECISIONS.md`).  Thresholds: detection/presence/tracking
  `min_confidence` 0.25.  Left/right is always the body wrist the crop came
  from (model handedness recorded only, ignored; duplicate-hand suppression
  as before).  Hand-shape plausibility check on every detection
  (`hand_plausibility`: finite, chain length vs hand size 0.4-2.0, collapsed
  palm, finger root ordering, finger-tip self-intersection, finger bones
  0.02-2.5 x palm, 3D edge-on palm): implausible shapes at score <
  `min_confidence_validated` 0.25 are rejected (with the detection threshold
  also 0.25 this rejects almost nothing in practice — measured: 16.5% /
  22.7% of calls flagged, 0 rejected) and implausible shapes above are
  flagged; the flag/reject counts are reported (`plausibility_flagged` /
  `plausibility_rejected`).
  Offline temporal gating per hand (`postprocess_hand`, state per frame):
  `tracked` (real detection) -> gaps <= `predict_frames` 8 are `predicted`
  (interpolated between neighbouring detections, linear extrapolation clamped
  to 0.25 x hand size at the clip ends) -> longer gaps fade to the relaxed
  rest hand (`faded` -> `relaxed`) and return with a 4-frame `blend_in`
  (quaternion SLERP from rest).  No frozen "hold" state any more.  Step 8
  additions (all measured, see `docs/DECISIONS.md` Step 8):
  (1) **offline bidirectional propagation** (`tracking.hands.propagation`,
  `enabled: true`): from high-confidence seeds (score >= 0.85) walk gaps
  <= `max_gap` 45 frames forward and `fwd_frames` 16 / backward `bwd_frames` 8
  on a tight crop centred on the previous/next accepted hand landmarks
  (stateless IMAGE landmarker, ROI 2x max(landmark bbox, 0.8 hand size)); a
  hit is kept only when it agrees with the neighbour on wrist step (<= 0.45
  hand sizes), distance to the interpolated gap-end wrist (<= 0.6), hand
  size ratio (0.7-1.3), finger-bone direction change (<= 45 deg), shape
  plausibility and score >= 0.5.  Result on the two clips: street L 81.8 ->
  82.5%, street R 49.2 -> 54.3% (non-real share 59.1 -> 53.4%), urban L
  95.3 -> 96.1%, urban R 99.1%; flicker unchanged or lower on the shared
  frames; +1-3 s.  (2) **fist / curl check** (`hand_curl_metrics`, from 2D
  landmarks: bend = sum of phalanx bend angles, chord = |tip-MCP| / segment
  sum; curled = bend >= 90 deg AND chord <= 0.80, extended = bend <= 50 AND
  chord >= 0.85; fist = >= 4 of index/middle/ring/pinky curled): if a detected
  neighbour of a gap is a fist, the gap's fade target is the fist rest pose
  (`fist_flex_deg` 65) instead of the relaxed open hand.  Before/after on
  `dance_street`: 42 non-tracked frames change (up to 37.9 px at the hand),
  fist output L 161 / R 266 frames.  FiFitting
  (mocap/skeleton/hand_fit.py + mocap/skeleton/wrist_fit.py): Step 9 Part
  B anatomical wrist model.  Per frame the measured hand frame F and the
  body-pose forearm frame G give L = G^T F = Rz(dev) Rx(flex) Ry(twist):
  twist +-90 deg, flex +-80 deg, deviation -30..+20 deg.  The palm-normal
  sign ambiguity is resolved per frame by temporal continuity (previous
  accepted twist, gap reset 10 frames) + body prior (back of the hand faces
  outward -> palm normal towards the body, weight 0.35) + anatomy penalty;
  frames whose winner is still beyond 90 + 20 deg are orientation outliers
  (discarded, not clamped).  Low-confidence frames (palm edge-on |n.z| <
  0.25; fingers foreshortened ratio < 0.45; predicted/blend/faded weight <
  1; outliers) are interpolated from the confident frames of the same active
  run (0 = body-pose wrist), the twist is median-filtered (5-frame window,
  30 deg), angles are Savitzky-Golay smoothed, and the local hand rotation is
  quaternion-smoothed and step-capped (wrist 20 deg/frame, fingers 20, 12 on
  foreshortened frames; pairwise cap = min of the two frames).  Foreshortening
  ratio = mean 2D/3D finger chain (px/m) divided by the in-plane scale
  estimated from palm segments (largest 2D/3D ratio) -> independent of
  camera distance.  Fingers are fitted from MediaPipe's metric
  hand_world_landmarks (one camera, hand-relative, not 2D-lifted); 2D
  landmarks are used for curl, foreshortening and overlays.  40 finger joints
  (<side>_<finger>_<segment>; anatomical limits from 	racking.hands.limits;
  flex/abduct clamped; open-hand flex cap 35 deg when 2D chord >= 0.85; 3D
  SLERP hold with alpha 0.5 on foreshortened frames) smoothed in quaternion
  space (Savitzky-Golay window 7, smooth.max_step_deg now 20) inside active
  runs only, then the return SLERP.  -> BVH with 64 joints (24 body + 40
  fingers; channel order ZXY, one motion row per frame).  ingers: false
  keeps the 24-joint skeleton with the constrained wrist twist.  Body-only
  runs never change.  On the two real clips (provisional, no ground truth;
  fit fidelity, detection rate, diagnostics only): detection unchanged by
  Part B (street L 82.5% / R 54.3%, urban L 96.1% / R 99.1%); palm sign flips
  0 (the raw measured normal flips 39/37/20/45 times per hand, all resolved),
  twist wrap flips 4 -> 0 and 2 -> 0 on the right hands, max |twist| 176 ->
  91 deg, jump frames (> 20 deg/frame) 198/297/49/122 -> 0, wrist step max
  30 -> 10.3-20 deg, finger step max 30 -> 20 (12 on foreshortened frames),
  finger-bone flicker 11.3/14.5/6.6/9.7 -> 8.1/10.6/5.5/7.9 deg, no
  bend-plane flips, hand fit fidelity 3.1-4.1 cm -> 5.0-6.7 cm (clamping
  to anatomically plausible orientations).  Diagnostics:
  mocap hands-diag <video> --out DIR [--save-npz f.npz] (plots + worst-20
  frames), scripts/validate_hands_dynamics.py --labels
  docs/validation_labels_hands_gestures.json for the controlled clip
  (not recorded yet).  Finger tracking from one camera is noisy and limited
  by hand pixel size (hands are 114-158 px here): fists, blur, hands behind
  the body, hands crossing each other / near the face fail and become
  predicted or relaxed; single-camera 3D depth is weak (fingers pointing at
  the camera cannot be judged from a real clip yet).
  The GUI draws raw hand landmarks on the video:
  solid for real detections, dashed (other colours) for predicted / blend /
  faded / relaxed, and a state strip under the timeline.
- **Head and face** (`tracking.face.*`, default off; GUI "Head and face"):
  MediaPipe FaceLandmarker on a head crop from the full-resolution frame
  (centre = `head` joint, side = 2.0 x head height from shoulder width or
  body height).  It provides the facial transformation matrix -> head world
  rotation (converted once to world axes) and 52 blendshape weights.  Gating:
  a face missing for <= 8 frames holds the head rotation and expression, then
  the expression fades over 6 frames; yaw > 60 deg or pitch > 40 deg (turned
  away) holds the last valid head rotation for a converted face (weight 0 if
  the previous frame was not a valid face) and fades the expression.  The
  head/neck fit (`mocap/skeleton/head_fit.py`) twists `head` about its rest
  bone axis (neck/head positions unchanged) and `neck` by `neck_blend` 0.5 of
  it (capped at `max_twist_deg` 45); `head_top` follows the face pitch/roll.
  Blendshape weights are exported next to the BVH as `<name>.face.json` and
  `<name>.face.csv` (`tracking.face.export`); BVH itself has no blendshape
  channels.  GUI: face outline (jaw, brows, eyes, lips, nose) drawn on the
  video overlay, live blendshape-bar panel under the timeline following
  scrub/playback, and a 3D head gizmo in the 3D view driven by the head
  rotation from the BVH.  On the two real clips: face detected on 99.3% /
  99.7% of frames, 3 / 1 frames without a face, 5 turned-away frames on
  `dance_street`; head twist max 45 deg (capped) and 45 deg.  The blendshape
  values are not validated against a reference; off by default until
  validated on more clips.  Models: the GUI header shows "Hands: ON/OFF
  (model found/ MODEL MISSING)"; a stage whose model file is missing is not
  run — the GUI refuses with the download command and the startup check /
  Quality tab say so (`python scripts/download_models.py --only hands|face`).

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
  frames; apparent body size drifts 14% for MediaPipe and 20% for
  RTMPose+lifter, but the background is static (camera-motion diagnostic:
  pan 3.9% of width, zoom 0.4%, roll 0.38 deg; an independent 0->N feature
  match agrees), so the drift is the subject's own motion and the warning
  now says so. M4 on this clip (MediaPipe): floor -0.871 m, 177 contact
  point-frames (toes only), 28 plants, lock-frame foot speed 0.099/0.149 ->
  0.000/0.000 m/s (target met), 0 joint-limit clamps, fit error still
  2.46 cm; RTMPose+lifter: 37 plants, lock speed median 0.000 / max 0.242
  m/s (target not fully met), knee/elbow clamps on many frames.  `mocap
  compare` numbers measured on this clip are in Development below; they are
  based on a single clip, so treat the default recommendation as provisional
  until more real clips are checked.
- `samples/real/dance_urban.mp4` — second real clip (portrait 1080x1920,
  25 fps, 281 source frames / 11.2 s -> 337 frames @ 30 fps).  **The camera
  pans** (background flow: pan 33.3% of width, zoom 1.1%, roll 2.28 deg; an
  ORB homography between first/last frame agrees: 22% of width, scale 0.89),
  so the "Camera moving ... root motion is approximate and may be wrong"
  warning applies and the root path on this clip is not reliable.  Both
  backends detect the person in 337/337 frames.  MediaPipe: fit 2.28 cm,
  stretch 0.990, max rotation step 11.2 deg, 2D jitter 0.52 raw / 0.30 after
  cleanup, bone CV 0.070 mean / 0.309 max, M4 lock-frame foot speed 0.085/
  0.143 -> 0.000/0.034 m/s (target NOT met on 2 of 89 lock frames, r_heel
  plant f147-150), 1 knee clamp.  RTMPose + MotionBERT-Lite: fit 4.24 cm,
  stretch 1.030, max rotation step 35.2 deg (r_ankle f233-235, from the
  lifter's foot attach, not M4), bone CV 0.163/0.537, M4 lock speed 0.000/
  0.055/0.546 m/s (target NOT met, 56 of 257 lock frames), knees clamped
  120+40 frames, 2 flips; exported joint angles read up to 6-8 deg outside
  the M4 limit (fit moves the clamped targets back).  MediaPipe wrist/hand
  keypoints are noisy on this clip (f333-336, f15-20, 33-96% bone-length
  deviation; hands near the face).  Full numbers and the error list are in
  `docs/DECISIONS.md` Step 5; outputs under `tmp/step5/`.  With 2 real clips
  the backend recommendation is still provisional.
- `samples/walk_6s.mp4`, `walk_18s.mp4`, `walk_6s_rot.mov`, `demo.mp4` — old
  samples: they are a looped still image (no motion); keep them for speed /
  memory measurements only, not as motion evidence. Their static exports are
  in `samples/static_for_speed_only/` (walk_6s.bvh, walk_6s_rot.bvh,
  walk_6s_preview_static.mp4).
- `samples/real/` is no longer empty, so the startup warning is gone; the
  synthetic-clip numbers in `docs/DECISIONS.md` remain the labelled
  PROVISIONAL baseline for the motion regressions.

## Blender import (Gate 1 check)

The BVH rest skeleton is now a **canonical T-pose** scaled to the subject's
median bone lengths (`output.bvh.rest_pose: tpose`, default; `frame0` keeps
the old frame-0 rest directions). The posed motion is identical either way
(verified: posed FK max difference 1.4e-6 m on the real street clip), only the
rest pose and local Euler values change. T-pose rest means the imported
armature stands in a T-pose and retargets onto a normal T-pose character
without twisted limbs.

1. File > Import > Motion Capture (.bvh)... (add-on "Import-Export: Motion
   Capture" is enabled by default; if you drag the file into the viewport it
   uses the default settings).
2. Set Orientation = Y, Scale = 1.0, Frame Rate = 30, Start frame = 0, and
   clear the rotation field.
3. Press Space. The figure should stand upright (rotate the armature 90 deg
   about X if your scene is Z-up) and the limbs visibly swing; the root stays
   near the origin plus the approximate root path (see above).

### Check the import numerically (`scripts/blender_check_bvh.py`)

Our round-trip test uses our own reader, so it cannot catch an importer
convention mismatch. Run this in your Blender and send me the JSON:

```powershell
blender --background --python scripts/blender_check_bvh.py -- tmp/calibration/tpose.bvh tpose_blender.json --expected tmp/calibration/tpose.expected.json
blender --background --python scripts/blender_check_bvh.py -- out/dance.bvh dance_blender.json --expected tmp/calibration/swing.expected.json
```

The script imports with the standard Blender BVH importer, evaluates every
pose bone's world head position at the chosen frames, compares with the
expected JSON (calibration set written by `mocap calibrate-bvh --out tmp/calibration`)
under both the as-written and the Y-up -> Z-up alignment, reports per-joint
max/mean error, the best alignment, and the left/right mirror check of the
imported rest armature. Without `--expected` it still writes Blender's raw
pose-bone world positions so we can compare them to `mocap check-bvh <file>.bvh`.

**Unverified here:** Blender is not installed in this environment, so the
actual import, the script's bpy calls and the alignment result are unchecked
until you run it. `mocap check-bvh` covers the independent pure-Python FK
(second parser, agrees to 0.0 m on the calibration set).

### Retarget to a standard T-pose character (Blender)

1. Import the BVH (above). The armature rest pose is the T-pose; bone lengths
   follow the subject (metres, 1 unit = 1 m).
2. Select your character's armature, then the imported armature, and use
   Pose Mode > Constraints > Add > Copy Rotation (or a Constraint set /
   `Retarget` add-on), mapping each BVH joint to the character bone of the same
   role (`pelvis`, `spine`, `thorax`, `neck`, `head`, `l_shoulder` ... `l_wrist`,
   `l_hip` ... `l_ankle`, `l_heel`, `l_toe`, fingers `l_thumb_mcp` ...).
   `mocap/retarget.py` / the `.retarget.json` beside a `.glb` contains the
   name maps for Mixamo / Rigify / Unity Humanoid / Unreal.
3. For wrists and feet add Copy Rotation with World Space -> World Space; for
   the pelvis also Copy Location from the BVH root so the approximate root
   path drives the character.
4. If the character's rest pose is a T-pose with palms down and arms along
   +-X like ours, no rest-offset correction is needed; otherwise enable the
   constraint's "Offset" or use the retarget add-on's rest-pose alignment.
5. Because the rest pose is now a true T-pose, a Mixamo/Rigify/Mixamo-style
   humanoid does not need the body rotated by hand; only the scene Z-up
   conversion (armature rotation X +90) applies.

## Face blendshapes in Blender (`.face.json` -> shape keys)

Run with "Head and face" on: the pipeline writes `<name>.face.json` and
`<name>.face.csv` next to the BVH (52 ARKit-named blendshape weights per
frame, `fps` stored in the file). `scripts/blender_apply_face.py` keys them
onto a mesh:

1. Import the BVH as above (body + head/neck rotation).
2. Select or create the mesh that should act (e.g. a face mesh with an
   ARKit-named shape-key set: `jawOpen`, `mouthSmileLeft`, ... or Blender
   `.L`/`.R` names). The mesh needs an armature modifier only if you also
   want the head to follow the BVH; the shape-key curves are independent of it.
3. Either in Blender: open the Scripting workspace, open
   `scripts/blender_apply_face.py` in the Text Editor, set
   `FACE_JSON = r"C:/path/clip.face.json"` and `MESH_NAME = "FaceMesh"` at the
   top of the file, then Run Script. Or headless:

   ```powershell
   blender --background scene.blend --python scripts/blender_apply_face.py -- --face C:/path/clip.face.json --mesh FaceMesh
   ```

   Options: `--start-frame 1` (default 1 = frame 0 of the clip), `--fps` to
   rescale keyframes to the scene rate, `--suffix-style blender|underscore|none`
   (ARKit `mouthSmileLeft` -> `mouthSmile.L` / `mouthSmile_L` / exact name),
   `--no-create-missing` (only drive keys that exist), `--clear-action`.
   Existing keys with matching names are reused; missing ones are created (so
   `--no-create-missing` only drives a pre-made ARKit shape-key set).
4. Set the scene frame rate to the clip fps (30) and press Space. The shape
   keys play back the expression curves; the head rotation comes from the BVH.
5. glTF export with morph targets: use `mocap run clip.mp4 --gltf` and import
   the `.glb` (see "glTF (.glb) export" below); `scripts/blender_apply_face.py`
   stays the way to key the blendshapes onto an existing character mesh.

Blender is not installed in this environment, so the in-Blender run is
**unchecked**; the script's name matching, file parsing and keyframing logic
are covered with a fake `bpy` in `tests/test_hands_face.py`.

## Export section: BVH + glTF + retarget map from the GUI (Step 9 Part C)

The **Export & Compare** tab has an **Export** box: format checkboxes
(BVH / glTF (.glb) / Retarget map), rest pose (T-pose default or frame 0),
include fingers, root motion, units (m / cm), axis (Y-up / Z-up), output
folder and base name, with the buttons **Export selected** and **Open output
folder**.  Below it, "Files written and read-back check" lists the files
written (path, size, frames) and the read-back result:

- BVH read-back: an independent second parser + FK compares every frame with
  the project's own parser (`independent FK diff 0.0 m`), plus the rest-state
  check (arms horizontal, mirror).
- glTF read-back: `verify_glb` recomputes FK from the `.glb` nodes + animation
  channels and compares against the BVH (position max 0.0014 mm, rotation max
  0.000 deg on the synthetic walk; 25 nodes, 48 channels, 0 morphs without
  face).

The same options live in the Settings panel (root motion, units, axis, base
name, folder are kept in sync).  The Batch tab has "Also export glTF (.glb)" (off by default: batch writes the
BVH; tick it to export .glb + retarget map for the queue entries).
CLI equivalent: `mocap run clip.mp4 --gltf` (or `output.gltf.enabled` in
`mocap/config.yaml`); options are the `export:` block in the config and
`output.bvh.rest_pose`.

Measured on `samples/synthetic_walk.mp4` (180 frames, 24 body joints, no
hands/face): `.bvh` 141.0 kB, `.glb` 143.5 kB, `.retarget.json` 4.6 kB;
BVH read-back independent FK diff 0.0 m; glTF vs BVH position max 0.0014 mm,
rotation max 0.000 deg.  `Export selected` runs the pipeline in the worker
process (same as **Run**), then writes the selected files and shows the
read-back lines under the file list.  Known limits: Z-up rotation is applied
to the root joint (all frames) and the root translation; the BVH offsets are
left in the Y-up skeleton frame (the FK convention makes that correct);
glTF Z-up is checked against our own BVH only, **not in Blender/Unity**;
"Root motion off" zeroes the root translation; "Include fingers off" drops
the 40 finger joints (24-joint skeleton; the two hand joints stay); units cm
scales the BVH offsets/root and the glTF translations by 0.01.

## glTF (.glb) export, retarget maps, validation, stress test (Step 8)

- **`.glb`** (`mocap/export/gltf.py`; `output.gltf.enabled: true` or
  `mocap run clip.mp4 --gltf`): glTF 2.0 binary with one node per joint (64
  with fingers on, 24 body-only), local rotation + translation
  (`R_local @ offset`, the BVH FK convention) animation at the clip fps, a
  skinned marker mesh (one octahedron per joint so an armature/skeleton is
  imported), and — when the face stage ran — a placeholder head ellipsoid
  with the 52 ARKit blendshapes as morph targets and a `weights` animation
  channel.  Only some morph deltas are shaped (jawOpen, mouthSmile, eyeBlink,
  browInnerUp, ...); replace the mesh with a real character head for a visible
  face — the animation data (the weights) is what transfers.  Read-back
  check `mocap.export.gltf.verify_glb` on both real clips: FK position error
  max 0.0001 mm, rotation error 0.000 deg, morph weight error 0.0 (see
  `tmp/gate/gltf/roundtrip.json`).
- **Retarget maps** (`mocap/retarget.py`, written next to the .glb as
  `<name>.retarget.json`): Mixamo (`mixamorig:*`), Rigify metarig deform
  bones, Unity Humanoid (`HumanBodyBones`), Unreal mannequin names, body +
  three phalanges per finger, with unmapped helpers (`hand_l/hand_r`, heels,
  finger tips) and axis notes.  The target rig's own retargeter still does
  the axis alignment.
- **Blender steps (.glb)**: `File > Import > glTF 2.0` the `.glb`; it arrives
  as an armature (`pelvis` ... `r_pinky_tip`) plus a `skeleton_markers` mesh
  parented to it, and (with face data) a `face_head` mesh with 52 shape keys
  whose weights are animated.  For Mixamo/Rigify/Unity/Unreal use
  `<name>.retarget.json` as the bone map in their retargeter (Blender:
  Rigify/auto-rig or a Copy Rotation constraint per mapped pair; Mixamo:
  upload the BVH and map `mixamorig:` names; Unity: Humanoid avatar
  auto-map by name; Unreal: IK Retargeter with the map).  **Blender, Mixamo,
  Unity and Unreal are not installed here: the imports and retargets are
  unverified**; only the own `.glb` read-back and the map contents are tested.
- **Validation clips** (`scripts/validate_hands_face.py`): put
  `samples/real/hands_gestures.mp4` and `samples/real/face_expressions.mp4`
  in place, run `python scripts/validate_hands_face.py --out validation_out`
  (lists candidate segments + `hands_preview.png`), confirm the timestamps in
  a labels JSON (format in `docs/validation_labels_example.json`) and rerun
  with `--labels`.  Outputs per-gesture finger flexion, extended/curled
  pattern agreement and a confusion-style table (agreement with labelled
  gestures), and face response plots (jawOpen, mouthSmile, eyeBlink,
  browInnerUp, gaze/yaw) with detectable/not-detectable calls.  **The two
  clips were not present at Step 8 gate time, so no results exist yet.**
- **Stress test** (5 min 1080p, 9000 frames, synthetic composition of the
  two real clips with black "person left" intervals and an overlaid second
  dancer; `tmp/stress/stress_summary.json`): see `docs/DECISIONS.md` Step 8
  §5 for time, peak RAM and the leave/return/two-person behaviour (single
  person only; a second person is ignored unless they are more confident).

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
  camera-motion diagnostic measures 2D image-space background flow (pan px,
  zoom factor, roll deg); it is not 3D camera tracking, its moving-camera
  thresholds are provisional (calibrated on one real static clip plus a
  warped copy), and it needs the person box (without keypoints the subject's
  motion leaks in); flat/featureless backgrounds make it inconclusive.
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
  length CV ~0.5–0.6 raw, many bone-length outlier flags), and the M4
  joint-limit clamps bite hard on its targets (knee 170 deg on 388 frames,
  elbow limits on 154 frames of dance_street); the M4 ground plane assumes
  the lowest foot point is on the floor, so imprecise lifter feet move the
  whole body vertically.
- M4 ground/feet/limits (default on, `m4.enabled`): the floor comes from the
  lowest foot points (1st percentile), so a clip where the feet are never
  both on the ground / a jump clip is not modelled specially — the crouch
  compensation pulls the body down whenever a foot is within 12 cm of the
  floor (clamped to 15 cm).  Contact detection uses the **root-relative**
  3D speed (<= 0.15 m/s, 3D), so real forward walking at > 0.15 m/s relative
  to the hips is not detected as planted and gets no anti-skate; in-place
  motion (the real clip, marching) works.  On `dance_street.mp4` MediaPipe
  only the toe points ever qualify as contact (heels stay 8-12 cm above the
  floor).  Anti-skate holds the lock frames to < 2 cm/s with MediaPipe
  (max 0.000 m/s) but NOT fully with RTMPose+lifter (median 0.000, p90 0.023,
  max 0.242 m/s: two feet locked at once with conflicting drift and a nearly
  straight leg, the root plan takes the average and the leg IK hits its
  length clamp).  The touch-down / lift-off frames at the edges of a lock and
  short contact runs (< 3 frames) are not locked and still move (all contact
  frames after M4: median 0.025 m/s, max 0.148 m/s with MediaPipe).  Joint
  limits were verified on synthetic poses only (knee 10->15 deg, elbow
  179.9->165 deg, flip 172->70 deg/frame, torso 70->55 deg); on the real clip
  with MediaPipe they did not trigger at all.  These thresholds are
  **provisional** (one real clip + one synthetic clip).  The GUI "Ground and
  feet" checkbox turns all of M4 off (`m4.enabled: false`); the M4 report is
  in `result.m4`, the metrics JSON and the `mocap compare` report.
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
- Real clip `samples/real/dance_street.mp4` (first real clip): the camera is
  static (background flow: pan 3.9% w, zoom 0.4%), the apparent body size
  drifts 14% (MediaPipe) / 20% (RTMPose+lifter) because the subject moves
  towards the camera, so root motion on it is still approximate (assumes
  known body height) but the camera-motion caveat does not apply;
  MediaPipe's bone-length max CV after cleanup+smooth is 0.818 (a few
  severe outlier frames).  Neither backend has a true rotation step > 50 deg
  (max 18.9 / 36.2 deg).  The Euler channel output can still show a
  single-frame jump > 60 deg at a gimbal crossing where no ZXY representation
  avoids it (mediapipe 2 frames, max 76.9 deg; rtmpose 1 frame, 99.4 deg —
  the DP is the brute-force optimum there).  RTMPose+lifter's feet/hands
  still come from the pinhole attachments and its weights are research-only.
- Real clip `samples/real/dance_urban.mp4` (second real clip): **the camera
  pans** (pan 33% of width, zoom 1.1%, roll 2.3 deg; ORB homography agrees),
  so the moving-camera warning is correct and the approximate root path is
  contaminated by the pan (do not trust root motion on this clip).  M4
  anti-skate misses its < 2 cm/s target on both backends here (MediaPipe
  worst lock frame 0.034 m/s on one short r_heel plant f147-150; RTMPose
  worst 0.546 m/s on f239, 56 of 257 lock frames > 2 cm/s) — short heel
  plants that overlap a toe plant of the same foot conflict; proposed fix:
  merge heel+toe into one lock per foot.  The RTMPose BVH can read 6-8 deg
  beyond the M4 knee/elbow limits after the rotation fit (knee 176-178 deg,
  elbow 179.5 deg) although the M4 targets were clamped; the MediaPipe BVH
  stays inside.  RTMPose has a 35 deg/frame r_ankle rotation step at
  f232-235 caused by the pinhole heel/toe attach on the lifter's swinging
  foot (not M4, not smoothing; under the 59 deg cap).  MediaPipe wrist/hand
  keypoints are noisy on this clip (raised hand near the face: 33-96%
  bone-length deviation at f15-20 and f333-336; cleanup fills them, BVH max
  step 11.2 deg) — do not trust hands on fast clips.  The baseline 3D
  detection is otherwise consistent: fit 2.28 cm, 0 frames > 50 deg, feet
  within 3 cm of the floor on 99% of frames (MediaPipe).  Timing anomaly:
  one compare run reported a MediaPipe stream loop of 16.3 s vs a 6.8 s
  bench for the same clip, unreproduced.
- Hands/fingers and head/face (both optional, off by default) are
  **provisional**: measured on 2 real clips only, no ground truth. Finger
  tracking from a single camera is noisy and limited by hand pixel size;
  fists, motion blur, hands behind the body, hands crossing or in front of
  the face fail (MediaPipe returns the wrong hand or landmarks); such frames
  are flagged by the shape check, rejected if the score is low, or predicted
  / faded / relaxed.  Hand detection rate on `dance_street` is still low for
  the right hand (49.2% with the chosen per-hand VIDEO mode at threshold
  0.25, up from 45.7%); the >= 70% target per hand there is **not met** and
  the non-real-frame target (< 15%) is **not met** for the right hand
  (predicted 37.9% + blend 8.3% + faded 9.2% + relaxed 3.7%).  The RTMPose
  hand backend was evaluated and rejected (always returns a pose, ~2.4x
  slower, 2x jitter, no 3D); upright crop rotation, predicted-centre crops,
  IMAGE mode and rejecting implausible detections were all A/B tested and
  are off by default (worse detection or flicker — see `docs/DECISIONS.md`).
  Head/face is off until validated on more clips; the blendshape files are a
  separate JSON/CSV sidecar (BVH cannot carry them; glTF morph targets do
  not exist yet) and `scripts/blender_apply_face.py` keys them onto a Blender
  mesh (the in-Blender run is unchecked — Blender is not installed here).
  Hand/face models are optional downloads (`scripts/download_models.py
  --only hands` / `--only face`) and their weights need a model-card check
  before commercial bundling (see `MODELS.md`).
- GUI preview: playback/scrubbing reads a timeline-aligned **display proxy**
  (mp4v MP4 in `%TEMP%\LightMocap\proxy\`, built once per clip in ~2.9 s for
  457 frames of dance_street, removed on exit).  It is a lossy downscaled copy
  used for display only (mean abs diff ~3/255 vs the pipeline frame); the BVH,
  keypoints and numbers always come from the real pipeline.  The proxy build
  is paid on the first seek/play after opening a clip (frame 0 is read
  directly from the source); the compare view shows the two backend BVHs at
  once and raises the GUI process RSS to ~290-320 MB (overhead over the 86 MB
  startup ~236 MB), close to the 300 MB overhead rule.  GUI playback timing
  was measured offscreen on this machine (30 fps timeline reached at ~29 fps,
  3.9 ms/frame single view, 5.1 ms compare view); smoothness on a physical
  display / real DPI scaling was not verified here (screenshots at
  QT_SCALE_FACTOR 125 % / 150 % were rendered offscreen).  MP4 previews
  (`mocap preview`, `mocap compare --preview`) are H.264 yuv420p now and need
  ffmpeg on PATH for H.264 (the compare preview falls back to mp4v without
  it).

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
| Camera motion (background flow, static camera) | static (pan 3.9% w, zoom 0.4%, roll 0.38 deg) | static (pan 3.9% w, zoom 0.3%, roll 0.29 deg) |
| M4 ground: floor shift / crouch | -0.87 m / 11.2 cm | -0.90 m / 11.4 cm |
| M4 foot contact frames (toe, heel) | 157 (r_toe 62, l_toe 115, heels 0) | 159 (r_heel 129, r_toe 124, l_heel 30, l_toe 0) |
| M4 anti-skate lock-frame foot speed before -> after (median/max m/s) | 0.099/0.149 -> 0.000/0.000, target < 0.02: met | 0.090/0.149 -> 0.000/**0.242**, target < 0.02: NOT met |
| M4 joint limits (clamped frames, flips damped) | none (0 / 0), torso tilt 21.9 deg | knee 153+235 at 170 deg, elbow 141+13, 7 flips, torso 18.1 deg |
| Warnings | camera static, 14% body-size drift is subject's own motion | camera static, 20% body-size drift is subject's own motion |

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
to the detector output, not accuracy.  The camera on this clip is static
(background flow pan 3.9% of width, zoom 0.4%, roll 0.38 deg; an independent
0->N feature match agrees), so the 14% / 20% body-size drift is the
subject's own motion (approaching the camera), not camera zoom; the root
path is still only an approximation (2D hips + body scale, assumed 1.6 m
body height, Y = 0) and its depth on this clip should not be trusted as
measured translation.  `docs/DECISIONS.md` has the worst-frame tables
(bone-length outliers and rotation steps per backend).  Re-measure on more
clips in `samples/real/` before choosing a production default.
