# Status, pipeline details and measurements

This file holds the long-form status notes that used to live in the README:
what the output is right now, the samples inventory, how each export works and
the performance numbers measured on this machine.  For the short view see
`README.md`; for known limits see `docs/KNOWN_LIMITS.md`; for the decision log
see `docs/DECISIONS.md`; for model sources and licences see `MODELS.md`.

**Current state (Step 9, Parts A-D done):** offline single-camera video ->
3D skeleton -> BVH / glTF (.glb) + retarget maps, from the CLI and a PySide6
desktop GUI.  Two real clips are in `samples/real/` (dance_street,
dance_urban); all backend statements remain **provisional** (2 real clips,
no ground truth) and finger/face stages are off by default until validated
on more clips.  The temporal lifter weights (MotionBERT-Lite, VideoPose3D)
are **RESEARCH ONLY** (Human3.6M) - see `MODELS.md`.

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
- **Hands** (`tracking.hands.*`, palm orientation on by default since 2026-12-25,
  relaxed fingers follow the palm; tracked fingers opt-in `--fingers`, GUI
  "Hands (palm orientation)" + "Track fingers (experimental)"): each body wrist/elbow places a square crop cut from the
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
  fingers; channel order ZXY, one motion row per frame).  fingers: false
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
- `samples/walk_6s.mp4`, `walk_18s.mp4`, `walk_6s_rot.mov`, `demo.mp4` — removed
  from the repository in Step 9 Part F (third-party / undocumented footage);
  older speed / memory numbers measured on them are kept in
  `docs/DECISIONS.md` as history only.  Their local exports were deleted too.
- `samples/real/` is no longer empty, so the startup warning is gone; the
  synthetic-clip numbers in `docs/DECISIONS.md` remain the labelled
  PROVISIONAL baseline for the motion regressions.

## Blender import (Gate 1 check)

The exported BVH and glTF use the **standard BVH convention** (a joint's
rotation orients its children's bones — what Blender's importers implement):
`pos[j] = pos[parent] + R_world[parent] @ OFFSET[j]`.  The pipeline converts
the fitter's internal rotations with `mocap.export.rest.to_standard` before
writing.  The BVH rest skeleton is a **canonical T-pose** scaled to the
subject's median bone lengths (`output.bvh.rest_pose: tpose`, default): legs
straight down, hips lateral (+-X), arms horizontal along +-X, feet forward;
`frame0` keeps the fitted frame-0 rest directions.  Both rest modes give a
standard-convention pose that round-trips exactly through standard FK; the
T-pose and frame-0 exports differ by at most 1.6-3 cm on the synthetic walk
(a standard rig cannot reproduce the fitter's independent sibling angles
exactly; measured T-pose vs the fitter's own positions: mean 0.33 cm / max
3.01 cm body, 1.56 / 4.83 cm with hands+face).

1. Keep the Export **Axis** at **Y-up** (the default).  Blender's BVH and
   glTF importers convert Y-up -> Blender Z-up `(x, -z, y)` themselves.
2. File > Import > Motion Capture (.bvh)... with the importer defaults
   (`axis_forward='-Z'`, `axis_up='Y'`); for a `.glb`: File > Import >
   glTF 2.0.  Leave the armature rotation at 0.
3. Press Space. The figure stands upright (Blender Z up), the rest pose is
   the T-pose (arms horizontal, legs straight), the pose bones match the
   exported joint positions to < 2e-6 m (Blender 5.3.1, MCP-checked), and the
   limbs visibly swing; the root stays near the origin plus the approximate
   root path (see above).  The BVH importer places the clip's frame 0 on
   Blender frame 1 (action 1..N); the glTF animation starts at 0 at the
   scene's frame rate (set the scene to the clip's fps, e.g. 30, before
   importing a `.glb` — default 24 plays it 1.25x slower).
4. **Z-up setting** (advanced): a Z-up BVH holds raw Z-up coordinates.  The
   default Y-up importer then puts it lying on its back.  Import it with
   `axis_forward='Y'`, `axis_up='Z'` (verified upright to 0.0006 mm), or
   simply export Y-up for Blender.  A Z-up `.glb` imports consistently with
   the Y-up one except for a +-90 deg rotation: rotate the armature object
   +90 deg about X (or use Y-up).

### Check the import numerically (`scripts/blender_check_bvh.py`)

Our round-trip test uses our own reader, so it cannot catch an importer
convention mismatch. Run this in your Blender and send me the JSON:

```powershell
blender --background --python scripts/blender_check_bvh.py -- tmp/calibration/tpose.bvh tpose_blender.json --expected tmp/calibration/tpose.expected.json
blender --background --python scripts/blender_check_bvh.py -- out/dance.bvh dance_blender.json --expected tmp/calibration/swing.expected.json
```

The script imports with the standard Blender BVH importer, evaluates every
pose bone's world head position at the action's frames (the importer puts the
file's frame 0 on Blender frame 1; the script maps expected rows by
`frame - action_start`), compares with the expected JSON (calibration set
written by `mocap calibrate-bvh --out tmp/calibration`) under both the
as-written and the Y-up -> Z-up alignment, reports per-joint max/mean error,
the best alignment, and the left/right mirror check of the imported rest
armature. Without `--expected` it still writes Blender's raw pose-bone world
positions so we can compare them to `mocap check-bvh <file>.bvh`.

**Verified on Blender 5.3.1 (installed here at
`D:\SteamLibrary\steamapps\common\Blender\blender.exe`; MCP for Blender on
localhost:9876):** calibration `tpose` / `arm_forward` / `swing` -> best
alignment `yup_to_zup`, max error 0.000 / 0.000 / 0.002 mm; Y-up T-pose BVH
of the synthetic walk -> max 2.2e-7 m (frame0 rest 2.7e-6 m), 64-joint
hands+face BVH -> 1.8e-7 m, glTF -> 1.4e-6 m (64 joints 1.8e-6 m), face node
on the head bone, no "zero length node" warnings.  `mocap check-bvh` covers
the independent pure-Python FK (second parser, agrees to 0.0 m).

### Retarget to a standard T-pose character (Blender)

1. Import the BVH (above, Y-up). The armature rest pose is the T-pose; bone
   lengths follow the subject (metres, 1 unit = 1 m).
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
5. No manual body rotation is needed for scene Z-up when importing Y-up
   (Blender's importer already puts the figure upright in Blender's Z-up).
   The retarget itself (Copy Rotation onto a character) is **unverified**
   (no character rig tested here).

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
  channels and compares against the BVH (position max 0.0015 mm, rotation max
  0.000 deg on the synthetic walk; 25 nodes, 25 channels = 24 rotations + root
  translation, 0 morphs without face; non-root node translations are the
  constant rest offsets).

The same options live in the Settings panel (root motion, units, axis, base
name, folder are kept in sync).  The Batch tab has "Also export glTF (.glb)" (off by default: batch writes the
BVH; tick it to export .glb + retarget map for the queue entries).
CLI equivalent: `mocap run clip.mp4 --gltf` (or `output.gltf.enabled` in
`mocap/config.yaml`); options are the `export:` block in the config and
`output.bvh.rest_pose`.

Measured on `samples/synthetic_walk.mp4` (180 frames, 24 body joints, no
hands/face, T-pose rest, standard convention): `.bvh` 136.8 kB, `.glb` 88.9 kB,
`.retarget.json` 4.6 kB; BVH read-back independent FK diff 0.0 m, standard FK
round trip 1.1e-6 m; glTF vs BVH position max 0.0015 mm, rotation max 0.000
deg; Blender import pose-bone error max 2.2e-7 m (BVH) / 1.4e-6 m (glTF).
`Export selected` runs the pipeline in the worker process (same as **Run**),
then writes the selected files and shows the read-back lines under the file
list.  Known limits: Z-up = raw Z-up coordinates (root rotation + root
translation rotated +90 deg about X, heights at +Z); Blender's default
importers assume Y-up, so a Z-up BVH needs `axis_forward='Y'`,
`axis_up='Z'` and a Z-up `.glb` needs a +90 deg X rotation of the armature
object after import (verified upright with those settings; Mixamo/Unity/
Unreal untested); "Root motion off" zeroes the root translation; "Include
fingers off" drops the 40 finger joints (24-joint skeleton; the two hand
joints stay); units cm scales the BVH offsets/root and the glTF translations
by 0.01.  `mocap run clip.mp4 --gltf` now writes the `.glb` even though the
config `export.glb` default is false.

## glTF (.glb) export, retarget maps, validation, stress test (Step 8)

- **`.glb`** (`mocap/export/gltf.py`; `output.gltf.enabled: true` or
  `mocap run clip.mp4 --gltf`): glTF 2.0 binary with one node per joint (64
  with fingers on, 24 body-only), standard TRS skeleton (constant rest-offset
  node translations, animated local rotation per joint, animated root
  translation only — the same standard convention as the BVH, converted by
  `rest.to_standard`) at the clip fps, a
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
- **Blender steps (.glb)**: set the scene frame rate to the clip fps (e.g.
  30), then `File > Import > glTF 2.0` the `.glb`; it arrives upright as an
  armature (`pelvis` ... `r_pinky_tip`, T-pose rest) plus a
  `skeleton_markers` mesh parented to it, and (with face data) a `face_head`
  mesh with 52 shape keys whose weights are animated and whose node follows
  the head bone.  Verified on Blender 5.3.1 (MCP): pose bones match the
  exported positions to 1.4e-6 m (24 joints) / 1.8e-6 m (64 joints).  For
  Mixamo/Rigify/Unity/Unreal use
  `<name>.retarget.json` as the bone map in their retargeter (Blender:
  Rigify/auto-rig or a Copy Rotation constraint per mapped pair; Mixamo:
  upload the BVH and map `mixamorig:` names; Unity: Humanoid avatar
  auto-map by name; Unreal: IK Retargeter with the map).  **Mixamo,
  Unity and Unreal are not installed here: those imports and retargets are
  unverified**; the Blender import, the own `.glb` read-back and the map
  contents are tested/verified.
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

## Development

```powershell
python -m pytest -q                       # unit + small integration tests
mocap bench samples/synthetic_walk.mp4    # sample numbers below
mocap compare samples/real/<your_clip>.mp4 -o compare_report.md  # both backends
```

Samples in `samples/` are test assets only: `synthetic_walk.mp4` is generated
locally by `scripts/make_synthetic_clip.py`; the old third-party `walk_*.mp4`
and `demo.mp4` clips were removed in Step 9 Part F (the table below still
includes numbers measured on them before removal).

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


## Samples and test assets inventory (Step 9 Part D; updated Step 9 Part F)

**Step 9 Part F (owner's decision): third-party footage was removed from the
repository.**  Deleted from the tree and from local git history
(`git filter-branch` over `refs/heads/master` + `refs/remotes/origin/master`,
so all commit hashes changed; see `docs/DECISIONS.md` Part F):
`samples/walk_6s.mp4`, `samples/walk_6s_rot.mov`,
`samples/walk_18s.mp4`, `samples/demo.mp4` (third-party / undocumented
footage) and the four screenshots rendered on real footage
(`docs/screenshots/09_compare_real_clip.png`, `10_compare_real_highlight.png`,
`11_compare_real_table.png`, `20_gui_quality_m4.png`).  Not done here: the
GitHub remote (`origin/master`, fetched back to `0285d5d` for this check) still
holds the pre-rewrite commits with the removed footage until the owner
force-pushes; the local harness checkpoint refs (`refs/t3/...`) and the backup
ref were deleted so the local object store no longer contains the blobs.  Local derived
scratch files (gitignored): `samples/static_for_speed_only/` (outputs of the
removed clips), `samples/real/dance_street.bvh` / `.kp2d.npz` (a local
convenience BVH/2D cache made from the owner's `dance_street.mp4`, no other
copy exists now) and the `tmp/exporttoblender/DOOOM.*` outputs (made from
`dance_urban.mp4` by the owner's GUI).  The owner's videos
(`samples/real/dance_street.mp4`, `dance_urban.mp4`) are untouched and remain
gitignored.  Nothing else was deleted.  The remaining tracked assets:

| Path | Size | Committed | Provenance | Redistribution note |
| --- | --- | --- | --- | --- |
| `samples/synthetic_walk.mp4` | 576 kB | yes | Generated locally by `scripts/make_synthetic_clip.py` (animated mannequin, 180 frames) | Own asset, no third-party footage |
| `samples/real/README.md` | - | yes | Instructions only | - |
| `docs/screenshots/01..08, 12..19` (16 files) | 5.4 MB total | yes | GUI screenshots rendered offscreen by this project on `samples/synthetic_walk.mp4` | Own asset (no real footage) |
| `compare_report.md`, `compare_report.json` (root) | 2.4 kB + 5.6 kB | no (`.gitignore`: `compare_report.*`) | Generated compare reports | Scratch output, regenerate locally |
| `samples/real/*.mp4` | 10.8 MB + 7.2 MB | **no** (`.gitignore`: `samples/real/*`) | The owner's real clips | Not in git; user-owned |

Screenshots on real clips can be regenerated locally with
`python scripts/make_screenshots.py --video <clip>` (the script now adds only
the given clip to the batch tab).  Older numbers in `docs/DECISIONS.md` that
were measured on the removed clips stay as the recorded history of those
measurements; the clips themselves are no longer in the repository.

## Step 9 Part D: person selection, speed, Windows one-folder build

**Person selection (`mocap/person.py`, `person:` config block).**
`mocap people <video>` (frame 0 by default, `--frame N`) lists the detected
people with **display-video** centre/box (after rotation metadata) and
scores; `mocap run <video> --person
x,y` tracks the candidate containing or nearest to that point (display video
pixels) and keeps identity by box continuity (IoU / centre distance), with
`lost` frames (no matching candidate; the backend continues on the predicted
box / nearest candidate) and `reacquired` events (nearest candidate accepted
after `reacquire_after` misses; identity not verified). `result.person_report`
holds the state counts, `frames_lost`, `reacquired`, max lost run,
`first_candidates`, `selected_index`; the pipeline adds warnings when frames
were lost or re-acquired.  GUI: after opening a video the worker detects the
people on frame 0 (a `people` job; models stay out of the GUI process), their
boxes are drawn on the preview, clicking a box selects that person
(`person_label`, **Clear**), and the selection is passed to the run job
(`BatchItem.person`).  Config: `person.select` (default null = largest),
`person.max_center_shift: 0.75`, `person.min_iou: 0.05`,
`person.reacquire_after: 2`, `person.candidate_poses: 5`; the MediaPipe
landmarker returns `pose2d.mediapipe.num_poses_select: 3` poses per frame
only when a person point is given (`num_poses: 1` otherwise).  No re-identification model:
identity is a box heuristic; there is no appearance/face matching.

Measured (provisional, synthetic two-person test clips built from the real
clips, 180 frames, 1280x720; `tmp/partd/two_person.mp4` and
`two_person_drop.mp4`): `mocap people` -> 2 persons (display centres 329,273
and 969,273; boxes 232,10-427,536 and 875,10-1064,536; scores 0.944/0.876).
`--person 329,273`: 180/180 detected, 180 tracked, 0 lost (mean keypoint x
219.7 analysis px = left person); `--person 969,273`: 180/180, 0 lost (mean x
659.9 = right person).  Drop clip, right person selected: 180/180 detected,
178 tracked, 1 lost, 1 re-acquisition, max lost run 2, warnings emitted; left
person selected: 180/180, 0 lost.  Auto (single pose) saw only one face on
frame 0 and lost/re-acquired once on the drop clip.

**Speed (Part D3).**  Vectorised loops, outputs identical within floating
point: `apply_hands` 84.52 s -> 22.48 s on the 9000-frame 1080p synthetic
stress result (3.76x; positions 9.7e-16 m, rotation matrices 2.2e-14,
offsets/targets 0.0, `fit_error_cm` identical), `apply_face` 15.82 s -> 1.19 s
(0.0 diff), `export_bvh` total on the same stress result 221.90 s -> 125.08 s
(1.77x; BVH numerically identical: Euler 0.0 deg, FK 0.0 m, independent FK
0.0 m, one `-0.0` minus-zero text byte).  Remaining hot spots (not changed):
`camera_motion` 46 s (cv2 decode of 9000 1080p frames ~34 s + resize/flow),
`fit_rotations` ~20 s (body rotation loop), face/blendshape sidecar writes.
`apply_face` and `apply_hands` now use `_fk_batch`; `continuous_euler` is
vectorised over joints for n >= 8; `_median_outlier` uses an incremental
sorted window.  Tests: `tests/test_speed_helpers.py` (6 tests).

**Windows one-folder build (Part D4).**  `pwsh scripts/build_gui_windows.ps1`
(PyInstaller 6.22.3, build tool only) -> `dist\LightMocap\LightMocap.exe`
(one-folder, 548 MB, **no models**: 0 `.task`/`.onnx`; the script fails if
any model ends up in the folder).  In a frozen build `project_root` is the
folder next to `LightMocap.exe` (`mocap/config.py`), so `models\` is created
beside the exe (not inside `_internal`).  The build must include mediapipe
package data + native DLLs (`--collect-data mediapipe --collect-submodules
mediapipe.tasks --collect-binaries mediapipe`) and rtmlib data; without them
the worker fails with `ModuleNotFoundError: No module named
'mediapipe.tasks.c'`.  First run: `MainWindow._first_run_models()` opens a
"Download models (one time)" dialog when any of the MediaPipe pose/hand/face
models (or the RTMPose models if that backend is configured) is missing, with
**Download now** (background thread, logs to the Log tab, uses the same
`mocap/model_download.py` as `scripts/download_models.py`) and **Later**
(no network).  Clean-folder launch test (`tmp\clean_dist\LightMocap\`, copy
of the bundle, no `models\`): `LightMocap.exe --offscreen --smoke --smoke-out
file.txt` -> exit 0, `frozen=True`, dialog appeared listing the 3 MediaPipe
models under `<exe folder>\models\`, tracking status `MODEL MISSING`; with
the 3 MediaPipe models copied into `<exe folder>\models\` -> no dialog,
`model found`; frozen worker job `LightMocap.exe --worker --job job.json` on
`samples/synthetic_walk.mp4` -> exit 0, BVH byte-identical to
the existing `samples/synthetic_walk.bvh` baseline (generated locally before
Part D; gitignored).  Not verified: downloading from the frozen GUI
with real network (the shared downloader is tested offline with `file://`
URLs), code signing, installer, running on a second PC.  `mocap/model_download.py`
(GROUPS, `model_entries`, `first_run_models`, `missing_models`,
`download_models`); `scripts/download_models.py` is now a thin CLI over it.
`tests/test_model_download.py` (7 tests) covers entries, first-run set,
`file://` download of plain + zip models, failure reporting, check-only
lifter entries, missing list, and the GUI dialog (no download on "Later", the
dialog lists the missing models under the exe folder).  Without `models\` the
frozen worker job emits a worker error message with
`MissingModelError: Model file not found: ...` and the download command.

**Clean-environment test (Part D1).**  `git clone` of the committed repo into
`tmp\clean_clone` (no `models\`, no real clips): full suite **209 passed, 26
skipped, 0 failed** in 15.9 s (the skips are the tests that need the
downloaded MediaPipe/RTMPose/lifter models).  The first clean-clone run
exposed a repo-hygiene bug: `.gitignore` rule `_*` matched every package
`__init__.py` and `mocap/gui/__main__.py`, so a fresh clone had no
`mocap/__init__.py` (`__version__`, `python -m mocap.gui` broken) and 3 tests
assumed models were present.  `.gitignore` now uses `/_*` (repo-root scratch
only), the 9 package files are tracked, and those 3 tests no longer require
real model files (dummy model path + fake landmarker/lifter, case-insensitive
"model" check).  In the clean clone `mocap people` without models exits 1 with
"Model file not found: '...pose_landmarker_full.task'. Run the model setup
script first: python scripts/download_models.py"; the GUI smoke in a folder
without models shows the first-run dialog and `MODEL MISSING`.
