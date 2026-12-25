# Known limits

Be honest about these.  Fit fidelity (FK round-trip error against the
detector's own output) is NOT accuracy against ground truth; no ground-truth
motion data exists in this project.  Anything measured on fewer than 3 real
clips is **provisional**.  Synthetic-clip results are labelled as such.


- Calibration (docs/CALIBRATION.md) fixes proportions/scale from a one-time
  A-pose photo(s)/video + tape measurements; a single photo rests on one
  detection (no held-pose stability check; 2-3 photos medianed are safer,
  profile quality flags this); it does not fix occlusion or depth ambiguity,
  camera FOV is not derivable from one A-pose without camera distance, and
  wrong measurements actively hurt (a deliberately wrong test profile on
  DOOOOM worsened root path 0.24 -> 0.58 m; provisional, 1 real clip).
- Monocular depth is ambiguous for forward/back motion. The **root motion is
  approximate** (2D hip position + body-scale pinhole model, Y = 0, assumed
  static camera and 1.6 m body height); it is not measured translation.
  The horizontal FOV and body height it uses are assumptions (Settings:
  enter your camera's real FOV for metric scale) - recovering the focal
  length from MediaPipe's 2D + world landmarks was measured and rejected
  (76-98 px median reprojection residual; see DECISIONS "Accuracy pass"). The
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
  in target space; the exported BVH still slides more (rotation fit +
  smoothing + approximate root motion), partly recovered by the M4
  refit pass (`m4.refit_passes`, default 1: standing clip exported
  slide median 0.096 -> 0.023 m/s, floor -2.9 -> -0.5 cm, provisional)
  but NOT fully with RTMPose+lifter (median 0.000, p90 0.023,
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
  pose back; remaining per-limb swaps are un-swapped per joint pair
  against the first-pass cleaned track (`repair_label_swaps`,
  `cleanup.label_swap_repair`, same exchanges applied to the 3D track),
  and swaps the repair misses are caught by the cleanup outlier
  rejection, its excursion-segment pass (short jump-away-and-return runs,
  e.g. the 4-5 frame label-swap bursts measured on `DOOOOM.mp4`), and gap
  fill. Swaps longer than the 8-frame gap cap are not bridged. Hand
  left/right assignment gets a separate repair in postprocessing (records
  swapped back when each root sits closer to the other side's body wrist,
  wrong-wrist records dropped); hands crossing close together can still
  confuse it.
- 2D cleanup (confidence gate 0.3, temporal outlier rejection, cubic gap fill
  up to 8 frames, One Euro min_cutoff 1.0 / beta 0.05) reduces jitter but
  cannot recover detail hidden by the detector. Sub-gate points that are
  temporally consistent with the last accepted position are rescued
  (`cleanup.rescue_low_conf`) instead of freezing the joint — measured on
  DOOOOM legs whose visibility decays below the gate while the track stays
  plausible; a rescued track is still an estimate, not a detection, and
  inconsistent sub-gate points stay filled.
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
- Hands (palm orientation on by default since 2026-12-25; `--no-hands` or
  the GUI toggle disables) and head/face (optional, off by default) are
  **provisional**: measured on 2 real clips only, no ground truth.
  **Tracked fingers are OFF by default** (`--fingers` / GUI "Track fingers"
  to opt in): the default export carries tracked palm orientation plus a
  relaxed natural finger pose.  Reason, measured on DOOOOM: at full-body
  framing hands are ~19-22 px wrist->MCP in the analysis frame (~70 px at
  1080p, fingers ~10 px), so single-camera finger tracking is unreliable
  (23% of kept detections implausible before the 0.99 shape gate, palm
  flips 10/15).  **For finger work, film closer** (upper-body framing,
  hands several times larger in frame, plain background, avoid motion
  blur); no model swap fixes 10 px fingers (RTMPose-m hand measured ~2.5x
  worse; HaMeR/WiLoR/MANO need PyTorch + restrictive licences, see
  DECISIONS).  Finger tracking from a single camera is noisy and limited
  by hand pixel size;
  fists, motion blur, hands behind the body, hands crossing or in front of
  the face fail (MediaPipe returns the wrong hand or landmarks); such frames
  are flagged by the shape check, rejected if the score is low, or predicted
  / faded / relaxed.  Hand detection with the heavy body model + per-hand VIDEO mode:
  dance_street R 76.1%, L 87.5%; dance_urban R 100%, L 100%; the owner's
  `DOOOOM.mp4` R 92.6%, L 91.3% (its left arm-forward segment f178–218
  was 31.7% before the hand-size floor below).  So the >= 70%
  detection target is met on both clips — but detection is not
  correctness (no ground truth): palm orientation was inverted until
  2026-12-25 despite good detection/step numbers (see DECISIONS "Hand
  orientation correctness pass"); judge hands from skinned-character
  close-ups vs source frames.  Remaining hand defects: single-frame
  landmark depth flips, thumb opposition and finger curl underfit
  (~25%), forearm candy-wrapper on rigs without twist bones (split the
  wrist twist in the retargeter, see EXPORTING.md).  The < 15% non-real-frame target is
  still **not met** for the street right hand: long predicted stretches
  remain, e.g. f451–456 where the hand is too fast/blurred to detect and
  only predicted poses following the body wrist are available (finger
  shape lags).  A wrist-proximity gate (`tracking.hands.
  max_wrist_offset_frac` 0.75) rejects hits on the other hand inside the
  crop (8 rejections on dance_street, 0 on dance_urban; see DECISIONS
  "Right-hand/arm fixes"), and landmarks with visibility 0.3–0.5 still
  track the arm (`pose2d.mediapipe.min_visibility` 0.3) although hand
  crops distrust the elbow below 0.5 (`tracking.hands.
  min_elbow_confidence`).  Hand size is also floored at the body-height
  estimate (`hand_size_body_floor_factor` 1.0) so a foreshortened forearm
  (arm pointing at the camera) does not shrink the crop below the
  apparent hand.  The RTMPose
  hand backend was evaluated and rejected (always returns a pose, ~2.4x
  slower, 2x jitter, no 3D); upright crop rotation, predicted-centre crops,
  IMAGE mode and rejecting implausible detections were all A/B tested and
  are off by default (worse detection or flicker — see `docs/DECISIONS.md`).
  Head/face is off until validated on more clips; the blendshape files are a
  separate JSON/CSV sidecar (BVH cannot carry them; the `.glb` carries them
  as 52 morph targets on the placeholder head mesh) and
  `scripts/blender_apply_face.py` keys them onto a Blender mesh (the
  in-Blender keying run is unchecked; the `.glb` head node/morph targets were
  imported in Blender 5.3.1 and follow the head bone).
  Hand/face models are optional downloads (`scripts/download_models.py
  --only hands` / `--only face`) and their weights need a model-card check
  before commercial bundling (see `MODELS.md`).
- Export/standard skeleton: the BVH/glTF use the standard BVH FK convention
  (a joint's rotation orients its children).  The fitter's internal
  own-rotation representation cannot be reproduced exactly by a standard rig
  at joints with several children (root, thorax, a wrist with fingers), so
  the standard export deviates slightly from the fitter's own joint
  positions: measured on the synthetic walk, T-pose rest mean 0.33 cm / max
  3.01 cm (body), mean 1.56 cm / max 4.83 cm with hands+face (the fingers'
  T-pose rest straightening), frame0 rest 0.32 / 2.17 cm; on the test_fit
  synthetic rest skeleton (arms down, bent torso) up to 9.5 cm.  The
  export report gives `standard_vs_fit_mean_m` / `max_m` per export.
  Z-up export is raw Z-up coordinates: Blender's default importers expect
  Y-up (keep the default Y-up for Blender; a Z-up BVH needs
  `axis_forward='Y'`, `axis_up='Z'`, a Z-up `.glb` a +90 deg X armature
  rotation after import).  A `.glb` plays at the Blender scene frame rate
  (set the scene fps before importing; the file has no fps field).  The
  Blender BVH importer puts the file's frame 0 on Blender frame 1.
  Unreal Engine does not import BVH; the glTF imports via Interchange
  (UE5) with Light Mocap bone names and pelvis as root (no ground
  root bone), or convert BVH -> FBX in Blender
  (`scripts/blender_bvh_to_fbx.py --rename-unreal`, Manny names,
  root > pelvis; conversion verified by FBX re-import in Blender
  4.5.14, UE editor import itself unverified).  See docs/EXPORTING.md.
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
- Person selection (`--person x,y`, `mocap people`, GUI click on the
  first-frame boxes) is a **box-continuity heuristic**, not re-identification:
  no appearance, face or pose-history model.  Two people crossing/overlapping
  or leaving and returning can swap identity; the run reports `lost` frames
  and `reacquired` events (with warnings) but a re-acquisition takes the
  nearest candidate and **does not verify identity** (`person.reacquire_after`
  2 misses).  The default single-pose mode (`num_poses: 1`) cannot see a
  second person at all; a person point switches the MediaPipe landmarker to
  `num_poses_select: 3`, which is slower per frame.  Measured only on two
  180-frame synthetic two-person test clips built from the real clips (plus
  tests), **provisional**; the GUI click selection was exercised in tests on
  the synthetic clip, not by hand on a real multi-person video.  On a real
  crowd clip (moonwalk, CC BY 3.0, provisional) auto selection tracked a
  background person for roughly the first third before switching to the
  dancer — on crowd clips, select the person explicitly.
- Feet cropped out of frame or legs occluded collapse the heel/toe
  landmarks near-collinear (measured heel-toe angle 31 -> 3 deg at
  confidence ~0.15-0.3), which left the exported ankle rotation's twist
  unconstrained and flipped it up to 176 deg in one frame.  The export
  now repairs this: degenerate cluster frames are SLERP-interpolated
  between well-conditioned neighbours and exported local rotation steps
  are capped at `skeleton_fit.smooth.max_step_deg` (59 deg), so the
  measured clips export with max step 59 deg (feet cropped, synthetic),
  57 deg (legs occluded, synthetic) and no flip warning; the warning
  remains as a safety net.  The foot orientation during cropped/
  occluded stretches is interpolated, not measured -- treat it as
  approximate.
- Speed (Part D3) is measured on the cached 9000-frame 1080p synthetic stress
  result: `export_bvh` 221.9 -> 125.1 s (1.77x), `apply_hands` 84.5 -> 22.5 s,
  `apply_face` 15.8 -> 1.2 s, outputs identical.  Still slow: `camera_motion`
  ~46 s (cv2 decode of 9000 1080p frames ~34 s; the decode loop is I/O- and
  codec-bound), `fit_rotations` ~20 s, face/blendshape sidecar writes.  The
  speed changes were verified on the stress result and synthetic regression
  data (positions 9.7e-16 m, rotation matrices 2.2e-14, BVH numerically
  identical; the stress result carries hand and face tracks, so `apply_hands`
  and `apply_face` were compared against the committed code on real-data
  tracks); the Step 8/9 hand/face detection and diagnostics numbers on the two
  real clips were measured before the speed change and were not re-run.
- Windows one-folder build (`dist\LightMocap\LightMocap.exe`,
  `scripts/build_gui_windows.ps1`, PyInstaller 6.22.3): the bundle is ~548 MB
  (Python + PySide6 + OpenCV + onnxruntime + OpenVINO + mediapipe + rtmlib),
  **no models** are bundled (the first-run dialog downloads MediaPipe
  pose/hand/face into `<exe folder>\models\`; the research-only lifter ONNX
  files are never inside the build).  Verified on this machine only: clean
  folder launch (`--offscreen --smoke`), dialog text, model-found path, and a
  frozen worker run on `samples/synthetic_walk.mp4` (BVH byte-identical to the
  committed one).  **Not verified:** the real download from the frozen GUI
  (the shared downloader is tested offline via `file://`), the exe on a PC
  without Python/VC runtime, code signing / SmartScreen, an installer,
  the frozen GUI's Qt rendering on a physical display, and RTMPose/lifter
  backends inside the frozen build (rtmlib data is bundled; only the
  MediaPipe/worker path was run).
- `mocap/model_download.py` is the only network code in the app (shared by
  `scripts/download_models.py` and the GUI first-run dialog).  The runtime
  itself never downloads anything; the dialog only runs when the user clicks
  **Download now**, and the rest stays offline.  The RTMPose hand model and
  the two lifter ONNX files are not offered by the dialog (they need
  `--only hands` / `rtmpose` / `lifter` or manual placement); the lifters are
  research-only (Human3.6M): they are not covered by the project's Apache-2.0
  licence (`LICENSE`) and must not be redistributed commercially.

## Recording tips

- Fixed camera on a tripod, 30 or 60 FPS, shutter fast enough to avoid blur.
- Full body in frame the whole time, with space around the feet.
- Even lighting, plain background, clothing that contrasts with the
  background and is not baggy.
- Camera at chest to waist height, 3 to 5 m away.
- Portrait or landscape both work; rotated phone videos are handled (OpenCV
  reports rotation metadata; we disable its auto-rotation and apply it).
- Keep orientation constant.
