# Decisions and measurements

One entry per design decision or measurement, newest first.

## Arm depth fusion (2026-12-26)

Owner: arm coming forward must read as forward. Model z (MediaPipe /
InstantHMR) is compressed for a limb pointing at the camera, so
`skeleton/depth_fusion.py` fuses the 2D-foreshortening magnitude
sqrt(L^2-p^2) into elbow/wrist z (L = calibration bone length when a
profile is loaded -- owner's 60 cm arm on DOOOOM -- else clip p95;
p = projected length via per-segment m/px from the most-extended
decile). Sign from model z + hand apparent-size growth, resolved by a
two-state DP (switch penalty 1.0, no flip-flopping); blend weight
0.5 scaled by foreshortening strength, delta capped 0.30 m, smoothed
7 frames. Only elbow/wrist/hand z moves: slide/floor/root unchanged
by construction (verified identical). Default ON
(`skeleton.depth_fusion.enabled`, `--no-depth-fusion` opts out),
provisional, no ground truth, fit fidelity is not accuracy.

Measured (fusion off -> on): DOOOOM+calibration MediaPipe wrist z
rel. shoulder f180 L 0.409 -> 0.443 m, R 0.414 -> 0.441; f210
0.473 -> 0.490 / 0.476 -> 0.484; max rot step 31.1 -> 30.5 deg.
DOOOOM InstantHMR essentially unchanged (its z already places the
forearm forward: f180 L 0.241 -> 0.239) -- fusion is a MediaPipe
correction and an InstantHMR no-op, not a uniform boost. Weight 0.75
was tried first and worsened MediaPipe max step to 39.3 deg; 0.5/7
fixed that. Moonwalk/annabelle/synthetic (InstantHMR, weight 0.75
runs): slide/floor/root identical, annabelle max step 47.3 -> 43.9
deg but accel p99 38.7 -> 45.2, wrist z range L 0.535 -> 0.629 m.
Synthetic unit test: forearm rotating to 80 deg at camera, model z
compressed to 30%, fused wrist recovers >65% of true depth at
weight 0.75. Still unverified: a true arm-reach clip (requested);
sign when the arm reaches backward with a shrinking hand.

## Root/floor/flip guard pass (2026-12-26)

Owner asked how close single-camera CPU mocap can get to MetaHuman
Animator body quality (multi-cam/TrueDepth parity is impossible;
closing the measurable body gap). Fixes, all provisional (3 real clips
+ synthetic, no GT, fit fidelity is not accuracy):

- had_3d bug: native-3D backend detection was decided by frame 0; a
  missing person there discarded model 3D for the whole clip and
  pinhole-lifted instead (Annabelle, both backends). Any native-3D
  frame now counts.
- Root-jitter guard on the approximate root path: velocity clip
  3 m/s + median/Savitzky cleanup; constant-velocity travel passes
  exact (unit test). Backend model root (InstantHMR cam_trans) plumbed
  through FramePose.root_cam but measured WORSE (box jumps: Annabelle
  root path 60 m vs 11.7 m approximate) -- opt-in only
  (`root_motion.use_model_root: false`).
- Final ground shift: exported standard-FK lowest-foot p1 shifted to
  exactly Y=0 (cap 5 cm, `m4.ground.final_shift_max_m`). Floor p1:
  DOOOOM IH -2.1 -> 0.0 cm, moonwalk -3.2 -> 0.0, Annabelle -2.8 -> 0.0,
  synthetic -1.3 -> 0.0.
- Leaf + cluster local rotation step caps 35 deg in to_standard
  (heel/toe/ankle Kabsch twist flips): moonwalk worst step moved off
  l_heel/l_ankle (59 deg cap) to l_shoulder; Annabelle max step
  59 -> 47 deg.
- Arm/toe splay investigated: MHR segment lengths realistic (forearm
  25.5 cm, heel-toe 16.9 cm vs MediaPipe 18.8/5.8 cm); elbow splay at
  palms-up is bend-plane/depth error, not a mapping bug. Not fixed.
- Annabelle IH root path 11.69 -> 10.96 m, slide median/p90
  1.46/2.26 -> 0.82/1.40 m/s; still severe low-frequency depth wander
  (dress occludes the scale estimator's legs). Moonwalk travel
  preserved (root path IH 6.02 m, MediaPipe 6.84 m, camera-pan clip);
  DOOOOM/synthetic root and slide unchanged. IH still ~5x slower.
  Recommendation unchanged: optional, strong default candidate after
  speed pass + owner's calibrated clip. Not pushed; owner decides.

## InstantHMR optional backend prototype (2026-12-26)

Owner approved prototyping InstantHMR (Naturalpad-studio; code Apache-2.0,
MHR rig Apache-2.0, weights SAM License) as an optional backend
(`--backend instanthmr` / `pose2d.backend: instanthmr`), NOT the default.
Default weights `medium-commercial` (129.3 MB) + `mhr-body.onnx` (12.7 MB),
explicit download `--only instanthmr`; plain `medium` is non-commercial
and is never downloaded/default. Person boxes reuse existing YOLOX-tiny
(rtmlib) every 10 frames, predicted from keypoints between; preprocessing
follows upstream (square 1.2x crop, ImageNet norm, CLIFF cond, focal
1.05x diagonal). MHR70 mapped to the 24-joint skeleton (palm centre =
index/pinky knuckle midpoint); MHR finger joints unused -- palm-default
hand tracking stays authoritative. No new dependency; ONNX Runtime CPU.

DOOOOM A/B vs MediaPipe default (real, provisional, 1 clip, no GT; fit
fidelity is not accuracy): detection 230/230 both; fit fidelity 0.08 vs
0.10 cm; planted slide median/p90 0.007/0.025 vs 0.015/0.104 m/s; floor
min -2.1 vs -0.6 cm (worse); max rotation step 20.0 vs 31.8 deg; root
path standing still 0.109 vs 0.240 m; head path 0.384 vs 0.699 m, head
depth range 0.109 vs 0.316 m; pelvis height 0.877 vs 0.813 m, head y max
1.595 vs 1.440 m; exported arm 53.4 vs 43.9 cm (owner tape: 60 cm), leg
82.5 vs 79.8 cm (tape 90). Visual: proportions/gestures closer to source;
elbows splay at palms-up frames, head_top (nose, weak) sits high, toes
splay. Cost on this VM: pose stage ~483 ms/frame, full run 150 s vs 41 s
(19.6x vs 5.4x realtime), peak RAM 672 vs 527 MB. Synthetic walk
(synthetic only): detection 180/180. Moonwalk clip not available locally.
Unverified: >1 real clip, Windows target speed, SAM License legal review,
kinematic-fit graph variant. Recommendation: keep optional; do not
default until 2+ more real clips and a speed pass (smaller variant /
OpenVINO / fit graph). Owner decides.

## A-pose calibration photo support (2026-12-25)

Owner suggestion, approved on Telegram: a photo instead of a calibration
video.  `mocap calibrate` now accepts 1-3 A-pose photos (jpg/png/webp,
medianed, bad ones dropped if at least one is good) as the easy default,
or one held-pose video as before; mixing is rejected.  Same pose checks
(full-body visibility, arms ~45 deg) with re-take guidance; held-pose
stability check is video-only.  Profile records source
photo/photos/video + source_files and quality.single_detection_risk for
photo profiles (one detection can skew proportions; 2-3 photos safer).
GUI picker accepts photos + video.  Photo detection needs a native-3D
backend (MediaPipe default); 2D-only backends get a clear error.
Tests: synthetic single/multi-photo profiles, bad-photo drop/reject,
classify, fake-backend image detection + unreadable-image errors.
Unverified: a real A-pose photo end-to-end (owner's photo not sent yet),
Windows GUI.

## Measurements-only interim calibration profile (2026-12-25)

Owner supplied tape measurements (height 180, arm 60, leg 90, finger
8 cm; arm re-confirmed after a plausibility flag) but cannot record the
A-pose video yet, and asked for a measurements-only preview run of
DOOOOM.  Added `mocap calibrate --measurements-only`: interim profile
(source="measurements_only") applying true height, arm/leg totals
(segment measurements or typical splits 0.545/0.51), finger size;
widths/torso/floor unset (null), staying clip-estimated until the
A-pose profile replaces it.  Profile with his measurements kept outside
git.

DOOOOM before -> after (real, provisional, 1 clip, no GT; fit fidelity
not accuracy): detection 230/230 both; exported arm total 43.9 -> 60.0
cm and leg 79.8/77.6 -> 90.0/90.0 cm (exact measured; detector
underestimates arm length badly on this clip even after height
rescaling, 49.4 cm); middle finger chain 8.0/9.3 -> 8.0/8.0 cm;
pelvis height 0.813 -> 0.925 m, head y max 1.44 -> 1.56 m (still below
1.80 m: torso/head stay clip-estimated until A-pose); slide planted
0.015/0.104 -> 0.015/0.100 m/s, floor min -0.57 -> -0.49 cm, body rot
max 31.8 -> 31.1 deg, body accel p99 5.53 -> 6.05 m/s2, root path
0.240 -> 0.283 m (slightly worse standing-still drift, provisional).
Elbow angles unchanged (median within 0.1 deg): the 60 cm arm causes
no visible elbow/forearm distortion in skeleton sheet or MakeHuman
retarget renders.  Suite 277 passed, 2 skipped, 1 known
flaky-under-load lifter test (passes alone).  A-pose still needed for
widths, torso/head/foot lengths at true scale, floor reference, and
his real segment splits.

## One-time calibration intake: A-pose + measurements (2026-12-25)

Owner requirement (supersedes the earlier discussion-only hold): clips need
a one-time per-person calibration -- A-pose video plus height/arm/leg/finger
measurements (cm; definitions in mocap/calibration.py MEASUREMENTS and
docs/CALIBRATION.md, optional upper/forearm, thigh/shin, hand).

Built: `mocap calibrate apose.mp4 --height-cm .. --arm-cm .. --leg-cm ..
--finger-cm .. -o profile.json` (pose checks: full-body visibility, arm
~45 deg, held-pose stability; rejects with re-record guidance), profile
JSON v1 (measurements m + derived bone lengths rescaled to measured
height, arm/leg totals = measured, shoulder/hip widths, pelvis/ankle floor
heights, finger size; FOV not guessed -- needs camera distance),
`mocap run --calibration profile.json`, GUI Settings > Calibration
(measurement fields, create/load profile).  Pipeline: true height replaces
assumed 1.6/1.7 m in lift/lifter/root motion; profile bone lengths are
rest-length overrides in fit_rotations (measured wins); finger size scales
the rest hand (clamped 0.7-1.4x).  No profile = previous behaviour
(regression-tested byte-identical offsets).

Measured (synthetic only): detector biased 10% small (1.62 m reported,
1.80 m true) -- leg error 9.2 cm -> 0.0 cm, arm 0.9 -> 0.0 cm with
calibration; fit fidelity worsens (1.14 -> 6.82 cm) because the targets
themselves are biased, which is exactly the point.  DOOOOM with a
deliberately-labelled TEST profile (not the owner's measurements):
detection 230/230 both, no crash, arm/leg offsets exactly as profiled;
root path worsened 0.24 -> 0.58 m because the test measurements are wrong
for that clip -- wrong measurements hurt, provisional (1 real clip).
Unverified: a real A-pose calibration end-to-end (none supplied yet),
Windows GUI.

## Palm-default hands: relaxed fingers, implausible-detection gate (2026-12-25)

Owner verdict on the orientation-fix preview: still "horrible".  A model-swap
evaluation on DOOOOM (provisional, 1 real clip) measured why no swap fixes
it: hands are ~19-22 px wrist->MCP in the 960 px analysis frame (~70 px at
1080p, fingers ~10 px) with motion blur and monocular depth.  MediaPipe
current: detection L/R 90/88.7%, palm-sign flips 10/15, 94/411 kept
detections implausible by the project shape check.  RTMPose-m hand is ~2.5x
worse (bone-step mean 19-22 deg vs 7-9, flips 30/34) -- do NOT swap to it.
RTMW body + MediaPipe hands: hand fit error 7.7/9.3 cm, bad.  HaMeR / WiLoR /
MANO-class hand models are not an option here: they need PyTorch (banned by
AGENTS.md hard rule 1) and MANO weights carry a restrictive licence; an
ONNX/OpenVINO export would still need licence + size review and owner
approval before any dependency is added.

Changes, evidence-based:

1. **Default = palm orientation + relaxed natural fingers**
   (`tracking.hands.fingers: false` default; tracked fingers opt-in via
   `--fingers`, GUI "Track fingers (experimental)", or config).  Hands stay
   ON by default for palm orientation.  The relaxed pose (MCP 18 / PIP 26 /
   DIP 16 / thumb 10 deg flexion, `tracking.hands.relaxed_pose`) is exported
   on the 64-joint skeleton and follows the tracked palm, so a skinned
   character shows natural hands instead of tracked garbage or stiff
   straight fingers.  The old palm-only mode rotated the wrist joint about
   the forearm; standard-BVH conversion moved that twist onto the exported
   elbow bone (elbow rotation step mean doubled, DOOOOM L 4.17 -> 8.24
   deg/frame).  Palm orientation now lives on `hand_l`/`hand_r` in both
   modes; elbow step is back to the body value (4.17/2.69).  Note
   `hand_l`/`hand_r` local rotation step 0.0 in exported BVH is the
   standard convention (rotation shifts to the parent `l_wrist`/`r_wrist`
   joint), not a defect -- retarget by world orientation / map `hand_l`.
2. **Gate implausible detections**: `min_confidence_validated` 0.25 -> 0.99.
   It equalled `min_confidence`, so the shape check never rejected anything
   (23% of kept detections implausible; handedness score median 0.99 even
   on garbage, so score alone cannot gate).  DOOOOM measured: palm flips
   10/15 -> 8/8, implausible kept 94 -> 48 (46 rejected -> interpolated),
   detection L/R 90/88.7% -> 89.1/76.5%, bone-step mean 8.8/7.3 ->
   7.6/6.5 deg.  0.97 was worse (flips 9/12, det 90.4/82.2%).  Rejecting
   more exposed a crash in gap propagation (`prop_to` None at clip-edge
   gaps); fixed.
3. Filming guidance (KNOWN_LIMITS): finger tracking at full-body framing
   is unreliable at ~10 px/finger; film closer (upper-body) so hands are
   several times larger for finger work.

## Hand orientation correctness pass (DOOOOM visual, provisional)

Owner verdict on the MakeHuman hands64 preview: "scary bad" -- palms
twisted the wrong way, fingers splayed, forearm candy-wrapper.  The
previous report's detection % / step caps were not visual correctness.
Diagnosed against DOOOOM source frames f30/60/120/180/210 and close-up
renders; five defect classes, each fixed where it lives:

1. **Palm-normal sign inverted** (`hand_model.SIDE_SIGN`).  z pointed out
   of the BACK of the hand for both sides: thumb palmar offset was
   negative on 91-95% of DOOOOM frames and fingertip curl measured
   toward -z, so the flexion clamp (-20..90, positive = toward palm)
   clamped real curl away and the rest hand was a mirrored hand.
   Skeleton positions partly compensated (rest geometry flipped too),
   which is why position metrics looked fine while a skinned character
   showed backwards palms.  Fixed sign; thumb offset now positive on
   91-95%, curl toward +z.
2. **Wrist neutral reference was palm-up.**  G was built from the
   body-fit wrist roll (minimal rotation from hanging forearm), so
   palm-down poses measured ~180 deg twist, exceeded the clamp, and
   flipped to the palm-up branch.  G now uses the anatomical neutral
   palm (to midline / thumb up, from the elbow bend plane + inward/down
   blend, `neutral_palm_normal`).  `F_used` also had a transposed
   F_rest.  Deviation limits now mirror per side (radial is +dev left,
   -dev right).
3. **Decomposition order** Rz(dev) Rx(flex) Ry(twist) read pronated
   wrist extension (palm to camera, fingers up, DOOOOM f180) as
   111 deg deviation + -9 flex and clamped it away.  Intrinsic
   Ry(twist) Rx(flex) Rz(dev) reads it as twist ~90 + flex ~-70.
4. **Sign choice trapped by one flipped frame.**  Greedy twist/twist+180
   choice let a single landmark depth-flip (DOOOOM f145) invert the
   palm for f146-167.  Now a global DP over both branches with a
   measured-branch flip penalty (45 deg), near-zero body prior (gestures
   are often palm-out), and single-frame orientation-jump outliers
   excluded from the confident set.  Wrist limits widened to measured
   ranges (twist 110, flex 95, deviation 45/45; DOOOOM p95 twist ~105,
   radial deviation median ~21) -- textbook limits clamped real
   gestures into flips given body-wrist direction error.
5. **Dropout fallback pose** was fixed fingers-up/palm-to-camera
   regardless of arm direction; now oriented along the forearm with
   the neutral palm.  Finger smoothing window 11 -> 7 (367 ms flattened
   curl peaks; flicker 4.6 -> 5.4 deg on DOOOOM, still step-capped).

Retarget-side defects (documented in EXPORTING.md, verified on
MakeHuman CC0): mapping `l_wrist` (forearm bone) to the character hand
bone discards palm orientation -- map `hand_l`/`hand_r`; direction-only
alignment leaves finger roll arbitrary (fingers curl sideways) -- use
full palm-frame alignment for hand/finger/arm bones; split wrist twist
into the forearm bone (0.5) on rigs without twist bones.

Measured after (DOOOOM, provisional, fit = fidelity): fitted-vs-measured
palm-normal dot median 1.0 both hands, >0.5 on 82-85% of detected frames
(before: R 51%); fingertip fit error 3.4-5.1 cm (before 5.3-7.3);
fitted/measured finger bend ratio median 0.72-0.78; detection unchanged
L 207/230 R 204/230; finger step max 12 deg, wrist step max 20 deg.
Remaining: single-camera depth flips on individual frames (f52/58/60 R,
f145 L), thumb opposition underfit, curl still ~25% under-measured,
forearm twist visible without twist bones.  Roll back with
`git revert <this commit>`.

## Hand presentation fix + hands on by default (DOOOOM, provisional)

Owner report: the hand looked like a too-long sleeve and hand tracking
seemed missing. Two root causes, both measured on DOOOOM (230 f, real/
provisional, fit = fidelity not accuracy):

1. `hand_l`/`hand_r` were missing from `mediapipe_map`, so they defaulted
   to the origin: the exported wrist->hand bone was the wrist-to-origin
   distance, 0.326/0.361 m. Now mapped to the palm centre
   (midpoint of index/pinky knuckles, landmarks 19/17 and 20/18):
   0.062/0.107 m on DOOOOM, 0.070/0.052 moonwalk, 0.055/0.079 synthetic
   base (synthetic only). Body joint positions moved <= 1.5 mm; fit
   fidelity 2.65 -> 2.35 cm; wrist step max 7.6 -> 13.8 deg (real palm
   direction now drives wrist flex). A test asserts every backend map
   covers every joint.
2. `to_standard` Kabsch-fitted the palm helper over five near-collinear
   knuckle offsets per frame, flipping it up to 59 deg/frame in the
   exported 64-joint BVH (finger locals counter-jumped) although internal
   finger steps are capped at 12 deg. The palm helper now keeps its
   anatomical palm frame (one constant cluster alignment): exported
   finger step max 59.0 -> 23.7 deg, no finger joint over 30 deg.
   Hand detection on DOOOOM: L 205/230 (89%), R 203/230 (88%), mean
   score 0.95/0.96; the rest is predicted/blend interpolation, no relaxed
   fallback frames.

Hands are now ON by default (`tracking.hands.enabled`, GUI default;
`--hands`/`--no-hands` CLI switch added - there was none). Reasoning:
detection is high on the owner's clip, body metrics are unchanged, and
the owner needs fingers for game/animation work. Cost measured on the
Linux VM: 26.1 -> 39.4 s for the 7.7 s clip (+51%, peak RAM 359 ->
520 MB); Windows target unverified. A missing hand model no longer
breaks a run: warning + 24-joint body-only export (GUI still refuses
with the download command, and first-run offers the download). Face
stays off by default (owner: not important). Verified on a skinned
character WITH fingers: MakeHuman CC0 base mesh + game-engine rig
(53 bones, 3 joints/finger), DOOOOM hands64 retargeted in Blender;
gestures and finger curl read correctly, forearm candy-wrapper twist
remains because that rig has no twist bones. Roll back with
`git revert <this commit>`.

## Skinned-character retarget verified (CesiumMan); neutral offsets documented

DOOOOM 24-joint BVH retargeted onto CesiumMan (Khronos sample asset,
CC BY 4.0, Cesium; 19-bone skinned mesh, A-pose) in Blender 4.5.14
headless, world-space rotation-delta transfer, root scaled by leg
ratio 0.754. Plain delta transfer failed two ways, both from joint
semantics, not export corruption (BVH FK was already verified):
neck/head carry a constant ~91 deg pitch delta vs T-pose rest (head
joint sits in front of the neck in posed frames), pitching the
character head fully forward; ankle/toe carry constant 17-34 deg
pitch offsets, sinking the mesh 5-7 cm. Subtracting each such
joint's median delta, aligning A-pose arm rest directions to the
T-pose (27/40 deg; leg alignment measured worse, -3..-5 cm floor),
and a 3 cm grounding lift gave: rotation-delta error 0.0 deg at
sampled frames, mesh floor clearance -2.1..+1.4 cm, gestures
readable on the character. The neutral-offset warning now ships in
every retarget map's notes (`mocap/retarget.py`, regression test in
`tests/test_hands_face.py`) and `docs/EXPORTING.md`. No pipeline or
export-format change; head-joint placement itself is unchanged
(provisional, one real clip).

## Accuracy pass 3: stationary root anchoring + arm symmetrization

DOOOOM (real/provisional, one clip, no ground truth; fit = fidelity)
root still travelled 0.50 m standing still (z path 0.40 m over a
0.11 m range: the anti-skate plan locks the feet by moving the root,
so the root inherits pelvis-vs-feet detector drift) and the rest arm
lengths were asymmetric (upper arm l 0.21 m vs r 0.29 m, forearm
0.175 vs 0.202; same pattern on synthetic/moonwalk clips).

1. `m4.root_anchor` (inside anti-skate, config-gated): while BOTH
   feet stay in contact continuously >= 1 s (standing evidence;
   moonwalk/base/feet_cropped/legs_occluded have no both-feet contact
   run >= 1 s, DOOOOM has 199 frames), the total root path (input
   root + plan, xyz) is pulled to its 2 s moving-average trend with a
   0.5 s weight ramp, and the existing leg IK re-locks the feet.
   Post-hoc root smoothing alone was measured worse (slide median
   0.019 -> 0.050 m/s: it un-locks the feet), hence anchoring inside
   the plan.  Anchor only on DOOOOM: root path 0.50 -> 0.30 m, slide
   0.019/0.109 -> 0.015/0.104 m/s, accel p99 6.5 -> 5.4, fit/floor
   unchanged.
2. `skeleton_fit.symmetrize`: arm pairs (hip/shoulder/elbow/wrist
   segment lengths) go to their pair mean (upper arm 0.251/0.251 m).
   Legs are NOT symmetrized by default: full and ratio-preserving
   leg forms both worsened floor penetration on the synthetic clips
   (base foot min -0.8 -> -1.6 cm, feet_cropped -0.9 -> -2.6/-1.1 cm)
   despite slide gains; `ratio_chains: [[knee, ankle]]` opts in.
   Cost: fit fidelity 2.24 -> 2.65 cm on DOOOOM (+0.3..0.5 cm on
   regression clips) -- posed elbows/wrists sit at the symmetric
   length instead of the detector's asymmetric estimate.

Combined DOOOOM before -> after: root path 0.501 -> 0.240 m
(displacement 0.109 m preserved), slide median/p90 0.019/0.109 ->
0.015/0.104 m/s, floor min -0.59 -> -0.57 cm, max rotation step
32.1 -> 31.8 deg, accel p99 6.46 -> 4.92 m/s^2, head path
0.90 -> 0.70 m (head z range still 0.31 m: slow torso depth drift,
not root).  Regressions (anchor inactive on all four, verified in
the m4 report; synthetic = synthetic only): base/feet_cropped/
legs_occluded/moonwalk slide, floor, root path and displacement
unchanged from pass 2 (moonwalk root path 7.327 m and displacement
0.234 m preserved exactly -- genuine travel is not anchored); only
fit fidelity worsened by the arm symmetrization above.  Old
behaviour: `m4.root_anchor.enabled: false` +
`skeleton_fit.symmetrize.enabled: false`.  Calibration feature
still NOT implemented (owner has not approved).

## Blender/Unreal verification + DOOOOM accuracy pass 2

Blender 4.5.14 LTS headless (official tarball, 361 MB, GPL; external
test tool, not a project dependency) on the DOOOOM exports: BVH
(24 + 64 joints) imports upright, action 1..230, pose-bone world
positions vs BVH FK max error 0.001 mm at frames 1/60/120/180/230;
glTF imports with the same 0.001 mm agreement at matching times
(Blender rescales glTF second-based keys to scene fps: 230 frames at
30 fps = action 0..183.2 at default 24 fps, duration preserved);
Khronos glTF-Validator 0 errors/warnings on both .glb files; Cycles
CPU renders of the imported skeleton checked visually (upright, feet
on the ground plane).  Unreal: no UE install here, editor import
unverified.  UE does not import BVH; glTF goes through Interchange
(metres -> cm) with Light Mocap names and pelvis root, or convert
BVH -> FBX in Blender with the new `scripts/blender_bvh_to_fbx.py`
(--rename-unreal: Manny bone names, armature renamed `root` so UE
gets root > pelvis, scene fps from BVH frame time, FBX unit header,
no leaf bones; palm-helper name collision fixed).  FBX conversion
verified by re-import into Blender (24/64 bones, scale 1.0, Manny
names).  Exact steps in docs/EXPORTING.md.

Accuracy (DOOOOM real/provisional, exported BVH FK; fit = fidelity):
elbow/knee max 165/170 -> 175 deg (straight arm was clamped 15 deg
bent on 106/230 frames), antiskate plan_smooth 9 -> 17,
refit_passes 1 -> 2, new m4.depth_denoise (torso/head/shoulder z
relative to pelvis, 0.5 s window, strength 0.7; head z range was
35 cm standing still).  DOOOOM before -> after: slide median
0.021 -> 0.019 m/s, slide p90 0.164 -> 0.109, floor min -0.4 ->
-0.6 cm, max rotation step 35.9 -> 32.1 deg, accel p99 7.3 -> 6.5
m/s^2, root path 0.52 -> 0.50 m, head path 1.11 -> 0.90 m, thorax
path 0.95 -> 0.78 m, detection 230/230, fit fidelity 2.21 -> 2.24 cm
(elbow clamp no longer distorts straight-arm targets).  Regressions
(synthetic = synthetic only, moonwalk real/provisional): base slide
med 0.410 -> 0.398, floor -1.1 -> -0.8 cm, rot max 12.6 -> 12.2;
feet_cropped 0.261 -> 0.234, -1.4 -> -0.9, 41.9 -> 32.3; moonwalk
0.558 -> 0.480, -2.7 -> -1.7, rot max 59.0 -> 46.7, accel p99
63.3 -> 46.2.  Old behaviour: elbow/knee max 165/170 +
plan_smooth_frames 9 + refit_passes 1 + depth_denoise strength 0.
Calibration feature still NOT implemented (owner has not approved).

## M4 refit pass + plant merging + smoothed anti-skate plan (DOOOOM clip)

Owner clip DOOOOM (standing in place, arm gestures, feet at frame edge;
real, provisional -- one clip, no ground truth; fit error = fit
fidelity).  Diagnosis: the anti-skate lock is exact in target space
(median contact speed after lock 0.004 m/s) but the rotation fit +
smoothing + approximate root motion reintroduce slide in the exported
BVH (median planted-foot horizontal speed 0.096 m/s, p90 0.25, floor
penetration -2.9 cm, max rotation step 59 deg at head_top, root path
0.82 m for a person standing still).  The speed gate also fragmented
one stand into 33 plants, each locked at its own median.

Changes (all config-gated, old behaviour = refit_passes 0 +
merge_gap_frames 0 + plan_smooth_frames 1):
1. `m4.refit_passes` (default 1): after the first fit, re-run M4 on
   the fitted WORLD positions (root motion included) and refit.
   Reported fit fidelity stays the first fit's.
2. `m4.antiskate.merge_gap_frames` (default 10): contact runs
   separated by a short gap while the foot stays near the floor merge
   into one plant; a real step lifts the foot and never merges.
3. `m4.antiskate.plan_smooth_frames` (default 9): moving-average the
   root correction plan so detector jitter does not go straight into
   the root path / lock-transition acceleration spikes.
4. `m4.ground.crouch_smooth_s` 0.1 -> 0.3 s: the crouch correction
   stepped the root Y when the near-floor gate toggled (synthetic
   walk root step 6.0 -> 2.8 cm/frame, accel p99 35 -> 11 m/s^2).

Measured before -> after (MediaPipe, exported BVH FK; DOOOOM real =
provisional): slide median 0.096 -> 0.021 m/s, p90 0.25 -> 0.16,
floor min -2.9 -> -0.5 cm, max rotation step 59.0 -> 35.9 deg,
joint-acceleration p99 14.2 -> 7.3 m/s^2, root path 0.82 -> 0.52 m,
root displacement 0.19 -> 0.09 m, detection 230/230 and fit fidelity
2.21 cm unchanged, wall ~24 s, peak ~374 MB on this VM.
RTMPose/RTMW (pinhole lift, lifter weights absent) also improved
(RTMW slide median 0.170 -> 0.075, floor -2.9 -> -0.4 cm) but stay
worse than MediaPipe on this clip.  Regression clips (synthetic =
synthetic only; moonwalk real = provisional): base slide median
0.61 -> 0.41, floor -8.4 -> -1.1 cm, rot max 28.3 -> 12.6 deg;
feet_cropped 0.36 -> 0.25, -3.7 -> -1.2 cm, 59 -> 41.9 deg;
legs_occluded 0.32 -> 0.20, -4.6 -> -1.3 cm, 57 -> 44.8 deg;
moonwalk 0.60 -> 0.55, -4.5 -> -2.5 cm, rot max unchanged 59 deg
(person-switch frames).  Detection and fit fidelity unchanged on all.
A second refit pass helped DOOOOM further but raised acceleration
p99 on synthetic clips, so the default stays 1.  Regression tests in
tests/test_m4.py (plant merging, plan smoothing, refit pass).

## Ankle/heel flip repair at export (degenerate cluster interpolation + step cap)

Owner-approved 2026-12-25 (repair, not just warn).  Diagnosis: the
internal fit already caps local rotation steps at 59 deg, but the
standard-convention conversion (`export/rest.to_standard`) Kabsch-fits
multi-child cluster joints (ankle = heel+toe) per frame with no
continuity constraint.  When feet are cropped/occluded the heel/toe
landmarks collapse near-collinear (feet-cropped synthetic clip:
heel-toe angle 31 -> 3 deg, confidence 0.15-0.3, toe length jumping
0.11 -> 0.19 m), the Kabsch twist about the foot line is unconstrained,
and the exported r_ankle/r_heel/r_toe flipped 176/176/176 deg in one
frame (legs-occluded: 156/157/156 deg).

Repair, in `to_standard`: (1) frames whose child-cluster
singular-value ratio drops below `skeleton_fit.smooth.
cluster_degenerate_frac` (0.35) of the rest cluster's ratio are
SLERP-interpolated between the nearest well-conditioned neighbours
instead of Kabsch-trusted; (2) cluster world rotations get a despike +
forward/backward quaternion step cap; (3) the final standard local
rotations (what BVH/glTF carry) are capped at the same
`smooth.max_step_deg` budget (59 deg) as the internal fit.

Measured before -> after (MediaPipe, this VM; synthetic = synthetic
only, moonwalk/annabelle real = provisional; fit error = fit fidelity,
unchanged because the internal fit is untouched):
- feet_cropped (synthetic): max step 176.2 -> 59.0 deg, frames >60
  deg 7 -> 0, flip warning gone, detection 180/180, fit 3.02 cm,
  standard-vs-fit mean 0.99 -> 1.01 cm / max 4.69 -> 4.69 cm, floor
  min Y -3.7 cm.
- legs_occluded (synthetic): 156.8 -> 57.0 deg, frames >60 5 -> 0,
  detection 179/180, fit 2.83 cm, standard-vs-fit mean 1.02 -> 1.03 cm
  / max 4.31 -> 5.09 cm, floor min Y -4.6 cm.
- base (synthetic, clean): unchanged, max step 28.3 deg, fit 2.45 cm,
  standard-vs-fit 0.92 / 2.76 cm -- no degradation on clean motion.
- moonwalk (real, provisional): ankle flip 156 -> 52 deg; the thorax
  person-switch step 170.8 -> 59.0 deg (spread over frames), at the
  cost of standard-vs-fit max deviation 15.3 -> 37.3 cm on the switch
  frames (mean 1.30 -> 1.38 cm) -- the skeleton interpolates between
  the two people instead of teleport-rotating.  Detection 269/270,
  fit 3.53 cm.
- annabelle (real, provisional): max step 175.2 -> 59.0 deg,
  detection 70/300, fit 8.33 cm.

Foot orientation during degenerate stretches is interpolated, not
measured.  Regression tests: degenerate-cluster interpolation and the
exported local step cap in `tests/test_export_rest.py`.

## rtmlib declared as a runtime dependency (owner-approved)

Owner approved 2026-12-25. `rtmlib>=0.0.16` is now in
`pyproject.toml` dependencies, so a fresh `pip install -e .` gets the
RTMPose/RTMW pre/post-processing wrapper without a manual step.
Verified from the installed distribution metadata: rtmlib 0.0.16,
Apache License 2.0 (matches the project licence), 68 kB wheel /
~0.5 MB installed, requires numpy, onnxruntime, opencv-python,
opencv-contrib-python and tqdm -- no PyTorch/CUDA/TensorFlow, ONNX
Runtime only, no network at runtime. Note the transitive
`opencv-contrib-python` (Apache-2.0) and `tqdm` (MPL-2.0/MIT) now
install alongside `opencv-python`; recorded in `THIRD_PARTY.md`.
The clear MocapError for a missing/broken rtmlib install is kept.
`pip install -e .` + `pip check` clean in the test venv.

## New-clip test pass (synthetic variants + 2 licensed real clips): 5 fixes

Tested on Linux (not the Windows target; ~1.5 CPU VM) with the shipped
synthetic clip, 9 generated synthetic variants (mirrored, rotated 8 deg,
off-centre landscape, dark/low-contrast, noisy/compressed, 2x speed,
small person, legs occluded, feet cropped — synthetic only) and 2 real
clips with clear licences (moonwalk in a crowd, CC BY 3.0 via Wikimedia
Commons, attribution RichKaz; Annabelle butterfly dance 1894, CC0).
Only 2 valid real clips, so every real-clip conclusion is provisional.
Fit error below is fit fidelity, not accuracy; no ground truth.

Baseline suite on this machine: 245 passed, 2 failed, 2 skipped.
After the fixes: **253 passed, 2 skipped** (8 new tests).

Measured (MediaPipe heavy): synthetic variants detect 179-180/180,
fit fidelity 1.54-3.02 cm, max rotation step 8.6-37.9 deg on clean
variants. Moonwalk: 269/270 detected, fit 3.53 cm, but auto person
selection tracked a background crowd member for roughly the first
third (hybrid skeleton, legs stretched to the dancer), switching to the
dancer around f98 with a 171 deg thorax step — use `--person`/GUI click
on crowd clips. Annabelle: 70/300 detected (dress occludes legs),
fit 8.33 cm — correctly warned as mostly-no-person. RTMPose (pinhole
lift, lifter weights absent) and RTMW both ran end to end once rtmlib
was installed; on the synthetic clip RTMW had the lowest 2D jitter
(0.641 vs MediaPipe 1.029 %body) and fit error (1.39 vs 2.45 cm) —
synthetic only, provisional.

Fixes, each with regression tests:

1. **RTMW model download was broken**: the OpenMMLab zip URL 404s and
   `pose2d.rtmw.model_fallback_url` (HF mirror) was never read.
   `download_models` now retries the mirror; verified live (129 MB
   model, RTMW backend ran).
2. **NaN root path / failed BVH export on sparse detection**
   (Annabelle, 70/300): the scale median filter spreads finite scale
   into undetected frames where hip_x is NaN and `_fill` interpolated
   from NaN anchors. `_fill` anchors only on finite samples; final
   path has a non-finite guard. Clip now exports with its warnings.
3. **"Camera may be moving" false positive**: drift was the p95-p5
   spread of apparent body size = gait oscillation; it fired at
   13-20% on 9/9 static-camera synthetic clips. Drift is now the
   first-vs-last-decile trend, same 12% config threshold. A 40% ramp
   still warns; +-10% gait oscillation does not.
4. **Silent limb flips**: feet-cropped clip exported a 176 deg
   one-frame r_ankle rotation (7 frames >60 deg) with zero warnings;
   legs-occluded 157 deg. `export_bvh` now measures true geodesic
   steps of the written BVH and warns (joint + frame) above
   `rotation_limit_deg`; `RunResult.rotation_report` has the numbers.
5. **GUI minimum width 1391px on Linux fonts** (transport-row button
   padding) overflowed 1366x768; padding tightened, layout tests pass
   offscreen. GUI tests also skip cleanly when system Qt libs
   (libEGL) are missing. **rtmlib missing** (bundled in the frozen
   build, not a declared pip dependency) now gives an actionable
   error instead of ModuleNotFoundError; declaring it in pyproject
   (Apache-2.0, ONNX-only, verified 0.0.16) is proposed, not done.

Still open / unverified: Windows + real GUI display, Blender/Mixamo
import, lifter backends (weights absent, research-only), floor
penetration of fit positions measured -4 to -9 cm on these clips,
person-selection on crowd clips, accuracy (no ground truth).

## Arm lag, frozen legs, hand/arm offsets on DOOOOM.mp4 (label-swap repair + low-confidence rescue)

Owner-reported ranges on `samples/real/DOOOOM.mp4`: arms lagging f91-108,
legs not tracked f184-227, hand/arm off f187-219 (hands on).

Diagnosis: (1) Arms: the raw detector swaps whole-arm labels for f91-93
(both wrists land on the opposite hands) and flickers swaps f97-104 at
full confidence. The excursion pass bridged those runs, so the cleaned
arms froze at their f89 anchors while the real arms kept moving down
into f105 (raw-vs-cleaned deviation up to ~220 px) — the perceived lag.
The backend 3D track was never un-swapped (its validity was the raw
confidence gate), so the fit also saw swapped-label 3D.
(2) Legs: MediaPipe visibility decays steadily 0.64 -> <0.3 over
f180-198 while the raw knee/ankle positions stay smooth and plausible
(standing subject); the backend also zeroed sub-`min_visibility`
confidence, destroying the values. Runs longer than `gap_frames`
(r_knee f198-221, 24 frames) were held at the nearest valid value in
3D and drawn hollow in the preview — "legs not tracked".
(3) Hands f187-219: roots were already near the body wrists (median
9/19 px L/R, detection 84.8%/81.8% in range, predicted gaps L f207-210
and R f210-214); the arm side suffers the same raw swap bursts
(f188, f197-198, f219-221). No hand-detector change was needed.

Fixes (all thresholds in `mocap/config.yaml` `cleanup:`):

- `repair_label_swaps` (`mocap/cleanup.py`, `label_swap_repair`,
  `swap_ratio` 0.5, `swap_min_improve_px` 20): per left/right joint pair,
  exchange the raw 2D positions when the swapped assignment fits the
  first-pass cleaned reference much better (`cost_swap < 0.5 * cost_keep`
  and improvement >= 20 px); the identical exchanges are applied to the
  backend 3D track, then cleanup runs again so limbs follow their
  genuine motion. Per-pair (not per-limb) because a swap often covers
  elbow/wrist while the shoulder stays correct. A gradual genuine
  crossing is followed by the first-pass reference, so it is not swapped.
- Low-confidence rescue (`rescue_low_conf`): in missing runs, accept
  sub-gate points that are temporally consistent with the last accepted
  position (same step threshold as outlier rejection; forward walk,
  backward for a leading run); rescued points get the gate value as
  cleaned confidence. The MediaPipe backend now returns raw visibility
  (no zeroing); `cleanup.conf_gate` still decides what is missing.
- 3D validity = raw confidence gate OR rescued sub-gate points.
  Two rejected variants, measured on the synthetic walk: validity =
  full cleaned mask gave a 105.9 deg knee step (cubic-fill overshoot)
  and `res.confidence` = cleaned confidence broke the root-motion
  scale set (root step 0.187 m/frame); both reverted — `res.confidence`
  stays raw, the cleaned confidence is exposed as
  `confidence_cleaned` for the GUI overlay sidecar only.

Measured after (DOOOOM, hands on; detection proxies + visual overlays
only, no ground truth — provisional, one real clip for these ranges):
17 label-swap frames repaired, 248 rescued joint-frames, long gaps
25 -> 0, outlier joint-frames 418 -> 242, filled 1248 -> 666. Arms
f91-105 now move with the gesture (cleaned l_wrist y 168 -> 136,
r_wrist x 299 -> 370) instead of freezing at the f89 anchors. Legs
f184-227: cleaned-confidence-present frames r_knee 20 -> 38/44,
r_ankle 31 -> 42/44, l_ankle 40 -> 42/44, l_knee 37/44; frozen 3D
steps (<0.05 cm) 0-1 of 43 per leg joint (was a 24-frame hold on
r_knee). Hand detection overall L 89.1% / R 88.3% (in-range unchanged
84.8%/81.8%), `hand_swaps_corrected` 3. No false label repairs on the
other real clips: dance_urban 100%/100% hands, 0 swaps repaired;
dance_street L 85.8% / R 75.3%, 0 swaps repaired. Synthetic walk
regression gate still passes (root max step 0.038 m, rotation max
28.3 deg, 0 pairs > 60 deg). Tests: 2 new (rescue accepts consistent
sub-gate points and rejects wild ones; label-swap repair un-swaps the
limb, leaves correct shoulders alone, cleaned track follows the
motion). Full suite: **245 passed, 1 skipped**.
Unverified: owner eyeball of preview renders for f91-108 and f187-219;
accuracy (no ground truth); finger shapes in f187-219.

## Body/hand flicker and left/right swaps on DOOOOM.mp4 (excursion cleanup + hand assignment repair)

Follow-up to the hand-size floor entry below: hand detection improved but
body/hand tracking on the owner clips flickered and jumped, with left/right
swaps on some frames.  A/B (`min_visibility` 0.3 vs 0.5 on DOOOOM) showed
the threshold alone was not the fix (0.5 dropped the low-confidence ankles
and wrists entirely and lowered hand detection); 0.3 stays.

Diagnosis: (1) body-model label-swap bursts — e.g. DOOOOM f211–224 where
left/right shoulder/hip labels exchange for 4–5 frames at full confidence,
and f90–97 left elbow/wrist swaps.  The step-based outlier test in cleanup
only flags the entry/exit samples of such an excursion; the interior
survives as "good" and flickers between the two positions.  (2) Hand
cross-side assignment: f53–59 both hand tracks sat on the same physical
hand (right record on the right hand, left record drifting toward it),
because the wrong-hand gate was bypassed by forearm-source crops whose
distances exceeded `max_wrist_offset_frac x hand_size`, body-height-source
crops used a too-small hand-size reference, and propagation continuity
could walk onto the other hand when the hands were close.

Fixes:

- `cleanup_series` (mocap/cleanup.py): excursion-segment pass flags a
  whole short segment (<= `gap_frames` samples, large steps at both ends,
  returns close to its pre-excursion anchor, deviates > 0.75 x threshold
  from the anchor-to-anchor bridge) and lets the cubic fill bridge it.
  Genuine longer movements are untouched (segment cap).
- `postprocess_hand` (mocap/tracking/hands.py): cross-side swap repair —
  when both hands are detected and the swapped assignment is cheaper than
  the correct one by more than 0.25 x median hand size, swap the records
  back (`report.hand_swaps_corrected`); then drop any record whose root is
  implausibly far from its own body wrist (`> max_wrist_offset_frac x
  max(record, median) hand size`, counted as `wrong_wrist_rejected`).
  Downstream treats a dropped record as a miss and predicts/blends.
- `propagate_hands(..., body_wrist_full=...)`: propagated wrists must also
  match the side's body wrist; pipeline.py passes the scaled body wrists.

Measured after (detection proxies / fit fidelity only, no ground truth;
synthetic-or-real labels per clip): DOOOOM body median step 0.49 px
(unchanged), p95 step 9.7 -> 7.0 px, p95 accel 8.1 -> 4.8 px, frames with a
>30 px joint step 32 -> 4; left shoulder x stable across f209–226 (was
swapping).  Hand detection R 92.6% -> 88.3%, L 91.3% -> 90.4% (the gate now
drops a few wrong records; arm-forward segments unchanged at 90.2%/85.3%).
3 hand swaps corrected, wrong-wrist rejections L/R 2/6, 0 geometric swap
frames remain (was f53, f55).  dance_street: R 75.3%, L 85.8% (was
76.1%/87.5%; reported ranges 7/16/27/1 vs 8/17/29/1 — small detection cost
of the correct-side gate), 0 swap frames.  dance_urban: 100%/100%
unchanged, 0 rejections.  Regressions: excursion-segment test in
tests/test_compare_and_modules.py, swap-repair/wrong-wrist test in
tests/test_hands_face.py.  Full suite: **242 passed, 1 skipped, 1 flaky**
(`test_gui_shows_people_and_click_selects` timed out under full-suite load;
passes alone in 3.9 s — environment timing, unrelated to these changes).

## Hand-size floor for arms pointing at the camera (owner clip DOOOOM.mp4)

Owner added `samples/real/DOOOOM.mp4` (1920x1080, 230 frames @30 fps) and
reported hand tracking failing entirely when bringing the arm forward.
Diagnosis (pipeline diagnostics + overlay/zoom renders): with the arm
pointing at the camera the projected forearm collapses, so the crop's
forearm-based hand size collapses with it (median hs_spec/hs_body 0.46 in
the left arm-forward segment f178–218) while the hand itself is closer to
the camera and appears *larger*.  The crop (2.5x that size) clipped the
hand and the landmarker missed: left detection in f178–218 was 31.7%.

Fix: floor the crop hand size at the body-height estimate
(`tracking.hands.hand_size_body_floor_factor: 1.0` x
`hand_size_body_ratio` x body height) in `hand_crop_spec`.  A/B on
DOOOOM: factor 1.0 -> segment detection 31.7% -> 92.7% (wrapper) / 90.2%
(production code; run-to-run variance of a few frames); factor 1.3
rejected — crops too large, wrong-hand rejections 6 -> 85.  A gated
variant (floor only when hs < 0.65 x hs_body) was also measured: no
better (DOOOOM equal, street slightly worse) — rejected for simplicity.

Measured after (hands on; detection proxies, no ground truth):
DOOOOM R 89.6% -> 92.6%, L 82.6% -> 91.3%; dance_street R 72.9% -> 76.1%,
L 84.7% -> 87.5% (wrong-hand rejections unchanged at 8; reported ranges
296–309 8/14, 363–391 17/29, 451–456 1/6 unchanged, 401–437 29/37 vs
32/37 before — within the observed run-to-run variance and offset by the
overall gain); dance_urban R 98.8% -> 100%, L 97.3% -> 100% (0 wrong-hand
rejections).  Zoom renders at f195/f205 confirm detections now sit on the
forward hands.  Regression added to
`test_hand_crop_elbow_confidence_threshold` (collapsed-forearm floor).
Full suite: **241 passed, 1 skipped**.

## Right-hand/arm fixes for the reported dance_street frames (296–309, 363–391, 401–437, 451–456)

Owner-reported ranges on `dance_street` (30 fps timeline) diagnosed with
pipeline diagnostics + overlay renders (worst frames inspected, not just
averages).  Two measured root causes:

1. **Frozen elbow.** The `heavy` body model reports right-elbow visibility
   below the old backend zeroing gate for long stretches (mean cleaned conf
   0.16 in 296–309, 0.17 in 363–391, exactly 0 for frames at a time).
   Cleanup therefore treated the elbow as missing and gap-filled it
   (frozen/spline) — wrong arm segments in 2D and in 3D (3D cleanup follows
   2D validity) — and hand crops were aimed/sized from that frozen forearm.
2. **Wrong hand accepted.** No wrist-proximity acceptance check existed:
   when a large, mis-aimed crop contained the other hand, it was accepted
   as the right hand (f368 hand root 0.85x hand size from the body wrist,
   f383 0.84x — the "completely wrong" tracking; a high-score wrong hit
   could also seed gap propagation).

Fixes (all thresholds in `mocap/config.yaml`):

- `pose2d.mediapipe.min_visibility` 0.5 -> **0.3** (matches
  `cleanup.conf_gate`; an override A/B at 0.0 was identical after cleanup
  gating).  Landmarks at visibility 0.3–0.5 now track the arm instead of
  being zeroed.
- `tracking.hands.min_elbow_confidence: 0.5`: below it the hand crop is
  aimed along shoulder->wrist and sized from body height; the elbow still
  tracks the arm, only the crop geometry distrusts it.  Without this gate,
  lowering `min_visibility` alone *reduced* hand detection (401–437:
  34 -> 27; 296–309: 8 -> 5) — measured and rejected.
- `tracking.hands.max_wrist_offset_frac: 0.75`: reject a hit whose wrist is
  farther than 0.75 x max(crop hand size, body-height hand size) from the
  body wrist; counted as `wrong_hand_rejected` in the hand report.
  Threshold from the measured accepted-hit offset distribution (p95 ~0.6
  on both clips; the wrong-hand hits above measured 0.84–0.85).

Measured after the fixes (`heavy`, hands on; PROVISIONAL proxies, no
ground truth): street R detection 72.0% -> 72.9%, L 84.2% -> 84.7%; urban
unchanged (R 98.8%, L 97.3%, 0 wrong-hand rejections; street 8).  Reported
ranges, right-hand detections: 296–309 **4/14 -> 8/14**; 363–391 18/29
(including wrong-hand hits) -> 15/29 with max wrist offset 0.63x hand size
— the rejected wrong hits become predicted frames at the correct body
wrist instead of the other hand; 401–437 **29/37 -> 32/37**; 451–456
unchanged at 1/6 (the hand is too fast/blurred at the clip end to detect;
the predicted hand follows the body-wrist translation but the finger pose
lags, and with no right boundary there is nothing to interpolate from).
Right-elbow conf >= 0.3 coverage in the ranges -> 100% (was 0.29 / 0.28 /
0.76); elbow median step 5.0 -> 5.5 px (jitter essentially unchanged).
Overlay renders at f300/368/375/383/401/410/454 inspected: the hand is now
on the correct hand through 363–391 and the elbow dot sits at the arm bend.

Tests: the hand-tracker test stubs mirror the new gate attributes; the
duplicate/garbage test geometry was moved inside production gate semantics
(duplicate detection itself unchanged); new regressions
`test_wrong_hand_hit_rejected_by_wrist_offset_gate` and
`test_hand_crop_elbow_confidence_threshold`.  Full suite: **241 passed,
1 skipped**.  Still unverified: finger correctness in these ranges (no
ground truth; overlays + detection/offset proxies only) and 451–456,
which remains predicted-only.

## Accuracy pass: MediaPipe `heavy` default, stronger hand smoothing; camera-calibration and hip-width depth rejected on measurement

Owner asked for a better tracking model, less hand flicker/desync, better
depth/distance from the camera, and CGI-grade (Blender/Unreal) output,
"1000x more accurate" within the existing performance rules.  No ground
truth exists in this project, so nothing below is an accuracy claim
against truth - these are detection/jitter/flicker/fit-fidelity proxies
on the 2 real clips (PROVISIONAL, fewer than 3) plus the synthetic clip.
"1000x" is not achievable or claimed: monocular depth remains ambiguous
(see the rejected experiments).

**Better body model: MediaPipe Pose Landmarker `heavy` is now the
default** (`pose2d.mediapipe.model`, 29.2 MiB measured, same Apache-2.0 /
Google-weights terms as `full`; `MODELS.md` updated; first-run dialog and
`scripts/download_models.py` pick it up from config).  A/B, both real
clips, hands+face on, 30 fps resample: 2D jitter (mean 2nd-difference,
% of body height) street 0.356% (`heavy`) vs 0.416% (`full`), urban 0.212%
vs 0.217%.  Hand detection (better wrists -> better crops): street R
72.0% vs 54.3%, street L 84.2% vs 82.5%, urban L 97.3% vs 96.1%, R 98.8%
vs 99.1%.  Fit fidelity (NOT accuracy) similar: street 4.65 vs 4.54 cm,
urban 4.05 vs 4.60 cm mean.  Cost: pose stage 10.6 s vs 5.0 s on street
(457 frames, still ~43 fps pose-only), peak RAM 562 vs 497 MB - well
inside the budget (total run still ~1.3-1.5x clip duration).  `full`
stays documented in config as the faster alternative.  RTMPose+lifter
re-measured on the same clips for the table: fit fidelity comparable
(street 4.49, urban 5.34 cm mean - fit fidelity only, against its own
lifter output, NOT accuracy) but no native metric 3D (depth comes from
the research-only Human3.6M lifter) and previously measured ~10x 2D
jitter; not the default.

**Hand flicker.**  Best-lag analysis shows no systematic frame offset
between hand 2D wrists and body wrists (best lag 0 on both clips; the
"out of sync" impression is detection-boundary stepping plus blurred-hand
detector noise, street R tip step mean 3.1 cm/frame raw).  A/B of the
finger smoothing (`tracking.hands.smooth`) on the exported BVH (mean
finger bone-direction step, street, `heavy` model): window 7 / cap 20 deg
= L 9.06, R 11.04 deg (p95 R 31.7); window 11 / cap 12 = L 7.60, R 8.62
(p95 23.1); window 15 / cap 12 = L 6.82, R 7.23 (p95 19.5).  Urban same
direction with hand fit error essentially unchanged at window 11 (L
4.52 -> 4.54 cm, R 5.86 -> 5.92 cm).  **Chosen default: window 11, cap
12 deg** (flicker -14..27%, fit cost <=1%); window 15 was not chosen
because a 15-frame (0.5 s) window risks lagging fast real gestures,
which these clips cannot measure.

**Depth / camera distance: two ideas measured and rejected.**  (1)
Recovering focal length + hip depth Z0(t) from MediaPipe raw 2D + world
landmarks (alternating least squares on u = cx + f*X/(Z0+z)): median
reprojection residual 76 px (street), 98 px (urban), 80 px (synthetic) -
MediaPipe world landmarks are a learned metric reconstruction, not
pinhole-consistent, so focal length cannot be recovered from them here.
(2) Hip-width 2D scale instead of vertical-extent scale for root depth:
worse on the synthetic clip whose true depth is constant (smoothed Z
std 0.019 m vs 0.010 m, range 0.092 vs 0.052 m).  The existing
extent-based pinhole root motion stays, with its assumptions exposed
(`root_motion.fov_deg`, `root_motion.body_height_m`, GUI Settings):
enter your camera's real horizontal FOV for metric scale.  Monocular
forward/back depth remains the fundamental limit (KNOWN_LIMITS).

**Blender/Unreal usability.**  Exports are unchanged by this pass (BVH
standard FK, glTF, retarget maps incl. Unreal/Unity/Mixamo/Rigify).
Blender 5.3.1 import was verified in Step 9 Part E; Unreal is still not
installed on this machine, so the Unreal retarget path remains
UNVERIFIED here - use axis Z-up + cm scale (`output.axis_convention`,
`output.scale`) for Unreal-style pipelines and check the first import.

Full suite after these changes: **239 passed, 1 skipped** (199 s vs
122 s before - the pose stage in the model-backed tests now runs
`heavy`; per-clip budgets still met, see numbers above).

## GUI 3D preview: Z-up BVHs are rotated back to Y-up for display

**Bug.** With the export axis set to Z-up (the owner's persisted GUI
setting), the centre 3D preview showed the figure upside down/backwards:
head at the bottom, legs up.  Cause: `PreviewData` fed the exported BVH's
raw FK positions straight to `SkeletonView`, which draws the project's
Y-up world axes; a Z-up file's up axis is +Z, so the figure was rotated
90 deg about X in the view.  Measured on the owner's run
(`tmp/exporttoblender/dance_street.bvh`): height span along file Z 1.887 m
vs file Y 0.892 m, median pelvis->head file vector (0.05, -0.24, 0.68).

**Fix.** Display-side only, in `mocap/gui/preview.py`: `PreviewData` now
detects a Z-up BVH and rotates positions, root trail and head rotations
back to Y-up ((x, y, z) -> (x, z, -y), the inverse of the writer's
`R_up`) before `SkeletonView` sees them.  `reset_view` is unchanged
(yaw/pitch/zoom/pan back to the front view) and the BVH file and the
export axis setting are untouched.  Detection is from the figure itself
(median head->ankle vector points along the up axis), because a BVH file
carries no axis marker; `output.axis_convention` only breaks ties when
the vector is ambiguous (e.g. a clip spent lying down).  The head->ankle
span is used instead of pelvis->head: single-view 3D puts the head
~0.4 m in front of the pelvis in depth (synthetic walk, measured mean),
almost as large as its ~0.6 m height above the pelvis, so a
pelvis->head test was marginal (ratio 1.48 vs a 1.5 threshold - the first
attempt failed on the synthetic Z-up export).

**Measured after the fix** (offscreen renders, reset view): the owner's
Z-up `dance_street.bvh` is detected as Z-up even with cfg saying Y-up;
median head-minus-pelvis is +0.678 m in Y (was along +Z) and median
`l_wrist` X minus `r_wrist` X is +0.287 m, i.e. anatomical left on the
viewer's right - the figure faces the screen.  The Y-up
`samples/synthetic_walk.bvh` is unchanged, and a Y-up file loaded with a
Z-up cfg is still shown Y-up (detection from the data wins).  Regression
test `test_preview_orients_z_up_bvh_upright_facing_viewer`
(`tests/test_export_gui.py`): the same run exported Y-up and Z-up plays
back identically (max frame difference < 1e-3) and upright/facing at
reset view.  Full suite: **239 passed, 1 skipped**.

## GUI visual redesign (theme module, cards, app bar)

**What changed.** The GUI was restyled without changing the pipeline or the
widget names the tests use.  New `mocap/gui/theme.py` centralises the palette
(deep navy surfaces, blue accent), typography (Segoe UI 13 px, Consolas for the
log), and the Qt stylesheet.  The four small control glyphs (combo chevron,
spin up/down, check tick) are painted with QPainter once into
`%TEMP%/lightmocap_theme/` at startup - no image assets or new dependencies.
`main_window.py`: new 56 px app bar (logo mark, title, version badge, Help menu
button, Open video / Run / Cancel), a clip card with an inset drop target and
file + tracking summary, the main row becomes three cards (Settings, Preview,
transport with the redesigned timeline bar and a hidden-text 10 px progress
bar), and the right-hand tabs (Quality / Export & Compare / Batch / Log) get
titled sections with consistent margins.  The native menu bar is hidden (its
two actions live in the Help button menu).  Side columns are widened to 300 /
404 px so the denser 13 px UI does not clip buttons; the Export format
checkboxes wrap to two rows (BVH + glTF, then Retarget map).  `face_panel.py`
and `skeleton3d.py` draw from the same palette; the 3D floor grid, axes and
root trail use the accent/success/danger colours.  No behaviour, worker,
config or export changes.

**Layout / cost.** Window minimum at 1366x768 is 1361x758 (fits the
`test_gui_layout` sizes without clipping; FacePanel minimum height 150 -> 110
and the export files pane 84 -> 68 to keep 768 px height).  Offscreen
screenshot run: GUI RSS 148 MB (limit 300 MB).  `docs/screenshots/01..08`
regenerated with the new theme; `12..19` (scale/compare captures) still show
the old theme and were not re-rendered.  Test side: `test_gui_layout`'s compare
view test now waits for the background stream thread (`qtbot.waitUntil`) before
checking the highlight flag (it was a fixed 50 ms pump race, not a changed
assertion).  Full suite: 238 passed, 1 skipped.


## Step 9 — Part F: licence Apache-2.0, third-party samples removed

**Owner's decisions (asked in the Part D gate, answered now).** (F1) **Project
licence = Apache License 2.0.**  `LICENSE` (Apache 2.0 full text + project
header, "Copyright 2026 the Light Mocap project owner"), `pyproject.toml`
`license = "Apache-2.0"`, README top line, `THIRD_PARTY.md` header, GUI About
box (`mocap/licenses.py`: `APP_LICENSE = "Apache-2.0"`, line "Light Mocap:
Apache-2.0 (see LICENSE)"), `docs/KNOWN_LIMITS.md`.  The Human3.6M-trained
lifter weights (MotionBERT-Lite, VideoPose3D) stay **research-only** and are
explicitly not covered by the project licence (noted in `LICENSE`, README,
`MODELS.md`, the About box and the M3 config warning).  Test:
`tests/test_lifter.py::test_project_license_is_apache_2_and_third_party_footage_is_removed`
+ the About summary check.  No NOTICE file (no third-party code is bundled;
dependencies are pip-installed and their licences are listed in
`THIRD_PARTY.md`).

(F2) **Third-party footage removed from the repository** (owner: "i dont
have copyright for them").  Removed from the tree and rewrite of all history
(`git filter-branch --index-filter`, every commit re-written; the object
store was pruned): `samples/walk_6s.mp4`, `samples/walk_6s_rot.mov`,
`samples/walk_18s.mp4`, `samples/demo.mp4` (cropped from the OpenMMLab
MMPose demo video / undocumented looped still), and the four screenshots
rendered on real footage `docs/screenshots/09_compare_real_clip.png`,
`10_compare_real_highlight.png`, `11_compare_real_table.png`,
`20_gui_quality_m4.png`.  `samples/synthetic_walk.mp4` (generated locally),
the other 16 screenshots (rendered on the synthetic clip) and the owner's
gitignored `samples/real/dance_street.mp4` / `dance_urban.mp4` stay.  Local
gitignored scratch derived from the same footage was deleted too:
`samples/static_for_speed_only/` (exports of walk_6s), `samples/real/dance_street.bvh`
+ `.kp2d.npz` and `tmp/exporttoblender/DOOOM.*` (outputs derived from the
owner's clips; no other copy exists).  `docs/USER_GUIDE.md` no longer embeds
the removed screenshots; `scripts/make_screenshots.py` no longer adds
`walk_6s.mp4` to the batch tab; `docs/STATUS.md` inventory updated; the older
numbers in this file measured on the removed clips stay as history.  Git
history rewrite: all 11 pre-Part-F commits re-written; old -> new hashes:
Part A `45016eb -> 50b3809`, B `c9e0f47 -> f0a991b`, C `4870581 -> 1180095`,
D `0285d5d -> 3f9b600`, E `dfe5bad -> 754c4f0`; the Part F commit is the tip of
`master` (the no-rewrite equivalent of the old `dfe5bad`, same message; roll
back with `git revert master` or `git reset --hard 754c4f0`); provenance notes
for the removed assets are kept in `docs/STATUS.md` ("Samples and test assets
inventory (Step 9 Part D; updated Step 9 Part F)").  Verification: before the
final clean-up the local refs that still held pre-rewrite commits were deleted
(`refs/original/*` from filter-branch, the temporary `refs/backup/pre-partf`,
the 18 harness checkpoint refs `refs/t3/orchestration-v2/checkpoints/...`
-written by the agent harness, not project branches, and the stale
`refs/remotes/origin/*` tracking refs re-fetched from GitHub), then `git reflog
expire --expire=now --expire-unreachable=now --all` + `git gc --prune=now
--aggressive`: object store 6.5 MB, 397 objects in one pack; `git log --all
--name-only` and `git rev-list --objects --all` contain none of the removed
paths / blobs; the working tree of the rewritten Part E equals the old Part E
except the 8 deleted files; suite re-run (see the report).  **Pushed copies
are unaffected until force-pushed** (the removed file paths are still named in this entry, in older docs entries and in the Part F commit message; the blobs themselves are gone) - the GitHub remote `origin/master` still
at `0285d5d` until the owner force-pushes `master`; the remote's own object
store is not accessible from here.

## Step 9 — Part E: standard BVH/glTF export FK, Z-up sign fix, T-pose rest fix, Blender-verified

**What changed.** (E1) **Export FK convention = standard BVH.** The fitter
keeps its internal own-rotation convention (a joint's world rotation carries
its own incoming offset; unchanged, all fitter/hand/face tests untouched), but
`mocap.export.rest.to_standard(euler, offsets, rest_offsets, parents, names,
channels)` re-expresses every fitted motion in the STANDARD BVH/glTF
convention BEFORE writing (`pipeline.write_export`): `pos[j] = pos[parent] +
W[parent] @ OFFSET[j]`, `W[j] = W[parent] @ L[j]`, a joint's own rotation
orients its children's bones — what Blender's BVH importer, Maya,
MotionBuilder and glTF nodes do.  `write_export` calls it for both rest modes
(`tpose` with `tpose_offsets`, `frame0` with the fitted offsets) and passes
the result to the BVH writer, the glTF writer and the read-back checks.
`to_standard` rules: root = Kabsch of the rest offsets of its non-spine
children onto the measured directions; joints with >= 2 children = Kabsch of
the children's rest offsets onto their measured directions (rigid sibling
compromise); a parent with one child takes the child's internal bone rotation
(then the child lands exactly on its fit position); leaf joints keep their
internal rotation re-expressed; the head keeps its internal orientation (face
yaw/pitch/roll); the root translation is unchanged.  (E2) **Z-up sign bug.**
`write_bvh` and `write_gltf` rotated Z-up by `(x, z, -y)` (R_x(-90 deg)) while
Blender's importers convert Y-up -> Z-up by `(x, -z, y)` (R_x(+90 deg)), so
Z-up files imported lying on the back facing up.  Both writers now use
`R_up = [[1,0,0],[0,0,-1],[0,1,0]]` (root local rotation `R_up @ L[0]` + root
translation rotated, offsets unchanged); the glTF writer docstring/comment and
GUI tooltips updated (Y-up is the config default and what Blender expects;
Z-up is raw Z-up coordinates for tools that expect them).  (E3) **glTF is a
standard TRS skeleton now.**  Before, the .glb emulated the own-rotation FK
with per-node animated translations `R_local[t,j] @ offset[j]` (48 channels
for 24 joints).  Now every non-root node's translation is its constant rest
offset, rotations are animated on every joint, and only the root translation
is animated: `n_animation_channels = J + 1` (25 for 24 joints, 65 for 64+head).
(E4) **T-pose rest skeleton.**  `TPOSE_DIRS` had `l_hip/r_hip = (0, -1, 0)`
(hip joints below the pelvis centre -> both legs on the centre line, hips
`[0,-0.1,0]`) and `l_ankle/r_ankle = (0, 0, 1)` (shins horizontal, ankles at
`[0,-0.52,0.42]`); now `l_hip/r_hip = (1, 0, 0) / (-1, 0, 0)` (hips lateral),
`l_knee/l_ankle = (0, -1, 0)` (thigh/shin straight down), feet
`l_toe/r_toe = (0, -0.9, 1)` and `l_heel/r_heel = (0, -1, -0.15)` (toe forward
with a downward slope, heel back and slightly down; chosen so the T-pose
rest conversion residual on the synthetic walk stays low — the first version
`(0,-0.55,1)` / `(0,-0.95,-0.35)` gave 0.49 / 3.32 cm mean/max, the final
foot directions 0.33 / 3.01 cm).  In the T-pose export with fingers the
finger joints use the subject's tracked canonical rest hand
(`fit.hand_report["sides"][side]["rest_landmarks_local_m"]`, fallback
`default_hand_local`).  (E5) **Non-zero End Sites.** Every leaf End Site now
has a 15..80 mm offset along its rest bone direction (or `[0, 0.02, 0]`), so
Blender's BVH importer no longer warns "zero length node found" / invents
0.1 m tails (it warned for `hand_l hand_r head_top l_heel r_heel l_toe r_toe`).
(E6) **Shared FK consumers fixed to standard.** `bvh.fk_standard` (new) and
`fk_from_parsed`; `independent_fk.fk_independent_tokens` (child position uses
`rot[parent] @ offset`); `calibrate.fk_independent` (same).  The old
`rest.rotate_local_to_rest` (own-rotation rest re-parameterisation) is
removed.  (E7) **`run --gltf` fix.** The config `export:` block (`glb:
false`) overrode the `--gltf` flag's `output.gltf.enabled = true`, so the CLI
wrote no `.glb`; `export_bvh` now enables glb when either is set.  (E8)
**`scripts/blender_check_bvh.py`**: Blender 5.3 `import_anim.bvh` rejects the
old `use_fps` kwarg (-> `use_fps_scale=False`); it now uses the action's
frame range (the importer places the file's frame 0 on Blender frame 1)
instead of the default scene range 1..250, maps bone names exactly first (so
`head_top` no longer maps to `head`), and maps expected rows by
`file frame = Blender frame - action_start`.  Calibration `arm_forward`
`l_wrist.z`: 0.68 -> 0.52 m (standard FK: the l_shoulder rotation no longer
rotates the 0.16 m thorax->shoulder offset); `knee_bent r_ankle.z` stays
-0.42 m (r_knee now at y -0.42 m).  Calibration expected positions unchanged
in every other check.

**Measured — Blender 5.3.1 (installed at
`D:\SteamLibrary\steamapps\common\Blender\blender.exe`), MCP for Blender
(localhost:9876, addon v2.2) `execute_code` + standalone `blender -b
--factory-startup --python scripts/blender_check_bvh.py`, synthetic walk
(180 frames, 24-joint body, T-pose rest), Blender pose-bone heads vs the
exported JSON expected positions (Y-up -> Blender `(x, -z, y)`).**

| Import (fresh post-fix files, `tmp/fix2`) | Before (HEAD `0285d5d`) | After |
| --- | --- | --- |
| Y-up BVH (T-pose rest) vs expected, Blender frames 1..179 | pelvis matched, **0.929 m max error** at r_heel (l_heel 0.92, r_ankle 0.856, l_ankle 0.852, l_toe 0.706) — own-rotation FK mismatch | **max 2.2e-7 m, mean 9.3e-8 m** (file frame = Blender frame - 1) |
| Y-up BVH (frame0 rest) | — | max 2.7e-6 m, mean 6.2e-7 m |
| Y-up glTF at Blender 30 fps | pose matched | max 1.4e-6 m (file frame = Blender frame) |
| Y-up BVH, 64 joints with hands+face, T-pose rest | — | max 1.8e-7 m, mean 7.4e-8 m |
| Y-up glTF, 64 joints with hands+face | — | max 1.8e-6 m, mean 7.1e-7 m; `face_head` node to head bone 4.7e-10 m; 53 shape keys |
| Z-up BVH imported with defaults `-Z`/`Y` | pelvis `[0.002, +0.823, 0.026]` (height on Y = lying on the back, facing up) | pelvis `[0.002, -0.823, -0.026]` (height on -Y); with import `axis_forward="Y"`, `axis_up="Z"` (Z-up input) pelvis `[0.002, -0.026, 0.823]` **upright**, max 5.6e-7 m |
| Z-up glTF imported with defaults | pelvis `[0.002, 0.822, 0.026]` lying on the back | pelvis `[0.002, -0.822, -0.026]`; skeleton_markers bbox Z -0.417..0.290, Y -1.472..-0.021 |
| Y-up T-pose rest: arms horizontal / legs straight / mirror (Blender rest bones) | l_elbow and r_elbow at [0, 0, -0.1107] (arms on the floor), shins horizontal | `rest_arms_horizontal_z` 0.0, `rest_legs_straight_x` 0.0, `mirror_ok` true; hips +-0.1107 on X, knees/ankles straight down (z -0.386 / -0.752), toes forward (-Y) |
| BVH importer warnings "zero length node found" | 7 leaves | none (standalone `blender -b` import stdout clean) |
| `scripts/blender_check_bvh.py` on calibration `tpose` / `arm_forward` / `swing` | script failed in Blender 5.3 (bad `use_fps` kwarg); then it compared against default scene frames | `yup_to_zup` **max error 0.000 / 0.000 / 0.002 mm** |
| GUI Z-up export + default Blender import (the user's saved GUI setting is Z-up) | lay on the back | lies on the back (default importer assumes Y-up); import with axis Z up (`axis_forward="Y"`, `axis_up="Z"`) is upright to 5.6e-7 m — see USER_GUIDE |

**Measured — standard export vs the fitter's own positions (rigid-skeleton
residual of `to_standard`), synthetic walk, 180 frames (fit fidelity, not
accuracy).**  Body only: T-pose rest mean 0.33 cm / max 3.01 cm (head_top
3.01, l_heel 1.93, l_toe 1.07, neck/head 1.13, thorax/shoulders 0.84 cm,
hips 0.47 cm, ankles 0.47 cm, toes 0.41 cm), frame0 rest mean 0.32 cm / max
2.17 cm.  With hands+face (64 joints, T-pose rest): mean 1.56 cm / max 4.83
cm (worst finger joints 1.9..4.8 cm, head_top 3.01 cm, wrist/arm 0.85 cm;
the tracked-rest-hand T-pose straightens the fingers along +-X while the
fitted hand curls them).  T-pose vs frame0 exports of the same clip differ by
max 1.6 cm.  The fitter's own fit error on the same clip is 1.33 cm mean
(unchanged; the residual of the standard export against the 3D targets is
not re-measured here).  `pipeline.write_export` reports `convention:
"standard_bvh"`, `posed_fk_max_abs_m` (parsed BVH round trip, 1.1e-6 m
body / 1.7e-6 m 64 joints), `standard_vs_fit_mean_m`, `standard_vs_fit_max_m`;
glTF read-back vs BVH position error max 0.0015 mm, rotation 0.000 deg.

**Measured — file sizes / counts (synthetic walk, 180 frames, T-pose
rest).**  24 joints: `walk.bvh` 136,803 B (frame0 rest 132,334 B), `walk.glb`
88,888 B with 25 animation channels (24 rotations + root translation; the
old own-rotation glTF needed 48 channels), retarget map 4,617 B.  64 joints
+ face: `walk.bvh` 360,302 B, `walk.glb` 377,036 B (66 animation channels:
64 rotations + root translation + face weights), 64 retarget joints.  glTF
node translations: non-root = constant rest offsets, root = animated path;
verified by reading the JSON chunk.

**Tests.**  Updated to the standard convention: `tests/test_rotations.py`
(Z-up = `(x,-z,y)`, T-pose export via `to_standard` checks the standard FK
round trip and that Z-up height is at +Z), `tests/test_bvh_roundtrip.py`
(standard `_fk_from_parse`, frame0 export deviation 1.03 cm mean / 1.92 cm
max, new `test_standard_fk_matches_blender_formula`), `tests/test_export_rest.py`
(calibration 0.52 m, T-pose rest leg/arm directions, `test_export_standard_writer_and_report`
= write_export BVH+glb tpose/frame0 Y-up/Z-up: report fields, glTF channels
J+1, constant node translations, Z-up upright), `tests/test_bvh.py`
(non-zero End Sites), `tests/test_export_gui.py` (25 channels, standard
round-trip + 3.01 cm tolerance, Z-up sign, new `--gltf`/`export.glb:false`
precedence test), `tests/test_hands_face.py` (standard 64-joint export round
trip, step-cap test now checks the fitted local rotations where the cap is
applied, glTF 5 channels with constant non-root translations).  Full suite:
**238 passed** (baseline 235 + 3 new; `QT_QPA_PLATFORM=offscreen`, ~95-118 s).
Note: tests/test_fit.py's synthetic rest skeleton (arms down, bent torso at
frame 0) is an adversarial case for the standard conversion (frame0 1.03 cm,
tpose 5.22 cm mean / 9.50 cm max) and its tests document those measured
numbers; the synthetic walk clip (used by test_export_gui.py) measures 3.01
cm max.  Unverified: real clips in Blender (the user's `DOOOM.bvh` was
exported by the old code; re-export it), Mixamo/Unity/Unreal import, GUI
interactive preview of the new BVH (headless only), retargeting onto a
character rig.  The running Blender instance's scene was cleared and replaced
by the diagnostic imports (the scene held only default/add-on objects at the
time; the last imported file is `tmp/fix2/yup64/walk.glb`, not saved to any
.blend).  The calibration `arm_forward` check `l_wrist.z` changed 0.68 ->
0.52 m (standard FK, see E6); the `self_collision` arm_torso count (6) was
re-measured under the new standard FK and is unchanged.

## Step 9 — Part D: repo hygiene, person selection, speed, Windows one-folder build

**What changed.** (D1) Repo hygiene: `README.md` is a short front page with
`**License: to be decided by the owner**` (no licence chosen by the agent);
long-form content moved to `docs/STATUS.md`, `docs/KNOWN_LIMITS.md`,
`docs/USER_GUIDE.md`; new `THIRD_PARTY.md` (dependency/runtime licence table);
a samples/test-asset inventory with provenance and redistribution notes is in
`docs/STATUS.md` -> "Samples and test assets inventory (Step 9 Part D)".  No
file in `samples/` or `docs/screenshots/` was deleted at that point; the open
question (git-lfs vs removing the OpenMMLab-derived `walk_*.mp4` clips and the
real-footage screenshots from the public repo) was left to the owner and
**decided in Step 9 Part F: removed from the tree and from git history** (see
the Part F entry).  The
clean-clone test found a repo-hygiene bug: the `.gitignore` rule `_*` also
matched every Python package `__init__.py` and `mocap/gui/__main__.py`, so a
fresh clone had no `mocap/__init__.py` (`mocap.__version__`, `python -m mocap.gui`
broken).  Rule narrowed to `/_*` (repo-root scratch only) and the 9 files are
tracked.  Clean-clone result (fresh `git clone`, no models): **209 passed, 26
skipped (model-dependent tests), 0 failed**; the first clean-clone run failed
3 model-dependent tests (header message case, propagation/lifter tests needing
a real model file) and they now use a dummy model path + fakes.  In the clean
clone `mocap people` without models exits 1 with the "Model file not found ...
Run the model setup script first" message, and the frozen exe worker without
models emits `MissingModelError` with the same message.
(D2) Person selection: `mocap/person.py` (`PersonTracker`, IoU/centre-distance
box matching, `lost` / `reacquired` states, `pick_candidate`), backends accept
`person=(x, y)` in analysis-frame pixels and remember the selected candidate;
`mocap people <video>` lists the people on frame 0 with **display-video**
centres for `--person x,y`; `mocap run --person x,y` / `run_pipeline(...,
person=...)` selects the candidate nearest (or containing) that point,
falls back to the largest candidate if none was found on frame 0, and reports
identity continuity in `result.person_report` (state counts, `frames_lost`,
`reacquired`, `max_lost_run_observations`, `first_candidates`,
`selected_index`) with warnings when frames were lost or re-acquired.
Config block `person:` (`select`, `max_center_shift: 0.75`, `min_iou: 0.05`,
`reacquire_after: 2`, `candidate_poses: 5`); the MediaPipe backend runs
`num_poses_select: 3` candidates when a person point is given (`num_poses: 1`
otherwise).  GUI: the first-frame preview shows the detected people boxes
(`_VideoLabel`, worker `people` job so models stay out of the GUI process);
clicking a person selects that candidate (highlighted, `person_label`,
**Clear** button, `BatchItem.person` passed to the worker job as `person`).
(D3) Speed: vectorised the per-frame loops in `hand_fit.apply_hands`
(finger fit over all frames/fingers with `_min_rot_v`, `_twist_align_v`,
`_clamp_hinge_v`, `_clamp_flex_abduct_v`, `_cap_flex_deg_v`, per-joint chain
with the foreshortened hold applied before children, `_fk_batch` for FK),
`fit.fit_rotations` utilities (`_fk_batch`, `_min_rot_v`, `_twist_align_v`,
`matrix_to_euler(loc)` in one call), `head_fit.apply_face` (`_fk_batch`),
`wrist_fit._median_outlier` (incremental sorted window, same median semantics)
and `rotations.continuous_euler` (vectorised over joints for n >= 8; scalar
path kept for small skeletons).  (D4) Windows one-folder PyInstaller build:
`scripts/build_gui_windows.ps1` no longer copies `models\` and fails the build
if any `.task`/`.onnx` ends up in `dist\LightMocap`; `mocap/config.py`
`project_root` resolves next to `LightMocap.exe` when `sys.frozen` (models/,
samples/, outputs/ live beside the exe, not inside `_internal`);
`mocap/model_download.py` is the single download implementation shared by
`scripts/download_models.py` and the GUI; first-run dialog (MainWindow
`_first_run_models`): when the MediaPipe pose/hand/face models (or the RTMPose
models when that backend is selected) are missing, a dialog lists them and the
path, with **Download now** (runs in a background thread, logs to the Log tab,
refreshes the Quality rows) / **Later** (no network); `--smoke` /
`--smoke-out` in `mocap.gui.app` write a launch report (paths, model status,
dialog text) and exit for testing the frozen build on a clean folder.

**Measured — D2 person selection (provisional, synthetic two-person test clips
`tmp/partd/two_person.mp4` and `two_person_drop.mp4` built from the real
clips, 180 frames, 1280x720).**  `mocap people` found 2 people on frame 0
(centres 329,273 and 969,273 display px; boxes 232,10-427,536 and
875,10-1064,536, scores 0.944 / 0.876).  Selection + identity on
`two_person.mp4`: `--person 329,273` -> 180/180 detected, 180 frames tracked,
0 lost, 0 re-acquired (mean keypoint x 219.7 analysis px = left person);
`--person 969,273` -> 180/180, 0 lost, 0 re-acquired (mean x 659.9 = right
person); both `first_candidates: 2`.  `two_person_drop.mp4` (right person
leaves the frame and returns): selecting the right person -> 180/180
detected, 178 frames tracked, 1 frame lost, 1 re-acquisition, max lost run 2
observations, warnings "could not be matched in 1 of 180 frames" and
"re-acquired 1 time(s) ... identity not verified"; selecting the left person
-> 180/180, 0 lost.  Auto (no selection, single-pose MediaPipe) found only
one face on frame 0 (`first_candidates: 1`) and on the drop clip lost one
frame and re-acquired once.  Limits: identity is a box-continuity heuristic
(no re-identification model / appearance features); a re-acquisition is
flagged, never verified; single-pose default mode cannot see a second person.

**Measured — D3 speed (same machine, cached 9000-frame 5-min 1080p synthetic
stress result `tmp/partd/stress_res.pkl`, export path `export_bvh`).**

| Stage | Before (HEAD 4870581) | After | Factor |
| --- | --- | --- | --- |
| `apply_hands` (64-joint fit, 9000 frames) | 84.52 s | 22.48 s | 3.76x |
| `apply_face` (9000 frames) | 15.82 s profiled (11.1 s section timing) | 1.19 s | ~9-13x |
| `export_bvh` total (camera motion + root motion + M4 + fit + hands + face + rest pose + BVH/face files) | 221.90 s | 125.08 s | 1.77x |
| leftover hot spots (unchanged) | `camera_motion` 46 s (cv2 decode of 9000 1080p frames ~34 s + resize/flow), `fit_rotations` ~20 s, face/blendshape sidecar files | | |

Output identity: the optimized BVH written for the stress result is
numerically identical to the committed baseline
(`tmp/partd/stress_before.bvh` vs `stress_prof.bvh`): same joints/parents,
offsets max diff 0.0, root max diff 0.0, Euler max abs diff 0.0 deg, world
rotation matrices 0.0, FK positions 0.0 m, independent-parser FK 0.0 m (the
only byte difference is one `-0.000000` vs `0.000000` minus-zero).  The
optimized `apply_hands` vs the committed reference run on the same stress
inputs: positions max diff 9.7e-16 m, rotation matrices 2.2e-14, offsets and
targets 0.0, `fit_error_cm` identical (4.427972718760362 cm); Euler raw
max diff 6.02 only because `continuous_euler` picks equivalent 2*pi
representations (same rotations).  `apply_face` vs reference: 0.0 diff
(euler, matrices, positions).  Bugs found while comparing with the committed
reference (both in the rewritten `apply_hands`): (1) `wres` and `ratio` in the
second per-side loop were not re-read from `prep[side]` and leaked the last
side (right hand's wrist rotation and foreshortening ratio were applied to the
left hand) — caught by per-side comparison (col0 diff 0.338, fingers 0.705),
fixed; (2) the foreshortened-frame hold must be applied before the joint
feeds its children (`parent_W[name] = parent_Wj @ Lc`), not after the chain —
caught by the foreshortened synthetic case (0.349), fixed and re-verified to
1e-15.  Regression tests: `tests/test_speed_helpers.py` (FK batch vs scalar
1e-12, `_min_rot_v`/`_twist_align_v`/clamp/cap helpers vs scalar 1e-12,
`continuous_euler` vector vs scalar 1e-12 and same rotations,
`_median_outlier` vs the naive running-median reference on random windows/
masks, and `apply_hands` left/right independence).

**Measured — D4 Windows one-folder build + clean-folder launch.**
`python -m PyInstaller` 6.22.3 (build tool only, installed via pip; not a
runtime dependency), `scripts/build_gui_windows.ps1` -> `dist\LightMocap\`
(548 MB), **no models**: 0 `.task`/`.onnx` files in the bundle (the
build script now checks and removes a stale `models\` folder).  The MediaPipe
native DLLs (`mediapipe\tasks\c\*.dll`) are required: the first build (457 MB,
without mediapipe data) failed
in the worker with `ModuleNotFoundError: No module named 'mediapipe.tasks.c'`
when loading a model; the build now passes `--collect-data mediapipe
--collect-submodules mediapipe.tasks --collect-binaries mediapipe` (plus
`rtmlib` data).  Launch test on a clean copy `tmp\clean_dist\LightMocap\`
(no `models\`): `LightMocap.exe --offscreen --smoke --smoke-out ...` exited 0,
reported `frozen=True`, config in `_internal\mocap\config.yaml`, project_root
= the folder next to the exe, all three first-run models MISSING under
`<exe folder>\models\`, the first-run dialog appeared ("Download models (one
time)") listing the three MediaPipe models, tracking status "MODEL MISSING".
With the three MediaPipe models copied into `<exe folder>\models\`: no modal
dialog, models found, tracking status "model found".  Frozen worker job
(`LightMocap.exe --worker --job ...`) on `samples/synthetic_walk.mp4` run from
the clean folder (models next to the exe): exit 0, 180 frames, BVH written
(140,994 B) and **byte-identical** to the existing
`samples/synthetic_walk.bvh` baseline (generated locally before Part D; it is
gitignored).  Not verified: the actual model download inside the frozen GUI
(network download was not run from the exe here; the shared
`mocap/model_download.py` path is tested offline with `file://` URLs in
`tests/test_model_download.py`), code signing, an installer, and running the
frozen exe on a second PC without Python installed.

## Step 9 — Part C: GUI export section, shared export options, BVH/glTF/retarget round-trip, Batch .glb

**What changed.** The **Export & Compare** tab now has an **Export** box:
format checkboxes (BVH, glTF (.glb), Retarget map), rest pose (T-pose rest
default / frame 0 legacy), include fingers, root motion, units (m / cm), axis
(Y-up / Z-up), output folder (with `...` picker), base name, and the buttons
**Export selected** and **Open output folder**.  Under it, "Files written and
read-back check" lists every file written (path, size, frames) plus two
read-back lines (BVH: independent second parser + FK vs our own FK, joints,
frames, rest-state arms-horizontal/mirror; glTF: nodes, channels, frames,
morph targets, vs BVH position/rotation error).  The same options exist in
the Settings panel (root motion, units, axis, base name, folder are kept in
sync in both directions).  The Batch tab has "Also export glTF (.glb)" (off by default: batch
entries write the BVH only unless ticked); batch items carry `export_glb`.  `mocap/config.yaml` has an `export:` block
(bvh, glb, retarget_map, include_fingers, base_name) that `export_bvh`
applies over `output.*`.  `mocap/pipeline.py` refactored export into
`write_export(result, fit, names, parents, channels, out_path, opts, fps)`
returning a report (files, rest-pose report, glTF result, read-back) and
storing it on `result.export_report`; `RunResult.export_report` added; the
worker puts it in `item.metrics["export"]` and the GUI fills the label from it.
`mocap/export/bvh.py` Z-up: root rotation `R_up @ R` on every frame (unwrapped
with the new flip-aware `unwrap_euler(..., flips=...)` from
`matrix_to_euler(..., return_flips=True)`), root translation rotated, offsets
LEFT UNCHANGED; `mocap/export/gltf.py` same convention; `verify_glb` detects
the Z-up root rotation (`axis_fix_deg`) and compares after removing it;
glTF-only export (no BVH) reports a structural read-back (nodes/frames) instead
of a position error.  `include_fingers=False` drops the 40 finger joints (the
24-joint body skeleton stays, hand_l/hand_r included); `root_motion=False`
zeroes the root translation; `scale=0.01` = cm (BVH offsets + root and glTF
translations scaled).

**Measured (Gate 3, `samples/synthetic_walk.mp4`, 180 frames, 24 body joints,
no hands/face, GUI "Export selected" through the worker process).**  Files:
`synthetic_walk.bvh` 140,994 B (137.7 kB), `synthetic_walk.glb` 143,536 B
(140.2 kB), `synthetic_walk.retarget.json` 4,617 B (4.5 kB), plus the kp2d
sidecar.  BVH read-back: 24 joints, 180 frames, independent FK diff
0.0e+00 m, rest arms horizontal True, mirror True.  glTF read-back: 25 nodes
(24 joints + marker mesh), 48 animation channels, 180 frames, 0 morphs, vs
BVH position error max 0.0014 mm (mean 0.0006, p95 0.0011), rotation error
max 0.0000 deg.  Options test (same clip): frame-0 rest keeps posed FK equal
(< 1e-4 m) with arms not horizontal; root motion off -> |root| max < 1e-9;
root motion on -> root ptp > 1e-3; cm -> BVH root and offsets x 0.01 and glTF
root x 0.01 (allclose 2e-6 / 1e-5); Z-up -> `p_z = p_y @ R_up.T` (< 1e-3 m),
root z mean < -0.5, glTF still agrees with BVH (< 0.01 mm, < 0.01 deg);
base_name renames the .glb / retarget map only (BVH path kept); BVH-only and
glTF-only exports both report ok.  Fingers test (hands on, 64-joint skeleton):
include_fingers=True -> 64 joints written and read back; False -> 24 joints
with the same posed body positions (matched by joint name; the 64-joint
skeleton orders head_top earlier than the 24-joint one).

**Bugs found and fixed while measuring Part C.**  (1) `unwrap_euler` did not
handle gimbal-branch switches: at |middle| near 90 deg the alternate triple
(outer+pi, middle pi-x, inner+pi) is the closer representation, but the old
unwrapper saw a ~pi step and kept it, so the next frame jumped back -> 180
deg channel steps and wrong FK after re-parse.  Fixed with `return_flips` from
`matrix_to_euler` + flip-aware `unwrap_euler`; the rest-pose reparametrisation
(`rotate_local_to_rest`) now produces continuous Euler channels.  (2) Z-up
rotated the BVH offsets as well as the root rotation -> limb vectors rotated
twice (FK off by up to 1.4 m); offsets must stay in the Y-up skeleton frame
because `rot' = R_up rot` already gives `R_up (rot @ offset)`.  Fixed in
`write_bvh` and `write_gltf`; FK check `max |p_z - R_up p_y| = 2.2e-16 m` on
the calibration set.  (3) The T-pose FK check in `write_export` and the test
compared the parsed BVH (depth-first joint order) with the fit's index order
-> reported 0.63 m "error"; now matched by joint name (real difference
1.2e-6 m).  (4) `collect_settings` and `_update_export_summary` called each
other recursively (the GUI froze at startup, and the GUI tests hung); the
summary now builds from `collect_settings` + `gs.export_options` directly.
(5) Settings-panel and Export-section base-name fields now sync both ways and
`export_base_name` reads the Export-section field.  (6) glTF-only export
reported `ok=False` because there is no BVH to compare positions against; now
a structural check (nodes/frames) when `bvh=False`.  (7) The Batch tab
"Also export glTF (.glb)" toggle defaulted to on, so the existing batch test
(and any batch run) wrote `.glb` + `.retarget.json` next to `samples/`; it now
defaults to off (batch writes the BVH unless ticked), matching the batch
behaviour before Part C.  (8) `collect_settings` read only the Export-section
folder label (`w_exp_folder`), which is a read-only label; existing tests set
the Settings-panel label (`w_out`) and the GUI wrote next to the video.  Now
the Export-section folder wins, else the Settings-panel label, else the stored
setting.  All settings fields stay in sync through the pickers.

**Tests.** `tests/test_export_gui.py` 8 tests (settings defaults/mapping;
all formats + read-back; all options; include_fingers False; cfg `export:`
block applied by `export_bvh`; GUI Export widgets + settings round-trip and
1366x768 geometry; GUI "Export selected" button writes .glb and shows
read-back; Batch queue exports .glb) + a flip-aware Z-up / rest-pose
regression test in `tests/test_rotations.py` (calibration `swing` BVH:
posed FK preserved < 1e-5 m, `p_z = p_y @ R_up.T` < 1e-5 m, offsets
unchanged).  Full suite: **213 passed** (204 before Part C).

**Unverified.**  The `.glb` is read back only by our own `verify_glb`; Blender
/ Mixamo / Unity / Unreal import of the GUI-exported `.glb` (especially Z-up)
is not verified (not installed here).  Screenshots (1366x768):
`tmp/gate/gui/export_tab_1366x768.png` (defaults before a run),
`export_tab_options_1366x768.png`, `export_tab_done_1366x768.png` (files +
read-back lines after "Export selected"), `log_tab_1366x768.png`,
`batch_tab_1366x768.png`; output files in `tmp/gate/gui/run/`.

## Step 9 — Part B: Hand orientation (wrist twist/flex/dev, palm sign, foreshortening), diagnostics, synthetic regressions

Problem reported by the user: hands jump, twist randomly and fingers point at
the camera.  Rule followed: diagnostics first, then the fix, then before/after
on the same two real clips.  All numbers below are from
mocap/hand_diag.py on saved captures (	mp/ab/hands_before_*.npz =
committed Step 8 fit; 	mp/ab/hands_after_*.npz = Part B fit), gate plots in
	mp/gate/hands_diag/{before,after}/; diagnostics are recomputed from the
FITTED skeleton (euler + positions), the raw measured hand frame is kept as
*_raw.

**Which 3D hand data is used.**  Fingers are fitted from MediaPipe's
hand_world_landmarks (metric, hand-relative 3D landmarks from the single
camera, converted once to world axes); they are NOT 2D-lifted.  The 2D
landmarks are used only for curl (hand_curl_metrics), the foreshortening
ratio, and overlays.  Single-camera caveat: hand-relative depth is estimated
by the hand model, so fingers pointing at the camera are the least reliable
case; that is what the hold / step cap / foreshortened flag are for, and it
cannot be validated on a real clip until samples/real/hands_gestures.mp4
exists.

### Diagnostics (mocap/hand_diag.py, mocap hands-diag <video> --out DIR [--save-npz f.npz])

Per hand, per frame: wrist twist (swing-twist decomposition of G^T F about the
forearm axis, 0 = body-pose wrist frame), palm-normal sign (vs the outward
body-pose direction), |palm normal . camera axis| and palm-normal angle to the
camera axis, 2D finger foreshortening ratio (new definition: mean 2D/3D
finger chain px/m divided by the in-plane scale from the largest palm-segment
2D/3D ratio, so it does not depend on camera distance; fingers along the view
axis give a small ratio), detection score and state code, per-frame rotation
step of the wrist and of each finger joint (from euler), and the flicker
metric (mean frame-to-frame direction change of the 20 finger bones on
consecutive active frames, same definition as Step 8).  Outputs: one 6-panel
plot per hand (twist with the +-90 limits, palm sign / edge-on, palm-normal to
camera, foreshortening with the 0.45 threshold, score/state, steps with the
20 deg line), a JSON summary, and the worst 20 frames by step with the top
3 finger joints at each.

### What the diagnostics showed before the fix

| clip | hand | palm sign flips on the raw measured normal | twist wrap flips | jump frames (> 20 deg/frame) | max abs twist | frames outside +-90 | wrist step max | finger step max | flicker deg |
|---|---|---|---|---|---|---|---|---|---|
| dance_street | L | 39 | 0 | 198 | 103.5 | 3 | 30.0 | 30.0 | 11.32 |
| dance_street | R | 37 | 4 | 297 | 176.1 | 27 | 30.0 | 30.0 | 14.47 |
| dance_urban | L | 20 | 0 | 49 | 79.1 | 0 | 30.0 | 30.0 | 6.61 |
| dance_urban | R | 45 | 2 | 122 | 160.4 | 8 | 30.0 | 30.0 | 9.69 |

(edge-on frames, |raw palm normal . z| < 0.25: 73 / 181 / 57 / 75;
foreshortened frames, ratio < 0.45: 77 / 47 / 55 / 86; worst 20 lists in
	mp/gate/hands_diag/before/*_diag.json; the worst frames were finger DIP /
tip joints at the 30 deg cap and wrists at 30 deg.)  The old fit had no
anatomical limits and no palm-sign continuity: the free twist followed the
measured normal through 176 deg wraps and the finger step cap was 30 deg
(the worst 20 frames were mostly finger joints pinned at that cap).

### Fix (mocap/skeleton/wrist_fit.py, mocap/skeleton/hand_fit.py, 	racking.hands.wrist)

1. L = G^T F = Rz(dev) Rx(flex) Ry(twist) relative to the body-pose forearm
   frame G (forearm direction u from the body fit + predicted palm normal);
   limits twist +-90, flex +-80, deviation -30..+20 (wrist_cfg DEFAULTS,
   documented in config.yaml).
2. Palm-normal sign ambiguity: for each active frame the two candidates
   (twist, twist+180) are scored by temporal continuity (previous accepted
   twist, reset after 10 inactive frames) + body prior (back of the hand faces
   outward, palm normal towards the torso centre, weight 0.35) + anatomy
   penalty (1.0 per degree beyond 90).  Winner beyond 90 + 20 deg = outlier
   (dropped, not clamped).
3. Low-confidence frames (edge-on |n.z| < 0.25, foreshortened ratio < 0.45,
   predicted/blend/faded weight < 1, outliers) are linearly interpolated from
   the confident frames of the same active run (0 = body-pose wrist when a run
   has none), then the twist is median-filtered (5, 30 deg), scaled by state
   weight, smoothed (Savitzky-Golay 5/2), turned into the local hand rotation
   and smoothed in quaternion space (5/2 per active run) and step-capped.
4. limit_steps caps the pairwise step at the MIN of the two frames' caps
   (wrist 20 deg/frame, foreshortened frames 12); the finger cap
   	racking.hands.smooth.max_step_deg was lowered 30 -> 20 deg/frame (the
   measured worst frames were pinned at 30).  Fingers: open-hand flex cap
   35 deg when the 2D chord >= 0.85, 3D SLERP hold (alpha 0.5) on foreshortened
   frames, Savitzky-Golay in quaternion space, pairwise 12/20 deg cap (3D
   bend direction preserved; no bend-plane flips measured, see below).

### After (same clips, same diagnostics)

| clip | hand | det frames | palm sign flips | twist wrap flips | jump frames (> 20) | max abs twist | wrist step max | finger step max | fore step max | flicker deg |
|---|---|---|---|---|---|---|---|---|---|---|
| dance_street | L | 377 (same) | 0 | 0 | 0 | 90.9 | 20.0 | 20.0 | 12.0 | 8.07 |
| dance_street | R | 248 (same) | 0 | 0 | 0 | 91.0 | 20.0 | 20.0 | 12.0 | 10.59 |
| dance_urban | L | 324 (same) | 0 | 0 | 0 | 90.1 | 10.3 | 20.0 | 12.0 | 5.47 |
| dance_urban | R | 334 (same) | 0 | 0 | 0 | 90.6 | 20.0 | 20.0 | 12.0 | 7.85 |

- Detection unchanged in all four hands (the fit does not gate detection).
- Flicker improved on all four hands (11.3/14.5/6.6/9.7 -> 8.1/10.6/5.5/7.9).
- 90.x is the +-90 clamp plus the 5-frame smoothing overshoot; twist wrap
  flips 4 -> 0 (street R) and 2 -> 0 (urban R); palm sign flips 0 -> 0 (the
  raw flips 39/37/20/45 are all resolved by continuity + prior).
- Jump frames 198/297/49/122 -> 0 with the 20 deg threshold; worst-20 lists
  now start at 20.0 deg (the cap itself, wrist and finger).
- Foreshortened-frame finger step 30.0/30.0/20.2/30.0 -> 12.0 deg on all.
- Bend-plane flips 0 -> 0 on all hands.
- **Fit fidelity got worse** (mean fingertip/MCP distance to the detected
  hand landmarks, cm): street L 3.93 -> 5.02, R 4.09 -> 6.48; urban L 3.11 ->
  6.70, R 3.57 -> 5.83.  This is the price of the anatomical clamp + smoothing
  (the measured twist beyond 90 was clamped to 90); it is fit fidelity, not
  accuracy, and no ground truth exists for the two clips.  If the user prefers
  the old fidelity, 	racking.hands.wrist.max_twist_deg can be raised, at the
  cost of the twist wrap flips returning.
- Edge-on frames measured on the fitted orientation (|fitted palm normal .
  z| < 0.25): street L 79 -> 31, street R 181 -> 105, urban L 59 -> 102,
  urban R 83 -> 90.  The raw measurement is unchanged (73/181/57/75).  The
  flags used inside the fit are the raw ones; the fitted count moves because
  the clamp/smoothing keeps the palm normal away from the camera axis less
  often on street and more often on urban L (body-pose prior).

### Synthetic regression tests (	ests/test_hand_orientation.py, 7 tests)

Known wrist sweeps (twist +-100 deg crossing edge-on 6 times; +-70 deg with
5 spikes of +165 deg; noise 4 deg), full apply_hands on a 90-frame sweep
with fingers, and a camera-pointing hand with sharp finger curl: no twist wrap
flips, no palm sign flips, |twist| <= 90 + 0.5, per-frame step <= 20 deg
(wrist/finger) and <= 12 deg on foreshortened frames (pairwise), twist error
median < 12 deg on confident frames, decompose_wrist/compose_wrist
round-trip 1e-9, foreshortening ratio flags the camera-pointing hand, and
diagnose_capture reports 0 jump frames on the fitted synthetic sweep.
plot_capture smoke-tested (PNG written).

### Validation clip (not recorded yet)

samples/real/hands_gestures.mp4 does not exist here.  The labels template
with placeholders is docs/validation_labels_hands_gestures.json (same
gesture timestamps as docs/validation_labels_example.json plus three
events: wrist_rotation palm up -> palm down slow, fingers_at_camera,
hands_crossing).  scripts/validate_hands_dynamics.py --labels
docs/validation_labels_hands_gestures.json --out validation_out scores those
events from the same diagnostics (twist range/flips, foreshortened frames,
finger step on them, bend flips, detection per side) after validate_hands_face.py
scores the finger-state gestures; the script also takes --from-capture npz
so the scoring path is tested on a real clip's capture (	mp/ab/).  Agreement
with labelled gestures is **not measured yet**.

## Step 9 — Part A: BVH rest pose T-pose, calibration set, independent FK, Blender check, self-collision resolver

Problem reported by the user: the exported BVH "looks wrong in Blender, the
model passed through itself".  Hypotheses checked with evidence:

1. **Rest pose takes bone directions from frame 0, not a T-pose — CONFIRMED.**
   `mocap/export/bvh.py` writes OFFSETs straight from the fit's rest offsets,
   which are the fitted rest skeleton's *parent-relative* vectors.  The fit's
   rest skeleton (from `fit_rotations`) uses the frame-0 bone directions (the
   median bone lengths, but directions that follow the first detected pose).
   Measured on `tmp/gate/dance_street_hands.bvh` and on
   `samples/synthetic_walk.bvh`: `l_elbow` OFFSET `[0.056, -0.216, -0.029]`
   (arm hanging down/back), `r_elbow` `[-0.047, -0.164, 0.13]`, `r_ankle`
   `[0.106, -0.316, -0.133]` — an arbitrary first-frame pose, not a T-pose.
   The left/right convention itself was fine (`l_hip.x +0.113`,
   `r_hip.x -0.113`, left = +X).  Retargeting a non-T-pose rest skeleton onto a
   T-pose character's rig twists/offsets the limbs, and the Blender importer
   builds its rest armature from those OFFSETs, so the character starts in a
   dancer pose and can look like it passes through itself.
2. **Axis / units / mirror / bone-orientation mismatch with Blender's
   importer — NOT yet confirmed or rejected (Blender not installed here).**
   The BVH is written Y-up (+X left, +Z forward), metres, ZXY channels, root
   with Xposition/Yposition/Zposition; `mocap check-bvh` confirms the independent
   FK matches.  Blender is Z-up and its importer applies its own conversion.
   `scripts/blender_check_bvh.py` must be run by the user in their Blender:
   `blender --background --python scripts/blender_check_bvh.py -- file.bvh out.json --expected file.expected.json`.
   It imports with the standard Blender BVH importer, evaluates pose-bone world
   head positions at chosen frames, compares against our FK / expected JSON
   under both alignments (as-is and Y-up -> Z-up), reports per-joint max error,
   the rest-skeleton left/right mirror check, and the best alignment.  Until
   that JSON exists, cross-DCC import remains **unverified**.
3. **Finger joints / 64-joint hierarchy / End Sites / scale — partly checked.**
   With fingers on, the writer emits 64 joints (24 body + 40 finger joints),
   depth-first order, an End Site on every leaf; the independent parser
   (`mocap/export/independent_fk.py`) reproduces the same hierarchy, parents
   and parents-before-children order on all calibration files.  Scale is metres
   (1 unit = 1 m, root translation in metres).  Whether the user's Blender
   imports leaf/End Site bones as expected is part of the Blender check.
4. **Genuine self-interpenetration with no collision handling — CONFIRMED
   (present) and now optionally handled.**  The pipeline had no self-collision
   handling; on the two real clips, using the capsule proxy (torso radius
   0.13 m, head 0.11 m, arm 0.045 m, leg 0.07 m; pelvis->spine and
   spine->neck capsules, neck->head head capsule, arm/leg chains, leg-leg
   crossing at 2*0.07 m), **every frame** of both clips had at least one
   penetrating pair at the 3D target level:

   | clip | frames (before) | pairs before (arm_torso / leg_torso / legs_cross) | frames (after) | pairs after | extra joint motion |
   |---|---|---|---|---|---|
   | dance_street | 457/457 | 1134 / 1828 / 45 (BVH level) | 199/457 (BVH), 131 (targets) | 364 / 0 / 0 | mean 11.8 cm, max 19.0 cm per frame |
   | dance_urban | 337/337 | 769 / 1348 / 5 | 144/337 (BVH), 97 (targets) | 266 / 0 / 0 | mean 11.4 cm, max 13.6 cm per frame |

   (before/after pairs at BVH level via `mocap self-collision-check <bvh>`;
   target-level numbers in `tmp/gate/self_collision_real.json`; the counts
   differ slightly because the fitter re-fits targets to fixed bone lengths.)
   The remaining `arm_torso` pairs after resolution are upper arms whose
   capsule is still near the chest capsule at the shoulder socket (a shoulder
   attaches at the torso, so a radius sum of 0.175 m is close to the natural
   shoulder-to-chest distance); the resolver pushes the whole limb rigidly,
   keeps bone lengths, smooths the correction over 3 frames, and is limited to
   `max_push_m 0.35`.  **Because it moves the targets by ~11-12 cm on average
   per frame, it is OFF by default** (`m4.self_collision.enabled: false`);
   GUI toggle "Avoid self-intersection" (Quality tab row "Self-intersection").
   Validate visually on more clips before turning it on.

### T-pose rest export (`output.bvh.rest_pose`, default `tpose`)

`mocap/export/rest.py` builds a canonical T-pose rest skeleton (same median
bone lengths, canonical directions: arms +-X horizontal, legs down, feet +Z,
spine/head +Y, fingers along the arm with palm down) and recomputes every
frame's local rotations so the **posed world positions are identical**:
`W'[t,j]` is the minimal rotation taking the T-pose offset direction to the
posed legacy bone direction `W[t,j] @ O[j]`, `L'[t,j] = W'[t,parent]^T W'[t,j]`,
root local rotation kept.  Measured on the street hands BVH: posed FK max
difference 1.4e-6 m (float32 write precision), same on both synthetic and
real exports (`rest_pose_report.posed_fk_max_abs_m`); bone lengths unchanged.
The legacy behaviour is kept as `rest_pose: frame0` (option).  `check-bvh`
rest-state on the T-pose export: left elbow +0.22 m on +X, right elbow -0.24 m
on -X, `mirror_ok` True (opposite sides), `arms_horizontal` True;
`symmetric_lengths` is a separate flag and is False for a real subject (their
left/right upper arms differ by ~1.5 cm).  On the old frame-0 export,
`arms_horizontal` is False (arms hang in frame 0's direction).  Real-clip
T-pose vs frame-0 export, independent FK: max posed difference 3.9e-6 m on
`synthetic_walk` (`tmp/smoke_pA.bvh` vs `tmp/smoke_pA_f0.bvh`).

### Calibration set + independent FK

`mocap calibrate-bvh --out DIR` writes 6 BVHs + `<case>.expected.json` +
`calibration_expected.json`: `tpose`, `arm_forward` (left arm 90° forward),
`knee_bent` (right knee 90°), `spine_twist` (45°), `head_yaw` (45°), `swing`
(60-frame combined motion).  Expected positions are built by an independent FK
implementation (`calibrate.fk_independent`, single-axis rotations in channel
order) and checked against the BVH text via `parse_bvh`/`fk_from_parsed`:
max |error| 0.0 m on 5 cases, 5e-7 m on `swing`.  `mocap check-bvh` uses a
second, self-contained parser + FK (`mocap/export/independent_fk.py`: own
tokenizer, own axis matrices, channels right-multiplied in file order,
root translation absolute) — agrees with our own FK to 0.0 m on all 6
calibration BVHs and with every expected JSON to < 1e-5 m.  Sanity values:
T-pose `l_elbow.x +0.43 / r_elbow.x -0.43`, `arm_forward l_wrist.z 0.68`,
`knee_bent r_ankle.z -0.42`, `spine_twist l_shoulder [0.113, 0.46, -0.113]`,
`head_yaw head_top [0, 0.75, 0]`.

Unverified: Blender import (user must run `scripts/blender_check_bvh.py`),
the visual look of the self-collision resolver, and retargeting in
Mixamo/Unity/Unreal.  Import/retarget instructions are in README (Added
Section "Importing the BVH into Blender").

## Step 8 — Hands/face: fair A/B, bidirectional propagation, fists, glTF, validation, stress (Gate: 2 real clips + 1 synthetic stress clip, **provisional**)

Two real clips again (`dance_street` 457 @30, `dance_urban` 337 @30, 1080x1920
source, 540x960 output) plus a generated 5-minute 1080p stress clip
(`tmp/stress/stress_5min_1080p.mp4`, not a real clip).  No ground truth on the
real clips: all hand numbers are **detection rate** and **flicker** (mean
frame-to-frame finger-bone direction change in degrees, lower = steadier),
never accuracy.  The validation clips `hands_gestures.mp4` /
`face_expressions.mp4` were **not** in `samples/real/` at gate time, so no
gesture agreement or face detectability numbers exist yet (tooling below).

### 1. Step 1 — A/B flicker on the INTERSECTION of detected frames

Harness `tmp/ab_inter.py` (+ `tmp/ab_inter_pair.py`), data
`tmp/ab/inter_raw.npz`, `tmp/ab/intersection.json`.  Variants run over the
same crops; each variant detected a different set of frames, so flicker is now
measured on the frames **all 9 variants** detected (a "consecutive pair" is
two consecutive frames both inside the intersection — not necessarily adjacent
source frames).

| clip | side | intersection | a | b | c | c25 | c25v | r4 | t25 | q | h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| street | L | 146/381 (38.3%) | 10.31 | 8.46 | 11.67 | 11.62 | 11.26 | 35.61 | 34.54 | 31.24 | 16.55 |
| street | R | 32/381 (8.4%) | 15.57 | 25.14 | 18.41 | 20.05 | 18.35 | 33.19 | 43.09 | 37.05 | 16.42 |
| urban | L | 164/281 (58.4%) | 10.01 | 7.55 | 7.00 | 7.00 | 6.56 | 21.69 | 17.88 | 22.89 | 7.16 |
| urban | R | 144/281 (51.2%) | 16.70 | 9.89 | 11.36 | 11.48 | 10.29 | 25.69 | 28.76 | 38.77 | 11.10 |

(values: mean flicker° inside the intersection; detection rate inside the
intersection is 100% by construction, overall detection is in the Step 7
table).  Pairwise vs c25 (each variant scored on the frames it shares with
c25, `intersection.json: pairwise_vs_c25`): c25 still wins.  On every pair the
variants with high detection (b/c/c25/c25v) stay within ~1° of c25; the
rotated/retry/predicted-centre variants (r4/t25/q) stay 2.4-5.6x worse on the
same frames (street L 31-36° vs 10.9-11.8°), and RTMPose h is worse than c25
on every pair except street L/R where it detects far fewer frames (h keeps
only the easy ones).  Implication: the Step 7 flicker numbers were not an
artefact of detection sets; c25 remains the choice.  Intersections are small
(street R: 32/381), so the absolute values are provisional.

### 2. Step 2 — Offline bidirectional hand propagation (`mocap/tracking/hands.py: propagate_hands`, `tracking.hands.propagation`

enabled: true; A/B `tmp/ab_prop.py` -> `tmp/ab/prop_ab.json`)

Starts from high-confidence plausible detections (seeds, score >= 0.85),
walks every gap <= 45 frames forward from the left seed and backward from the
right seed.  Each missing frame is re-detected by a stateless IMAGE
HandLandmarker on a tight crop centred on the **previous accepted hand
landmarks** (ROI side = max(landmark bbox, 0.8 x hand size) x 2, not the body
wrist).  A hit is kept only if it agrees with the neighbouring real detection:
wrist step <= 0.45 hand sizes, distance to the linearly interpolated gap-end
wrist <= 0.6 hand sizes (when both ends are real), chain-length ratio
0.7-1.3, mean direction change of the 15 finger bones <= 45 deg, shape
plausible, score >= 0.5.  Forward and backward candidates are merged (higher
score wins).  Only the first `fwd_frames` (16) frames after a seed and the
last `bwd_frames` (8) before a seed are buffered (JPEG, <= 120 MB), decoded
one at a time; the first stress run buffered 11k frames of a 5-minute clip
(still under the cap) and this cap was added for time.

| clip | side | det before -> after | non-real share | flicker on the old detected set (intersection) | flicker on the new frames | ROI calls / accepted |
|---|---|---|---|---|---|---|
| street | L | 81.8% -> 82.5% (+3) | 22.1% -> 21.0% | 11.14° -> 11.11° | n/a (0 adjacent pairs) | 90 / 26 (both sides) |
| street | R | 49.2% -> 54.3% (+23) | 59.1% -> 53.4% | 20.05° -> 19.39° | 12.27° | |
| urban | L | 95.3% -> 96.1% (+3) | 5.3% -> 4.5% | 6.53° -> 6.49° | 7.95° | 8 / 3 (both sides) |
| urban | R | 99.1% -> 99.1% | 1.8% -> 1.8% | 10.01° -> 10.01° | n/a | |

Urban detection and flicker did not get worse, so propagation is accepted.
Cost: +1.1 s street (15.6 vs 14.5 s), +3.2 s urban (11.5 vs 8.3 s) in the A/B
runs.  **The street R target (>= 70%) is still not met** (54.3%).  Why: 21 of
the 44 gaps on street R hit no re-detection at all and the rest are rejected
by wrist/size/shape continuity — the hand is blurred by motion, crossed by the
other arm, or below the model's resolution on street footage, so a re-crop of
the same pixels cannot find it.  Footage that would move the number: higher
resolution / closer framing (hands > 100 px), less motion blur (higher
shutter speed or fps), hands not occluded at the crossings the target clip
contains.

### 3. Step 3 — Fist / curl check (2D finger geometry, `hand_curl_metrics`, `tracking.hands.fist`, `fist_flex_deg: 65`)

Per finger: bend = sum of the two phalanx bend angles (degrees), chord =
|tip - MCP| / sum of the three segment lengths.  A finger is **curled** when
bend >= 90 deg AND chord <= 0.80, **extended** when bend <= 50 deg AND chord
>= 0.85, else partial.  A hand is a **fist** when >= 4 of index/middle/ring/
pinky are curled (the thumb is not counted).  MediaPipe's 3D hand world
landmarks were tried first and gave 85-90% "fists" (useless); the 2D
landmark geometry separates open (bend 0-30, chord ~1.0) from fists (bend
150-180, chord 0.2-0.6) cleanly.

Fist-aware gaps (`postprocess_hand`): if a detected neighbour of a missing
frame is a fist, the gap still predicts by interpolation (so a return is
continuous) but the **fade target is the fist rest pose** (`fist_flex_deg`)
instead of the relaxed open hand, the clip-end extrapolation does not carry
the open-shape velocity, and `fist` is reported per frame (GUI strip,
reports).  Before/after on `dance_street` (`tmp/step3_fist_ab.py` ->
`tmp/gate/street_fist_before_after.png` / `.json`): 42 non-tracked frames
change; left 5 gap frames (mean 16.4 px, max 25.2 px at frame 219 faded),
right 37 gap frames (mean 19.8 px, max 37.9 px at frames 233/267/297/407);
fist-detected frames street L 141 / R 124, fist-output L 161 / R 266 (of 457).
The preview shows a hand behind the body (frames 233/267/297/407) now
predicted as a curled hand instead of an open palm, and the left hand at
frames 217-220 (fist held near the chest) kept as a fist through the gap.
Limits: the fist check sees only 2D geometry; a fist whose 2D projection
looks open (hand facing the camera) is missed, and a detected fist that is
actually noise still counts.

### 4. Step 4 — Validation clips (BLOCKED: files not provided)

`samples/real/hands_gestures.mp4` and `samples/real/face_expressions.mp4`
were not present when the gate was assembled.  `scripts/validate_hands_face.py`
is ready: without labels it runs the pipeline and writes
`validation_out/hands_preview.png` (timestamped frames to confirm segments)
and lists candidate segments; with `--labels` (format in
`docs/validation_labels_example.json`) it reports, for hands, detection rate,
per-finger flexion (bend°, chord), extended/curled fraction per finger,
template agreement per labelled gesture and a confusion-style compensated
table (rows labelled, columns classified; open_palm == count_5 and pointing ==
count_1 in finger states alone, stated in the report); for face it reports
jawOpen / mouthSmile / eyeBlink / browInnerUp (plus eye gaze and yaw) per
labelled window against a baseline, with `validation_out/face_response.png`
and a detectable / not-detectable call.  Run:
`python scripts/validate_hands_face.py --labels docs/validation_labels_example.json --out validation_out`.

### 5. Step 5 — glTF (.glb), retarget maps, stress test

glTF 2.0 binary export (`mocap/export/gltf.py`, `output.gltf.enabled` or
`mocap run --gltf`): 64 joint nodes when fingers are on (24 body +
hand_l/r + 40 finger joints), each node's translation is R_local @ offset
(BVH FK: pos[j] = pos[parent] + R_world[j] @ offset[j]) and rotation is the
local quaternion, LINEAR samplers at fps.  A skinned marker mesh (one small
octahedron per joint) is included so Blender/Unity see an armature.  Face:
placeholder head ellipsoid with 52 ARKit morph targets named after the
blendshapes and a `weights` animation channel (some targets are hand-shaped,
others zero — replace the mesh with a real character head for a visible
face).  `mocap/retarget.py` writes `<bvh>.retarget.json` with maps for
Mixamo, Rigify, Unity Humanoid and Unreal (body + 3 phalanges per finger;
hand_l/hand_r, heels and finger tips listed as unmapped; axis notes per
target).  Round trip (`tmp/gltf_check.py` -> `tmp/gate/gltf/roundtrip.json`):
read back both clips' `.glb`, FK from the node hierarchy + animation vs the
BVH: position error mean 0.000 mm, p95 0.000 mm, max 0.0001 mm; rotation
error 0.000°; morph weight error 0.0 (457 / 337 frames), names match;
file 1.08 MB (street, 457 frames, 64 joints, 52 morphs) and 0.84 MB (urban).
Blender itself is **not installed**, so the Blender import and retargeting
in Mixamo/Rigify/Unity/Unreal are **unverified**; README has the steps.

Stress test (`tmp/stress_run.py`, `tmp/stress/stress_summary.json`): 5-min
1080p (1920x1080 @30, 9000 frames, 44.8 MB) built from both dance clips
(seven 5-6 s fully black "person left" intervals at 28-33, 122-127, 212-218 s
and two 8 s "second person enters" intervals with a second dancer overlaid
on the left at 60-68 and 180-188 s; synthetic composition, not a real
multi-person capture).  Hands + face + fingers + propagation on:

| 5-min 1080p, 9000 frames, hands+face+fingers | value |
|---|---|
| pipeline (decode → fit) | 291.5 s |
| BVH export (fit + 64-joint hand fit + write) | 158.5 s |
| total | 450.0 s = 1.50x realtime |
| stage times | pose 94.7 s, hands 212.8 s (tracking ~172 s, propagation 40.8 s, hand fit ~52 s of which most is per-frame Python loops in `hand_fit`), face 58.8 s, model load 0.75 s |
| pose rate | 95.0 FPS (i5-12400, MediaPipe full, 960 px) |
| peak RAM | guard 619 MB, sampled RSS 629 MB (limit 4000 MB; no stage > 1.5 GB) |
| body detection | 8514/9000 frames = 94.6% (the 486 missing are the 7 black intervals + the frames where the second dancer was the more confident pose) |
| hands | L detection 70.4%, R 35.5%; propagation 341 ROI calls, 66 accepted (11 both) |
| face | 94.3% tracked, 510 hidden (the black intervals), 120 turned away, 48 held, 18 faded |
| BVH | 18.0 MB |

Limits in the stress run: the output frame is 960x540 (the 1920 wide frame is
scaled to max_side 960), face/hand are still tracked on the full-resolution
frame.  Behaviour: when the person is blacked out the body is undetected,
hands fade within predict_frames + fade_frames to relaxed and the face holds /
fades; on return the body re-detects on the first frame (no jump; wrist
position matches the pre-leave position inside the repeated clip).  With the
second person on screen MediaPipe returns one pose (the confident one — by
confidence the primary dancer keeps it; no identity switch was seen: wrist
positions at entry/exit shift < 16 px, the face stays tracked ~96%), the
second dancer is ignored, and nothing crashes.  **Single-person selection /
identity is not implemented**: a second person is simply not tracked, and if
they are more confident than the primary the pose (and crops) follow them.

### 6. Not changed / known limits

- Street R detection 54.3% (< 70% target), non-real share 53.4% (> 15%).
- Validation clips missing: no gesture agreement / face detectability numbers.
- Blender / Mixamo / Rigify / Unity / Unreal import unverified here.
- glTF placeholder meshes (markers, head ellipsoid) are visuals only.

## Step 7 — Hands: detection + robustness, face visibility (Gate: 2 real clips, **provisional**)

Two real clips again (`dance_street` 457 @30, `dance_urban` 337 @30, 1080x1920
source, 540x960 output), no ground truth: all numbers are **detection rate**
and **fit fidelity**, not accuracy.  A/B harnesses: `tmp/ab2_hands.py`,
`tmp/ab3_hands.py` (`tmp/ab/ab_log.txt`, `ab2_log.txt`, `ab3_log.txt`,
`ab3_raw.json`, `ab2_raw.json`); gate harness: `tmp/gate_hands_face.py` ->
`tmp/gate/gate_summary.json` + preview sheets.

### 1. Step 1 — detection A/B (same frames/crops, both clips)

Flicker = mean frame-to-frame direction change of the 20 finger bones on
consecutive **really detected** frames (degrees; lower = steadier).  Variant
letters follow the user's list; later rounds added ablations (`c25v` etc.):

| variant | street L det% / flicker° | street R | urban L | urban R | calls / wall s (street, urban) |
|---|---|---|---|---|---|
| a baseline: one shared VIDEO lm, 0.5 | 70.6 / 12.1 | 25.5 / 21.1 | 79.7 / 10.8 | 75.8 / 15.8 | 762/5.6, 562/3.7 |
| b one stateless IMAGE lm per hand | 63.8 / 10.2 | 30.7 / 26.0 | 94.3 / 7.6 | 94.0 / 9.9 | 762/7.0, 562/6.0 |
| c one VIDEO lm per hand, 0.5 | 78.2 / 11.7 | 47.0 / 19.0 | 95.0 / 7.0 | 98.9 / 11.4 | 762/4.9, 562/3.0 |
| d upright crop + retry 0/90/180/270, 0.5 | 63.5 / 33.5 | 32.0 / 43.8 | 81.8 / 24.9 | 86.8 / 29.2 | 2348/17.8, 1153/8.8 |
| e d + thresholds 0.25 + own validation | 69.0 / 36.4 | 39.9 / 44.1 | 86.5 / 28.0 | 88.6 / 30.6 | 2217/18.4, 1075/7.8 |
| f e + crop centre from previous hand | 61.4 / 43.2 | 31.8 / 50.8 | 81.1 / 29.2 | 85.8 / 46.0 | 2252/17.2, 1321/9.9 |
| g RTMPose-m hand5 (always returns) | 100 / 33.5 | 100 / 50.8 | 100 / 20.5 | 100 / 20.3 | 762/11.2, 562/8.5 |
| c25 = c with threshold 0.25 (**chosen**) | 82.7 / 12.0 | 53.5 / 20.6 | 95.4 / 7.0 | 98.9 / 11.5 | 762/4.8, 562/3.1 |
| c25v = c25 + rejecting implausible shapes | 71.4 / 11.5 | 32.3 / 20.9 | 76.5 / 5.8 | 73.7 / 9.8 | 762/4.9, 562/3.1 |

Why the chosen one: `c25` has the best real-detection rate on both clips
and the lowest flicker among the high-detection variants.  Upright rotation
with 0/90/180/270 retries (d/e) is 2-3x slower (more calls), drops detection
and raises flicker on both clips; predicted-centre crops (f) are the worst on
flicker; IMAGE mode (b) has lower detection than per-hand VIDEO (it is kept as
`tracking.hands.mode: per_hand_image`); RTMPose-hand gives 100% "detection"
only because it never rejects, with much higher flicker and ~2x time per crop
(kept as `backend: rtmpose`); rejecting implausible shapes (c25v) loses real
detections (urban 95→77%), so the plausibility check **flags** at score >=
`min_confidence_validated` and only rejects below it.

Chosen settings (`mocap/config.yaml`): `mode: per_hand_video`,
`min_confidence: 0.25`, `min_confidence_validated: 0.25`,
`rotate_upright: false`, `max_orientation_retries: 0`,
`predict_center: false`, `max_retries` off (`redetect_scale` only used by the
`baseline` mode), `crop_scale: 2.5`, `plausibility` (`size_ratio [0.4, 2.0]`,
`max_bone_ratio 2.5`, `max_self_intersections 0`, `min_palm_side 0.2`),
`predict_frames: 8`, `blend_frames: 4`, `fade_frames: 6`,
`relaxed_flex_deg: 15`, `smooth: {window: 7, polyorder: 2, max_step_deg: 30}`.
There is no `hold_frames` for hands any more (the old frozen hold state was
replaced by offline prediction).

### 2. Step 1/2 result on the gate run (chosen config, pipeline output)

Detection (gate run, duplicate-hand suppression on):
`dance_street`: L **81.8%** / R **49.2%**; `dance_urban`: L **95.3%** / R
**99.1%** (baseline before this step: 72.2/45.7 and 96.1/97.6 at 0.5).

Per-hand states (state of each output frame; sum = 457 / 337):

| clip | hand | tracked | predicted | blend_in | faded | relaxed | real tracked share | non-real share |
|---|---|---|---|---|---|---|---|---|
| street | L | 356 | 64 | 18 | 12 | 7 | 77.9% | 22.1% |
| street | R | 187 | 173 | 38 | 42 | 17 | 40.9% | 59.1% |
| urban | L | 319 | 15 | 2 | 1 | 0 | 94.7% | 5.3% |
| urban | R | 331 | 3 | 3 | 0 | 0 | 98.2% | 2.4% |

Targets and honest verdict:
- >= 85% real detection per hand on `dance_urban`-like footage: **met**
  (95.3% / 99.1%).
- >= 70% real detection per hand on `dance_street`: L **met** (81.8%), R
  **not met** (49.2%).  The right hand is small (hand size ~164 px, forearm
  2.5x crop), often tilted towards the chest/face, blurred and low-contrast
  against the clothing/background; the hand detector misses it and no tested
  orientation/crop variant recovered it without hurting flicker.
- held + faded + relaxed < 15% of frames: there is no "held" state any more;
  counting all non-real frames (predicted + blend_in + faded + relaxed):
  `dance_urban` **met** (L 5.3%, R 2.4%); `dance_street` L **not met** (22.1%;
  predicted 14.0%, blend 3.9%, faded 2.6%, relaxed 1.5%), R **not met**
  (59.1%; predicted 37.9%, blend 8.3%, faded 9.2%, relaxed 3.7%).  If only
  faded+relaxed are counted: street L 4.2%, R 12.9% (both < 15%), urban
  0.3% / 0%.  Predicted frames interpolate the hand from neighbouring real
  detections, so they are not real detections either — reported as non-real.

Plausibility check firing (on every detection; gate run): `dance_street` 147
flagged / 0 rejected of 890 crop calls (16.5% of calls; 24.5% of the 599
detections); `dance_urban` 153 flagged / 0 rejected of 674 calls (22.7% of
calls; 23.4% of the 655 detections).  Flags mean the landmarks fail at least
one shape check (finite, chain size 0.4-2.0 x hand size, collapsed palm, MCP
ordering, finger-tip X-crossing of non-adjacent fingers, bone length
0.02-2.5 x palm, 3D edge-on palm `|n.z| < 0.2`); the landmark is still used
when its score is >= `min_confidence_validated` (0.25), so the flags did not
silence real hands.  Handedness label mismatches (recorded, ignored): street
20 L / 16 R, urban 1 L / 7 R; duplicate-hand drops 2 / 0.

Fit fidelity and smoothing: finger fit error to the tracked landmarks
4.0 / 4.0 cm (`dance_street`), 3.2 / 3.6 cm (`dance_urban`) — fidelity, not
accuracy.  3D landmark jitter (2nd difference, tracked frames) 15.1 / 14.4 mm
median (street), 10.7 / 15.6 mm (urban); 2D jitter 0.04-0.08 x hand size
median.  After the return-blend fix (cap re-applied after the SLERP blend):
max local rotation step of any finger joint / `hand_l` / `hand_r` is **30.0
deg** (the configured cap) on both clips; the largest steps left are body
joints `r_wrist` 43.1 deg, `l_wrist` 35.5 (street) and `r_wrist` 35.1 (urban),
which come from the body pose fit and were already there.  Blender-imported
BVH FK round-trip 0.00015 cm mean (unchanged, exact to the fit).

Worst-frame previews (6 worst + 6 spread per clip, video crop with 2D
landmarks next to the fitted 3D hand from the BVH):
`tmp/gate/dance_street_hands_worst.png`, `dance_street_hands_spread.png`,
`dance_urban_hands_worst.png`, `dance_urban_hands_spread.png`; per-frame
score/state plots `*_hands_confidence.png`.  They show the remaining failures:
predicted hands during fast turns crossing their neighbours, and open-hand
predictions on fists (finger curl not captured when the fist gives garbage
landmarks).  These are the visible reason for the street-R miss.

### 3. Step 3/4 — face visibility and GUI (screenshots in `tmp/gate/`)

- Face overlay: simplified outline (face oval, brows, eyes, lips, nose) from
  the 478 landmarks stored in `.kp2d.npz`; hidden for relaxed/turned-away/faded
  frames.  Sheets: `dance_street_face_overlay.png`, `dance_urban_face_overlay.png`
  (8 frames each, head crops, face state label + blendshape values).
- Live blendshape panel (16 bars: jawOpen, mouthSmile L/R, eyeBlink L/R, brow
  InnerUp/Down, eyeWide, mouthFrown, mouthPucker/Funnel, jawLeft/Right) under
  the timeline, follows `seek()`/playback: `dance_street_face_panel.png`,
  `dance_urban_face_panel.png`.
- Hand state strip under the timeline (tracked green, blend_in violet,
  predicted orange, faded red, relaxed grey; white cursor per hand):
  `dance_street_hand_state_strip.png`, `dance_urban_hand_state_strip.png`.
- 3D head preview: `SkeletonView._paint_head` draws three great circles + nose
  + eyes at the `head` joint using the head joint's world rotation
  (`world_rotations_from_parsed` in `mocap/export/bvh.py`), so head yaw/pitch/
  roll follow the face-derived BVH rotation; no image difference is claimed
  beyond "the gizmo rotates with the head".
- Video overlay hand styling: solid = real tracked / blend_in in the side
  colour; lighter dashed = predicted; dim dashed = faded; grey dashed =
  relaxed (`hand_state_style` in `mocap/gui/preview.py`), covered by tests.
- Missing models: `real_clips.tracking_model_status()` / header line
  "Hands: ON/OFF (model found/MODEL MISSING) | Face: ..."; the startup check
  adds warnings to the Log + `warn_list` and sets the Quality rows to
  "model missing - run: python scripts/download_models.py --only hands|face";
  `run_current()` refuses to start a run whose enabled hands/face model is
  missing and shows the download command.  `HandTracker`/`FaceTracker` also
  raise `MissingModelError` with that command (worker safety net).
- Face export: `.face.json` / `.face.csv` unchanged (52 ARKit names, fps,
  n_frames, states, yaw/pitch).  `scripts/blender_apply_face.py` loads
  `.face.json` and keyframes matching shape keys on a chosen mesh (exact or
  Blender `.L`/`.R`, `_L`/`_R`, case-insensitive; creates missing keys by
  default, `--no-create-missing` only drives existing; LINEAR keys; fps
  rescale option).  README has exact Blender steps.  glTF morph-target export
  is still not implemented (planned for the glTF milestone).
- GUI settings checkbox renamed "Head and face (experimental)" -> "Head and
  face"; both stages default off, header shows the state.

### 4. Timing and RAM (single run per mode, i5-12400, 4 threads, MediaPipe body)

| clip | mode | wall s | peak MB | pose s | hands s | face s | joints | fit cm | stretch | max rot step° |
|---|---|---|---|---|---|---|---|---|---|---|
| dance_street (457 f) | body only | 7.74 | 320 | 5.74 | - | - | 24 | 2.46 | 0.998 | 18.9 |
| | + hands | 12.41 | 575 | 5.38 | 5.87 | - | 64 | 3.12 | 0.961 | 43.1 |
| | + hands + face | 14.80 | 611 | 5.11 | 5.49 | 2.74 | 64 | 3.14 | 0.961 | 43.1 |
| dance_urban (337 f) | body only | 4.11 | 451 | 3.70 | - | - | 24 | 2.28 | 0.990 | 11.2 |
| | + hands | 9.02 | 589 | 4.05 | 3.86 | - | 64 | 2.68 | 0.979 | 35.1 |
| | + hands + face | 11.71 | 624 | 3.89 | 3.71 | 2.08 | 64 | 2.69 | 0.979 | 35.1 |

(One run each; wall includes export + model load; the earlier 11-14 s run had
a slower pose stage — machine variance ~10-20%.)  Hands add ~1.6-2.2x wall
time (5.9 ms per crop street, 3.9 ms urban), face +2-2.7 s, peak RAM +170-255
MB, largest stage well under 1.5 GB, peak under 4 GB.  Model load 0.1-0.3 s.
GUI startup overhead unchanged (only extra widgets; no new model loaded in the
GUI process).

### 5. Errors / limits found (honest)
1. `dance_street` right hand stays below target (49.2% detection, 59.1%
   non-real frames).  The hand is small and often near the chest/face; every
   tested variant that improved R detection (upright rotation/retries,
   predicted centre) raised flicker a lot and slowed the run 2-3x.
2. Plausibility flags 16-23% of calls but rejects 0 at the 0.25 gate: the
   checks are strict enough that many *real* hands fail them (curled fingers,
   foreshortening).  Rejecting on flags cut detection by 18-23 points
   (`c25v`), so flags are informational and the score threshold decides.
   A better shape model (3D finger angles vs camera, not only 2D crossings)
   is the next step if R must improve.
3. Fists still produce open-hand predictions/landmarks: the landmarks are
   self-consistent enough to pass, and no fist classifier exists.
4. Face blendshape values are drawn and exported but not validated against
   any reference actor; the 3D head gizmo shows rotation only (no jaw/eye
   motion), and head twist hits the 45 deg cap on both clips (Step 6 error 3).
5. Blender is not installed here: `scripts/blender_apply_face.py` was tested
   with a fake `bpy` (name matching, file parsing, keyframing); the real
   Blender run is **unchecked**.
6. GUI overlay/panel/strip/3D head were rendered offscreen (tests + gate
   sheets), not on a physical display.

### 6. Tests
`tests/test_hands_face.py` extended (18 tests): state machine, prediction,
plausibility, return-blend step cap, face overlay, FacePanel/HandStateStrip
paint, 3D head gizmo, model status/missing-model refusal, sidecar round-trip,
Blender script helpers + keyframing with fake `bpy`.  Full suite: 179 passed
(`python -m pytest -q`, offscreen Qt).

### 7. Unverified / needed
- Real-detection target for `dance_street` R and non-real < 15% for
  `dance_street` are NOT met; needs a 3rd+ real clip (or better hand footage)
  and a shape-model pass that separates fists/curls from garbage without
  discarding real hands.
- Blendshape validation against a reference (or a marked expression clip).
- Blender run of the face script on a real mesh.
- Physical-display check of the overlay/panel.

## Step 6 — Hands, fingers, head/face (Gate: 2 real clips, **provisional**)

Two real clips (`samples/real/dance_street.mp4` 381 src -> 457 frames @30,
`samples/real/dance_urban.mp4` -> 337 @30, both 1080x1920, 540x960 output),
no ground truth, so everything here is **provisional** (2 clips < 3) and
**fit fidelity**, not accuracy.  Scratch harness: `tmp/gate_hands_face.py`
-> `tmp/gate/gate_summary.json`, `tmp/gate/*_hands_confidence.png`,
`tmp/gate/*_hands_worst.png`, `tmp/gate/*_hands_spread.png`, exported BVHs
and `.face.json/.face.csv`.

### 1. Hand model choice (MediaPipe HandLandmarker vs RTMPose-m hand5 via rtmlib)
Evaluation script `tmp/eval_hands.py` on `dance_street` (381 frames, 762
body-wrist crops, same crops/bboxes for both, 256x256 RTMPose input,
4 threads):

| measure | MediaPipe HandLandmarker | RTMPose-m hand5 |
|---|---|---|
| detection rate L / R | **0.709 / 0.289** | 1.000 / 1.000 (always returns a pose) |
| mean score (detected) | 0.978 / 0.955 | 0.524 / 0.418 (no reject; max ~0.6) |
| ms per crop (single calls) | **6.87** | 16.4 |
| 2D landmark jitter median / p95 (x hand size) | **0.073 / 0.252 (L), 0.148 / 0.827 (R)** | 0.143 / 2.16 (L), 0.581 / 5.64 (R) |
| 3D world landmarks | yes (bone CV 0.19-0.29) | none (2D only, flat-hand fallback) |
| handedness labels | 5/270 L + 11/110 R wrong -> ignored | none |
| same-hand-both-sides frames | 0 | 17 |

Chosen: **MediaPipe** (`tracking.hands.backend: mediapipe`, provisional).
RTMPose hand stays in the code as an option (model 55 MB extracted from
the OpenMMLab zip; download mirror was HuggingFace because download.openmmlab.com
was ~20 KB/s).  RTMPose never gives a confidence to reject on, is 2.4x slower
per crop and 2x noisier in 2D with no 3D landmarks.

### 2. What was implemented
- `mocap/tracking/crops.py`: square crop from the **full-resolution** frame
  (border-replicated when it crosses the image edge), hand crop at
  wrist + 0.35 x hand size along the forearm, side = 2.5 x hand size,
  hand size = 0.75 x forearm px (fallback 0.11 x body height px); head crop
  centred on the `head` joint, side 2.0 x head height (0.6 x shoulder width
  or 0.13 x body height).
- `mocap/tracking/hands.py`: `HandTracker` (MediaPipe VIDEO mode, one
  landmarker per run, strictly increasing ms timestamps; score gate 0.5;
  one 1.6x retry crop on loss; side = body wrist the crop came from, model
  handedness recorded and ignored; both crops landing within 0.35 x hand size
  of each other -> only the better score kept) and `postprocess_hand`:
  hold <= 8 frames, fade to the default relaxed hand over 6, blend in over 4,
  per-frame weight, report per hand (detection rate, states, mean/min/p05
  score, label counts + mismatches, 2D/3D jitter).
- `mocap/skeleton/hand_model.py`, `hand_fit.py`: wrist orientation from the
  palm plane (twist about the forearm axis, position-preserving, unwrapped,
  smoothed, 45 deg/frame) and 40 finger joints (`<side>_<finger>_<seg>`,
  20 per hand; landmark k rotates the bone from landmark k-1; canonical hand
  basis flex about lateral x / abduct about palm normal z, twist dropped,
  anatomical limits from `tracking.hands.limits`, Savitzky-Golay in
  quaternion space window 5, 45 deg/frame cap).  `fingers: false` = 24 joints
  with wrist twist only.  Rest hand = median tracked palm + straight fingers
  with median bone lengths (default open hand if < 3 detections).
- `mocap/tracking/face.py`, `mocap/skeleton/head_fit.py`: FaceLandmarker on
  full-res head crops, facial transformation matrix -> world rotation
  (one axis conversion with `skeleton.world_axes`), 52 blendshapes; missing
  face holds rotation+expression 8 frames then fades the expression 6 frames;
  yaw > 60 / pitch > 40 deg = turned away (holds last valid head rotation for a
  converted face, fades expression); head twist about the rest neck->head
  axis + neck 0.5x, capped at 45 deg, `head_top` follows the face pitch/roll;
  `<bvh stem>.face.json` + `.face.csv` sidecars.
- Pipeline (`mocap/pipeline.py`): `RunResult.hand_tracks/hand_report/face_tracks/face_report`,
  `StageTimes.hands/face`; full-res decode only when a tracker is on;
  `export_bvh` applies face then hands and writes 64 joints when fingers are
  on.  Worker saves hand overlay arrays in `.kp2d.npz`; GUI toggles "Hands
  and fingers" / "Head and face (experimental)" (both default off), Quality
  rows "Hands" / "Head / face", 2D overlay draws thin hand lines (L cyan,
  R orange, tracked/held/blend only), 3D view draws finger chains from the
  BVH hierarchy.

### 3. Measured (single run per mode, i5-12400, 4 threads, MediaPipe body)

| clip | mode | wall s | peak MB | pose s | hands s | face s | joints | fit cm | stretch | max rot step | BVH KB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dance_street (457 f) | body only | 6.48 | 306 | 4.76 | - | - | 24 | 2.46 | 0.998 | 18.9 | 366 |
| | + hands/fingers | 15.17 | 479 | 4.90 | 9.49 | - | 64 | 3.18 | 0.982 | 49.3 | 951 |
| | + face | 18.30 | 517 | 4.92 | 9.64 | 2.67 | 64 | 3.19 | 0.982 | 49.3 | 954 (+ .face.json 222 KB, .face.csv 196 KB) |
| dance_urban (337 f) | body only | 3.92 | 394 | 3.48 | - | - | 24 | 2.28 | 0.990 | 11.2 | 270 |
| | + hands/fingers | 10.01 | 495 | 3.61 | 5.65 | - | 64 | 3.18 | 0.981 | 49.9 | 667 |
| | + face | 12.09 | 524 | 3.62 | 5.52 | 1.93 | 64 | 3.19 | 0.981 | 49.9 | 669 |

Hands cost ~2.2-2.5x the wall time (6.5 / 5.7 ms per MediaPipe crop, 1431 /
936 calls incl. retries), face +2-3 s, peak RAM +175-195 MB (well under the
4 GB rule, largest stage < 1.5 GB).  Fit error rises from ~2.4 to ~3.2 cm
with 40 extra joints included in the mean; stretch stays ~0.98.

Hand detection (`min_confidence` 0.5, 1080x1920 source):
`dance_street`: L 72.2% (score mean 0.98, min 0.61, p05 0.93), R 45.7%
(0.95, min 0.51, p05 0.67); tracked output (tracked+held+blend) L 96.9%,
R 85.6%; states L tracked 288 / held 113 / blend 42 / faded 4 / relaxed 10,
R 158 / 182 / 51 / 41 / 25; label mismatches 10 (L) and 35 (R) — label was
ignored, side taken from the crop; duplicate-hand drops 24; hand/forearm
ratio 0.91 / 0.92.  `dance_urban`: L 96.1% (0.95, p05 0.78), R 97.6% (0.92,
0.62); tracked output 100% / 100%; label mismatches 18 / 46; duplicate drops 4;
ratio 0.79 / 0.86; hand size 114-158 px.
Fit fidelity of the finger fit to the tracked hand landmarks: 4.0 / 4.2 cm
(`dance_street`), 4.1 / 4.2 cm (`dance_urban`) — includes the damped wrist
twist; **not accuracy**.  3D landmark jitter (2nd difference, tracked frames)
15.0 / 16.8 mm median, 2D jitter 0.04-0.12 x hand size median.  Max rotation
step of any finger joint 23.0 / 24.7 deg/frame; `hand_l`/`hand_r` (palm
frame) and the wrists hit the 45 / 49.9 deg steps when a hand is lost and
returns and the twist re-aligns.  Exported 64-joint BVH parsed back with
`parse_bvh` + `fk_from_parsed`: FK round-trip 0.00013 cm mean / 0.0003 cm max
on both clips (the BVH is exact to the fit; the fit itself is the estimate).

Face: `dance_street` detected 99.3% (3 frames without a face, 5 turned
beyond limits at 43.7 deg yaw max / 43.7 pitch max), `dance_urban` 99.7%
(1 frame, 0 turned away, yaw 55.9 max, pitch 33.2).  Head twist from the face
reached the 45 deg cap on both clips (108 deg before the cap was added on
`dance_urban` — an axial direction cannot distinguish a twist from twist +
180 deg, so the cap is kept; see error 3).

Previews inspected: `tmp/gate/*_hands_worst.png` (6 worst frames: lowest
state priority, then lowest score) and `*_hands_spread.png` (6 spread
frames), video crop with 2D landmarks vs 3D hand drawn from the BVH.

### 4. Errors / limits found (honest)
1. **Fists / occluded hands produce garbage landmarks with high confidence**:
   on `dance_street` f2-8 the right hand's landmarks cross over themselves
   (2D zig-zag, 3D flat/odd) yet score ~0.99 and MediaPipe still detects it;
   the finger fit then honors the clamps and looks wrong.  The confidence
   gate does not catch this.  A hand-shape plausibility check (finger
   self-intersection / palm normal flip) is not implemented.
2. **Recovering from a lost hand**: the palm-frame (hand_l/hand_r) step cap
   is 45 deg, the wrist twist step 45 deg, and the body wrist itself moves
   up to 49.9 deg on the recovered frames; the fingers themselves stay <= 25
   deg/frame.  So a re-detected hand can pop back within ~2 frames.  The
   fade/blend reduces but does not remove this.
3. **Head twist cap needed**: the neck->head bone is nearly vertical, so the
   axial twist about it is ambiguous by 180 deg (a face turned to the back
   predicts a 180 deg error).  Clamped to `tracking.face.max_twist_deg` 45;
   the head_top joint follows the face pitch/roll directly.
4. **Hand detection on `dance_street` is unbalanced** (L 72% vs R 46%):
   the right hand is often at the face/chest, tilted or blurred.  A 2.5x
   crop with 1.6x retry still misses it.
5. **Quality tab honesty**: the "Hands" row shows detection rate, mean
   confidence and the landmark fit error, labelled fidelity not accuracy;
   the "Head / face" row shows detection, hidden/turned-away frames and max
   head twist.  The face blendshape values themselves were not validated
   (no reference actor / expression ground truth here).

### 5. BVH with fingers — Blender import steps
The 64-joint BVH is a plain hierarchy BVH (24 body joints + `l_thumb_cmc` ...
`r_pinky_tip`, ZXY channels, one row per frame).  Import: Blender >
File > Import > Motion Capture (.bvh); in the importer set Scale 1.0 (metres;
the default Blender scene unit is 1 m), "Rotation Mode" Euler, tick "Use
FPS".  The armature gets one bone per joint with the exact rest offsets;
the finger chains are children of `hand_l` / `hand_r` and animate through
the ZXY channels.  Blender was not installed in this environment, so the
Blender import itself is **unchecked**; the file was verified only with the
project's own reader + FK (numbers above).  Blendshape files are sidecars —
there is no glTF morph-target export yet.

### 6. Unverified / needed
- Accuracy of finger angles / head yaw: only fit fidelity and visual previews
  on 2 clips; needs a 3rd+ real clip and a reference (e.g. a hand with
  known poses) before enabling by default.
- GUI overlay/3D finger drawing was checked offscreen (unit test + layout
  tests) but not on a physical display.
- Blender import unchecked (not installed).

## Step 5 — Second real clip `dance_urban.mp4`: full analysis, errors, cross-check

Clip: `samples/real/dance_urban.mp4`, 281 source frames, 1080x1920 portrait,
25 fps, H.264 + AAC, 11.2 s -> 337 frames @ 30 fps, 540x960 output.  Second
real clip, so every backend / threshold statement is still **provisional**
(2 real clips < 3).  No ground truth exists: all numbers are fit fidelity,
consistency and visual checks on rendered frames, not accuracy.

### Measured (`mocap compare`, both backends on the same clip)

| quantity | MediaPipe | RTMPose + MotionBERT-Lite |
|---|---|---|
| detection | 337/337 | 337/337 |
| camera motion (background flow) | **moving**: pan 33.3% w (180 px), zoom 1.1%, roll 2.28 deg | moving: pan 33.2% w, zoom 1.0%, roll 2.26 deg |
| 2D jitter raw / after cleanup (% body height) | 0.520 / 0.300 | 0.856 / 0.390 |
| 3D jitter raw / after cleanup (% extent) | 1.205 / 0.186 | 0.279 / 0.080 |
| bone-length CV mean / max raw | 0.079 / 0.340 | 0.162 / 0.519 |
| bone-length CV mean / max after cleanup+smooth | 0.070 / 0.309 | 0.163 / 0.537 |
| fit error (FK round-trip, not accuracy) | 2.28 cm | 4.24 cm |
| stretch ratio | 0.990 | 1.030 |
| max BVH rotation step | 11.2 deg (r_wrist f334) | 35.2 deg (r_ankle f233-235) |
| frames > 50 / 60 / 90 deg | 0 / 0 / 0 | 0 / 0 / 0 |
| wall time / pose stage / pose FPS | 17.4 s / 3.50 s / 96.4 | 11.3 s / 7.15 s / 47.1 |
| peak RAM | 305 MB | 323 MB |
| 2D cleanup: low-conf / outliers / filled | 674 / 83 / 757 joint-frames | 0 / 95 / 95 |

2D cleanup: MediaPipe low-confidence (674) and gap-filled (757) joint-frames on
this clip are dominated by wrists/hands and toes (hand_l 163, hand_r 84,
l_wrist 7 flagged; wrists dropped below the 0.3 confidence gate when the hand
is near the face / blurred).

### M4 on this clip

| | MediaPipe | RTMPose + lifter |
|---|---|---|
| floor shift / crouch max (frames) | -0.872 m / 10.1 cm (335) | -0.916 m / 11.9 cm (251) |
| contact point-frames (any frame) | 135 (121): r_toe 64, l_toe 64, r_heel 7, l_heel 0 | 304 (160): r_heel 94, r_toe 91, l_toe 76, l_heel 43 |
| plants / locked / plant frames / IK calls | 15 / 99 / 89 / 96 | 28 / 161 / 257 / 282 |
| lock-frame speed before (med/p90/max) | 0.085 / 0.128 / 0.143 m/s | 0.086 / 0.133 / 0.148 m/s |
| lock-frame speed after (med/p90/max) | 0.000 / 0.000 / **0.034** m/s | 0.000 / 0.055 / **0.546** m/s |
| target < 0.02 m/s met | **no** (2 of 89 lock frames: 0.028, 0.034, r_heel f147-148 of plant f147-150) | **no** (56 of 257 lock frames) |
| all contact frames after (incl. edges) | 0.000 / 0.124 / 0.148 | 0.000 / 0.110 / 0.146 |
| knee r/l range (clamped) | 120-170 (1) / 110-161 (0) | 135-170 (120) / 126-170 (40) |
| elbow r/l range (clamped) | 77-140 (0) / 73-165 (0) | 13-130 (0) / 23-140 (0) |
| flips damped / torso tilt | 0 / 19.2 deg | 2 / 12.3 deg |

Exported BVH FK check (MediaPipe): lowest foot point Y p1 -4.4 cm, median
+0.3 cm, max 2.7 cm, no frame > 10 cm, none < -5 cm; knees 120-169 / 110-161,
elbows 43-75 / 95-150 deg (inside limits); root Y mean 0.835 m, X range
0.19 m, Z range 0.35 m (root motion + anti-skate), root horizontal step median
0.4 cm/frame, max 1.3 cm, path 1.41 m; max joint step 4.8 cm (f334, wrist);
body height 0.71-1.01 m (ratio 1.42: crouch + camera pan).  RTMPose BVH:
lowest foot p1 -10.7 cm, max +13.9 cm, 66 frames > 10 cm; knees up to 176/178
deg, elbows up to 141 resp. 179.5 deg **outside the M4 limits** (the export
check reads lower than the final targets: the fit moves ankle/wrist back
towards the targets — see error 2 below).

### Errors / issues found (and what was done)

1. **M4 anti-skate target misses on this clip** — MediaPipe max lock-frame
   speed 0.034 m/s (one short r_heel plant, f147-150, 3-4 cm/s: the r_heel
   lock and the r_toe lock f147-150 overlap and disagree by ~2 cm; the leg IK
   moved the ankle, the toe lock was fine, the heel end stayed 3.4 cm/s);
   RTMPose max 0.546 m/s (f239 l_heel, a 3-frame plant 236-243 conflicting
   with the long l_toe plant 213-239; same root/leg-reach conflict as on
   dance_street).  Diagnosis: short heel plants (< 4 frames) on a foot whose
   toe is already locked are the offender; a fix is to merge heel+toe of one
   foot into a single lock when both are in contact.  Not changed in this
   step (unverified on a 3rd clip).
2. **RTMPose BVH joint angles exceed the M4 limits** (knee 176/178 deg, elbow
   179.5 deg) although the target report says clamped: the M4 clamp works on
   the 3D target positions, then the rotation fit (median rest bone lengths,
   twist fit) moves joints; the fit error (4.24 cm) is large enough to move a
   bent knee by 6-8 deg.  The MediaPipe BVH stays inside limits (max 0.9 deg
   over).  Needs a post-fit check / re-clamp after FK if the limit is to hold
   in the file.
3. **Camera moving: the real clip is panned** — background flow says pan 33.3%
   of width (180 px), zoom 1.1%, roll 2.28 deg; independent ORB + RANSAC
   homography between frame 0 and frame 280 (source frames) agrees: centre
   moves 236 px = 21.8% of width, dy 74 px, scale ~0.89 (in the 540x960
   output the same pan is 33% of width = 180 px).  The camera pans and the
   subject moves toward the camera (body height in 2D 649->726 px in
   MediaPipe, 1.29-1.32x).  So the old "Camera moving ... root motion is
   approximate and may be wrong" warning is **correct here**, and the root
   motion (2D hips + body scale) is contaminated by pan (root X range 0.19 m,
   Z 0.35 m; 2D hip centre moves 82 px in X, 111 px in Y).  Do not trust the
   root path on this clip.
4. **RTMPose r_ankle rotation step 35 deg/frame (f232-235)** — not M4 and not
   smoothing (identical with M4 off, root motion off, smoothing off; the
   35.0 deg step is in the fitted rotations of the lifter's own output).
   Cause: the lifter's right foot slides 0.40 -> 0.10 m/s while its knee
   moves 0.15 m/s (leg swings), and the **attach of heel/toe from the pinhole
   lift** (`lifter.py` `MISSING_FROM_H36M`: ankle + s*(lift child - lift
   parent)) gives heel/toe offsets of 45->53 cm that grow with the 2D foot
   scale and lie along the ground/ankle axis; the foot bone twists with the
   swing.  Under the 59 deg cap, so nothing is clamped, but visually the
   right foot rotates quickly (verified on frame strips 232-235 and
   281-284: the raw 2D keypoints look plausible, the 3D lifter and the
   pinhole-derived foot points drive it).
5. **MediaPipe wrist/hand outliers** — f335/336/333 r_elbow/r_wrist 96%/95%/
   73% bone-length deviation (r_wrist keypoint collapsed onto the face when
   the arm is raised in front of the face: the right hand is at the mouth
   in f335); f15-20 l_wrist/r_elbow 33-39% (f18: left hand near the chest,
   the wrist keypoint jumps).  The pipeline's bone-length outlier rejection
   and fill handle these (BVH max step 11.2 deg, no jump), but the 2D
   wrist/hand data on this clip is noisy: hands cannot be trusted here.
   On f246 the 2D keypoints are correct; the 9.9 deg hand_l step is a
   real fast hand movement.
6. **Timing anomaly in the compare report for this clip: MediaPipe stream
   loop 16.33 s vs pose stage 3.50 s and wall 17.39 s** (bench measured
   6.8 s wall / 5.74 s loop for the same clip and backend).  The compare
   worker ran the two backends sequentially, so this is not contention;
   not reproduced, not explained (a timing outlier of the 457-frame run is
   not present; bench numbers are the reference).  Reported as unverified.
7. **Root motion**: root Y = pelvis height above the floor (0.835 m mean)
   with M4 on, X/Z from the approximate root estimate + anti-skate plan;
   the camera pan makes the Z component unusable (above).

### What was checked against AGENTS.md

- No PyTorch/CUDA/TensorFlow in tree or runtime: `git`-less grep of imports
  shows only onnxruntime / openvino / numpy / cv2 / PySide6 (unchanged).
- Offline: no downloads in this step.
- Memory: 305/323 MB peak; M4 0.018 s; no stage over 1.5 GB.
- Fit fidelity kept separate from accuracy everywhere in this entry.
- Thresholds unchanged (no magic numbers added); config keys m4.* match the
  module defaults (test).
- `samples/real/` untouched: only read `dance_urban.mp4`; outputs under
  `tmp/step5/` (`compare_dance_urban.md/.json`, `worst_dance_urban.png/.mp4`,
  `shots/urban_quality_1366x768.png`, `poses/*.png`, `sheet*`).

### Tests

Full suite re-run for this check: **161 passed in 52.5 s**.  No code
changed in this step (analysis only); no test added.

Unverified: ground-truth accuracy (none exists); whether the M4 anti-skate
fix (merge heel+toe locks) reaches the target on this clip; the compare
timing anomaly (6); the RTMPose ankle twist after a lifter/foot attach
change; behaviour on a third clip.

## Step 4 — M4: ground plane, foot contact, anti-skate, joint limits (measured on i5-12400)

Goal: make the exported skeleton stand on a floor (Y = 0), stay upright, keep
knees/elbows inside limits without limb flips, and stop planted feet from
sliding (target: foot speed during contact < 2 cm/s), with thresholds in
`config.yaml` and a "Ground and feet" GUI toggle.

### Method (`mocap/m4.py`, called from `pipeline.export_bvh` before the rotation fit)

M4 runs on the root-relative 3D targets `result.positions3d` (T, 24, 3, metres,
y-up) before `fit_rotations`; every change is a target position, so the
fitted FK skeleton follows the adjusted targets.  `RunResult.m4` holds the
report; `m4.enabled: false` (GUI "Ground and feet" unchecked) exports the raw
fitted targets.  M4 itself takes 0.018 s for 457 frames (0.006 s for 180).

1. **Ground plane** (`apply_ground`): floor = `floor_percentile` (1%) of the
   per-frame lowest foot point (heel/toe of both feet); all joints are shifted
   so the floor is Y = 0 (dance_street: shift -0.871 m).  While at least one
   foot point is within `near_floor_m` 0.12 m of the floor, the whole body is
   moved vertically down so the lowest foot touches it, clamped to
   `max_crouch_m` 0.15 m and smoothed over 0.1 s.  X/Z are never changed
   here.  This is needed because a fixed floor from the clip minimum leaves
   the lowest foot 5-12 cm above the floor on most frames, which would make
   `contact.height_m` 0.06 m almost never true.
2. **Upright** (`apply_upright`): torso tilt = angle of pelvis->thorax from
   +Y; above `limits.spine.max_tilt_deg` 55 deg the chain above the pelvis
   (spine/torso/arms/head) is rotated back around the pelvis, legs untouched.
   `upright_warn_deg` 45 deg adds a `QualityWarning` (category `upright`).
3. **Joint limits** (`apply_joint_limits`): knee 3D angle clamped to 15-170 deg,
   elbow to 10-165 deg (no hyper-extension; the child joint is moved on its
   sphere around the middle joint, bend plane and bone lengths kept,
   descendants follow rigidly).  Limb flips: a bend-plane normal turning more
   than `max_bend_plane_step_deg` 70 deg between frames is rotated back
   around the parent bone axis to the closest allowed plane (joint angle and
   bone length kept).
4. **Contact detection** (`detect_contacts`): per foot point (r_heel, r_toe,
   l_heel, l_toe) contact = clearance above the floor <= `contact.height_m`
   0.06 m AND 3D speed <= `contact.max_speed_ms` 0.15 m/s.  The speed gate
   uses the **3D** speed: an early version using only horizontal speed marked
   a foot lifting off at 1.3 m/s as "contact" (dance_street frame 245: the
   leg IK then pulled the knee 9.4 cm in one frame); with the vertical
   component in the gate that frame is no longer contact and the max non-root
   displacement on the real clip dropped to 0.62 cm.
5. **Anti-skate** (`apply_antiskate`): a run of >= `min_run_frames` 3 contact
   frames on a foot point becomes a plant locked at the median position of
   the run (plants with a needed correction > `max_reach_m` 0.35 m are
   released; 0 released on both clips).  The horizontal correction that holds
   the locked points is applied to the **whole body** (= the root path: the
   exporter adds it to the root translation), free intervals between plants
   are filled with a C1 cubic Hermite.  When two feet are planted at once and
   ask for different corrections, the plan takes the average and the
   two-bone leg IK (`_leg_ik`: ankle moved to the lock, knee bends in the
   existing bend plane, reach clamped to the leg length) removes the per-side
   residual.  Root Y is never changed by anti-skate.  The reported
   before/after speeds are on the **lock frames** (frames t, t+1 both inside
   the same plant: a real slide inside the lock, not the touch-down/lift-off
   transition); all detected contact frames after the lock are reported
   separately.

### Measurements

`dance_street.mp4` (real, 457 frames @ 30 fps), `samples/synthetic_walk.mp4`
(180 frames), M4 on the cleaned 3D targets, MediaPipe unless stated:

| quantity | dance_street MediaPipe | dance_street RTMPose+lifter | synthetic_walk MediaPipe |
|---|---|---|---|
| floor shift (floor -> Y=0) | -0.871 m | -0.90 m | -0.82 m |
| crouch compensation max (frames) | 11.2 cm (415) | 11.4 cm | 9.9 cm (178) |
| contact point-frames (any frame) | 177 (157) | 283 (159) | 38 (29) |
| contact per point (r_heel, r_toe, l_heel, l_toe) | 0, 62, 0, 115 | 129, 124, 30, 0 | 3, 20, 0, 11 |
| plants (runs >= 3) / locked frames | 28 / 107 | 37 / 144 | 1 / 3 |
| lock frames (t and t+1 locked) | 87 | 233 | 2 |
| leg IK calls | 99 | 267 | 2 |
| foot speed on lock frames, before (med/p90/max m/s) | 0.099 / 0.139 / 0.149 | 0.090 / 0.137 / 0.149 | 0.079 / 0.099 / 0.104 |
| foot speed on lock frames, after (med/p90/max m/s) | 0.000 / 0.000 / 0.000 | 0.000 / 0.023 / **0.242** | 0.000 / 0.000 / 0.000 |
| target < 0.02 m/s met | **yes** | **no** (max fails) | yes |
| all contact frames after, incl. transitions (med/p90/max) | 0.025 / 0.136 / 0.148 | 0.008 / 0.116 / 0.148 | 0.089 / 0.140 / 0.146 |
| knee range r / l (clamped) | 106-169 / 108-167 (0) | 130-170 (153) / 121-170 (235) | 161-170 (4) / 154-166 (0) |
| elbow range r / l (clamped) | 38-162 / 57-144 (0) | 10-125 (141) / 10-124 (13) | 138-150 / 148-158 (0) |
| limb flips damped | 0 | 7 | 0 |
| torso tilt max (clamped) | 21.9 deg (0) | 18.1 deg (0) | 29.9 deg (0) |
| non-root joint displacement mean / max | 0.003 / 0.62 cm | not measured | 0.001 / 1.00 cm |

Exported BVH after M4 (`dance_street.mp4`, MediaPipe, FK check of the written
rotations): knee r 106.9-168.9 / l 110.1-167.0 deg, elbow r 38.8-157.8 /
l 60.3-137.4 deg (inside limits); lowest foot point Y p1 -4.6 cm, median
+0.5 cm, max 14.5 cm (the fitted rest-length skeleton vs the floor-0 target:
median 0.000, p1 -0.2 cm); root Y mean 0.824 m (pelvis height above the
floor), root X range 0.19 m, Z range 0.14 m (root motion + anti-skate plan);
fit error 2.46 cm (unchanged from before M4), max rotation step 18.9 deg at
frame 316 (unchanged, 0 frames > 50 deg), warnings only the camera-static one.
`export_bvh` on the real clip 4.3 s (fit ~1.6 s + camera motion 2.4 s + M4
0.02 s + write), peak RAM 305 MB (bench, unchanged).

Honest findings:
- **The anti-skate target is met on MediaPipe but NOT on the RTMPose+lifter
  targets of this clip**: median 0.000 and p90 0.023 m/s pass, the worst lock
  frame is 0.242 m/s.  Cause: both feet locked at once with conflicting
  corrections (the 3D foot paths move relative to each other) and the leg
  almost fully extended (max extension ratio 0.996 of hip-ankle length): the
  root plan takes the average correction and the leg IK cannot reach the
  remaining lock point because the leg length is a hard clamp.  Possible fix
  (not done): when a lock is unreachable, relax that plant's lock towards the
  reachable sphere (or release the conflicting plant) instead of leaving a
  residual; this trades a small slide for a clean per-frame guarantee.
- On `dance_street.mp4` only the **toe** points ever qualify as contact
  (heels stay 8-12 cm above the floor in MediaPipe's foot geometry); heels
  appear in RTMPose's contact (129 and 30 frames) because its foot points are
  lower.  Contact and locks on this clip are therefore toe-driven.
- The joint limits do not trigger on the MediaPipe real clip (0 clamps, 0
  flips); they trigger on the RTMPose targets (knee at 170 deg clamped on 153
  (r) + 235 (l) frames, elbow clamped on 141 (r) + 13 (l) frames, 7 flips
  damped) and on the synthetic clip (knee clamped on 4 frames).
  The clamp behaviour itself (exact angles, bone lengths, descendants, flip
  damping, upright rotation) is verified by unit tests on synthetic poses:
  knee 10° -> 15°, elbow 179.9° -> 165°, bend-plane flip 172° -> <= 70°/frame,
  torso 70° -> 55°.
- Contact speed gate uses the root-relative (hip-centred) 3D targets, not
  world speed: a walking clip whose stance foot moves faster than 0.15 m/s
  relative to the hips (i.e. real forward walking at > 0.15 m/s) is not
  detected as planted and gets no anti-skate.  On in-place motion (dance,
  marching) the gate works.  Proposed fix for a later step: subtract the
  approximate root velocity before the contact gate, or gate only on the
  vertical speed + height and lock relative to the root path.
- Contact frames at the edges of a lock (touch-down, lift-off) and short
  contact runs (< 3 frames) are not locked; their foot speed after M4 is the
  original motion (all-contact-after median 0.025 m/s on MediaPipe, max 0.148
  m/s: that is the foot leaving/arriving, not a slide inside a plant).

### Integration

- `RunResult.m4`; `export_bvh` runs `apply_m4(result.positions3d, cfg, skel,
  result.fps)`, fits `p_m4 - pelvis`, and adds the M4 root offset (floor
  shift + anti-skate plan) to `root_translation` (also when root motion is
  off, so the floor is at Y=0 either way; with M4 off and root motion off the
  root Y is 0 as before).  `upright_warn_deg` warning category `upright`.
- `pipeline_metrics` (GUI/worker) and `metrics_from_run` (compare) carry `m4`;
  `mocap compare` report has four rows: M4 ground, M4 foot contact frames, M4
  anti-skate foot speed before -> after, M4 joint limits / torso tilt.
  `tmp/step4/compare_report.md` was regenerated with them.
- GUI: "Ground and feet" checkbox in the Basic settings (maps to
  `m4.enabled`, setting `ground_and_feet` in `gui_settings.json`); Quality
  tab rows "Feet / ground", "Anti-skate", "Joint limits"; feet contact frames
  shown as green ticks above the timeline track (merged into bands); the
  Quality tab is now inside a vertical scroll area (11 metric rows + lists did
  not fit 1366x768 without clipping).  Screenshots
  `docs/screenshots/03_result_quality.png` and
  `docs/screenshots/20_gui_quality_m4.png` (1366x768, real clip, M4 rows,
  toggle, green contact ticks visible).

### Tests

`tests/test_m4.py` (14): ground plane Y=0 (X/Z untouched); crouch compensation
vertical, only near-floor, clamped; contact needs height AND low 3D speed
(lifted foot / fast foot rejected); report structure; anti-skate locks a
planted foot drifting 0.10 m/s (before 0.10 -> after < 0.02, meets_target,
root takes the shift, Y untouched, foot held on lock); anti-skate off / M4
off; two feet planted with conflicting drift -> leg IK called, target met,
knee bends, bone lengths kept; plant released beyond max_reach_m; knee/elbow
clamp with bone lengths/descendants preserved; limb flip damped to <= limit;
torso tilt clamped; config keys match module defaults (no stale keys);
`export_bvh` applies M4 (report, floor 0, root Y) and the toggle off restores
raw targets.  `tests/test_gui.py`: settings default/round-trip and
`m4.enabled` mapping, run on the synthetic clip fills the three M4 quality
rows, timeline contact marks non-empty, "Ground and feet" checkbox present
and maps to `ground_and_feet`.  `tests/test_compare_camera_row.py`: M4 compare
report rows and cells, worker metrics carry `m4`.
`tests/test_cleanup_smooth.py::test_root_motion_estimate_and_axes` updated:
with M4 on the exported root Y is the pelvis height above the floor (> 0.5 m)
and with M4 off it is still 0.  Full suite: **161 passed in 52 s**.

Unverified: accuracy of the ground plane / contact against real ground truth
(none exists; measured only as consistency: feet on floor, limits respected,
lock frames speed); behaviour on a clip with real forward walking (see the
contact-gate limitation above); a jump clip (the crouch compensation pulls the
body down whenever a foot is within 12 cm of the floor); different
skeletons/cameras (all numbers above come from the single real clip
`dance_street.mp4` + the synthetic clip, so the thresholds are provisional by
the < 3 real clips rule).

## Step 3 — Camera-motion diagnostic (measured on i5-12400)

Goal: decide from the clip itself whether the camera is static or moving,
so the old "Camera may be moving: apparent body size changes by X%"
warning can be replaced by "camera is static, the body-size change is the
subject's own motion" when the background does not move, and kept (with
measured pan/zoom/roll) when it does.

### Method (`mocap/camera_motion.py`, called from `pipeline.export_bvh`)

- Frames are streamed sequentially with the pipeline's own `iter_frames`
  (the clip is never held in memory); tracking runs at `camera_motion.work_size`
  480 px max side (270x480 for the real clip), 2.4 s for 457 frames.
- The person box is the bounding box of the confident 2D keypoints
  (`conf_gate` 0.3) of the previous frame, padded by `box_pad` = 0.08 of the
  box's larger side.  Padding is small on purpose: a dancer's 2D box at
  480 px tracking size can span nearly the whole frame, and 0.25 padding
  masked every background pixel (0 background, 0 features).
- Up to 150 corner features are detected on the background
  (`goodFeaturesToTrack`, quality 0.003, min distance 5) and tracked frame to
  frame with Lucas-Kanade (15 px window, 2 pyramid levels), forward-backward
  checked (0.5 px).  Points inside the person box of the new frame or outside
  the frame are dropped.
- Per frame: translation = **median** tracked displacement (robust to the
  subject's shadow and moving points); scale and roll = least-squares
  similarity around the centroid of the inlier points, only when the points
  span at least `min_spread` = 0.15 of the frame (std*2 on both axes).  A
  frame is skipped when fewer than 12 points remain, the spread is too
  small, or the increment exceeds 3% of the width / 2% scale / 1 degree.
- Cumulative pan (px, output resolution), zoom (factor) and roll (deg)
  relative to frame 0 are stored per frame.
- Background texture check: median fraction of background pixels with
  Sobel gradient > 20 (0-255 scale) over the first 10 frames; below
  `min_texture_frac` 0.05 the result is **inconclusive** (flat synthetic
  backdrop) and the old warning is left untouched.
- Decision thresholds (`camera_motion.*` in `config.yaml`), chosen from the
  measurements below: `camera_moved` when max cumulative pan >= 5% of the
  frame width, or |zoom - 1| >= 4%, or |roll| >= 1.5 deg.

### Measurements

| clip | background texture | valid frames | pan max | zoom change | roll max | verdict |
|---|---|---|---|---|---|---|
| `samples/real/dance_street.mp4` (box masked with its keypoints) | 0.29 | 457/457 | 21 px = 3.9% of width | 0.4% | 0.38 deg | **static** |
| `dance_street` warped by a known 60 px pan + 8% zoom (same keypoints warped) | 0.40 | 370/380 | 46 px = 8.5% (known 60 px; estimated from output px) | 6.3% (known 7.4%) | 0.72 deg | **moving** |
| `samples/walk_6s.mp4` (synthetic, textured background) | 0.47 | 180/180 | 0 px | 0.0% | 0.00 deg | static |
| `samples/synthetic_walk.mp4` (flat background) | 0.03 | — | — | — | — | inconclusive |

Independent check on `dance_street.mp4` (not used by the estimator): matching
background features between frame 0 and source frames 100/200/300/380 gives
scale 0.998-1.000 and rotation 0.05-0.08 deg; frame-to-frame mean absolute
difference is flat (median 4.2, max 6.6, no cuts).  The camera of the real
clip is static; the 14% (mediapipe) / 20% (rtmpose_lifter) body-size drift is
the subject's own motion (approaching the camera).

Notes / caveats:
- Earlier per-frame alternatives were rejected on these measurements:
  RANSAC similarity per frame on the same points (roll 3.6 deg on the static
  real clip); anchor-segment direct estimation over 20-40 frames (background
  changes too fast on the real clip: 101-165 of 457 valid frames, still 5%
  pan on the static clip); feature tracking alone with 0.25 padding (no
  background pixels).
- On `dance_street.mp4` the estimator needs the person box.  Without
  keypoints the subject's own motion leaks into the "background" flow and
  the clip is reported as moving (11.7% pan; measured in a test).
- The estimate is a monocular 2D similarity: it measures image-space pan,
  zoom and roll, not camera translation in metres.
- `samples/synthetic_walk.mp4` and other flat synthetic clips are
  inconclusive; the old warning stays as it was.

### Integration

- `RunResult` has `video` and `camera_motion`; `export_bvh` runs the
  estimate after the root-motion estimate and calls
  `apply_camera_warnings`: camera static -> warning replaced by "Camera
  static (background pan X% of width, zoom Y%): the Z% body-size change over
  the clip is the subject's own motion, not camera zoom."; camera moving ->
  "Camera moving: ... root motion is approximate and may be wrong.";
  inconclusive -> untouched.
- `pipeline_metrics` (GUI / worker) and `metrics_from_run` (compare) carry
  `camera_motion`; `mocap compare` report has a "camera motion (background
  flow)" row; the GUI Quality tab has a "Camera" row showing
  `camera_summary(...)` (truncated only by the fixed-width column + tooltip).
- Real-clip run: CLI prints the new warning; compare report:
  `static (pan 3.9% w, zoom 0.4%, roll 0.38 deg)` for mediapipe and
  `static (pan 3.9% w, zoom 0.3%, roll 0.29 deg)` for rtmpose_lifter.
- Screenshot: `docs/screenshots/03_result_quality.png` and
  `docs/screenshots/19_gui_quality_camera.png` (1366x768, real clip).

### Tests

`tests/test_camera_motion.py` (9): static clip -> static; known pan/zoom
clip -> moving; flat synthetic background -> inconclusive; disabled/missing
clip; warning replaced/kept/untouched (categories `camera_static`,
`camera`); summary strings; real clip (with keypoints) measured static.
`tests/test_compare_camera_row.py` (3): compare report row for both verdicts,
worker `pipeline_metrics` carries `camera_motion` + `video`.
`tests/test_gui.py`: Quality tab "Camera" row is filled after a run
("inconclusive" on the flat synthetic clip).  Full suite: 145 passed.

Unverified: estimator accuracy where the camera really moves in a real
recording (only a synthetically warped copy of the real clip and a textured
synthetic clip were used); a real clip with a moving camera, and long clips
with slow zoom (threshold 5% width / 4% zoom is provisional).

## Gate A+B — GUI playback speed, timeline-aligned preview proxy, layout (measured on i5-12400)

Problem reported by the user: playback of `samples/real/dance_street.mp4`
(1080x1920 source, 25 fps, 381 frames -> 457 frames at `video.constant_fps`
30) ran at ~4 fps, and the layout had splitters on the sides, a horizontal
scrollbar in the settings panel and a cramped compare view.

### Root cause of the slow playback

`FrameReader.get(i)` with `target_fps` != source fps goes through the resample
generator `_frames`, which restarts decoding from frame 0 for every random
access (`get()` re-opens or seeks), and `get()` on backward seeks re-captures
from 0. Measured before on dance_street: `FrameReader.get()` target_fps 30 =
median 923 ms/frame (gui-bench "read", 30 sequential indexes), backward seek
to frame 199 = 792 ms.  The old compare view also created a new offscreen
`SkeletonView` widget per backend per frame (`show()` + `grab()` +
`processEvents()`), plus one `FrameReader` per player.

### Fix A — what changed

1. **Timeline-aligned preview source** (`mocap/io/preview_source.py`):
   a proxy MP4 (mp4v) built once per clip by decoding the source
   sequentially through `iter_frames` (same resample as the pipeline) and
   writing the downscaled frames to the temp folder
   (`%TEMP%/LightMocap/proxy/proxy_<stem>_<hash>.mp4`, keyed by path, size,
   mtime, max_side, target fps; never in `samples/real`; removed on exit and
   stale ones > 24 h on close).  Proxy frame i is pipeline/BVH frame i.
   Option (b) mapping output index -> source index with a persistent capture
   was measured too: forward 3.1 ms/frame, random seek 31-106 ms, backward
   scrub 101 ms/frame (too slow for the < 50 ms scrub target).  Proxy
   measurements on dance_street: build 2.69-2.9 s (457 frames, 8.4 MB), seq
   read 0.81 ms/frame, random seek 4.7 ms, backward 4-8 ms.  JPEG sequence
   proxy was also tried: build 2.6 s, random 2-8 ms, seq 5.6 ms/frame, 40 MB
   -> worse.  H.264 proxy: random seek up to 50 ms (GOP), so mp4v chosen.
   Also fixed a pre-existing bug in `video_reader._frames`: the resample tail
   frame (when the last source frame is duplicated) was a black image because
   the failed read had overwritten the last frame (`last_img` kept now).
2. **Background frame stream** (`mocap/gui/frames.py`, `FrameStream`): a daemon
   thread owns one `PreviewSource` per player, decodes on demand with
   read-ahead in the travel direction, buffer capped at 8 frames
   (`MAX_BUFFER`), `take(i)` never blocks and returns None until ready; the UI
   thread never decodes.  `KeypointOverlay` caches the overlay per frame
   (LRU 8) so it is drawn once.
3. **Time-based playback** (`_tick_playback`, 10 ms timer): frame =
   start + elapsed_wall_clock * fps; frames are skipped when behind; loop
   restart resets the clock; a pending frame is retried each tick while the
   timer keeps running.  `seek()` is non-blocking (requests from the stream,
   draws when ready; `wait=True` exists for tests/screenshots).
4. **Scaling**: `FastTransformation` while playing, `SmoothTransformation`
   when paused (`_render_video_label(force)` with a cache key so a resize or
   redundant call does not re-scale); compare panes re-scale from the stored
   pane image on resize/pause (`_render_compare_now`).
5. **Compare view**: two large panes (one per backend) in a 2x2 grid
   (video + 2D overlay on top, 3D skeleton below), one shared video stream for
   both panes (one decode, two overlays), skeletons painted directly by
   `SkeletonView` (no offscreen widgets, no per-frame grab); orange highlight
   border + title drawn by the same painter; `SkeletonView.render_to_image`
   added for the diagnostics sheet / tests without extra widgets; projection
   now fits the figure vertically between a title strip and the floor
   (`_height`), so the head is no longer clipped in wide/portrait panes.
6. **Codec of the preview MP4s** (`mocap/io/video_writer.py`, `Mp4Writer`):
   `mocap preview` wrote H.264 **yuv444p** (matplotlib FFMpegWriter default)
   and `mocap compare --preview` wrote MPEG-4 Part 2 (mp4v) 1182x390; both are
   now H.264 yuv420p with even dimensions and `+faststart` (`preview.py` adds
   `-pix_fmt yuv420p -movflags +faststart`; `Mp4Writer` uses ffmpeg/libx264
   `crf 23 veryfast` because the OpenCV wheel here cannot encode H.264 —
   `avc1` silently falls back to a missing OpenH264 — and falls back to mp4v
   when ffmpeg is absent).  Verified with ffprobe:
   `mocap preview` -> h264, 1000x450, yuv420p; compare preview -> h264,
   1536x390, yuv420p.
7. **`mocap gui-bench <clip>`** (`mocap/gui/bench.py`, `mocap.cli`): prints ms
   per frame for read, overlay, BGR->QImage, scale, 3D paint and total for
   the single view and the compare view (real GUI classes, offscreen), plus
   the worker-side proxy read/seek and the proxy open time.

### Gate A numbers (gui-bench, dance_street, 1366x768, 60 frames sampled)

| step (ms/frame) | single before | single after | compare before | compare after |
| --- | ---: | ---: | ---: | ---: |
| read | 923.14 | 0.00 (buffered; worker 0.81 seq / 4.73 seek) | 1949.21 | 0.00 (shared stream) |
| overlay | 915.68 | 0.88 | 1811.88 | 1.65 |
| ->QImage | 0.66 | 0.66 | 0.98 | 0.63 |
| scale | 0.50 | 0.53 (1.00 at 1920x1080) | 0.82 | 0.92 |
| 3D paint | 1.94 | 1.80 | 1.21 | 1.88 |
| **total** | **1841.92** | **3.88** (target < 25) | **5581.51** | **5.09** (target < 35) |

Smooth (paused) mode: single 4.17, compare 5.51 ms.  At 1920x1080: single
5.02, compare 5.81 ms.  Note: the before numbers were measured with the
earlier bench variant (it read frames via `PreviewData.video_frame`), the
after numbers include the worker-side proxy read separately.
GUI playback measured in the app loop (offscreen, 1366x768, dance_street):
single view 29.0 frames shown/s, timeline 29.3 fps (target 30); compare view
29.7 fps.  Seek 14-15 ms (request -> shown), backward scrub 6.7 ms/frame,
loop restart last -> 0 = 0.8 ms.  First frame after proxy build: 2.9 s once
per clip (build), subsequent opens of the same clip 0.05 s.
The proxy is a lossy mp4v copy for display only (mean abs diff ~3/255 vs the
pipeline frame); BVH, keypoints and all numbers come from the real pipeline.
RSS (offscreen): startup 86 MB, single view real clip 214 MB, playing peak
226 MB; compare view 287 MB, playing peak 322 MB (two BVHs + overlays).

### Fix B — layout (what changed)

- Left settings column (286 px) and right tabs (360 px) are fixed-width
  widgets in a normal QHBoxLayout; the only splitter is the centre
  video | 3D splitter (handle width 4).
- Settings: `QScrollArea` with `ScrollBarAlwaysOff` horizontally (vertical as
  needed), elided form labels (82 px column), elided combos (`_ElidedComboBox`
  paints elided text; item list shows the full names), elided output path
  (`_ElidedLabel`, full text in the tooltip), tooltips with the long
  descriptions.  "Basic" (backend, lifter provider, smoothness, root motion,
  output folder) is always visible; "Advanced" (FOV, height, output fps,
  scale, axis, threads, memory) is a collapsed checkable group.
- Compare table: `QHeaderView.Stretch` on all sections, no horizontal
  scrollbar, short row names + tooltips, word wrap, vertical scroll inside
  the table only (the tab is not inside a scroll area).
- Compare view: see Fix A item 5; timeline synced, worst-frame highlights
  (orange border + `[highlight]` label), "Back to single view" button.
- Quality tab: shorter row names with tooltips, warning/problem lists no
  horizontal scrollbar (word wrap / elide).
- Hint: a `QFormLayout` row whose label has an `Ignored` horizontal size
  policy is misplaced (the field overlaps the label) — labels use Preferred.
- Tests: `tests/test_gui_layout.py` (11 tests: no visible horizontal
  scrollbar and no label text not fitting at 1366x768, 1600x900, 1920x1080;
  fixed columns / single splitter; Basic visible + Advanced collapsed;
  compare table stretch; compare view two panes + sync + highlight; time-
  based playback skipping; fast/smooth scale; elided combo; gui-bench target
  check; gui-bench CLI), `tests/test_preview_source.py` (5 tests: map ==
  iter_frames timeline, proxy in temp and frame match, persistent reader,
  bounded non-blocking stream, tail frame regression),
  `tests/test_preview_codec.py` (4 tests: even dims, Mp4Writer H.264 yuv420p,
  fallback, preview h264 yuv420p).  Full suite: 133 passed.
- Screenshots: 36 rendered (1366x768, 1600x900, 1920x1080 x QT_SCALE_FACTOR
  1.0/1.25/1.5 x startup/opened/result/compare) in `tmp/step3/shots/`;
  `docs/screenshots/01-11` regenerated with the new layout and
  `12-18` added (125 % / 150 % / 1600x900 / 1920x1080).  Not verified: real
  display DPI scaling (offscreen `QT_SCALE_FACTOR` only approximates it) and
  playback smoothness on a physical display (measured offscreen only).
- Unverified / limits: proxy build (2.7-2.9 s for 457 frames) is paid once per
  clip and on the first seek/play, not when opening the clip (frame 0 is read
  synchronously from the source, ~11 ms); a clip change while a stream is
  running for the old clip keeps that old proxy until the next run; the
  compare view memory (322 MB) is above the 300 MB GUI overhead rule only if
  counted as total process size (overhead over the 86 MB startup is ~236 MB).

## Step 1 follow-up — where the RTMPose rotation steps come from: knee twist through a straight leg (fitter fix)

- The Step 1 question was to explain RTMPose rotation steps > 50 deg (lifter
  output / heel-toe pinhole attachments / fitter).  Answer, measured on
  dance_street: the steps > 50 deg were the Euler-branch bug fixed in Step 2
  (no true rotation step > 50 deg remains).  The large **true** local steps
  that remain on rtmpose (max 41.3 deg at r_ankle f304, r_knee 41.0 deg; 36
  deg at l_elbow / hand_l) are a **fitter** artefact, not the lifter and not
  the pinhole attachments:
  - the 3D joint targets barely move there: ankle-knee and toe-ankle
    directions step 0.4-3 deg/frame through f300-310 (foot bone direction
    step 0.5-3.5 deg, raw 3D up to 7.5 deg); the ankle's *world* rotation
    steps 0.4-2.9 deg/frame while the *knee's* world rotation steps
    28-41 deg/frame;
  - cause: the knee's roll reference is the knee bend-plane normal
    `cross(hip-knee, ankle-knee)`, whose length is `|hip-knee||ankle-knee|
    sin(bend)`.  On rtmpose the right knee is near-straight for ~120 frames
    (sin(bend) < 0.15; min 0.010) and the left ~197 frames.  At f296-308 the
    measured roll about the shin swings -2 -> -175 -> +172 -> +17 deg while
    the bend plane normal flips >100 deg in a frame (f302, f306).  MediaPipe
    never goes below sin 0.19 (right) / 0.23 (left) on this clip and its max
    step is 18.9 deg.
  - fix in `mocap/skeleton/fit.py`: `_blend_twist` blends the measured
    bend-plane reference with the prediction `prev_world @ rest_twist` (the
    previous roll carried to this frame) by the relative length of the
    perpendicular measured component; below `twist_plane_lo` (0.1) the roll
    is carried from the previous frame, above `twist_plane_hi` (0.4) the
    measured plane is used alone.  Thresholds are in
    `config.yaml skeleton_fit.twist_plane_lo/hi`; `twist_plane=(0, 0)`
    reproduces the previous behaviour.
  - measured before/after: rtmpose fit error 3.02 -> 3.02 cm (the roll never
    moves a child), max true local step 41.3 -> 36.2 deg, frames > 40 deg
    2 -> 0, frames > 50 deg 0 -> 0; mediapipe unchanged (2.46 cm, 18.9 deg).
  - Attempts that did **not** work (kept as notes, not in the code): holding
    the previous roll below a single threshold (improved one threshold,
    worsened others: 59 deg cap triggered at theta 0.1-0.2), and dropping the
    twist alignment to swing-only there (many 59 deg steps).
- Tests added in `tests/test_fit.py`: `test_blend_twist_follows_measured_when_bend_is_clear`,
  `test_blend_twist_carries_previous_roll_when_bend_is_degenerate`,
  `test_blend_twist_is_continuous_across_the_thresholds`,
  `test_blend_twist_off_is_identity`.

## Step 2 — BVH Euler continuity: dynamic-programming branch selection (measured on dance_street)

- Problem reported: raw BVH channels jumped up to 169 deg/frame while the true
  local rotation step was <= 23.5 deg/frame — Euler branch flips at gimbal
  lock.  Measured on the exported files this was worse than reported: the raw
  `matrix_to_euler` output had **355.3 deg** max channel step (mediapipe) and
  **357.1 deg** (rtmpose_lifter).
- Root cause (three bugs, all in `mocap/skeleton/rotations.py`):
  1. `euler_alternatives` produced *invalid* alternate triples: the middle
     channel was `pi - x` with a sign error and the shifts were +-pi instead
     of 0 / +2*pi.  Every "equivalent" candidate was a 180 deg different
     rotation, so the continuity DP picked a wrong rotation (fit error went
     to 14.37 cm and rotation steps to 146-359 deg).  Fixed: alternate is
     `(outer+pi, where(x>=0, pi-x, -pi-x), inner+pi)`, shifts are 0 or +2*pi;
     candidate 0 is the primary triple.  Verified against `euler_to_matrix`
     over 6 orders (`test_euler_alternatives_encode_same_rotation`).
  2. The previous DP over 16 shifted candidates made the chosen 2*pi shift
     flicker (equivalent candidates tie under a wrapped step cost), which is
     itself a 360 deg raw jump.  Rewritten: DP over the **2 branches only**
     (primary / gimbal mirror), cost = wrapped max channel step with a 1e9
     penalty above `max_half_step_deg`; the 2*pi shifts are fixed afterwards
     by unwrapping each channel.  No per-frame proximity-to-primary term (a
     previous version had `0.05*|cand-primary|` which charged the correct
     alternate branch every frame and made the DP prefer a branch flip).
  3. `euler_max_step_deg` returned `rotation_limit_deg - rotation_budget`
     (= 1 deg when smoothing is on) — the DP then rejected legitimate branch
     switches.  It now returns `rotation_limit_deg` (60).
- Result on `samples/real/dance_street.mp4` (457 frames, 24 joints; "raw" =
  matrix_to_euler, "DP" = continuous_euler; the DP is optimal — checked by
  brute force over both branches + shifts around every remaining case):

| channel-step stat | mediapipe raw | mediapipe DP | rtmpose raw | rtmpose DP |
| --- | --- | --- | --- | --- |
| max channel step (deg/frame) | 355.3 | 76.9 | 357.2 | 99.4 |
| frames with channel step > 60 deg | 7 | 2 | 16 | 1 |
| frames with channel step > 50 deg | 7 | 2 | 17 | 2 |
| true rotation step < 60 but channel step > 60 (violations) | 7 | 2 | 16 | 1 |
| max true rotation step (deg/frame) | - | 18.9 | - | 36.2 |
| true rotation step > 50 / > 60 deg | - | 0 / 0 | - | 0 / 0 |

  (rtmpose numbers are after the twist-blend fix below, which also reduced
  the rtmpose true rotation step 41.3 -> 36.2 deg.)

  The remaining over-60 frames are one-frame gimbal crossings: mediapipe
  hand_l f452 (middle 108->97->79 deg, 76.9 deg), l_wrist f319 (63.9 deg);
  rtmpose hand_r f240 (99.4 deg).  At a near-pole crossing no ZXY Euler
  encoding avoids one large channel step (brute force confirms the DP's
  value is the minimum), and the true rotation is unchanged.  The DP output
  encodes the identical rotation at every frame (asserted) and is
  byte-identical to the input when there is no branch flip
  (`test_continuous_euler_plain_motion_is_unchanged`).
- Tests added in `tests/test_rotations.py`: `test_euler_alternatives_encode_same_rotation`,
  `test_continuous_euler_keeps_rotation_and_channel_budget`,
  `test_continuous_euler_branch_flip_avoided`,
  `test_continuous_euler_plain_motion_is_unchanged`.  Note the input shape of
  `continuous_euler` is (T, ..., 3) (frame axis first).
- Full suite: 110 passed.
- Decided: keep ZXY channels (the BVH's declared order) and the DP; do not
  switch to a gimbal-safe representation (e.g. quaternion or XYX) — out of
  scope and would change the BVH convention.

## Step 1 — Stop ranking by fit error; worst-frame diagnostics and compare view (dance_street)

- `mocap compare` no longer ranks backends by fit error.  The report table has
  no winner column; it lists detection rate, jitter, bone variance, **fit
  error labelled "FK round-trip, not accuracy"**, stretch, rotation steps
  (>50/>60/>90 deg counts), timings and RAM.  The verdict line is replaced
  with the note that no ground-truth motion was used.
- Worst-frame diagnostics per backend (`mocap compare --sheet` /
  `--preview`, and in the GUI compare view): worst 10 frames by bone-length
  outliers (joints, max deviation %, joints derived from the lifter ignored)
  and worst 10 by local rotation step (joint, deg/frame).  On dance_street:
  mediapipe worst bone outliers f235 61% (head, l_elbow, l_wrist), f236 38%,
  f204 72% (r_elbow, r_wrist), f257 68%; worst rotation steps 18.9 deg
  hand_l f316, 18.3 l_wrist f454, 16.5 head_top f236.  rtmpose worst bone
  outliers f262 48% (l_wrist, r_elbow, r_wrist), f236 54%; worst rotation
  steps 41.3 deg r_ankle f304 (36.2 deg after the twist-blend fix), 36.2
  hand_l f248.
- Explanation of RTMPose rotation steps > 50 deg (measured, not guessed):
  the steps > 50 deg were **Euler branch jumps** in the raw encoding (Step 2;
  after that fix neither backend has a true rotation step > 50 deg).  The
  large **true** local rotation steps that remained on rtmpose (then 41.3 deg
  r_ankle f304, r_knee 41.0 deg; after the twist-blend fix in the follow-up
  entry: 36.2 deg max) are a **fitter** artefact — the knee roll reference
  (bend-plane normal) is noise when the leg is nearly straight
  (sin(bend) 0.01-0.05 for ~120 frames on rtmpose; the 3D joint directions
  move only 0.4-3 deg/frame there) — not the lifter and not the pinhole
  attachments (the lifter-derived joints' rotation steps are listed in the
  worst-frame table; l_toe's 177 deg in the old raw encoding was the
  Euler-branch bug, not a rotation step).  See the follow-up entry for the
  measurements and the fix.
- "Compare backends" GUI view (`mocap/gui/main_window.py`): centre pane plays
  both results side by side on the same video, synced timeline, per-frame
  highlight borders on the worst frames of both backends.  Fixes made this
  session: `_compare_job` crashed with `AttributeError: 'dict' object has no
  attribute 'backend'` (rows must be wrapped in `CompareRow`); runs lacked
  worst-frame lists (now built via `metrics_from_run`); `KeyError: 'n_frames'`
  (now taken from `_compare_players`); the compare composite was squeezed into
  the 240x280 `video_label` next to `skel_view` (now `skel_view` is hidden in
  compare mode and restored by `_back_to_single_view`).
- GUI compare end-to-end on dance_street: 24.7 s, GUI idle 85 MB, peak 286 MB
  (includes worker), highlight frames for mediapipe [149, 204, 227, 235, 236],
  rtmpose [229, 230, 235, 236, 237]; screenshots copied to
  `docs/screenshots/09_compare_real_clip.png`, `10_compare_real_highlight.png`,
  `11_compare_real_table.png` (working copies in `tmp/step1/gui/`).
- GUI vs CLI mismatch found and fixed: the GUI "Smoothness 3" preset mapped to
  savgol window 7 while the CLI default config now uses window 5, so the GUI
  compare table showed fit 2.43 / max step 23.5 (rtmpose 53.2, 3 frames > 50)
  instead of 2.46 / 18.9 / 36.2.  `SMOOTH_PRESETS[3]` is now window 5 (the
  CLI default); GUI and CLI compare numbers match after the change.
- Default backend is still MediaPipe (label "provisional default (real-clip
  compare: 1 clip)") until the user has seen the side-by-side preview and
  several real clips exist (only 1 now).

## PyTorch removal — no PyTorch in the project (correction)

- The user rule is "No PyTorch or CUDA at runtime. ONNX Runtime only."
  Step 2 had kept a 761 MB dev venv (`scripts/dev/.venv`, `torch==2.16.0+cpu`)
  plus cloned repos and checkpoints under `scripts/dev/` to convert the two
  lifter checkpoints to ONNX. That was over the line: PyTorch was present in
  the project's own tree.
- Removed: `scripts/dev/.venv/` (761 MB), `scripts/dev/MotionBERT/`,
  `scripts/dev/VideoPose3D/`, `scripts/dev/models/` (checkpoints).
  The exported ONNX graphs in `models/` stay — the runtime loads them only
  through ONNX Runtime / OpenVINO runtime.
- `scripts/download_models.py --only lifter` no longer downloads checkpoints
  or prints an export command; it only checks the ONNX files exist.
  `scripts/dev/README.md` is now a short conversion note, no install/export
  instructions. README/MODELS.md/config comment updated.
- Verified: system Python has no `torch` module (`pip show torch` -> not
  found, `importlib.util.find_spec('torch')` -> None), no `import torch` in
  `mocap/`, `tests/`, `scripts/` (outside the two reference scripts) or
  `pyproject.toml`; only the two reference scripts in `scripts/dev/` mention
  it and they are never imported or executed by the app.

## Real clip run — dance_street.mp4 (Gate 2 re-measure)

- The user put the first real clip in `samples/real/dance_street.mp4`
  (1080x1920 portrait, 25 fps, 381 source frames / 15.2 s, H.264; resampled to
  30 fps -> 457 frames of 540x960). `samples/real/` is no longer empty, so the
  startup warning is gone.
- **Bug fixed: `TypeError: QualityWarning.__init__() missing 2 required
  keyword-only arguments: 'missing_frames' and 'total_frames'`** in
  `export_bvh` whenever the approximate root motion emitted a "Camera may be
  moving" warning. `QualityWarning` now defaults `missing_frames=0,
  total_frames=0`; `tests/test_pipeline.py` has two regression tests
  (`test_quality_warning_can_be_created_with_message_only`,
  `test_export_bvh_appends_root_motion_warning`). The CLI, the GUI worker job
  and `mocap compare` all run the real clip after the fix.
- One bad job file was left in the folder by the failed GUI run
  (`samples/real/dance_street.job.json`, plus a stale
  `dance_street.kp2d.npz`); both were removed after verification.
- `mocap bench samples/real/dance_street.mp4` (MediaPipe): 540x960 @ 30 fps,
  457 frames, wall 6.83 s, pose 4.79 s (95.4 FPS), peak RSS 303 MB.
- `mocap compare samples/real/dance_street.mp4` (report in
  `compare_report.md`/`compare_report.json`):

| Metric | MediaPipe | RTMPose + MotionBERT-Lite |
| --- | --- | --- |
| Detection rate | 457/457 | 457/457 |
| 2D jitter raw / after cleanup (% body / frame^2) | 1.279 / 0.611 | 1.617 / 0.647 |
| 3D jitter raw / after cleanup+smooth (% 3D extent / frame^2) | 1.994 / 0.289 | 0.444 / 0.121 |
| Bone-length CV raw (mean / max) | 0.089 / 0.411 | 0.111 / 0.274 |
| Bone-length CV after cleanup+smooth (mean / max) | 0.113 / 0.818 | 0.101 / 0.261 |
| Fit error (cm, FK round-trip, not accuracy) | 2.43 | 3.00 |
| Stretch ratio | 0.998 | 1.008 |
| Max BVH rotation step (deg/frame) | 23.5 | 54.1 |
| Frames with rotation step > 50 / > 60 deg | 0 / 0 | 8 / 0 |
| Rotation steps checked (frames) | 457 | 457 |
| Model load (s) | 0.60 | 0.45 |
| Pose stage (s) | 4.71 | 9.59 |
| Lifter window time | - | 1.21 s (OpenVINO GPU, 3 windows) |
| Wall time (s) | 6.75 | 14.05 |
| Pose FPS | 97.0 | 47.6 |
| Peak RAM (MB) | 304 | 321 |
| Cleanup outlier / filled joint-frames | 307 / 1323 (3 long gaps) | 345 / 345 (0 long gaps) |
| Warnings | Camera may be moving: apparent body size changes by 14% | Camera may be moving: apparent body size changes by 20% |

- Measurements on the real clip differ from the synthetic cartoon in useful
  ways: RTMPose's 2D jitter is close to MediaPipe's on real footage (1.62 vs
  1.28 raw) rather than 3.5x worse; the lifter's 3D is much smoother (3D
  jitter 0.121 vs 0.289 after cleanup) and its bone-length mean CV is lower
  (0.101 vs 0.113), but it produces 8 frames with a local rotation step over
  50 deg (max 54.1 deg) where MediaPipe has none; MediaPipe has a few severe
  outlier frames (bone-length max CV 0.818 after cleanup); both flag apparent
  camera motion (14% / 20% body-size drift) so root motion on this clip is
  approximate and may be wrong. Lifter bone-length outliers (532 joint-frames
  in 217 frames) are concentrated in heels/toes and elbows/wrists (pinhole
  attachments).
- Recommendation: **MediaPipe stays the default — PROVISIONAL (one real clip
  + synthetic)**; re-measure on more clips from `samples/real/` before a
  production default.

## M3 — Temporal 3D lifter for the RTMPose path (Gate 2)

### Models and export (dev-only PyTorch)
- Two H36M-17 temporal models, exported to ONNX with PyTorch 2.16.0+cpu in an
  isolated dev venv (`scripts/dev/.venv`, `scripts/dev/README.md`); PyTorch is
  never imported by the app:
  - `models/motionbert_lite_h36m.onnx` (64.3 MB) from the official
    MotionBERT-Lite H36M checkpoint
    (`walterzhu/MotionBERT .../FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin`),
    DSTformer dim_feat 256 / depth 5 / heads 8 / dim_rep 512 / 17 joints /
    maxlen 243, input `motion_2d` [B, 243, 17, 3] (x, y, conf), output
    [B, 243, 17, 3], opset 17, batch/frames dynamic.
  - `models/videopose3d_h36m.onnx` (67.8 MB) from the official VideoPose3D CPN
    checkpoint (`pretrained_h36m_cpn.bin`, epoch 80), `TemporalModel(17, 2, 17,
    [3,3,3,3,3], causal=False, channels=1024)`; input `pose_2d`
    [B, T_in, 17, 2] with T_in = 243 + 2*121 = 485 (valid convs), output
    [B, 243, 17, 3].
- MotionBERT-Lite's ONNX graph was re-exported with a 243-frame window to match
  its `maxlen=243` (an 81-frame export was tried first).
- Licences: both code bases MIT; both checkpoints trained on Human3.6M ->
  **research-only weights**. Flagged in `MODELS.md`, `mocap/config.yaml`
  (`pose2d.lifter.research_only: true`), `mocap/licenses.py` and the GUI About
  box ("RESEARCH ONLY (Human3.6M)").
- `python scripts/download_models.py --only lifter` verifies the two ONNX
  files exist; if missing it downloads the official checkpoints into
  `scripts/dev/models/` and prints the dev export command.

### Runtime (ONNX Runtime + OpenVINO runtime, no PyTorch, no CUDA)
- `mocap/runtime/ov_session.py`: direct OpenVINO runtime (`openvino` 2026.5.1
  Python API, `Core().compile_model(..., "GPU" | "CPU")`, cache dir
  `%APPDATA%/LightMocap/ov_cache`). `onnxruntime-openvino` was tried and
  abandoned: its provider DLL fails to load on this machine ("specified
  procedure could not be found").
- `mocap/runtime/onnx_shape.py`: minimal pure-Python protobuf walker reading
  the declared input shapes from the ONNX graph (OpenVINO's GPU plugin
  reported compiled ports as fully dynamic; VideoPose3D's valid-conv padding
  needs the static shape). No `onnx` package dependency at runtime.
- `mocap/runtime/provider_bench.py`: order OpenVINO GPU -> OpenVINO CPU ->
  ONNX Runtime CPU. `provider: auto` benchmarks every candidate once per model
  (warm-up + 2 runs of a shape-correct dummy input: [1,243,17,3] for
  MotionBERT, [1,485,17,2] for VideoPose3D), picks the fastest, caches the
  choice keyed by model name/size/mtime, kind, threads and runtime versions
  (`%APPDATA%/LightMocap/provider_cache.json`, `_BENCH_VERSION` in the key)
  and uses the cached provider first on later runs. Any failure (import, GPU
  plugin, graph support) falls through to the next candidate; explicit
  providers also fall back; only an all-fail situation raises.
  - Bug found and fixed during integration: the first version returned the
    first *working* candidate instead of the fastest, which would have sent
    VideoPose3D to OpenVINO GPU (85-478 ms) instead of ORT CPU (~42-56 ms).
    Also corrected the VideoPose3D benchmark dummy from 245 to 485 frames
    (245 frames produce only 3 output frames and understated cost).
  - Measured benchmark (i5-12400, 4 threads): MotionBERT-Lite openvino_gpu
    380.6 ms, openvino_cpu 515.7 ms, cpu (ORT) 717.4 ms -> auto picks
    openvino_gpu. VideoPose3D openvino_gpu 84.8 ms, openvino_cpu 486.1 ms,
    cpu (ORT) 56.4 ms (auto run 41.7 ms) -> auto picks cpu.
  - `onnxruntime` 1.32 on this machine exposes only
    `AzureExecutionProvider` and `CPUExecutionProvider`; there is no ORT
    OpenVINO provider available.

### Lifter (`mocap/skeleton/lifter.py`)
- Input 2D: native Halpe-26 keypoints from RTMPose mapped with
  `halpe_to_h36m` (MotionBERT's `halpe2h36m` mapping: pelvis=Halpe 19,
  spine=mid(neck, hip), thorax=neck, head_top=17, head=nose, ...), cleaned with
  the same 2D cleanup as the unified stream; if the native stream is absent
  (e.g. stub backends) the unified 24-joint 2D is mapped with
  `unified_to_h36m`.
- `normalize_window` implements MotionBERT's crop-scale normalisation (bounding
  box of visible joints -> square [-1, 1]): 3 channels (x, y, conf) for
  MotionBERT, 2 channels (x, y) for VideoPose3D. Feeding 3 channels to
  VideoPose3D fails in OpenVINO ("model input [?,?,17,2] vs tensor
  [1,485,17,3]").
- Windowed inference: `_windows(T, W, stride)` with default W=243, stride=121
  (50% overlap, configurable `window`/`stride`), cosine blending on the
  overlap sides (`_cosine_weights`, quarter-window ramps; edge weights are 0
  at a blended boundary and the accumulator is clamped by 1e-6). Clips
  shorter than W are edge-padded; MotionBERT gets a fixed W-frame input.
  VideoPose3D gets a fixed W + 2*121 input window shifted to cover the clip
  and the matching slice of its 243-frame output is taken.
- Axis convention: H36M model output is x right, y DOWN (image convention),
  z away from camera - the same convention as the pipeline's camera space and
  `lift_2d`, so **no axis flip** is applied. (A first version flipped y,
  assuming y-up; the probe showed the head at negative y and the feet from
  `lift_2d` on the opposite sign, producing a bogus 1.41 m ankle->toe bone.
  Fixed by keeping y-down: ankle->toe is now ~0.04-0.05 m.)
- H36M-17 has no feet/hands: heels, toes, `hand_l`, `hand_r` are attached to
  the model's parent joint (ankle / wrist) using
  `out[parent] + s * (lift[j] - lift[parent])`, where `lift` is `lift_2d` on
  the unified 2D with validity = finite keypoints (the cleaned confidence is 0
  for filled gaps) and `s` is the median ratio of the pinhole body span
  (pelvis->head_top) to the model span, clamped to [0.05, 5]. Root moved to
  the origin. Lifter report: lifter, provider, backend, windows, window,
  input_shape, time_s, scale.
- Pipeline (`mocap/pipeline.py`): RTMPose 2D-only path uses the lifter when
  `pose2d.lifter.enabled` (default true) or `backend_name == "rtmpose_lifter"`;
  `kind: motionbert_lite | videopose3d`, `kind: pinhole` or `enabled: false`
  keeps the old lift. A lifter failure (missing model, provider failure) adds
  a warning ("3D lifter '...' unavailable (...); used the pinhole lift
  instead.") and falls back to `lift_2d`, never failing the run. The lifted 3D
  now goes through the same 3D cleanup as 3D backends (gap fill + One Euro
  with all-valid mask); `res.raw_positions3d` is the lifted 3D before that
  cleanup and `res.lifter_report` holds the report; `res.backend` becomes
  `rtmpose+<kind>`. `FramePose` and `RTMPoseBackend` now carry the native
  Halpe-26 2D (`raw_keypoints2d`, `raw_confidence`).
- Config defaults: `pose2d.lifter = {enabled: true, kind: motionbert_lite,
  provider: auto, window: 243, stride: 121, model:
  models/motionbert_lite_h36m.onnx, videopose3d_model:
  models/videopose3d_h36m.onnx, research_only: true}`. The pinhole lift is
  kept for fallback and for the "RTMPose + pinhole lift (legacy M2)" GUI
  entry.
- M4 (foot-contact / ground-plane) is NOT in this step; feet/hand bones stay
  the weak spot (toe bone CV ~0.5-0.6 raw; 381 bone-length outlier joint-frames
  in 108 frames on the synthetic clip vs 43/17 for MediaPipe).

### GUI and compare updates
- Backend combo: "MediaPipe", "RTMPose + pinhole lift (legacy M2)", "RTMPose +
  3D lifter (M3)" -> config `pose2d.backend` = mediapipe/rtmpose and
  `pose2d.lifter.enabled` false/true (pinhole/lifter); lifter provider combo
  maps to `pose2d.lifter.provider`. About box lists the research-only warning.
- Worker metrics include `lifter` (kind/provider/windows/time/scale) and the
  log line shows `lifter motionbert_lite (openvino_gpu, 0.40 s)`.
- `mocap compare` default backends are now `mediapipe,rtmpose_lifter`; the
  report/table gained 3D jitter (raw and after cleanup/smooth), fit/stretch,
  max BVH rotation step and counts of frames with local rotation step > 50 /
  60 / 90 deg (`rotation_step_stats`, fixed to call `parse_bvh(path)`), lifter
  provider; GUI compare table gained the same rows and the "water time" typo
  was fixed. `compare` metrics `raw_positions3d` for the RTMPose path is now
  the lifted 3D before 3D cleanup.
- `tests/test_lifter.py` (16 tests): Halpe-26 mapping, unified mapping,
  normalisation modes, window coverage, cosine weights, MotionBERT and
  VideoPose3D fake-session input shapes/window offsets, lift scale + missing
  joint attachment, provider auto benchmark/caching, GPU -> OpenVINO CPU ->
  ORT CPU fallback, all-fail error, pipeline fallback when the lifter model is
  missing, pipeline using the lifter, 3D jitter + rotation stats on a tiny
  BVH, research-only licence flags. Full suite: **92 passed in 37 s**
  (pytest, QT_QPA_PLATFORM=offscreen).

### Gate 2 measurements — PROVISIONAL (synthetic clip only)
Clip: `samples/synthetic_walk.mp4` (180 frames, 640x720, 30 fps); no real clip
in `samples/real/` yet (`mocap bench` and GUI warn; all numbers provisional).
`python -m mocap.compare samples/synthetic_walk.mp4`:

| Metric | MediaPipe | RTMPose + MotionBERT-Lite |
| --- | --- | --- |
| Detection rate | 180/180 | 180/180 |
| 2D jitter raw (% body height / frame^2) | 2.941 | 10.417 |
| 2D jitter after cleanup | 0.591 | 1.686 |
| 3D jitter raw (% 3D body extent / frame^2) | 3.318 | 1.454 |
| 3D jitter after cleanup/smooth | 0.442 | 0.255 |
| Bone-length CV raw (mean / max) | 0.059 / 0.176 | 0.179 / 0.589 |
| Bone-length CV after cleanup+smooth (mean / max) | 0.039 / 0.121 | 0.115 / 0.399 |
| Fit error (cm, FK round-trip, not accuracy) | 1.29 | 2.15 |
| Stretch ratio | 0.994 | 1.007 |
| Max BVH rotation step (deg/frame) | 55.9 | 26.3 |
| Frames with rotation step > 50 deg | 3 | 0 |
| Rotation steps checked (frames) | 180 | 180 |
| Model load (s) | 0.62 | 0.51 |
| Pose stage (s) | 1.77 | 3.31 |
| Lifter window time (180 frames) | - | 0.40 (OpenVINO GPU, 1 window) |
| Wall time (s) | 3.70 | 6.90 |
| Pose FPS | 101.6 | 54.3 |
| Peak RAM (MB) | 216 | 234 |
| Cleanup outlier / filled joint-frames | 113 / 485 | 637 / 655 |

VideoPose3D variant through the same pipeline (`kind: videopose3d`, provider
openvino_cpu forced for the probe): input [1,485,17,2], 0.56 s for the 180
frames, fit 4.85 cm, stretch 0.987, backend `rtmpose+videopose3d`, no
warnings. On auto it would pick ORT CPU.

Pinhole (legacy M2) on the same clip: fit 4.02 cm, stretch 1.071, bone-length
CV raw 0.320 -> the lifter improves 3D consistency clearly, while RTMPose 2D
jitter stays at 10.4 vs 2.9 for MediaPipe.

GUI offscreen run with "RTMPose + 3D lifter (M3)" (`scripts/gui_smoke.py
--backend rtmpose_lifter`): run 8.6 s; GUI process RSS idle 85 MB, peak
120 MB; worker peak 234 MB; exported BVH plays back 180 frames; quality panel
shows 381 bone-length outlier joint-frames in 108 frames (mostly hands/feet/
head_top/l_elbow from the pinhole attachments), max rotation step 26.3 deg at
frame 115, fit 2.15 cm, stretch 1.007, root range x 0.10 / z 0.06 m, drift
1.5%, no warnings. Screenshots `docs/screenshots/` regenerated with the new
labels/table.

### Recommendation — PROVISIONAL (synthetic only)
MediaPipe stays the default: faster (101.6 vs 54.3 pose FPS, 3.7 vs 6.9 s
wall), lower RAM (216 vs 234 MB), much lower 2D jitter, lower fit error and
native 3D. RTMPose + MotionBERT-Lite gives a smoother 3D trajectory and a
cleaner BVH (3D jitter 0.255 vs 0.442 after cleanup; 0 frames above 50 deg
rotation step vs 3; bone-length consistency) and is the better RTMPose 3D
source than the pinhole lift, but its 2D is noisier, its non-H36M joints
(feet/hands) come from the pinhole lift, and its weights are research-only.
Neither has been measured on a real clip. Next: drop a real clip into
`samples/real/`, rerun `mocap compare`, then M4 foot-contact/ground-plane
constraints.

## M2.5 — Desktop GUI (PySide6, software rendered)

### Real clip handling (Step 0)
- `samples/real/` is the user's inbox (with `samples/real/README.md`). The
  workspace still has no real clip, so every number and recommendation
  remains **PROVISIONAL (synthetic only)**.
- `mocap/real_clips.py::startup_check` lists clips in `samples/real/` and
  warns when it is empty. Wired into `mocap bench` (stderr warning) and the
  GUI startup check (log + warning list + status bar).
- README and this file now mark the MediaPipe-vs-RTMPose recommendation as
  PROVISIONAL (synthetic only).

### GUI architecture
- PySide6 (PySide6-Essentials 6.12.1, `[gui]` extra), no OpenGL/pyqtgraph:
  the 3D view is a QPainter widget (`mocap/gui/skeleton3d.py`) with orbit
  (left drag), pan (right drag), zoom (wheel), floor grid, axes triad and root
  trail; the video pane is a QLabel with a pixmap. Qt platform "windows" on a
  normal desktop; the offscreen tests use QT_QPA_PLATFORM=offscreen (+
  QT_QPA_FONTDIR=C:\Windows\Fonts to render text in headless screenshots, Qt
  no longer ships fonts).
- Entry points: `python -m mocap.gui` and `mocap-gui` (`mocap/gui/app.py`).
  PyInstaller one-folder build script `scripts/build_gui_windows.ps1` +
  `scripts/gui_entry.py` (worker = same exe with `--worker`); not run here.
- Worker process: `mocap/gui/worker.py` (`python -m mocap.gui.worker --job
  <json>`) started via QProcess; messages are JSON lines prefixed `@@MSG`.
  Same functions as the CLI (`run_pipeline`, `export_bvh`, `compare_clip`).
  Cancel = kill the worker process. Crash/OOM -> readable `QMessageBox` and
  the GUI stays alive. Errors in the dialog are shown from a queued timer
  (opening a modal box inside the QProcess signal handler re-entered signal
  delivery and hung the error test).
- `run_pipeline` / `export_bvh` gained an optional `stage(name, fraction)`
  callback (decode, detect, pose, cleanup, fit, export) and `output.fps: null`
  now means "keep the clip's fps"; `export.bvh.write_bvh` gained
  `axis_convention` ("Z-up" rotates the root -90 deg about X).
- Settings: `%APPDATA%\LightMocap\gui_settings.json`; every control maps to
  config.yaml keys (`mocap/gui/settings.py::apply_settings`). Smoothness
  slider 1..5 -> One Euro min_cutoff [4,2,1,0.5,0.25], beta [0.2,0.1,0.05,
  0.02,0.01], savgol window [3,5,7,9,13]; slider 3 = the CLI default.
- Preview: video pane draws the cleaned 2D keypoints saved by the worker
  (`<name>.kp2d.npz`, green >= 0.3 confidence, red below); the skeleton pane
  plays the exported BVH read back with `parse_bvh` + new `fk_from_parsed`
  (same FK convention as the writer) so what is shown is what was exported.
  If `output.fps` differs from the analysis rate the skeleton is linearly
  resampled onto the timeline for display only.
- Quality panel: detection rate/gaps, bone-length-flagged joint-frames
  (`smooth_bone_outliers` report now also returns `flagged_frames`),
  max rotation step from the BVH (`rotation_steps_deg`), fit error, cleanup
  stats, approximate root range/drift, `result.warnings`, problem frames
  (bone-length flags, zero-detection frames, frames at the 59 deg step cap)
  as red ticks with prev/next jump.
- Diagnostics zip: settings.json, metrics.json, log.txt, environment.txt,
  README.txt and 6 side-by-side PNGs (video+keypoints | skeleton) including
  the worst frames, rendered offscreen via `QWidget.grab(QRect)`.
- Batch queue: per-item status pending/running/done/error/cancelled; runs
  items sequentially in the worker.
- Tests: `tests/test_gui.py` (pytest-qt, offscreen) - open video metadata, run
  on the synthetic clip through the worker (180/180 frames, BVH written,
  quality panel filled, diagnostics zip with 6 PNGs), cancel mid-run, error
  dialog on a bad file and on a person-less clip (NoPersonError from the
  worker), settings round-trip + config mapping, batch queue, compare table.
  All 8 pass.

### GUI measurements (offscreen smoke run, synthetic_walk.mp4, 180 frames)
- GUI process RSS: idle ~85 MB, peak ~120 MB during a run and playback (the
  budget was < 300 MB).
- Worker process peak RSS (reported by the run): 216 MB (MediaPipe full).
- Run wall time ~5.2 s including worker start; screenshots in
  `docs/screenshots/`.

## M2 — RTMPose, 2D cleanup, mocap compare (Gate 2)

### After Gate 1: three corrections
- **Correction 1 (re-run Gate 1 on the user's real clip):** the real clip
  is NOT in this workspace (searched the project, attachments store, temp
  dirs and `Light_Mocap.zip`: only the old looped-still samples and the
  generated synthetic clip exist). The Gate 1 re-run is therefore still done
  on `samples/synthetic_walk.mp4`: 180/180 detected, FK round-trip error
  1.29 cm mean (MediaPipe, after correction 2), preview
  `samples/synthetic_walk_preview.mp4`. NOTE: the round-trip error measures
  how closely the fitted FK skeleton reproduces the detector's own 3D
  landmarks; it is NOT accuracy against ground truth. Re-run with the real
  clip once provided.
- **Correction 2 (rotation glitches):**
  - before: the synthetic BVH had 10 frame pairs with >60 deg max-channel
    steps, 7 pairs >90 deg, max 155.7 deg at frame 70 (thigh collapse from
    noisy landmarks);
  - fix before fitting: `mocap/skeleton/cleanup.py::smooth_bone_outliers` -
    a bone deviating >25% from its clip median marks the child joint missing
    and fills it linearly from neighbours (105 joint-frames flagged on the
    synthetic clip: l_toe 32, l_knee 17, l_heel 17, l_ankle 16, ...);
  - fix after fitting: quaternion-space smoothing
    (`mocap/skeleton/smoothing.py`): Savitzky-Golay on WORLD rotations
    (window 7, polyorder 2), then back to local rotations, then a hard 59
    deg/frame local step cap (`fit._limit_local_steps`); Euler angles are
    never filtered. (Local-space smoothing accumulated error down chains:
    11 cm fit error vs 5.5 cm for world-space on RTMPose.)
  - after: 0 pairs above 60 deg (max 55.9 deg MediaPipe, max 59.0 deg
    RTMPose after the cap), fit 1.29 cm (was 1.70 cm with savgol, 1.28 cm
    without smoothing);
  - regression test: `tests/test_cleanup_smooth.py::
    test_synthetic_clip_no_step_above_60_degrees` (before: >=5 pairs >60 and
    max >90; after: 0 pairs >60, fit < 2.5 cm, >=20 channels with std > 1 deg).
  - final synthetic BVH: 60 of 72 rotation channels have std > 1 deg (max
    18.8 deg), so the clip is alive after cleanup+smoothing; root X/Z range
    0.11 / 0.05 m from the approximate root motion.
- **Correction 3 (cheap root motion):** `mocap/rootmotion.py::
  estimate_root_motion`: root X/Z from the 2D hip (pelvis) position and the
  apparent body scale: pinhole camera with configurable FOV (default 60 deg),
  Z = f * body_height / span_px, X = (u - cx) * Z / f, Y = 0. Heavily
  smoothed (One Euro 0.4 Hz, beta 0.01). On the synthetic clip: root range
  [0.106, 0, 0.067] m, body-size drift 4.5% (below the 12% camera-motion
  warning threshold). `output.root_motion` defaults to true; README marks it
  as approximate; `root_motion.mode: off` disables it; a warning is added to
  `result.warnings` when apparent body size drifts > `camera_motion_warn`.

### RTMPose backend (rtmlib, ONNX Runtime CPU only)
- `mocap/pose2d/rtmpose_backend.py`: RTMPose-m Halpe-26 (model_input_size
  (192, 256) = (width, height)), fallback RTMPose-s when the measured pose
  FPS is below 20 (rerun once, kept if detection count is not worse).
  YOLOX-tiny detector every `det_every` frames (default 10) and on tracking
  loss (scores < 0.3); between detections the box is predicted from the last
  keypoints (padded 15%/10%, aspect matched to the last box, extrapolated by
  box velocity). Keypoints far outside the box are zeroed; keypoints clamped
  to the box.
- Halpe-26 -> 24-joint skeleton mapping in `skeleton.rtmpose_map`
  (pelvis 19; ankles 15/16 with heels 25/22 and toes 24/20; spine/thorax/
  neck derived from shoulders and hips; hand_l/hand_r = wrist + 0.25 *
  forearm because Halpe has no hands).
- **Observed model quirk:** on the synthetic clip RTMPose mirrors the whole
  pose horizontally (left/right labels swapped) for stretches of frames
  (frames 3-7, 9, 34-37, 41-43, 63-66 of the first 80). A mirrored pose is
  internally consistent, so the repair is temporal: the screen-x side of the
  hip line must keep the sign it had in the previous frame; if it flips while
  the body is near the last pose, x is reflected about the body centre
  (`_fix_lr_glitch`). This cut raw 2D jitter from 13.4 to 10.4 and the lifted
  fit error from 9.8 to 4.0 cm on the synthetic clip.
- **2D -> 3D for RTMPose (pinhole lift, approximate):**
  `mocap/skeleton/lifting.py::lift_2d`: body plane at Z0(t) = f * 1.6 m /
  span_px(t) (span = 5-95 percentile of visible joint y), plus a per-bone
  depth offset from foreshortening (sqrt(rest_2d_px^2 - d2_px^2) * scale),
  median-centred. Tried and rejected: plane-only (22 cm fit error), free
  Gauss-Newton bone-length solve (10.6 cm, wrist depth wandering). Latest
  lift gives 4.02 cm fit error, stretch 1.071 on the synthetic clip; the
  body_height_m assumption (1.6 m default) and FOV (60) are the main error
  source. A learned temporal 3D model (M3) replaces this.
- Model downloads: `scripts/download_models.py` now also fetches
  RTMPose-m/s and YOLOX-tiny zips, extracts the .onnx to `models/`, removes
  the zip; `--only mediapipe|rtmpose`. Sources and terms in `MODELS.md`
  (rtmlib/MMPose Apache-2.0; weights trained on COCO + Halpe and the body7
  mixture; HF mirror https://huggingface.co/Tau-J/RTMPose).

### 2D cleanup module (`mocap/cleanup.py`)
- Order: confidence gate (0.3) -> temporal outlier rejection (2D step >
  max(20 px, 3x the joint's median step)) -> cubic gap fill up to 8 frames
  (CubicSpline; longer gaps hold the nearest value and raise `long_gaps`) ->
  One Euro filter (min_cutoff 1.0, beta 0.05), per joint and axis; 3D
  positions of 3D backends get the same gap fill + One Euro with the
  confidence mask. Config block `cleanup:` in `mocap/config.yaml`.
- Runs on the synthetic clip: MediaPipe flagged 366 low-conf joint-frames,
  113 outlier joint-frames, 485 filled (0 long gaps); RTMPose 18 / 637 / 655.

### `mocap compare` (Gate 2 tool)
- Subprocess per backend (clean peak-RSS and model-load separation), report
  written as markdown: detection rate, 2D jitter raw/clean (RMS of the
  second temporal difference of 2D paths, % body height per frame^2),
  bone-length variance raw/post (std/median 3D bone length, mean and max CV),
  per-stage time (model load, pose, decode wait, loop, wall), pose FPS, peak
  RAM, fit error, stretch, cleanup counts.

### Gate 2 numbers (synthetic_walk.mp4, 180 frames, 640x720, 30 fps, CPU)

| Metric | MediaPipe full | RTMPose-m + YOLOX-tiny |
| --- | --- | --- |
| Detection rate | 180/180 | 180/180 |
| 2D jitter raw | 2.94 | 10.42 |
| 2D jitter after cleanup | 0.59 | 1.69 |
| Bone-length CV raw 3D | 0.059 | 0.320 |
| Bone-length CV after cleanup+smooth | 0.039 | 0.183 |
| Fit error (FK round-trip, cm) | 1.29 | 4.02 |
| Stretch ratio | 0.994 | 1.071 |
| Model load (s) | 0.61 | 0.50 |
| Pose stage (s) | 1.73 | 3.45 |
| Pose FPS | 104 | 52 |
| Peak RAM (MB) | 215 | 233 |

- **Recommendation — PROVISIONAL (synthetic only): keep MediaPipe as the
  default**, with these numbers:
  it is ~1.9x faster in pose, uses less RAM, has ~3.5x lower raw 2D jitter,
  and lower fit error (native 3D vs RTMPose's approximate pinhole lift).
  RTMPose stays available as `pose2d.backend: rtmpose` for its 2D model.
- RTMPose-m at 54 FPS is above the 20 FPS threshold, so the RTMPose-s
  fallback did not run on this clip.
- No real-clip numbers yet (clip not provided in the workspace).
  `samples/real/` is the inbox for the user's clip; `mocap bench` and the GUI
  check it at startup and warn while it is empty. All recommendations stay
  PROVISIONAL (synthetic only) until measured on a clip from that folder.

## M1.5 — BVH with real joint rotations (Gate 1)

### What was wrong in M1 (measured)
- M1 exported a 17-joint skeleton with zero rotation channels (all constant)
  and only root translation; the BVH had 54 channels and no motion.
- `samples/walk_6s.mp4` is a looped crop of a single still image (no motion),
  so it could not prove anything but speed. Kept for speed tests only, moved
  static exports to `samples/static_for_speed_only/` (walk_6s.bvh,
  walk_6s_rot.bvh, walk_6s_preview_static.mp4).
- New synthetic moving clip `samples/synthetic_walk.mp4` (180 frames, 640x720,
  30 fps; a shaded figure walking in place with arm swings and leg lifts;
  generator `scripts/make_synthetic_clip.py`). MediaPipe detects a person in
  180/180 frames and the 3D joints move (max displacement 0.73 m from frame 0,
  mean 0.23 m). A flat stick figure was NOT detected by MediaPipe - the figure
  needs a human-like silhouette.
- Control measurement: fitting a static hold (frame 0 repeated 180x) gives 0
  varying channels and 0 deg jumps; the moving clip gives 65-67 of 72 channels
  with std > 1 deg (test threshold: >= 20 channels with std > 0.5 deg plus a
  round-trip error bound, so pure detector jitter would not count as motion
  unless it also lowers the fit accuracy). Test file
  `tests/test_motion_regression.py`.

### Skeleton (24 joints, hand-defined, no SMPL weights)
- Joints: pelvis (root), r_hip, r_knee, r_ankle, r_heel, r_toe, l_hip, l_knee,
  l_ankle, l_heel, l_toe, spine, thorax, neck, head, l_shoulder, l_elbow,
  l_wrist, r_shoulder, r_elbow, r_wrist, hand_l, hand_r, head_top.
  Heel/toe from MediaPipe landmarks 29-32 (was missing in the 17-joint M1
  skeleton). `hand_l/hand_r` and `head_top` are weak (no source landmark).
- BVH channel order: **ZXY** (`R = Rz @ Rx @ Ry`, first letter outermost),
  declared in `mocap/config.yaml` (`skeleton.channels`) and repeated in every
  JOINT's CHANNELS line. 3 rotation channels per joint, root has 3 position
  channels first. Every leaf gets an End Site. Offsets parent-relative.
- World axes: pipeline converts MediaPipe camera space (x right, y down) to
  world **y up** ONCE in `run_pipeline` using `skeleton.world_axes: [0, -1, -2]`.
  The z sign is a convention: with `[0, -1, 2]` the fitted body lay horizontal
  (head 0.6 m behind the pelvis) and the preview looked mirrored; `[0, -1, -2]`
  gives an upright, front-facing figure. Measured on the synthetic clip; the
  regression test `test_3d_joints_match_detected_2d_layout` fails if the body
  is not upright (head above pelvis).

### Rotation fit (first version of the M5 IK stage)
- Rest pose: median bone length over the clip per bone (no stretching) +
  frame-0 bone directions. `FitResult.stretch_ratio` reports measured/rest
  length (1.000 = no stretch).
- Root (pelvis): rigid frame from pelvis->thorax (V1) and the hip line (V2);
  degenerate frames fall back to a swing of the previous rotation.
- Other joints: minimal swing from the rest bone direction to the measured
  bone direction (exact), then twist from branch vectors (shoulder line for
  the thorax; knee/elbow bend-plane normals for knees/elbows). A limb that is
  straight has no bend-plane normal -> swing only.
- FK convention (shared by fitter, writer, reader and preview):
  `pos[j] = pos[parent] + world[j] @ offset[j]`, `world[j] = world[parent] @
  local[j]`. NOTE: this is the "child world = parent world @ local" form, and
  the offset is rotated by world[j]. Blender's BVH importer reads offsets the
  same way (joint's own rotation applied to its offset).
- Euler angles per joint converted with `matrix_to_euler` (ZXY), unwrapped:
  only a >pi step that is closer to a 2pi shift than to its raw value is
  corrected; genuine ~pi steps near gimbal lock are kept (no 2pi jumps).
- Root translation: the measured root path is written to the root position
  channels (`output.root_motion: true`). MediaPipe world landmarks are
  hip-centred, so with the current backend the root path is zero; the channel
  plumbing is in place for a backend with global translation (M2+).
- One frame per source frame is written (180 motion rows for 180 frames). A
  keyframe-with-linear-interpolation writer is NOT implemented; the keyframes
  config flag is accepted but not used. Not needed for BVH correctness.

### Measurements on `samples/synthetic_walk.mp4` (180 frames)
- Run wall 3.8 s (pose 1.7 s, ~105 pose FPS), peak RAM 215 MB.
- Exported BVH: 24 joints, 72 channels, 180 frames at 30 fps; 65 of 72
  channels vary (std > 1 deg). Max frame-to-frame Euler step 155 deg (a fast
  leg swing); 11 (frame, joint) pairs with a >95 deg step, all at l_knee /
  l_ankle (frames 6, 7, 10, 69, 70, 130). At frame 70 the measured left
  thigh shrinks to 0.12 m (median 0.33 m) - MediaPipe world-landmark depth
  noise on the lifted leg - so the bone direction flips by 155 deg and the
  ~180 deg Euler change is a genuine representation of that flip, not a 2pi
  unwrap artefact. M2's One Euro filter should smooth such spikes; record
  the result there.
- Fit round-trip (fitted FK vs target 3D joints, whole clip, all joints):
  **mean 1.73 cm**, stretch ratio 0.986 (target bones vary by ~1.4% across
  frames because MediaPipe world landmarks are noisy; the skeleton is fitted
  to the median lengths). With the earlier y-flip-only axes the error was
  3.16 cm and the per-joint errors were largest at the feet (heel/toe
  6-8 cm); after the axis fix the whole-body error dropped to 1.73 cm.
- Test: pure synthetic motion with exactly consistent bone lengths fits to
  0.000 cm mean (tests/test_fit.py, tests/test_bvh_roundtrip.py).
- BVH written from the fitted motion, re-read with own reader, FK rebuilt
  (joints matched by name, file rows are in depth-first hierarchy order, not
  config order): mean 1.728 cm vs the target positions on the detector output
  (identical to the in-memory fit error: the file adds no error), and
  < 1e-6 cm on synthetic motion with exactly consistent bone lengths
  (tests/test_bvh_roundtrip.py).
- The old static clip (walk_6s.mp4) with the new fitter: 0.37 cm mean error,
  stretch 1.001 (one pose repeated).

### Gate 1 outputs
- Preview: `samples/synthetic_walk_preview.mp4` (video left, fitted skeleton
  right, 180 frames); covers `samples/synthetic_walk_preview_f0.png`,
  `_f45.png`, `_f90.png`. Static sample: `samples/walk_6s_preview_static.mp4`.
- BVH: `samples/synthetic_walk.bvh` (24 joints, 180 frames, 30 fps).
- Blender import: File > Import > Motion Capture (.bvh) ... (or drag the .bvh
  into the viewport; enable the "Motion Capture" add-on if needed, it ships
  enabled). In the import dialog set Orientation = Y, Scale = 1.0 (offsets are
  metres), Frame Rate = 30, "Start frame" 0. The figure faces -Y in Blender
  (BVH y-up); rotate the armature 90 deg about X if you want Z-up. Press
  Space to play: hips/arms/legs visibly move; the root curve stays at the
  origin with MediaPipe world landmarks.

### Decisions / limits recorded during Gate 1
- MediaPipe world landmarks are noisy per frame (bone lengths ~1.4% stdev);
  the median-length rest pose removes the jitter but costs the 1.73 cm FK
  error. M2's cleanup (One Euro filter) should reduce it.
- The synthetic clip is a mannequin: it validates the motion machinery, not
  real-world accuracy. Real-clip accuracy is pending a real moving-person clip
  and the RTMPose comparison (M2 / Gate 2).

## M1 — 2026-12-18

### Environment
- Target machine: i5-12400 (6C/12T), 16 GB RAM, no CUDA. Verified: 12 logical
  CPUs reported by the OS.
- Python 3.12.4 (the plan said 3.11; 3.12 is the only interpreter installed).
  All chosen libraries support 3.12.
- Installed: numpy 2.4.4, opencv-python 5.1.0.95, mediapipe 1.4.0,
  onnxruntime 1.32.0, scipy 1.17.1, PyYAML 6.0.3, psutil 7.2.2.
  Installed pytest 9.2.0 (dev only).

### MediaPipe 1.x API
- `mediapipe 1.4.0` has **no `mp.solutions`** (legacy API removed). M1 uses
  the Tasks API: `PoseLandmarker` in `VIDEO` mode with a `.task` bundle.
- Model: `pose_landmarker_full` float16 (~9.4 MB) from
  `storage.googleapis.com/mediapipe-models`. `lite` also downloaded and
  measured but not bundled in `config.yaml`.
- Why `full`: at 540x694, full = 10.3 ms/frame vs lite = 8.3 ms (+24%);
  the 2D skeletons differ by 12.4 px mean / 78 px max (different fitting, not
  noise), so accuracy wins. `heavy` (30 MB) was not measured.
- MediaPipe `close()` joins a worker thread and costs ~1.0 s per process; the
  backend drops the reference instead (the process is exiting anyway). Exit
  still takes a few seconds unfiltered; upstream INFO logs come from C++.

### 2D landmarks -> unified skeleton
- Output skeleton = 17-joint H36M-like list in `mocap/config.yaml`, parents
  before children, root = pelvis at index 0.
- MediaPipe supplies 33 landmarks; `skeleton.mediapipe_map` maps them.
  Derived joints: pelvis = mid(hips), thorax = mid(shoulders), head = mid(ears),
  nose = landmark 0, spine = mid(hips) + 0.25 * (mid(shoulders) - mid(hips)).
- Confidence = MediaPipe `visibility`; < `min_visibility` (0.5) is set to 0.
- 3D source: `pose_world_landmarks` (metres, hip-centred, MediaPipe camera
  space: x right, y down, z into the scene). Re-rooting done in the pipeline.
  If a backend has no world landmarks, `_unproject` approximates 3D from 2D
  with a 50-degree FOV pinhole and a 1.7 m body span (rough; fallback only).

### Stage 1 (video reader)
- OpenCV `VideoCapture`, streaming, one decoded frame at a time.
- Producer/consumer: `BoundedQueue(queue_size=8)`; the producer thread blocks
  when full, so at most 8 frames are in flight (tested).
- Rotation: OpenCV reports `CAP_PROP_ORIENTATION_META` as **CCW degrees
  needed to display** (ffmpeg `-display_rotation 90` -> OpenCV 270); mapping
  is `90 -> ROTATE_90_COUNTERCLOCKWISE`, `270 -> ROTATE_90_CLOCKWISE`. Auto
  rotation is disabled (`CAP_PROP_ORIENTATION_AUTO = 0`) so it is never
  applied twice. Verified: `walk_6s_rot.mov` (display rotation 90, 540x694 raw)
  produces frames identical to the unrotated clip; BVH root rows byte-equal.
- Downscale: long side <= `video.max_side` (960), INTER_AREA.
- VFR: every frame gets timestamp `index / source_fps`; if the source rate
  differs from `video.constant_fps` (default 30), frames are duplicated/dropped
  onto the constant-rate timeline, and the tail is padded to
  `duration * target_fps` (an exact 10 -> 20 fps clip would otherwise be 39
  frames, not 40). Per-frame PTS is not read (OpenCV has no reliable VFR
  PTS); shortcut: a truly irregular-timestamp clip is resampled by index, not
  by real PTS. Upgrade: PyAV PTS when a VFR clip is reported wrong.
- Output timeline: when `constant_fps` is set, the BVH frame time is
  `1 / constant_fps` (default 30) even if the source is 25/60 fps. M1 keeps
  this simple (frame duplication, not optical-flow interpolation).

### Output (BVH)
- Root-relative motion: positions already have the root at zero
  (`output.root_motion: false`), rotations are zero in M1, every joint has an
  empty End Site, offsets from frame 0. M5 adds fitted rotations.

### Error handling / quality
- Hard errors (exit 1): no person at all (`No person detected`), memory
  limit, missing model (with the setup command), unreadable codec file
  (exit 2 if the file is missing).
- Soft: frames without a confident detection repeat the nearest detected
  pose; a `QualityWarning` is attached to the result and printed as
  `warning: ...`. Under 50% detection the message says "No person in most
  of the clip"; under 90% "Low confidence"; else a count.
  Rationale: MediaPipe drops ~17% of frames on the rotated sample, and the
  requirements say to degrade instead of crashing.
- MemoryGuard polls RSS every 10 frames; `MemoryLimitError` is raised before
  the 3.5 GB default limit (hard rule: 4 GB budget).

### Measurements (this machine, CPU only, 4 threads)
- `walk_6s.mp4` (540x694, 180 frames, 6 s): wall 3.5 s, pose 1.8 s (~98-105
  FPS), model load 0.7 s, peak RSS 216 MB. (Source = frame 0 of the MMPose
  demo video cropped and re-encoded to 30 fps; a static image, so this
  measures speed, not accuracy.)
- `walk_18s.mp4` (3x loop, 540 frames): wall 6.7 s, pose 5.1 s (~107 FPS),
  peak RSS 217 MB. RAM is flat in clip length.
- `walk_6s_rot.mov` (same clip, display rotation 90): 31/180 frames without a
  detection (17%), 149 frames detected, 219 MB, 3.5 s.
- Memory per frame: only ~17x3 floats ~= 200 bytes per frame are kept, so a
  5-minute 30 fps clip (9000 frames) adds ~2 MB in - well inside budget.
- Startup incl. model load: ~0.8 s measured (import + load), well under 10 s.
