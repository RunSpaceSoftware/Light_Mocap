# Decisions and measurements

One entry per design decision or measurement, newest first.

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
