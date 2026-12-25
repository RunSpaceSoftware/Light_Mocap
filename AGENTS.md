# AGENTS.md

Standing instructions for any coding agent working on Light Mocap. Read this fully at the start of every session. If a task prompt conflicts with a HARD RULE below, stop and ask the user instead of breaking the rule.

## 1. What this project is

An offline desktop tool that turns a pre-recorded single-camera video of one person into a full-body 3D skeleton animation (BVH first, later glTF/FBX). Accuracy and stability matter more than speed. "Fast but not instant" is fine: 1 to 3x the clip duration.

Pipeline: streaming video decode -> person detection/tracking -> 2D pose (MediaPipe or RTMPose) -> 2D cleanup -> 3D (MediaPipe native 3D, or RTMPose + temporal lifter) -> bone-length cleanup -> rotation fit (IK) -> smoothing -> root motion -> BVH export -> preview. A PySide6 GUI wraps the same pipeline as the CLI.

## 2. Target machine (the user's PC)

- Intel Core i5-12400 (6 cores / 12 threads, no E-cores), Intel UHD 730 iGPU, 16 GB RAM, Windows 10/11.
- Treat the iGPU as an optional accelerator. Always keep a working CPU fallback.
- Commands in docs and scripts must work in Windows PowerShell. Keep code cross-platform where it costs nothing.

## 3. HARD RULES (never break these)

1. **No PyTorch, CUDA, or TensorFlow anywhere in the project tree or at runtime.** Runtime inference uses ONNX Runtime and the OpenVINO runtime only. Do not create dev venvs, clone training repos, or store checkpoints inside the project. If a model must be converted, say so, give the user the steps to do it outside the project, and ask first.
2. **Everything runs offline** after a one-time, explicit model download (`scripts/download_models.py`). No network calls or telemetry at runtime, including in the GUI.
3. **Memory:** peak RAM under 4 GB, no single stage over 1.5 GB, GUI overhead under 300 MB. Never load a whole video into memory. Process in bounded chunks with a bounded queue. Honour the memory guard.
4. **Never crash the machine.** Degrade gracefully (smaller input, fewer threads, CPU fallback) and report clear errors. The GUI runs the pipeline in a separate worker process so failures cannot freeze or kill the UI.
5. **Do not add a dependency** that needs a GPU, CUDA, or internet at runtime without asking the user first. Tell the user the license and the size of any new dependency or model.
6. **No SMPL / SMPL-X.** The skeleton is hand-defined (see `mocap/skeleton/definition.py`).
7. **Do not claim accuracy you have not measured.** See section 7.

## 4. Repository map

```
mocap/
  cli.py, config.py, config.yaml      # CLI entry and all tunable settings
  pipeline.py                         # the single pipeline; CLI and GUI both call it
  person.py                           # person selection / box-continuity identity tracker
  model_download.py                   # the only network code (CLI + GUI first-run dialog)
  io/video_reader.py                  # streaming decode, rotation metadata, fps resample
  pose2d/                             # mediapipe_backend.py, rtmpose_backend.py (same interface)
  cleanup.py                          # 2D gating, outlier rejection, gap fill, One Euro
  skeleton/                           # definition, lifting, lifter (temporal 3D), cleanup,
                                      # fit (IK), rotations, smoothing
  rootmotion.py                       # approximate root path from 2D hip + body scale
  export/bvh.py                       # BVH writer (ZXY channels)
  runtime/                            # providers, ov_session (OpenVINO), memory guard, queue
  compare.py, preview.py              # mocap compare / preview
  gui/                                # PySide6 app (app, main_window, preview, worker, settings)
scripts/                              # download_models.py, build_gui_windows.ps1, helpers
models/                               # ONNX files, not committed
samples/real/                         # the user's real clips (drop clips here)
samples/                              # synthetic and speed-only samples
tests/                                # pytest suite
docs/DECISIONS.md, docs/STATUS.md, docs/KNOWN_LIMITS.md, docs/USER_GUIDE.md, MODELS.md, THIRD_PARTY.md, README.md
```

## 5. Commands

Run these before reporting results. Use the exact names present in the repo; see README for the full list.

```powershell
python -m pytest -q                              # full suite (must pass before every report)
mocap bench samples/real/<clip>.mp4              # per-stage timing and peak RAM
mocap compare samples/real/<clip>.mp4 -o compare_report.md
python -m mocap.cli preview <clip> -o out.mp4 --bvh <file>.bvh
python -m mocap.gui                              # launch the GUI
$env:QT_QPA_PLATFORM="offscreen"; python -m pytest tests/test_gui.py -q   # GUI tests
python scripts/download_models.py --only <name>  # one-time model download
```

## 6. Conventions (what the code already does; keep it consistent)

- **World axes:** Y-up, front-facing. The axis conversion happens once in the pipeline (`skeleton.world_axes`). Do not convert again elsewhere.
- **Skeleton:** 24 joints, pelvis is the root, rest pose uses median bone lengths over the clip (no stretching).
- **BVH:** channel order ZXY, declared in config and repeated in every JOINT line. Offsets are parent-relative. One motion row per source frame. The fitter uses its internal own-rotation FK (pos = parent + W[j] @ offset[j]); exported BVH/glTF files use the STANDARD BVH FK (pos = parent + W[parent] @ offset[j]) produced by mocap/export/rest.py to_standard; the writer, reader (fk_standard / fk_from_parsed), independent FK, calibration FK, glTF verify and preview all use the standard convention; do not fork it.
- **Rotations:** filter in quaternion or world-rotation space, never on Euler angles. Euler output must be continuous frame to frame (unwrap and pick the nearest equivalent triple).
- **Interfaces:** each stage is a small module (arrays in, arrays out). Backends are swappable behind a shared base class.
- **Config:** every threshold lives in `mocap/config.yaml`. No magic numbers in code. GUI settings map to config keys.
- **GUI:** calls the same pipeline functions as the CLI. No duplicated logic. Software rendering only (no OpenGL requirement).
- **Style:** type hints, short functions, docstrings that say what the units and coordinate frames are (metres, degrees, pixels).
- **OpenVINO:** the project uses the OpenVINO Python runtime directly (`runtime/ov_session.py`). `onnxruntime-openvino` was tried and fails to load on the user's machine, so do not switch back without testing.

## 7. Honesty and reporting rules

- Keep **fit fidelity** (FK round-trip error vs the detector's own output) separate from **accuracy** (agreement with ground truth). Never rank backends by fit fidelity alone.
- Label any result from synthetic or cartoon clips as **synthetic only**. Label any decision based on fewer than 3 real clips as **provisional**.
- Judge quality from rendered previews of the worst frames as well as metrics. Always show the worst frames, not just averages.
- If something is bad, broken, or you are unsure, say so plainly and propose a fix. Do not hide failures, skip tests, or loosen a threshold to make a test pass. If you change a threshold, say why.
- State what you could not verify (for example, "Blender is not installed here, so the import is unchecked").
- Never delete the user's files in `samples/real/`. Leave job and temp files out of that folder.

## 8. Workflow for every task

1. Read this file, README, and the top of `docs/DECISIONS.md` first.
2. Work in the milestone order the user gives. Show a working result at each gate before moving on.
3. Measure before optimising: record time and RAM per stage.
4. Add or update tests for every change. A regression found once must get a test.
5. Run the full test suite. Report the pass count.
6. Update `docs/DECISIONS.md` (newest entry first, with measured numbers), `README.md` (status and known limits), and `MODELS.md` (source, license, restrictions) in the same change.
7. End each report with: what changed, what was measured, what is still unverified, and what you need from the user.
8. Commit after each part (one commit per part) and tell the user how to roll back (`git revert <hash>` or `git reset --hard <previous hash>`).

## 9. Licensing

Check the license of every model and dependency before adding it and record it in `MODELS.md`. The current temporal lifter weights (MotionBERT-Lite, VideoPose3D) were trained on Human3.6M and are **research-only**. Keep the warning visible in config, `mocap/licenses.py`, and the GUI About box. Do not describe the app as commercially usable until this is resolved. The project's own code is **Apache License 2.0** (owner's decision, Step 9 Part F; see `LICENSE`); that licence does not cover the research-only lifter weights or third-party footage.

## 10. Roadmap and status

Done: streaming pipeline, MediaPipe and RTMPose backends, 2D cleanup, BVH with real rotations, approximate root motion, temporal lifter (MotionBERT-Lite, VideoPose3D), `mocap compare`, GUI with preview, batch queue and diagnostics export; camera-motion diagnostic; M4 ground/foot contact/anti-skate/joint limits; hands (`tracking.hands.enabled`, palm orientation on by default since 2026-12-25, `--no-hands` to disable; tracked fingers `tracking.hands.fingers` OFF by default since 2026-12-25 -- relaxed natural fingers follow the palm, `--fingers` opts in, unreliable at full-body framing ~10 px/finger): MediaPipe HandLandmarker on full-resolution body-wrist-anchored square crops, one VIDEO landmarker **per hand** (`mode: per_hand_video`, threshold 0.25; alternatives `per_hand_image`, `baseline`; upright rotation / predicted-centre crops / retries available config keys, default off — A/B measured worse), left/right from the body wrist (model handedness ignored), hand-shape plausibility check (self-intersection, collapsed palm, bone/size ratios, edge-on palm; flags implausible shapes, rejects below `min_confidence_validated` 0.99), offline temporal state machine per frame (tracked / predicted by interpolation for gaps <= 8 / blend_in / faded / relaxed; no frozen hold), palm-plane wrist orientation, 40 finger joints (64-joint BVH in both modes: tracked fingers, or relaxed pose following the palm) smoothed in quaternion space (Savitzky-Golay window 7 per active run, 30 deg/frame cap, SLERP return blend), 2D overlay (solid = real detection, dashed = predicted/blend/faded/relaxed), hand state strip under the timeline and GUI "Hands (palm orientation)" + "Track fingers (experimental)" toggles; head/face (`tracking.face.enabled`, off by default): MediaPipe FaceLandmarker on full-resolution head crops, head/neck rotation from the facial transformation matrix, 52 blendshape weights exported next to the BVH (`.face.json` / `.face.csv`), hidden/turned-away gating, GUI face outline overlay + live blendshape panel + 3D head gizmo driven by head rotation, GUI "Head and face" toggle; GUI header shows Hands/Face on/off + model found/missing, startup check and Quality tab warn on a missing model, and the GUI refuses to run a stage whose model is missing (shows the download command). `scripts/blender_apply_face.py` keys `.face.json` blendshapes onto a Blender mesh (in-Blender run unverified).  Step 8: A/B flicker re-scored on the intersection of frames all variants detected (c25 still wins); offline bidirectional hand propagation (hand-landmark ROI re-detection across gaps, accepted only on wrist/size/finger-shape continuity; street R 49.2 -> 54.3%, urban 95.3/99.1 -> 96.1/99.1%, flicker not worse); fist/curl check from 2D finger geometry (gaps next to a fist fade toward a fist rest pose); glTF 2.0 `.glb` export (64-joint skeleton animation + placeholder head with 52 ARKit morph targets and weights animation; read-back FK error < 0.001 mm, weights exact) plus retarget maps for Mixamo/Rigify/Unity Humanoid/Unreal (`mocap/retarget.py`); `scripts/validate_hands_face.py` for the gesture/expression validation clips (clips not supplied yet, no results); 5-minute 1080p synthetic stress clip measured (time, RAM, leave/return, second person ignored — single-person tracking only).  Finger tracking from one camera is provisional/noisy (2 real clips, no ground truth; small hands, fists, occlusions and crossings fail; targets: urban >= 85% met, street >= 70% L met 82.5% / R NOT met 54.3%, street R < 15% non-real NOT met) and face is off until validated on more clips (controlled clips still missing) — see `docs/DECISIONS.md` Step 8.  Step 9 Part A: BVH rest pose default T-pose (output.bvh.rest_pose: tpose|frame0; canonical T-pose scaled to the subject median bone lengths, local rotations recomputed, posed FK unchanged to 1.4e-6 m; legacy frame0 kept as option); calibration BVH set (mocap calibrate-bvh --out DIR: tpose, arm_forward, knee_bent, spine_twist, head_yaw, swing + expected positions JSON); independent second-parser FK check (mocap check-bvh, mocap/export/independent_fk.py, agrees 0.0 m on calibration); scripts/blender_check_bvh.py (Blender-side import + pose-bone world positions + per-joint error vs expected + axis alignment + rest mirror check; the user runs it, Blender is not installed here); optional capsule self-collision resolver (mocap/self_collision.py, m4.self_collision, OFF by default, GUI Avoid self-intersection; real clips penetrating frames 457->199 / 337->144 at BVH level, arm_torso pairs 1134->364 / 769->266, leg_torso and legs_cross -> 0, at ~11-12 cm mean target displacement per frame).  Step 9 Part B: hand diagnostics (mocap/hand_diag.py, mocap hands-diag <video> --out DIR [--save-npz]: twist, palm sign, palm-to-camera angle, foreshortening ratio, score/state, wrist/finger steps, flicker, worst-20 frames, plots); anatomical wrist model (mocap/skeleton/wrist_fit.py: L = G^T F = Rz(dev) Rx(flex) Ry(twist), twist +-90 / flex +-80 / dev -30..+20, palm-sign continuity + body prior, outlier drop, low-confidence interpolation, twist median filter, quaternion smoothing, pairwise step caps 20/12 deg; fingers: open-hand flex cap 35 deg, 3D hold on foreshortened frames, smooth.max_step_deg 30 -> 20); real clips before/after (provisional, fit fidelity/detection/diagnostics only): detection unchanged, palm sign flips 0 (raw 39/37/20/45 resolved), twist wrap flips 4/2 -> 0, jump frames (>20 deg) 198/297/49/122 -> 0, finger flicker 11.3/14.5/6.6/9.7 -> 8.1/10.6/5.5/7.9 deg, no bend flips, hand fit fidelity 3.1-4.1 -> 5.0-6.7 cm (cost of the clamp); foreshortening ratio = 2D/3D finger chain / palm-segment in-plane scale; labels template docs/validation_labels_hands_gestures.json + scripts/validate_hands_dynamics.py (clip not recorded, agreement NOT measured); synthetic regressions tests/test_hand_orientation.py (7 tests).  Step 9 Part C: GUI Export section in Export & Compare (BVH / glTF (.glb) / Retarget map checkboxes, rest pose T-pose|frame0, include fingers, root motion, units m/cm, axis Y-up/Z-up, output folder + picker, base name, "Export selected" and "Open output folder"), files-written + read-back panel (file path/size/frames; BVH independent-parser FK diff + arms-horizontal/mirror; glTF vs BVH position/rotation error); same options in the Settings panel (synced); Batch "Also export glTF (.glb)" (default off); config `export:` block applied by export_bvh; `pipeline.write_export` report stored on `result.export_report`; Z-up in BVH and glTF rotates the root local rotation (all frames) + root translation, offsets unchanged, `verify_glb` auto-detects it; flip-aware `unwrap_euler` (gimbal-branch switches no longer jump 180 deg); measured on synthetic walk: 24 joints, 180 frames, independent FK diff 0.0 m, glTF pos max 0.0014 mm / rot 0.000 deg, files 141.0 kB / 143.5 kB / 4.6 kB; tests/test_export_gui.py 8 tests + flip/Z-up regression in tests/test_rotations.py; full suite 213 passed.  See docs/DECISIONS.md Step 9 Part C.  Step 9 Part D: repo hygiene (short README, docs/STATUS.md + docs/KNOWN_LIMITS.md + docs/USER_GUIDE.md hold the long content, THIRD_PARTY.md, samples inventory; the licence and the third-party footage were decided in Part F: Apache-2.0, removed from tree and history); person selection (mocap/person.py box-continuity tracker, mocap people <video>, --person x,y, GUI click on first-frame boxes, person_report + lost/re-acquired warnings; 2 synthetic two-person test clips: both people 180/180, drop clip 1 lost / 1 re-acquired flagged); speed (vectorised hand_fit/head_fit/fit helpers, _fk_batch, incremental _median_outlier, vector continuous_euler; apply_hands 84.52 -> 22.48 s, apply_face 15.82 -> 1.19 s, export_bvh 221.90 -> 125.08 s on the 9000-frame stress result; BVH numerically identical 0.0 deg / 0.0 m; tests/test_speed_helpers.py); Windows one-folder PyInstaller build (scripts/build_gui_windows.ps1, no models bundled, dist/LightMocap 548 MB, frozen project_root next to the exe, mocap/model_download.py shared by scripts/download_models.py and the GUI first-run "Download models (one time)" dialog, --smoke launch test, clean-folder launch + frozen worker BVH byte-identical to the local samples/synthetic_walk.bvh; tests/test_model_download.py; .gitignore _* rule narrowed to /_* so package __init__.py files are tracked; clean clone without models: 209 passed / 26 skipped).  See docs/DECISIONS.md Step 9 Part D.
  Step 9 Part E: standard BVH/glTF export convention (pipeline exports convert the fitter's internal own-rotation rotations with mocap/export/rest.py to_standard into the standard BVH FK pos[j] = pos[parent] + rot[parent] @ OFFSET[j] for both tpose and frame0 rest; BVH writer/reader fk_standard, independent FK, calibration FK and GUI preview all standard); Z-up sign fixed to (x, -z, y) (R_up +90 deg about X) in BVH and glTF (Y-up remains the default for Blender); glTF is a standard TRS skeleton (constant rest-offset node translations, animated rotations, root translation only: J+1 channels; non-root translation channels removed); T-pose rest fixed (hips lateral +-X, thighs/shins straight down, feet forward-down; fingers from the tracked rest hand); non-zero End Site offsets (no Blender zero-length warnings); run --gltf no longer overridden by export.glb:false; scripts/blender_check_bvh.py fixed for Blender 5.3 (use_fps_scale, action frame range, exact bone-name mapping). Verified in Blender 5.3.1 (MCP for Blender localhost:9876 + standalone blender -b): Y-up BVH/glTF import upright with pose bones matching the exported positions to < 2e-6 m (24 and 64 joints), calibration check max error 0.000-0.002 mm, Z-up BVH upright with axis_forward=Y/axis_up=Z. Standard-vs-fit residual (fit fidelity) synthetic walk: T-pose 0.33 cm mean / 3.01 cm max body, 1.56 / 4.83 cm hands+face; frame0 0.32 / 2.17 cm. Full suite 238 passed.  See docs/DECISIONS.md Step 9 Part E.
  Step 9 Part F: project licence **Apache License 2.0** (LICENSE, pyproject.toml, README, THIRD_PARTY.md, GUI About via mocap.licenses.APP_LICENSE; Human3.6M lifter weights stay research-only and are not covered).  Third-party footage removed from the tree AND from git history (git filter-branch + gc --prune=now; every commit hash changed): samples/walk_6s.mp4, walk_6s_rot.mov, walk_18s.mp4, demo.mp4, docs/screenshots/09_compare_real_clip.png, 10_compare_real_highlight.png, 11_compare_real_table.png, 20_gui_quality_m4.png; local derived scratch (static_for_speed_only/, samples/real/dance_street.bvh+.kp2d.npz, tmp/exporttoblender/DOOOM.*) also deleted; samples/synthetic_walk.mp4, the 16 synthetic-clip screenshots and the owner's samples/real/*.mp4 stay.  USER_GUIDE links, STATUS inventory, make_screenshots.py updated; test_project_license_is_apache_2_and_third_party_footage_is_removed added; test_real_clip_measured_static now skips without the deleted cache.  Rewritten hashes: A 50b3809, B f0a991b, C 1180095, D 3f9b600, E 754c4f0, F = tip of `master`, the no-rewrite equivalent of the old `dfe5bad` with the same message; roll back with `git revert master` or `git reset --hard 754c4f0`.  The GitHub remote still carries the old history until the owner force-pushes (origin/master fetched back to 0285d5d); the local harness checkpoint refs (refs/t3/...) and backup ref were deleted before gc so the local object store has no removed blobs.  Full suite 238 passed, 1 skipped.  See docs/DECISIONS.md Step 9 Part F.

Next:
- Decide the default backend from previews on several real clips (currently provisional).
- Validate head/face on at least 3 real clips before enabling by default; validate finger accuracy against a marked reference.
- Drop `hands_gestures.mp4` / `face_expressions.mp4` into `samples/real/`, confirm segments from `validation_out/hands_preview.png`, run `scripts/validate_hands_face.py --labels ...`.
- Verify the retarget maps in Mixamo / Unity / Unreal (not installed here); Blender 5.3.1 import of the BVH/.glb is verified (Step 9 Part E), retargeting onto a character rig is not.
- M5: FBX export (if still needed) after the glTF path.
- Packaging follow-ups: code signing / installer, test the frozen exe on a PC without Python, real network download from the frozen GUI, RTMPose/lifter inside the frozen build.

Optional later: appearance/face re-identification for person selection (box continuity only today), better handling of hand crossings for street-like footage (higher resolution / less blur needed — propagation cannot recover blurred hands), Blender add-on (fingers import via BVH works generically; face blendshapes are keyed by `scripts/blender_apply_face.py`; see docs/DECISIONS.md and README for steps).

## 11. When in doubt

Ask the user. A short question is cheaper than a wrong week of work.
