# Light Mocap

Offline, CPU-only markerless motion capture: pre-recorded single-camera video
in, 3D skeleton animation out (BVH, plus glTF `.glb` + retarget maps).
No GPU or network is needed at runtime, after a one-time model download.

**License: Apache License 2.0** (see `LICENSE`).  The Human3.6M-trained
temporal lifter weights are research-only and not covered by this licence
(see `MODELS.md`).

> The output is a fitted skeleton, not ground-truth mocap.  Numbers in this
> project are **fit fidelity** (FK round-trip error against the detector's
> own output), **detection rate** and **agreement with labelled gestures** —
> not accuracy against measured motion.  See `docs/KNOWN_LIMITS.md`.

## Install

Requires Python 3.10+ (developed on 3.12), Windows/Linux/Mac.

```powershell
python -m pip install -e ".[dev,gui]"    # dev: pytest/pytest-qt/openvino; gui: PySide6-Essentials
python scripts/download_models.py        # one-time, needs internet; writes models/
python scripts/download_models.py --only rtmpose   # optional: RTMPose + YOLOX only
# rtmlib (RTMPose/RTMW pre/post-processing, Apache-2.0, ONNX Runtime only)
# is a declared dependency and installs with the project.
```

Models are not committed (`models/` is gitignored).  `scripts/download_models.py`
fetches the MediaPipe Pose Landmarker (~9 MB) and, for the RTMPose backend,
RTMPose-m / RTMPose-s + YOLOX-tiny (~100 MB).  The M3 lifter ONNX graphs
(`models/motionbert_lite_h36m.onnx`, `models/videopose3d_h36m.onnx`) are
shipped separately / exported once outside the repo; source, licences and the
**research-only** warning for Human3.6M-trained lifter weights are in
`MODELS.md`.  Optional hand/face models: `--only hands` / `--only face`.
After that everything runs offline.  No PyTorch, no CUDA, no TensorFlow.

## Use

```powershell
mocap run walking.mp4 -o walking.bvh     # or: python -m mocap.cli run walking.mp4
mocap run walking.mp4 --gltf             # also write .glb + retarget map
mocap people walking.mp4                 # people on frame 0 (for --person x,y)
mocap run walking.mp4 --person 420,310   # track the person at x,y (display pixels)
mocap bench walking.mp4                  # per-stage timing + peak RAM
mocap preview walking.mp4 -o preview.mp4 # video | fitted skeleton, side by side
mocap compare walking.mp4 -o compare_report.md   # MediaPipe vs RTMPose + 3D lifter
mocap calibrate apose.jpg --height-cm 180 --arm-cm 62 --leg-cm 92 --finger-cm 9 -o me.json  # A-pose photo (or 2-3 photos / video)
mocap run walking.mp4 --calibration me.json  # one-time per-person calibration (docs/CALIBRATION.md)
mocap calibrate-bvh --out tmp/calibration   # BVH calibration set for checks
mocap check-bvh file.bvh                 # independent second-parser FK check
mocap hands-diag walking.mp4 --out hands_out   # hand diagnostics + worst frames
mocap gui-bench walking.mp4              # GUI preview cost per frame (ms)
mocap-gui                                # desktop GUI (or: python -m mocap.gui)
```

`run` writes a BVH next to the video if `-o` is omitted and prints the fit
round-trip error.  Exit code 1 with a one-line `error:` for missing person /
unsupported codec / memory limit, 2 for a missing input file.  Warnings
(person missing in some frames, camera may be moving) go to stderr.

Backend is chosen by `pose2d.backend` in `mocap/config.yaml` (`mediapipe` by
default; `rtmpose` for RTMPose + temporal lifter; optional `instanthmr`
prototype, `--backend instanthmr`, models via
`python scripts/download_models.py --only instanthmr`, see `MODELS.md`).
Arm depth fusion is on by default (`skeleton.depth_fusion`,
`--no-depth-fusion` to disable): 2D foreshortening fused into
elbow/wrist depth so an arm reaching at the camera reads as forward
(provisional, no ground truth; see `docs/DECISIONS.md`).  Config is a single file:
`mocap/config.yaml`; every threshold lives there.  Paths resolve against the
project root.

## GUI

`mocap-gui` (PySide6, software rendered, no OpenGL/GPU): drag a video or
**Open video**, settings in a left column mapped to `config.yaml`, **Run**
with stage progress + ETA + Cancel in a worker process (new dark theme in
`mocap/gui/theme.py`, card layout with app bar), centre preview
(video with 2D keypoints | BVH skeleton with fingers, orbit/zoom, floor grid,
root trail; the preview shows the exported BVH upright and facing the
viewer regardless of the export axis setting - a Z-up file is rotated back
to Y-up for display only), timeline with problem-frame and foot-contact ticks, right-hand
tabs: **Quality** (detection, gaps, bone outliers, rotation step, fit error,
2D cleanup, root motion, camera, feet/ground, anti-skate, joint limits,
hands, head/face), **Export & Compare** (export section: BVH / glTF (.glb) /
retarget map, rest pose, fingers, root motion, units, axis, folder, base name,
files-written + read-back panel; compare table), **Batch** (queue; also
export glTF), **Log**.  Settings live in `%APPDATA%\LightMocap\gui_settings.json`.
No network at runtime (the only network step is the one-time model download),
no telemetry.  See `docs/USER_GUIDE.md` and
`docs/screenshots/` (rendered on the synthetic clip).

More than one person in the clip: the first-frame preview draws numbered boxes
- click the person to track (or `mocap people` / `--person x,y`); identity is
kept by box continuity and lost/re-acquired frames are flagged (no
re-identification model).

**Windows one-folder build:** `pwsh scripts/build_gui_windows.ps1` produces
`dist\LightMocap\LightMocap.exe` (~548 MB, **no models bundled**).  On first
launch a dialog offers the one-time model download into `models\` next to the
exe; afterwards the app runs offline.  Not code-signed; verified on this PC
only (clean-folder launch + worker run).

**Hands** (`tracking.hands.enabled`, 64-joint BVH) are **on by default**
for palm orientation, with relaxed natural fingers following the palm -
GUI "Hands (palm orientation)" toggle or CLI `--no-hands` to disable
(`--hands` to force on).  **Tracked fingers** are opt-in (`--fingers` /
GUI "Track fingers (experimental)"): at full-body framing fingers are
~10 px and tracked fingers look wrong; film closer (upper-body) for
finger work.  **Head and face** (`tracking.face.enabled`, head
rotation + 52 blendshape weights as `.face.json` / `.face.csv`) stays off by
default.  The GUI header shows whether their models are found; a missing hand
model warns and exports body-only (24 joints) instead of failing, and the GUI
shows the exact download command (`python scripts/download_models.py --only hands|face`).
Both are **provisional** (2 real clips, no ground truth) - see
`docs/KNOWN_LIMITS.md`.

## What you get

- **BVH** (24 joints, T-pose rest by default — legs straight down, hips
  lateral, arms horizontal, feet forward; ZXY channels, Y-up world, metres,
  approximate root motion; `output.bvh.rest_pose: tpose|frame0`) - 64 joints
  with fingers when hands are on.  Written in the **standard BVH convention**
  (a joint's rotation orients its children, as Blender / Maya import it);
  the pipeline converts the fitter's internal rotations with
  `mocap.export.rest.to_standard`.
- **glTF 2.0 `.glb`** (`--gltf` / `output.gltf.enabled`) with the same
  standard skeleton (constant rest-offset node translations, animated joint
  rotations, root translation animation only), a skinned marker mesh and,
  with face on, a placeholder head with 52 ARKit morph targets.
- **Retarget maps** `<name>.retarget.json` for Mixamo / Rigify / Unity
  Humanoid / Unreal.
- `.face.json` / `.face.csv` blendshape sidecar when the face stage is on.
- `mocap compare` report (markdown + JSON) across backends.

Blender: keep the axis setting at **Y-up** (the default) — Blender's BVH and
glTF importers convert Y-up to Blender's Z-up, and the files import upright
with the pose bones matching the exported positions to < 2e-6 m (Blender
5.3.1, MCP-checked).  Z-up files carry raw Z-up coordinates: import a Z-up
BVH with `axis_forward='Y'`, `axis_up='Z'`, and rotate a Z-up `.glb` object
+90° about X after import.  Blender steps (BVH import, numerical check
`scripts/blender_check_bvh.py`, retargeting, face blendshapes) are in
`docs/STATUS.md`.  Blender 4.5.14 LTS headless re-verified 2026-12-25 on
the DOOOOM exports (BVH + glTF pose bones match FK to 0.001 mm; glTF
validator 0 errors).  Unreal does not import BVH: use the glTF through
Interchange, or convert BVH -> FBX in Blender with
`scripts/blender_bvh_to_fbx.py --rename-unreal` (Manny bone names,
root > pelvis); exact steps and what is still unverified in-editor are
in `docs/EXPORTING.md`.  Mixamo / Unity imports are unverified.

## Samples

`samples/` holds test assets; `samples/real/` is gitignored for your own
clips (drop a moving-person video there; see `samples/real/README.md`).
The only test clip shipped in the repository is the generated
`samples/synthetic_walk.mp4` (made locally by `scripts/make_synthetic_clip.py`).
Third-party sample footage (the old `walk_*.mp4` / `demo.mp4` clips) and
screenshots rendered on real footage were **removed from the repository** at
the owner's request (Step 9 Part F); the provenance notes are kept in
`docs/STATUS.md` -> "Samples and test assets inventory".

## Where to read more

| File | Contents |
| --- | --- |
| `docs/STATUS.md` | Current status, detailed pipeline description, export details, Blender steps, sample inventory, measured timings, Part D person selection / speed / Windows build notes |
| `docs/KNOWN_LIMITS.md` | Known limits (honest list) and recording tips |
| `docs/EXPORTING.md` | Blender / Unreal import steps, units/axes, FBX conversion |
| `docs/USER_GUIDE.md` | GUI guide |
| `docs/DECISIONS.md` | Decision log with measured numbers (newest first) |
| `MODELS.md` | Every model: source, size, licence, restrictions |
| `THIRD_PARTY.md` | Dependencies and their licences |
| `AGENTS.md` | Standing instructions for coding agents |
