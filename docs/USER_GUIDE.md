# Light Mocap — User Guide (M2.5 GUI / M3 lifter)

Offline markerless motion capture: video in, 3D skeleton (BVH) out. No GPU,
no network, no telemetry. The GUI is a thin shell over the same pipeline the
CLI runs; every heavy step happens in a separate worker process so a crash
cannot freeze the window.

## Launch on Windows

From the project folder `D:\Projects\Light_Mocap`:

```powershell
python -m mocap.gui                       # or: mocap-gui
python -m mocap.gui samples\real\my.mp4   # open a clip on start
```

(If `mocap-gui` is not on PATH, `python -m mocap.gui` always works.)
A standalone `dist\LightMocap\LightMocap.exe` can be built with
`pwsh scripts\build_gui_windows.ps1` (PyInstaller one-folder, ~548 MB, not
required).  **The build bundles no models**: on the first launch in a fresh
folder the GUI shows a "Download models (one time)" dialog (MediaPipe pose,
hand and face models into `models\` next to the exe, needs internet once;
**Download now** starts it in the background and logs to the **Log** tab,
**Later** skips it — the app stays offline and can still refuse stages whose
model is missing).  You can also copy `models\` next to the exe or run
`python scripts\download_models.py` in the project folder.

## First steps

1. **Drop your clip** into the dashed area at the top (or click **Open video**,
   or click the dashed area). The line under it shows the filename,
   resolution (output size and source size), FPS, duration, frame count and the
   rotation applied from metadata.
2. **Real clips folder:** put your own moving-person video in `samples\real\`.
   The GUI (and `mocap bench`) checks that folder at startup and warns while it
   is empty. All measurements and the MediaPipe-vs-RTMPose+lifter
   recommendation are *provisional (synthetic only)* until a clip from there
   is measured.
3. Adjust **Settings** (collapsible group on the left), then press **Run**.
4. Watch the progress bar and the stage label (`decode -> detect -> pose ->
   cleanup -> fit -> export`) with the ETA; **Cancel** stops the worker and
   frees its memory.
5. When it finishes the preview plays the **exported BVH** (read back with our
   own reader) next to the video with the 2D keypoints drawn on it.

![Startup](screenshots/01_startup.png)

![Video opened](screenshots/02_video_opened.png)

## Settings (saved per user)

The window has three fixed columns: **Settings** on the left, the video / 3D
preview in the centre (the only splitter handle is between video and 3D), and
the tabs (Quality, Export & Compare, Batch, Log) on the right.  Long values in
the settings panel are shortened with `...`; hover for the full text or the
explanation (tooltips).  The settings panel never scrolls sideways; it only
scrolls down when the window is too short for all rows.

**Basic** settings are always visible; **Advanced** (FOV, subject height,
output frame rate, output scale, axis convention, threads, memory limit) is a
collapsed section — click **Advanced** to expand it.

Stored in `%APPDATA%\LightMocap\gui_settings.json` (Windows),
`~/.config/LightMocap/gui_settings.json` (Linux). **Save settings** writes
them; they are also saved when the window closes. Each control maps to a
`mocap\config.yaml` key:

| Control | Config key(s) |
| --- | --- |
| Pose backend: MediaPipe / RTMPose + pinhole lift (legacy M2) / RTMPose + 3D lifter (M3) | `pose2d.backend` + `pose2d.lifter.enabled` |
| Lifter provider (Auto benchmark / CPU / OpenVINO CPU / OpenVINO GPU) | `pose2d.lifter.provider` (M3) |
| Smoothness slider 1..5 | `cleanup.min_cutoff`, `cleanup.beta`, `skeleton_fit.smooth.window`, `skeleton_fit.smooth.polyorder` |
| Root motion | `root_motion.mode: approx | off`, `output.root_motion` |
| Ground and feet | `m4.enabled` (M4: floor Y=0, foot contact, anti-skate lock, joint limits; default on) |
| Hands and fingers | `tracking.hands.enabled`, `tracking.hands.fingers` (default off; full-res wrist crops + MediaPipe HandLandmarker (one VIDEO landmarker per hand, `tracking.hands.mode: per_hand_video`, threshold 0.25) + plausibility check + offline tracked/predicted/blend/faded/relaxed state machine + 40 finger joints; adds ~0.6-1.2x run time, ~0.2 GB RAM). Video overlay: solid hand lines = real detection, dashed = predicted / blend / faded / relaxed; state strip under the timeline. |
| Head and face | `tracking.face.enabled` (default off; full-res head crops + MediaPipe FaceLandmarker, head/neck twist, 52 blendshapes exported as `.face.json` / `.face.csv` next to the BVH; face outline overlay, live blendshape panel under the timeline, 3D head gizmo in the 3D view). For Blender shape keys see `scripts/blender_apply_face.py` and the README section "Face blendshapes in Blender". |
| Camera FOV (Advanced) | `root_motion.fov_deg`, `pose2d.rtmpose.fov_deg` |
| Subject height (Advanced) | `root_motion.body_height_m`, `pose2d.rtmpose.body_height_m` |
| Output frame rate (Advanced) | `output.fps` (0 = clip fps, written as `null`) |
| Output scale (Advanced) | `output.scale` (1.0 metres, 0.01 centimetres) |
| Axis convention (Advanced) | `output.axis_convention`: **Y-up** (default; the BVH/glTF standard that Blender's BVH and glTF importers convert to Blender's Z-up — import with the importer defaults, upright) or **Z-up** (raw Z-up coordinates, rotated +90° about X: old +Y up -> +Z). A Z-up BVH imported with Blender's default Y-up importer lies on its back; import it with the importer's axis set to Z-up (`axis_forward='Y'`, `axis_up='Z'`) — verified upright to 0.0006 mm. A Z-up `.glb` needs a Y-up->Z-up rotation on the imported armature object (or use Y-up for Blender). |
| Output folder | where the BVH (and diagnostics) are written; default next to the video |
| Threads: Balanced (4) / All cores / Custom (Advanced) | `bench.threads` (4 / 0 / n) |
| Memory limit (Advanced) | `bench.memory_limit_mb` |

### M3 3D lifter (RTMPose path)

- **"RTMPose + 3D lifter (M3)"** runs RTMPose (Halpe-26 2D) and lifts 3D with
  a temporal model: MotionBERT-Lite by default (`pose2d.lifter.kind:
  motionbert_lite`, 243-frame windows, 50% overlap, cosine blending), or
  VideoPose3D (`kind: videopose3d`). The legacy pinhole lift is still
  selectable ("RTMPose + pinhole lift (legacy M2)") and is the automatic
  fallback, with a warning in the quality panel, if the lifter model cannot be
  loaded.
- **Lifter provider**: *Auto* benchmarks OpenVINO GPU, OpenVINO CPU and ONNX
  Runtime CPU once per model, caches the fastest choice in
  `%APPDATA%\LightMocap\provider_cache.json` and falls back silently to the
  next provider if one fails. On this machine MotionBERT-Lite picks OpenVINO
  GPU (iGPU, ~380 ms per 243-frame window); VideoPose3D picks ONNX Runtime CPU
  (~40–55 ms). *CPU* = ONNX Runtime CPU only. No PyTorch, no CUDA.
- **Research-only weights**: both lifter models were trained on Human3.6M;
  the About box shows **RESEARCH ONLY (Human3.6M)**. The remaining 24-joint
  skeleton has 6 joints the H36M-17 lifter does not predict (heels, toes,
  hands): they are attached to the lifter's ankle/wrist with the pinhole
  lift's offsets, so feet/hand bones are the least reliable part (many
  bone-length outlier flags).  M4 now puts the lowest foot point on the floor
  and locks planted feet, but the lifter's feet still drive the M4 result
  (its joint limits clamp knee/elbow on many frames of the real clip).
- Lifter output is root-relative; metric scale comes from the pinhole body
  height (Camera FOV + Subject height settings).

Smoothness presets (slider → filter values):

| Slider | One Euro min_cutoff | beta | Savitzky-Golay window | polyorder |
| --- | --- | --- | --- | --- |
| 1 (raw) | 4.0 | 0.20 | 3 | 1 |
| 2 | 2.0 | 0.10 | 4 | 2 |
| 3 (default = CLI) | 1.0 | 0.05 | 5 | 2 |
| 4 | 0.5 | 0.02 | 9 | 2 |
| 5 (heavy) | 0.25 | 0.01 | 13 | 2 |

## Preview and timeline

- **Left:** the source video frame with the 2D keypoints (green = confident,
  red = below the 0.3 confidence gate).
- **Right:** the 3D skeleton from the exported BVH — floor grid, world axes
  triad, root path trail. **Left-drag** orbits, **right-drag** pans, **wheel**
  zooms, **Reset 3D view** returns to the front view. Software rendered
  (QPainter); no OpenGL/GPU needed.
- **Timeline:** drag the playhead to scrub; **Play/Pause**, `<<` / `>>` step
  one frame; **Prev problem / Next problem** jump between red-ticked frames.
  Green ticks above the track are the M4 foot-contact frames (a foot point on
  the floor and slow; dense contacts merge into a band).
- **Playback** runs at the clip's / BVH frame rate (time-based: if the UI is
  late it skips frames instead of playing slow-motion).  Frames are decoded
  and prepared on a background thread from a **preview proxy** — a downscaled
  copy of the clip on the same timeline as the BVH, built once per clip in
  the temp folder on first play (~3 s for a 15 s 1080x1920 clip) and removed
  when the app closes.  Nothing is ever decoded on the UI thread; at most 8
  frames are held in memory.  Playback uses fast scaling, paused frames use
  smooth scaling.  Frame *i* of the preview is frame *i* of the exported BVH
  (same constant-fps resample as the pipeline); the proxy is for display
  only, the BVH, keypoints and numbers are the real pipeline's.
- If the output frame rate differs from the analysis rate the skeleton is
  resampled onto the same timeline by linear interpolation for display only
  (the file is untouched).

## Choosing which person to track

When a clip has more than one person, the default run tracks the largest
person on the first frame (single-pose detection).  To pick someone else:

1. Open the video.  The GUI asks the worker process for the people on frame 0
   (no model is loaded in the GUI process) and draws numbered boxes on the
   first-frame preview: green = candidate, orange = selected.
2. **Click the person** you want (or their box).  The label next to the video
   shows the chosen person (display video pixels) and **Clear** removes the
   selection (back to the largest person).  The selection is passed to the
   run job (`person`), which switches the MediaPipe landmarker to
   `pose2d.mediapipe.num_poses_select` candidates per frame and follows that
   candidate.
3. When the tracked person cannot be matched for a frame, the run continues
   on the predicted box / nearest candidate and the report says so: the
   pipeline adds "Person identity: ... could not be matched in N frames" and
   "re-acquired N time(s) ... identity not verified" warnings, and the counts
   (`frames_lost`, `reacquisitions`) are in `result.person_report`.  The
   Quality tab's **Person** row shows selected/auto, the candidates on frame
   0, tracked frames and `IDENTITY LOST` / `re-acquired ... (unverified)`.
4. CLI equivalent: `mocap people video.mp4` lists the people on frame 0
   (display pixels); `mocap run video.mp4 --person x,y` tracks one.

Identity is a box-continuity heuristic (IoU / centre distance), not face or
appearance re-identification: check the preview after a crossing or a
leave/return.  See `docs/KNOWN_LIMITS.md`.

![Result with quality panel](screenshots/03_result_quality.png)

![M4 quality rows, Ground and feet toggle, contact ticks](screenshots/20_gui_quality_m4.png)

![Worst frame](screenshots/04_worst_frame.png)

![Orbit view](screenshots/05_orbit_view.png)

## Quality panel

- **Detection rate** and **detection gaps** (frames with no detection).
- **Bone-length outliers**: joint-frames flagged by the >25% bone-length check
  before fitting (per-joint counts).
- **Max rotation step**: the largest per-frame local rotation step (true
  rotation angle, not the raw Euler channel value) in the exported BVH (cap
  59°). Frames at the cap are marked.
- **Worst frames**: per backend the worst bone-length-outlier frames (the
  affected joints and max deviation) and the worst rotation-step frames (the
  joint and degrees) are listed and highlighted on the timeline.  JSON
  columns (Euler channels) can still show a single-frame jump above 60° at a
  gimbal crossing (no ZXY encoding can avoid it there) — the rotation played
  back is unchanged.
- **Fit (FK round-trip)**: fit fidelity to the detector's 3D/lifted target —
  **not** accuracy against ground truth.
- **Cleanup (2D)**: low-confidence, outlier, filled joint-frames, long gaps.
  The log line after a run also shows the lifter kind/provider and its window
  time (e.g. `lifter motionbert_lite (openvino_gpu, 0.40 s)`).
- **Root motion (approx)**: root range in X/Z, body-size drift (approximate
  estimate, not measured translation).
- **Camera**: camera-motion diagnostic (background optical flow): static /
  moving with pan, zoom and roll, or inconclusive on a flat background.
- **Feet / ground**: M4 floor shift, crouch compensation and how many frames
  have a foot point in contact (per foot point counts).
- **Anti-skate**: M4 plants, lock-frame foot speed before -> after the lock
  (median / max) and whether the < 2 cm/s target was met, plus the speed on
  all contact frames after (including the touch-down / lift-off transitions
  that are not locked).
- **Joint limits**: M4 knee and elbow ranges in the exported targets, how
  many frames were clamped, damped limb flips and the maximum torso lean.
- **Warnings** from `result.warnings` (missing person frames, camera may be
  moving, torso lean).
- **Problem frames**: red ticks on the timeline; click an entry to jump.
  The Quality tab scrolls vertically when the window is short.

## Export, compare, diagnostics, batch

- **Export & Compare tab**: **Export BVH** (runs the current clip with the
  current settings), **Open output folder**,
  **Compare backends** (runs `mocap compare` in the worker — MediaPipe vs
  RTMPose + 3D lifter — and fills the table with detection rate, 2D and 3D
  jitter, bone-length variance, fit error (FK round-trip, not accuracy),
  stretch, BVH rotation-step counts (>50/>60/>90 deg frames), pose FPS,
  timings, peak RAM, lifter provider, **worst frames per backend**),
  **Save diagnostics (zip)**.  Once the compare finishes the centre pane
  switches to the **Compare** view: two large panes (one per backend), each
  with the video + that backend's 2D keypoints on top and its 3D skeleton
  below, scaled to the pane.  One synced timeline and synced playback drive
  both panes (they always show the same frame), worst frames of either backend
  are highlighted with an orange frame + `[highlight]` label, and **Back to
  single view** returns to the single video | 3D view.  The compare table on
  the right fills the tab (stretch columns, vertical scroll inside the table
  only; full row explanation in tooltips).  The compare does not pick a
  winner; the default backend stays provisional until several real clips are
  compared.
- The diagnostics zip contains `settings.json` (settings + mapped config
  keys), `metrics.json` (run metrics, timings, peak RAM, warnings),
  `log.txt`, `environment.txt`, and `png/` with 6 side-by-side frames
  including the worst frames.
- **Batch tab**: add several videos, **Run queue** processes them one after
  another with per-item status (`pending`, `running`, `done`, `error`,
  `cancelled`).
- **Log tab**: the same lines the CLI/worker print.

`mocap preview` and the `mocap compare --preview` clip are H.264 yuv420p MP4s
(even dimensions, faststart) so they play in common players.

![Export and compare](screenshots/06_export_compare.png)

Compare view on the real clip `dance_street.mp4` (both backends on the same
video, synced timeline, orange highlight on a worst frame):

![Compare view, real clip](screenshots/09_compare_real_clip.png)

![Compare view, highlighted worst frame](screenshots/10_compare_real_highlight.png)

![Compare report table](screenshots/11_compare_real_table.png)

The same window at other sizes and Windows display scaling (rendered offscreen
with `QT_SCALE_FACTOR`):

![Result at 1366x768, 125 % scale](screenshots/12_gui_1366x768_125.png)

![Compare view at 1366x768, 150 % scale](screenshots/13_gui_1366x768_150.png)

![Result at 1600x900](screenshots/14_gui_1600x900.png)

![Compare view at 1920x1080](screenshots/15_gui_1920x1080_compare.png)

![Compare view at 1600x900, 125 % scale](screenshots/16_gui_1600x900_125.png)

![Compare view at 1920x1080, 150 % scale](screenshots/17_gui_1920x1080_150.png)

![Compare table at 1920x1080](screenshots/18_gui_1920x1080_table.png)

![Batch](screenshots/07_batch.png)

![Log](screenshots/08_log.png)

## About / licenses

Help > About shows the model licences. Models trained on Human3.6M
(MotionBERT, VideoPose3D — used by the M3 lifter) are flagged
**RESEARCH ONLY**; do not use them commercially without a licence.

## Recording tips

- Fixed camera on a tripod, 30 or 60 FPS, shutter fast enough to avoid blur.
- Full body in frame the whole time, with space around the feet.
- Even lighting, plain background, clothing that contrasts with the background
  and is not baggy.
- Camera at chest to waist height, 3 to 5 m away.
- Portrait or landscape both work; phone rotation metadata is handled.
- Keep orientation and zoom constant — the approximate root motion assumes a
  static camera and a known subject height.

## Known limits

See `docs/KNOWN_LIMITS.md`. In short: fit error is fidelity to
the detector/lifter, not ground-truth accuracy; root motion is approximate
(the estimate does not measure Y; M4 places the floor at Y = 0); RTMPose is
2D-only and its 3D comes from the temporal lifter
(MotionBERT-Lite / VideoPose3D, research-only weights; VideoPose3D selected
in `config.yaml` only) or the pinhole lift; lifter heels/toes/hands still come
from the pinhole lift; M4 contact detection uses the root-relative 3D speed,
so fast forward walking is not locked; anti-skate meets the < 2 cm/s target
on the real clip with MediaPipe but not fully with RTMPose+lifter (worst
lock frame 0.242 m/s); all M4 thresholds are provisional (one real clip +
the synthetic clip).
