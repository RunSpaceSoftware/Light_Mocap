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
`pwsh scripts\build_gui_windows.ps1` (PyInstaller one-folder; not required).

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
| Camera FOV | `root_motion.fov_deg`, `pose2d.rtmpose.fov_deg` |
| Subject height | `root_motion.body_height_m`, `pose2d.rtmpose.body_height_m` |
| Output frame rate | `output.fps` (0 = clip fps, written as `null`) |
| Output scale | `output.scale` (1.0 metres, 0.01 centimetres) |
| Axis convention | `output.axis_convention` (Y-up as written, or Z-up: root rotated -90° about X on export) |
| Output folder | where the BVH (and diagnostics) are written; default next to the video |
| Threads: Balanced (4) / All cores / Custom | `bench.threads` (4 / 0 / n) |
| Memory limit | `bench.memory_limit_mb` |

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
  bone-length outlier flags) until M4 adds foot-contact / ground-plane
  constraints.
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
- Playback runs on the BVH timeline; if the output frame rate differs from the
  analysis rate the skeleton is resampled onto the same timeline by linear
  interpolation for display only (the file is untouched).

![Result with quality panel](screenshots/03_result_quality.png)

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
- **Warnings** from `result.warnings` (missing person frames, camera may be
  moving).
- **Problem frames**: red ticks on the timeline; click an entry to jump.

## Export, compare, diagnostics, batch

- **Export & Compare tab**: **Export BVH** (runs the current clip with the
  current settings), **Open output folder**,
  **Compare backends** (runs `mocap compare` in the worker — MediaPipe vs
  RTMPose + 3D lifter — and fills the table with detection rate, 2D and 3D
  jitter, bone-length variance, fit error (FK round-trip, not accuracy),
  stretch, BVH rotation-step counts (>50/>60/>90 deg frames), pose FPS,
  timings, peak RAM, lifter provider, **worst frames per backend**),
  **Save diagnostics (zip)**.  Once the compare finishes the centre pane
  switches to the **Compare** view: both backends on the same video side by
  side, one synced timeline, worst frames of both backends highlighted (orange
  frame).  The compare does not pick a winner; the default backend stays
  provisional until several real clips are compared.
- The diagnostics zip contains `settings.json` (settings + mapped config
  keys), `metrics.json` (run metrics, timings, peak RAM, warnings),
  `log.txt`, `environment.txt`, and `png/` with 6 side-by-side frames
  including the worst frames.
- **Batch tab**: add several videos, **Run queue** processes them one after
  another with per-item status (`pending`, `running`, `done`, `error`,
  `cancelled`).
- **Log tab**: the same lines the CLI/worker print.

![Export and compare](screenshots/06_export_compare.png)

Compare view on the real clip `dance_street.mp4` (both backends on the same
video, synced timeline, orange highlight on a worst frame):

![Compare view, real clip](screenshots/09_compare_real_clip.png)

![Compare view, highlighted worst frame](screenshots/10_compare_real_highlight.png)

![Compare report table](screenshots/11_compare_real_table.png)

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

See the root `README.md` "Known limits". In short: fit error is fidelity to
the detector/lifter, not ground-truth accuracy; root motion is approximate
(Y = 0); RTMPose is 2D-only and its 3D comes from the temporal lifter
(MotionBERT-Lite / VideoPose3D, research-only weights; VideoPose3D selected
in `config.yaml` only) or the pinhole lift; lifter heels/toes/hands still come
from the pinhole lift; all numbers are provisional on the synthetic clip
until a clip from `samples\real\` is measured.
