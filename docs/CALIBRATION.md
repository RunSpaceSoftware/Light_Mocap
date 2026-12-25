# Calibration intake (required, one-time per person)

Before performance clips, each person sends **one A-pose calibration —
photo(s) (easy default) or a video — plus tape measurements**.  The profile built from them is reused for every clip
of that person.  Without a profile the app still runs, but with assumed
proportions (1.6 m body height, bone lengths from the clip median) — scale,
root depth and limb proportions are then estimates, not measurements.

## What to send

### 1. Measurements (centimetres, tape measure)

| Measurement | Definition |
|---|---|
| `height_cm` | standing height, floor to top of head, barefoot |
| `arm_cm` | shoulder joint to wrist, arm straight |
| `leg_cm` | hip joint to ankle, leg straight |
| `finger_cm` | middle finger, base knuckle (MCP) to fingertip |
| `upper_arm_cm` *(optional)* | shoulder joint to elbow |
| `forearm_cm` *(optional)* | elbow to wrist |
| `thigh_cm` *(optional)* | hip joint to knee |
| `shin_cm` *(optional)* | knee to ankle |
| `hand_cm` *(optional)* | wrist to middle fingertip |

Definitions live in one place (`mocap/calibration.py` `MEASUREMENTS`) and
are copied into every profile, so if a definition should change (e.g. each
finger separately) it changes there and in this table.

### 2. A-pose calibration photo(s) or video (one-time)

A **photo is enough** — 2–3 photos of the same pose (medianed) are better
than one, since a single detection can be off.  A held-pose video is
optional and adds a stability check.

- **Full body in frame**, head to feet with margin; hands and feet visible.
- **A-pose**: feet about shoulder width, arms ~45° down from the torso
  (halfway between hanging and horizontal), elbows straight, palms
  forward, fingers extended.
- Plain background, even light, fitted clothing if possible; camera at
  about waist height, not tilted.  One person only.
- Same camera and roughly the same distance/framing as the performance
  clips, ideally.
- Video instead: hold still 3–5 seconds, static camera.

The builder checks the pose (full-body visibility, arm angle; held-pose
stability for video) and rejects unusable photos/clips with a message
saying what to fix.  Bad photos among good ones are dropped.  The profile
records `"source": "photo" | "photos" | "video"` and flags the
single-detection risk of photo profiles in its quality block.

## Use

```powershell
mocap calibrate apose.jpg --height-cm 180 --arm-cm 62 --leg-cm 92 --finger-cm 9 -o me.json
mocap calibrate a1.jpg a2.jpg a3.jpg --height-cm 180 --arm-cm 62 --leg-cm 92 --finger-cm 9 -o me.json
mocap calibrate apose.mp4 --height-cm 180 --arm-cm 62 --leg-cm 92 --finger-cm 9 -o me.json
mocap run clip.mp4 --calibration me.json -o clip.bvh
```

GUI: Settings → **Calibration (one-time per person)** — fill in the four
measurements, *Create profile from A-pose photo/video…* (pick 1–3 photos or one video), or *Load…* an existing
profile.  Clear the profile field to go back to assumed proportions.

### Interim: measurements only (no A-pose photo/video yet)

```powershell
mocap calibrate --measurements-only --height-cm 180 --arm-cm 60 --leg-cm 90 --finger-cm 8 -o me.json
```

Builds an interim profile (`"source": "measurements_only"`) from the tape
alone: true height, arm/leg totals (split by the optional segment
measurements, else typical ratios), and finger size are applied;
shoulder/hip widths, torso/head/foot lengths and the floor reference stay
clip-estimated (unset in the profile, not guessed).  Replace it with the
full A-pose profile when the calibration photo/video is taken.

## What the profile contains and changes

JSON (`version: 1`): the measurements (metres) with their definitions, and
derived from the A-pose: bone lengths (median A-pose lengths rescaled to
the measured height; arm/leg totals replaced by the measured values, split
by the optional segment measurements or the A-pose ratio), shoulder/hip
widths, pelvis/ankle height above the floor, finger size, and pose-quality
numbers.  Camera FOV is **not** guessed — it cannot be derived from one
A-pose without the camera distance; the A-pose pixel span is recorded for
future same-camera use.

With a profile, processing uses: true height for scale/root depth
(pinhole lift, lifter, root motion), profile bone lengths as the skeleton
rest lengths (measured wins over the clip median), and the measured finger
size to scale the rest hand.  No profile = previous behaviour, unchanged.

## What calibration does not fix

Occlusion, loose clothing, hands too small/blurred in frame, and the
fundamental single-camera depth ambiguity remain.  Calibration fixes
*proportions and scale*; it does not create ground truth, and fit-fidelity
numbers are still not accuracy.
