# Calibration intake (required, one-time per person)

Before performance clips, each person sends **one calibration video plus
tape measurements**.  The profile built from them is reused for every clip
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

### 2. A-pose calibration video (one-time)

- **Full body in frame**, head to feet with margin; hands and feet visible.
- **A-pose**: feet about shoulder width, arms ~45° down from the torso
  (halfway between hanging and horizontal), elbows straight, palms
  forward, fingers extended.
- **Hold still 3–5 seconds.** Static camera (tripod or propped phone),
  plain background, even light, fitted clothing if possible.
- Same camera and roughly the same distance/framing as the performance
  clips, ideally.  One person only.

The builder checks the pose (full-body visibility, arm angle, held-pose
stability) and rejects unusable clips with a message saying what to fix.

## Use

```powershell
mocap calibrate apose.mp4 --height-cm 180 --arm-cm 62 --leg-cm 92 --finger-cm 9 -o me.json
mocap run clip.mp4 --calibration me.json -o clip.bvh
```

GUI: Settings → **Calibration (one-time per person)** — fill in the four
measurements, *Create profile from A-pose video…*, or *Load…* an existing
profile.  Clear the profile field to go back to assumed proportions.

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
