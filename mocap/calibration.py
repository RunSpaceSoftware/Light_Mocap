"""One-time per-person calibration intake (A-pose video + tape measurements).

Requirement (owner, 2026-12-25): before performance clips, the user sends
ONE calibration video (A-pose, see docs/CALIBRATION.md) plus measurements
in centimetres:

  height_cm   standing height, floor to top of head
  arm_cm      shoulder joint to wrist, arm straight
  leg_cm      hip joint to ankle, leg straight
  finger_cm   middle finger, base knuckle (MCP) to fingertip
  optional: upper_arm_cm / forearm_cm, thigh_cm / shin_cm, hand_cm
  (wrist to middle fingertip).  Definitions are explicit here and in
  docs/CALIBRATION.md so they can be corrected/extended in one place.

`build_profile` turns the A-pose pipeline result + measurements into a
JSON profile (metres): median bone lengths rescaled to the measured
height, arm/leg segment splits constrained to the measured totals
(measured wins), shoulder/hip widths, floor reference (pelvis/ankle
height above the floor in the A-pose), and an FOV estimate when the 2D
span + measured height allow one.  `apply_profile` puts the profile on
a config dict; the pipeline then uses the true height for scale/root
depth and the profile bone lengths as rest-length overrides in the fit.
No profile = previous behaviour, unchanged.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .errors import MocapError

PROFILE_VERSION = 1

# measurement name -> (min_cm, max_cm, definition shown to the user)
MEASUREMENTS = {
    "height_cm": (80.0, 230.0, "standing height, floor to top of head"),
    "arm_cm": (25.0, 110.0, "shoulder joint to wrist, arm straight"),
    "leg_cm": (35.0, 130.0, "hip joint to ankle, leg straight"),
    "finger_cm": (3.0, 16.0, "middle finger, base knuckle to fingertip"),
    "upper_arm_cm": (12.0, 60.0, "shoulder joint to elbow (optional)"),
    "forearm_cm": (12.0, 60.0, "elbow to wrist (optional)"),
    "thigh_cm": (18.0, 70.0, "hip joint to knee (optional)"),
    "shin_cm": (18.0, 70.0, "knee to ankle (optional)"),
    "hand_cm": (8.0, 30.0, "wrist to middle fingertip (optional)"),
}
REQUIRED = ("height_cm", "arm_cm", "leg_cm", "finger_cm")

DEFAULTS = {
    "min_frames": 30,            # ~1 s of held A-pose at 30 fps
    "min_confidence": 0.5,       # per-joint confidence for required joints
    "min_good_frac": 0.7,        # fraction of frames passing all checks
    "arm_angle_deg": 45.0,       # A-pose: upper arm this far from torso-down
    "arm_angle_tol_deg": 25.0,
    "max_joint_std_m": 0.03,     # held-pose stability (root-relative)
}


class CalibrationError(MocapError):
    """Calibration input is unusable; message says how to re-record."""


def validate_measurements(m: dict) -> dict:
    """Return {name: metres} for supplied measurements; raise on bad input."""
    out = {}
    for name in REQUIRED:
        if m.get(name) is None:
            raise CalibrationError(
                f"missing measurement {name} ({MEASUREMENTS[name][2]}), in centimetres")
    for name, val in m.items():
        if val is None:
            continue
        if name not in MEASUREMENTS:
            raise CalibrationError(f"unknown measurement {name!r}; known: "
                                   + ", ".join(MEASUREMENTS))
        lo, hi, definition = MEASUREMENTS[name]
        try:
            v = float(val)
        except (TypeError, ValueError):
            raise CalibrationError(f"{name} must be a number of centimetres, got {val!r}")
        if not (lo <= v <= hi):
            raise CalibrationError(
                f"{name}={v:g} cm is outside the plausible range {lo:g}-{hi:g} cm "
                f"({definition}). Check the tape measure and the units (centimetres).")
        out[name] = v / 100.0
    # segment splits must agree with their totals when both are given
    for total, parts in (("arm_cm", ("upper_arm_cm", "forearm_cm")),
                         ("leg_cm", ("thigh_cm", "shin_cm"))):
        if all(p in out for p in parts) and total in out:
            s = sum(out[p] for p in parts)
            if abs(s - out[total]) > 0.03:
                raise CalibrationError(
                    f"{parts[0]} + {parts[1]} = {s * 100:.1f} cm but {total} = "
                    f"{out[total] * 100:.1f} cm; re-measure so they agree within 3 cm")
    return out


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


def build_profile(positions3d: np.ndarray, joints: list[str], parents: list[int],
                  measurements_cm: dict, confidence: np.ndarray | None = None,
                  keypoints2d: np.ndarray | None = None,
                  image_size: tuple[int, int] | None = None,
                  name: str = "", source_video: str = "",
                  cfg: dict | None = None) -> dict:
    """A-pose result (T,J,3) metres, Y-up, root-relative + measurements -> profile.

    Raises CalibrationError with re-record guidance when the pose is not a
    usable held A-pose (full body, feet+hands visible, arms ~45 deg down,
    stable)."""
    c = {**DEFAULTS, **(cfg or {})}
    meas = validate_measurements(measurements_cm)
    P = np.asarray(positions3d, dtype=np.float64)
    idx = {n: i for i, n in enumerate(joints)}
    need = ["pelvis", "thorax", "head_top", "l_shoulder", "r_shoulder", "l_elbow",
            "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee",
            "l_ankle", "r_ankle", "l_toe", "r_toe"]
    missing = [n for n in need if n not in idx]
    if missing:
        raise CalibrationError(f"skeleton is missing joints {missing}; cannot calibrate")
    if P.ndim != 3 or len(P) < int(c["min_frames"]):
        raise CalibrationError(
            f"calibration clip too short ({0 if P.ndim != 3 else len(P)} frames); "
            "record 3-5 seconds holding the A-pose still")
    T = len(P)
    conf = (np.ones((T, len(joints))) if confidence is None
            else np.asarray(confidence, dtype=np.float64))
    good = np.ones(T, dtype=bool)
    reasons = []
    vis = conf[:, [idx[n] for n in need]].min(axis=1) >= float(c["min_confidence"])
    if vis.mean() < float(c["min_good_frac"]):
        reasons.append("the full body (head, hands and feet) is not clearly visible "
                       "in most frames - step back so head-to-feet fits with margin, "
                       "keep hands away from the body, use plain background and good light")
    good &= vis
    # A-pose arm angle: upper arm vs torso-down direction, both sides
    down = P[:, idx["pelvis"]] - P[:, idx["thorax"]]
    for side in ("l", "r"):
        upper = P[:, idx[f"{side}_elbow"]] - P[:, idx[f"{side}_shoulder"]]
        ang = np.array([_angle_deg(upper[t], down[t]) for t in range(T)])
        ok = np.abs(ang - float(c["arm_angle_deg"])) <= float(c["arm_angle_tol_deg"])
        if ok.mean() < float(c["min_good_frac"]):
            reasons.append(f"the {side.upper()} arm is not in an A-pose (upper arm "
                           f"~{c['arm_angle_deg']:.0f} deg from the torso, palms forward); "
                           f"median angle was {np.nanmedian(ang):.0f} deg")
        good &= ok
    if good.mean() < float(c["min_good_frac"]):
        raise CalibrationError("calibration pose not usable: " + "; ".join(reasons)
                               + ". See docs/CALIBRATION.md and re-record.")
    G = P[good]
    # held-pose stability, root-relative
    rel = G - G[:, :1, :]
    std = float(np.median(rel.std(axis=0)))
    if std > float(c["max_joint_std_m"]):
        raise CalibrationError(
            f"the pose moves too much (median joint wander {std * 100:.1f} cm); "
            "hold the A-pose still for the whole clip, camera fixed")
    med = np.median(G, axis=0)
    # raw median bone lengths, then one global scale from measured height:
    # standing height estimate = head_top above the lowest foot point
    foot_y = min(med[idx["l_toe"], 1], med[idx["r_toe"], 1],
                 med[idx["l_heel"], 1] if "l_heel" in idx else 9e9,
                 med[idx["r_heel"], 1] if "r_heel" in idx else 9e9)
    raw_height = float(med[idx["head_top"], 1] - foot_y)
    if raw_height < 0.5:
        raise CalibrationError("could not estimate standing height from the pose; "
                               "make sure head and feet are both in frame")
    scale = meas["height_cm"] / raw_height
    lengths: dict[str, float] = {}
    for j, par in enumerate(parents):
        if par < 0:
            continue
        d = np.linalg.norm(G[:, j] - G[:, par], axis=1)
        lengths[joints[j]] = float(np.median(d) * scale)
    # measured totals win: split arm/leg by explicit segments, else by the
    # A-pose ratio, rescaled to the measured total (both sides)
    def split(total_key, seg_keys, joint_pair):
        for side in ("l", "r"):
            js = [f"{side}_{joint_pair[0]}", f"{side}_{joint_pair[1]}"]
            if not all(j in lengths for j in js):
                continue
            if all(k in meas for k in seg_keys):
                lengths[js[0]], lengths[js[1]] = meas[seg_keys[0]], meas[seg_keys[1]]
            else:
                tot = lengths[js[0]] + lengths[js[1]]
                if tot > 1e-9:
                    r = lengths[js[0]] / tot
                    lengths[js[0]] = meas[total_key] * r
                    lengths[js[1]] = meas[total_key] * (1.0 - r)
    split("arm_cm", ("upper_arm_cm", "forearm_cm"), ("elbow", "wrist"))
    split("leg_cm", ("thigh_cm", "shin_cm"), ("knee", "ankle"))
    # hand bone (wrist -> palm centre): from hand_cm if given (palm centre is
    # ~45% of wrist->middle-tip), else scaled A-pose estimate
    if "hand_cm" in meas:
        for side in ("l", "r"):
            if f"hand_{side}" in lengths:
                lengths[f"hand_{side}"] = 0.45 * meas["hand_cm"]
    profile = {
        "version": PROFILE_VERSION,
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_video": source_video,
        "measurements_m": meas,
        "measurement_definitions": {k: v[2] for k, v in MEASUREMENTS.items()},
        "derived": {
            "height_m": meas["height_cm"],
            "scale_applied": scale,
            "bone_lengths_m": lengths,
            "shoulder_width_m": float(np.linalg.norm(
                med[idx["l_shoulder"]] - med[idx["r_shoulder"]]) * scale),
            "hip_width_m": float(np.linalg.norm(
                med[idx["l_hip"]] - med[idx["r_hip"]]) * scale),
            # floor reference: heights above the floor in the A-pose
            "pelvis_height_m": float((med[idx["pelvis"], 1] - foot_y) * scale),
            "ankle_height_m": float((0.5 * (med[idx["l_ankle"], 1]
                                            + med[idx["r_ankle"], 1]) - foot_y) * scale),
            "finger_m": meas["finger_cm"],
        },
        "quality": {
            "frames": int(T), "good_frames": int(good.sum()),
            "good_frac": float(good.mean()),
            "median_joint_std_m": std,
            "raw_height_estimate_m": raw_height,
        },
    }
    # FOV estimate: only if the person fills a known fraction... without the
    # camera distance this is not derivable from one A-pose; record the 2D
    # span so a future same-camera clip can reuse it, and say so.
    if keypoints2d is not None and image_size is not None:
        kp = np.asarray(keypoints2d, dtype=np.float64)[good]
        span_px = float(np.median(kp[:, idx["l_toe"], 1] - kp[:, idx["head_top"], 1]))
        profile["derived"]["apose_span_px"] = span_px
        profile["derived"]["apose_image_size"] = list(image_size)
        profile["derived"]["fov_deg"] = None  # needs camera distance; not guessed
    return profile


def save_profile(profile: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(profile, indent=1), encoding="utf-8")
    return p


def load_profile(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise CalibrationError(f"calibration profile not found: {p} "
                               "(create one with: mocap calibrate <apose.mp4> "
                               "--height-cm .. --arm-cm .. --leg-cm .. --finger-cm ..)")
    try:
        prof = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise CalibrationError(f"calibration profile {p} is not valid JSON: {exc}")
    if not isinstance(prof, dict) or prof.get("version") != PROFILE_VERSION \
            or "derived" not in prof or "measurements_m" not in prof:
        raise CalibrationError(f"{p} is not a version {PROFILE_VERSION} calibration profile")
    return prof


def bone_length_overrides(profile: dict) -> dict[str, float]:
    """Joint -> rest bone length (m) the fit must use (measured wins)."""
    return {k: float(v) for k, v in
            (profile.get("derived", {}).get("bone_lengths_m") or {}).items() if v > 0}


def apply_profile(cfg: dict, profile: dict) -> dict:
    """Put a calibration profile on a config dict (in place, returns cfg).

    True height replaces the assumed 1.6/1.7 m everywhere scale is derived
    (pinhole lift, lifter, root motion); the profile itself rides in
    cfg['calibration'] for the fit's bone-length overrides and hand scale."""
    height = float(profile["derived"]["height_m"])
    cfg.setdefault("pose2d", {}).setdefault("rtmpose", {})["body_height_m"] = height
    cfg.setdefault("root_motion", {})["body_height_m"] = height
    fov = profile.get("derived", {}).get("fov_deg")
    if fov:
        cfg["pose2d"]["rtmpose"]["fov_deg"] = float(fov)
        cfg["root_motion"]["fov_deg"] = float(fov)
    cal = cfg.setdefault("calibration", {})
    cal["profile"] = profile
    cal["bone_lengths_m"] = bone_length_overrides(profile)
    cal["finger_m"] = float(profile["derived"]["finger_m"])
    if "hand_cm" in profile.get("measurements_m", {}):
        cal["hand_m"] = float(profile["measurements_m"]["hand_cm"])
    return cfg
