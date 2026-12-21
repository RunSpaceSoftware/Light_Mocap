"""Calibration BVH set with known expected joint positions.

Six cases, each a synthetic motion (T frames, 30 fps) plus the exact expected
world positions of the canonical 24-joint skeleton (Y-up, +X left, +Z
forward, metres), written to JSON next to the BVHs:

  tpose        still T-pose (identity rotations)
  arm_forward  left arm raised 90 deg forward (shoulder rotated about world Z)
  knee_bent    right knee bent 90 deg (knee rotated about world X)
  spine_twist  spine+yaw 45 deg about world Y (upper body turns)
  head_yaw     head yaw 45 deg about world Y
  swing        combined 60-frame motion for the independent FK check

`mocap calibrate-bvh --out DIR` writes DIR/<case>.bvh + DIR/<case>.expected.json
and DIR/calibration_expected.json.  The pose is built directly from a chosen
rest skeleton (T-pose offsets) and per-joint local rotations in the STANDARD
BVH convention (a joint's rotation orients its children's offsets; see
`mocap.export.bvh`), so the expected positions are the FK of those rotations
(an independent code path from the fitter: `fk_from_parsed` reads the BVH
text back and must reproduce them).  The expected positions are verified in
Blender itself by `scripts/blender_check_bvh.py`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .export.bvh import fk_from_parsed, parse_bvh, write_bvh
from .export.rest import TPOSE_DIRS
from .skeleton.rotations import axis_angle_matrix, euler_to_matrix

JOINTS = ["pelvis", "r_hip", "r_knee", "r_ankle", "r_heel", "r_toe", "l_hip", "l_knee", "l_ankle",
          "l_heel", "l_toe", "spine", "thorax", "neck", "head", "l_shoulder", "l_elbow", "l_wrist",
          "r_shoulder", "r_elbow", "r_wrist", "hand_l", "hand_r", "head_top"]
PARENTS = {
    "pelvis": -1, "l_hip": "pelvis", "l_knee": "l_hip", "l_ankle": "l_knee", "l_heel": "l_ankle",
    "l_toe": "l_ankle", "r_hip": "pelvis", "r_knee": "r_hip", "r_ankle": "r_knee",
    "r_heel": "r_ankle", "r_toe": "r_ankle", "spine": "pelvis", "thorax": "spine",
    "neck": "thorax", "head": "neck", "head_top": "head", "l_shoulder": "thorax",
    "l_elbow": "l_shoulder", "l_wrist": "l_elbow", "hand_l": "l_wrist", "r_shoulder": "thorax",
    "r_elbow": "r_shoulder", "r_wrist": "r_elbow", "hand_r": "r_wrist",
}
# canonical T-pose bone lengths (metres) for a 1.70 m subject
LENGTHS = {
    "spine": 0.11, "thorax": 0.35, "neck": 0.10, "head": 0.15, "head_top": 0.04,
    "l_shoulder": 0.16, "l_elbow": 0.27, "l_wrist": 0.25, "hand_l": 0.08,
    "r_shoulder": 0.16, "r_elbow": 0.27, "r_wrist": 0.25, "hand_r": 0.08,
    "l_hip": 0.10, "l_knee": 0.42, "l_ankle": 0.42, "l_heel": 0.07, "l_toe": 0.16,
    "r_hip": 0.10, "r_knee": 0.42, "r_ankle": 0.42, "r_heel": 0.07, "r_toe": 0.16,
}
CHANNELS = "ZXY"


def tpose_offsets(names=JOINTS, parents_map=PARENTS, lengths=LENGTHS) -> np.ndarray:
    """Parent-relative T-pose offsets (root at origin)."""
    idx = {n: i for i, n in enumerate(names)}
    off = np.zeros((len(names), 3))
    for j, nm in enumerate(names):
        par = parents_map[nm]
        if par == -1:
            continue
        d = np.asarray(TPOSE_DIRS[nm], dtype=np.float64)
        d = d / np.linalg.norm(d)
        off[j] = d * float(lengths[nm])
    return off


def parent_indices(names=JOINTS, parents_map=PARENTS) -> list[int]:
    idx = {n: i for i, n in enumerate(names)}
    return [idx[parents_map[n]] if parents_map[n] != -1 else -1 for n in names]


def _rot(axis: str, deg: float) -> np.ndarray:
    """Rotation matrix about world X/Y/Z by deg (image of unit x, y, z axes)."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fk_independent(offsets: np.ndarray, euler: np.ndarray, parents: list[int],
                   chans: list[str], root: np.ndarray) -> np.ndarray:
    """Independent standard-BVH forward kinematics from channel angles (no
    code shared with the fitter): R(t, j) = R(t, par) @ R_c0 @ R_c1 @ R_c2
    (single-axis rotations in channel order); a joint's rotation carries its
    children's offsets: pos(j) = pos(par) + R(t, par) @ offset(j)."""
    eu = np.asarray(euler, dtype=np.float64)
    T, J, _ = eu.shape
    out = np.zeros((T, J, 3))
    for t in range(T):
        R = np.zeros((J, 3, 3))
        for j in range(J):
            M = np.eye(3)
            for k, ch in enumerate(chans):
                M = M @ _rot(ch, np.degrees(eu[t, j, k]))
            par = parents[j]
            if par < 0:
                R[j] = M
                out[t, j] = root[t] + offsets[j]
            else:
                R[j] = R[par] @ M
                out[t, j] = out[t, par] + R[par] @ offsets[j]
    return out


def _case_tpose(n: int = 3):
    eu = np.zeros((n, 24, 3))
    root = np.zeros((n, 3))
    desc = "T-pose still (all rotations identity, root at origin)"
    return eu, root, desc


def _case_arm_forward(n: int = 3):
    """Left arm raised 90 deg forward: rotate l_shoulder about the world X
    axis?  The left arm points along +X in the T-pose; raising it FORWARD
    (+Z) is a rotation about world Y by -90 deg (x -> z)."""
    eu = np.zeros((n, 24, 3))
    root = np.zeros((n, 3))
    j = JOINTS.index("l_shoulder")
    R = _rot("Y", -90.0)
    eu[:, j] = _to_zxy(R)
    desc = ("left arm raised 90 deg forward: l_shoulder local rotation = "
            "Ry(-90) (T-pose +X arm -> +Z forward); l_elbow/l_wrist unchanged")
    return eu, root, desc


def _case_knee_bent(n: int = 3):
    """Right knee bent 90 deg: the shin points backward (-Z) instead of down;
    a rotation about world X by -90 deg maps (0,-1,0) -> (0,0,1)?  Test:
    Rx(-90): y-> -z?  Rx(90) maps y->z, z->-y.  Down (0,-1,0) under Rx(-90)
    -> (0, 0, 1)?  Compute: Rx(a) (0,-1,0) = (0,-cos a, -sin a); a=-90 -> (0,0,1)
    ... that is forward; a=+90 -> (0,0,-1) backward.  Knee flexion moves the
    shin BACKWARD, so Rx(+90)."""
    eu = np.zeros((n, 24, 3))
    root = np.zeros((n, 3))
    j = JOINTS.index("r_knee")
    eu[:, j] = _to_zxy(_rot("X", 90.0))
    desc = ("right knee bent 90 deg: r_knee local Rx(+90) (down shin -> -Z "
            "backward)")
    return eu, root, desc


def _case_spine_twist(n: int = 3):
    eu = np.zeros((n, 24, 3))
    root = np.zeros((n, 3))
    j = JOINTS.index("spine")
    eu[:, j] = _to_zxy(_rot("Y", 45.0))
    desc = "spine (and the whole upper body) twisted +45 deg about world Y"
    return eu, root, desc


def _case_head_yaw(n: int = 3):
    eu = np.zeros((n, 24, 3))
    root = np.zeros((n, 3))
    j = JOINTS.index("head")
    eu[:, j] = _to_zxy(_rot("Y", 45.0))
    desc = "head yaw +45 deg about world Y (head joint only)"
    return eu, root, desc


def _case_swing(n: int = 60):
    """Combined 2-second motion: swinging legs, bending knees, rotating
    shoulders and spine — exercises every joint's Euler channels."""
    T = n
    eu = np.zeros((T, 24, 3))
    root = np.zeros((T, 3))
    t = np.linspace(0.0, 2.0 * np.pi, T, endpoint=False)
    idx = {nm: i for i, nm in enumerate(JOINTS)}
    # local rotations about the channel axes directly (degrees)
    for k, nm in enumerate(("l_shoulder", "r_shoulder")):
        eu[:, idx[nm], 2] += 25.0 * np.sin(t + k * 1.1)        # Y (3rd channel of ZXY)
    for k, nm in enumerate(("l_elbow", "r_elbow")):
        eu[:, idx[nm], 1] += 40.0 + 30.0 * np.sin(t + 0.6 + k)  # X (2nd channel)
    for k, nm in enumerate(("l_hip", "r_hip")):
        eu[:, idx[nm], 1] += 20.0 * np.sin(t + k * 3.1)
    for k, nm in enumerate(("l_knee", "r_knee")):
        eu[:, idx[nm], 1] += 35.0 + 25.0 * np.sin(t + 1.9 + k * 3.1)
    eu[:, idx["spine"], 2] += 15.0 * np.sin(t * 0.5)
    eu[:, idx["spine"], 0] += 8.0 * np.sin(t + 0.3)            # Z (1st channel)
    eu[:, idx["head"], 2] += 20.0 * np.sin(t * 0.5 + 1.0)
    root[:, 0] = 0.1 * np.sin(t)
    root[:, 2] = 0.15 * np.cos(t)
    root[:, 1] = 0.02 * np.sin(2 * t)
    desc = "60-frame combined motion (arms, elbows, hips, knees, spine, head, root path)"
    return eu, root, desc


def _to_zxy(R: np.ndarray) -> np.ndarray:
    """Euler angles (radians) of R in the project's channel order (ZXY)."""
    from .skeleton.rotations import matrix_to_euler

    return matrix_to_euler(R, "ZXY")


CASES = {
    "tpose": _case_tpose,
    "arm_forward": _case_arm_forward,
    "knee_bent": _case_knee_bent,
    "spine_twist": _case_spine_twist,
    "head_yaw": _case_head_yaw,
    "swing": _case_swing,
}
EULER_AXIS = {"X": 0, "Y": 1, "Z": 2}      # channel index of each axis in ZXY


def write_calibration(out_dir: str | Path) -> dict:
    """Write the calibration BVH set and expected positions JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parents = parent_indices()
    offsets = tpose_offsets()
    chans = list(CHANNELS)
    summary = {"joints": list(JOINTS), "channels": CHANNELS, "fps": 30.0,
               "world_axes": "Y-up, +X left, +Z forward, metres",
               "note": ("expected positions are the FK of the canonical T-pose "
                        "offsets and the case's local ZXY rotations; the BVH "
                        "writer converts channels to the BVH file's channel order"),
               "cases": {}}
    for name, fn in CASES.items():
        eu, root, desc = fn()
        T = eu.shape[0]
        # BVH file: motion rows are degrees in channel order ZXY -> the
        # writer takes radians in `channels` order (Z, X, Y)
        bvh_path = out / f"{name}.bvh"
        write_bvh(str(bvh_path), offsets, eu, parents, JOINTS, fps=30.0,
                  root_translation=root, channels=CHANNELS)
        # expected: independent FK of the same rotations, plus the write/read
        # path (parse the file back and FK from its euler channels)
        exp = fk_independent(offsets, eu, parents, chans, root)
        d = parse_bvh(str(bvh_path))
        got = fk_from_parsed(d)
        # the writer stores joints in depth-first order; the expected
        # positions are in JOINTS order -> map the parsed joint order
        order = [d["names"].index(nm) for nm in JOINTS]
        path_err = float(np.abs(got[:, order] - exp).max())
        summary["cases"][name] = {
            "bvh": bvh_path.name, "frames": T, "description": desc,
            "expected": {nm: exp[0, i].round(6).tolist() for i, nm in enumerate(JOINTS)},
            "positions": exp.round(6).tolist(),
            "roundtrip_max_abs_m": path_err,
        }
        (out / f"{name}.expected.json").write_text(json.dumps({
            "case": name, "description": desc, "frames": T,
            "joints": JOINTS, "world_axes": summary["world_axes"],
            "positions": exp.round(6).tolist(),
            "frame0": {nm: exp[0, i].round(6).tolist() for i, nm in enumerate(JOINTS)},
        }, indent=1), encoding="utf-8")
    # T-pose sanity facts used by the tests
    c = summary["cases"]
    summary["checks"] = {
        "tpose_l_elbow_x": c["tpose"]["expected"]["l_elbow"][0],
        "tpose_r_elbow_x": c["tpose"]["expected"]["r_elbow"][0],
        "arm_forward_l_wrist_z": c["arm_forward"]["expected"]["l_wrist"][2],
        "knee_bent_r_ankle_z": c["knee_bent"]["expected"]["r_ankle"][2],
        "spine_twist_l_shoulder": c["spine_twist"]["expected"]["l_shoulder"],
        "head_yaw_head_top": c["head_yaw"]["expected"]["head_top"],
    }
    (out / "calibration_expected.json").write_text(json.dumps(summary, indent=1),
                                                   encoding="utf-8")
    return summary
