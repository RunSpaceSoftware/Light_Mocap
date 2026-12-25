"""Hand landmark geometry shared by hand tracking and skeleton fitting.

MediaPipe HandLandmarker gives 21 landmarks per hand:
  0 wrist
  1 CMC, 2 MCP, 3 IP, 4 TIP            (thumb)
  5 MCP, 6 PIP, 7 DIP, 8 TIP           (index)
  9 MCP, 10 PIP, 11 DIP, 12 TIP        (middle)
  13 MCP, 14 PIP, 15 DIP, 16 TIP       (ring)
  17 MCP, 18 PIP, 19 DIP, 20 TIP       (pinky)

The 20 finger joints per hand used by the extended skeleton are landmarks
1..20 (every landmark except the wrist); the wrist is the existing body joint
(l_wrist / r_wrist) and the existing hand_l / hand_r joint sits at the palm
centre.  Coordinates: hand frame F = [x, y, z] columns, x = y x z, y from the
wrist to the middle-finger MCP, z = palm normal (out of the palm) with the
left/right sign handled by SIDE_SIGN so z points out of the palm for both
hands.
"""
from __future__ import annotations

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_LANDMARKS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
SEG_NAMES = {
    "thumb": ("cmc", "mcp", "ip", "tip"),
    "index": ("mcp", "pip", "dip", "tip"),
    "middle": ("mcp", "pip", "dip", "tip"),
    "ring": ("mcp", "pip", "dip", "tip"),
    "pinky": ("mcp", "pip", "dip", "tip"),
}
# palm landmarks used for the palm centre (wrist + four MCPs)
PALM_LANDMARKS = (0, 5, 9, 13, 17)
# -1 for right, +1 for left: n = SIDE_SIGN * cross(y, index_mcp - pinky_mcp)
# World axes are Y-up, +X = subject's left, +Z towards the camera.  Check:
# right hand, palm to camera, fingers up: index MCP is medial (+X of the
# pinky), so cross(y, lateral) = Y x X = -Z, and the palm normal must be
# +Z, hence -1.  Left hand mirrored: lateral = -X, cross = +Z, hence +1.
# (The signs were inverted until 2026-12-25: z pointed out of the BACK of
# the hand, finger flexion measured negative and was clamped away, and the
# exported palms faced backwards on a skinned character.)
SIDE_SIGN = {"r": -1.0, "l": 1.0}

# default relaxed/open hand geometry in the local hand frame (metres, 0.085 m
# wrist-to-middle-tip): only used when a clip has no usable tracked hand
_DEFAULT_MCP = {
    "thumb": (-0.026, 0.026, 0.012),
    "index": (-0.029, 0.074, 0.0),
    "middle": (-0.007, 0.082, 0.0),
    "ring": (0.015, 0.078, -0.002),
    "pinky": (0.035, 0.070, -0.005),
}
_DEFAULT_BONE_LEN = {
    "thumb": (0.040, 0.032, 0.027),     # cmc->mcp->ip->tip
    "index": (0.039, 0.024, 0.021),
    "middle": (0.043, 0.027, 0.022),
    "ring": (0.040, 0.025, 0.021),
    "pinky": (0.032, 0.020, 0.018),
}


def finger_joint_defs(side: str) -> list[tuple[str, str, int, str, str]]:
    """Ordered finger joints for one hand: (joint_name, parent_name,
    landmark_index, finger, segment).  Parents always appear before children
    (or are the existing `hand_{side}` body joint)."""
    hand = f"hand_{side}"
    out = []
    for finger in FINGERS:
        parent = hand
        for seg, lm in zip(SEG_NAMES[finger], FINGER_LANDMARKS[finger]):
            name = f"{side}_{finger}_{seg}"
            out.append((name, parent, lm, finger, seg))
            parent = name
    return out


def all_finger_joints() -> list[tuple[str, str, int, str, str]]:
    """40 finger joints (20 per hand): left then right."""
    return finger_joint_defs("l") + finger_joint_defs("r")


def hand_frame(pts: np.ndarray, side: str) -> np.ndarray:
    """Palm frame F (3,3, columns x, y, z) from 21 3D landmarks (world axes).
    Degenerate frames fall back to the identity frame."""
    p = np.asarray(pts, dtype=np.float64)
    wrist = p[0]
    y = p[9] - wrist
    ny = float(np.linalg.norm(y))
    if ny < 1e-9:
        return np.eye(3)
    y /= ny
    lateral = p[5] - p[17]
    n = SIDE_SIGN.get(side, 1.0) * np.cross(y, lateral)
    n = n - y * float(np.dot(y, n))
    nn = float(np.linalg.norm(n))
    if nn < 1e-9:
        # flat/hidden palm: pick a stable perpendicular
        a = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        n = a - y * float(np.dot(y, a))
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            return np.eye(3)
    n /= nn
    x = np.cross(y, n)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    return np.column_stack([x, y, n])


def frame_from_forearm(forearm_dir: np.ndarray) -> np.ndarray:
    """Rest hand frame: y along the forearm (towards the hand), palm normal
    z as close to world +Z (towards the camera) as possible, x = y x z."""
    y = np.asarray(forearm_dir, dtype=np.float64)
    ny = float(np.linalg.norm(y))
    if ny < 1e-9:
        y = np.array([0.0, -1.0, 0.0])
    else:
        y = y / ny
    z = np.array([0.0, 0.0, 1.0])
    z = z - y * float(np.dot(y, z))
    nz = float(np.linalg.norm(z))
    if nz < 1e-6:
        z = np.array([0.0, 1.0, 0.0])
        z = z - y * float(np.dot(y, z))
        nz = float(np.linalg.norm(z))
    z = z / max(nz, 1e-12)
    x = np.cross(y, z)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    return np.column_stack([x, y, z])


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def default_hand_local(side: str, flex_deg: float = 0.0) -> np.ndarray:
    """Default open/relaxed hand in the local hand frame, (21, 3) metres.
    Zero landmarks at the wrist; fingers straight except `flex_deg` at every
    finger joint (MCP/PIP/DIP, thumb CMC/MCP/IP), curling towards +z (palm)."""
    sg = SIDE_SIGN.get(side, 1.0)
    pts = np.zeros((21, 3), dtype=np.float64)
    flex = np.radians(float(flex_deg))
    # palm MCPs (landmark 5, 9, 13, 17)
    for finger, lm in (("index", 5), ("middle", 9), ("ring", 13), ("pinky", 17)):
        x, y, z = _DEFAULT_MCP[finger]
        pts[lm] = (x * sg, y, z)
    # fingers: straight along +y from the MCP, each segment rotated by the
    # accumulated flexion (curling towards the palm, +z)
    for finger, lm0 in (("index", 5), ("middle", 9), ("ring", 13), ("pinky", 17)):
        p = pts[lm0].copy()
        R = np.eye(3)
        for k, seg_len in enumerate(_DEFAULT_BONE_LEN[finger]):
            R = _rot_x(flex) @ R
            p = p + R @ np.array([0.0, seg_len, 0.0])
            pts[lm0 + 1 + k] = p
    # thumb: CMC->MCP->IP->TIP along a diagonal direction in the local frame
    tdir = np.array([-0.55 * sg, 0.80, 0.22])
    tdir /= np.linalg.norm(tdir)
    p = np.array([_DEFAULT_MCP["thumb"][0] * sg, _DEFAULT_MCP["thumb"][1],
                  _DEFAULT_MCP["thumb"][2]])
    pts[1] = p
    R = np.eye(3)
    for k, seg_len in enumerate(_DEFAULT_BONE_LEN["thumb"]):
        # flex the thumb about a local lateral axis (same rotation sense as
        # the fingers: towards +z)
        R = _rot_x(flex) @ R
        p = p + R @ (tdir * seg_len)
        pts[2 + k] = p
    return pts


def landmarks_to_local(pts: np.ndarray, side: str) -> np.ndarray:
    """21 world-axis landmarks -> (21,3) local hand-frame coordinates
    (origin at the wrist, axes = hand_frame)."""
    p = np.asarray(pts, dtype=np.float64)
    F = hand_frame(p, side)
    return (p - p[0]) @ F


def local_to_world(local: np.ndarray, F: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Local hand-frame points -> world coordinates for frame F and origin."""
    return np.asarray(local, dtype=np.float64) @ np.asarray(F).T + np.asarray(origin)


def bone_lengths_from_local(local_pts: np.ndarray, side: str) -> dict:
    """Median per-bone lengths measured from local hand-frame coordinates."""
    out = {}
    for finger in FINGERS:
        lms = FINGER_LANDMARKS[finger]
        chain = [0] + list(lms) if finger == "thumb" else list(lms)
        lens = []
        for a, b in zip(chain[:-1], chain[1:]):
            lens.append(float(np.linalg.norm(local_pts[b] - local_pts[a])))
        out[finger] = lens
    return out
