"""Hand presentation regressions (2026-12-25, DOOOOM):

- hand_l/hand_r were missing from mediapipe_map, so they defaulted to the
  origin and the exported wrist->hand bone was 0.33/0.36 m ("long sleeve").
- to_standard Kabsch-fitted the palm helper over five near-collinear knuckle
  offsets per frame, flipping it up to 59 deg/frame in the exported BVH
  although internal finger steps were capped at 12 deg.
- hands had no CLI switch and defaulted off, so they looked missing.
"""
from __future__ import annotations

import numpy as np

from mocap.config import load_config
from mocap.export.rest import to_standard
from mocap.skeleton.rotations import euler_to_matrix


def test_every_backend_map_covers_every_joint():
    cfg = load_config()
    joints = set(cfg["skeleton"]["joints"])
    for key in ("mediapipe_map", "rtmpose_map", "rtmw_map"):
        missing = joints - set(cfg["skeleton"][key])
        assert not missing, f"{key} leaves {missing} at the origin"


def test_mediapipe_hand_is_palm_centre_midpoint():
    from mocap.pose2d.mediapipe_backend import MediaPipeBackend

    cfg = load_config()
    backend = MediaPipeBackend.__new__(MediaPipeBackend)
    backend._joints = list(cfg["skeleton"]["joints"])
    backend._map = cfg["skeleton"]["mediapipe_map"]
    raw = np.zeros((33, 3), dtype=np.float32)
    raw[15] = (0.20, 0.0, 0.0)    # l_wrist
    raw[19] = (0.28, 0.02, 0.0)   # l index knuckle
    raw[17] = (0.28, -0.02, 0.0)  # l pinky knuckle
    out, _ = backend._build(raw, np.ones(33, dtype=np.float32))
    hand = out[backend._joints.index("hand_l")]
    wrist = out[backend._joints.index("l_wrist")]
    assert np.allclose(hand, (0.28, 0.0, 0.0))
    assert abs(np.linalg.norm(hand - wrist) - 0.08) < 1e-6


def test_to_standard_hand_cluster_does_not_flip():
    # pelvis -> l_wrist -> hand_l -> five finger roots, hand rotating
    # smoothly about the finger axis (roll), fingers flexing smoothly.
    names = ["pelvis", "l_wrist", "hand_l"] + [f"l_f{i}_mcp" for i in range(5)]
    parents = [-1, 0, 1, 2, 2, 2, 2, 2]
    offsets = np.array([[0, 0, 0], [0.25, 0, 0], [0.07, 0, 0]] +
                       [[0.03, 0.02 - 0.01 * i, 0.0] for i in range(5)], dtype=float)
    rest = offsets.copy()
    T = 60
    euler = np.zeros((T, len(names), 3))
    euler[:, 2, 2] = np.linspace(0, np.radians(170), T)      # hand roll (ZXY: z first)
    for i in range(5):
        euler[:, 3 + i, 0] = np.radians(40) * np.sin(np.linspace(0, 3, T) + i)
    out = to_standard(euler, offsets, rest, parents, names, head_name=None)
    local = euler_to_matrix(out, "ZXY")
    rel = np.matmul(np.swapaxes(local[:-1], -1, -2), local[1:])
    ang = np.degrees(np.arccos(np.clip(
        (np.trace(rel, axis1=2, axis2=3) - 1) / 2, -1, 1)))
    # internal steps are <= ~3 deg/frame; export must stay in that class,
    # not jump to the generic 59 deg cap
    assert ang.max() < 15.0, f"exported step {ang.max():.1f} deg at {names[ang.max(axis=0).argmax()]}"


def test_hands_default_on_and_cli_switch():
    cfg = load_config()
    assert cfg["tracking"]["hands"]["enabled"] is True
    from mocap.cli import build_parser
    p = build_parser()
    assert p.parse_args(["run", "x.mp4"]).hands is None
    assert p.parse_args(["run", "--hands", "x.mp4"]).hands is True
    assert p.parse_args(["run", "--no-hands", "x.mp4"]).hands is False
