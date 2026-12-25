"""Tests for hands/fingers and head/face tracking + fitting + exports.

Covers:
- full-resolution square crop (border padding, coordinate mapping)
- body-wrist anchored hand crop spec
- left/right from the body wrist crop (model handedness ignored), duplicate
  hand suppression, redetect-on-loss
- temporal state machine: hold <= hold_frames, fade, blend-in, relaxed
- 64-joint BVH export + FK round trip; palm + relaxed-finger default mode
- anatomical limit clamp helpers
- face yaw/pitch gating, hidden hold/fade, blendshape fade, sidecar export
- head/neck rotation override preserving neck/head positions
- GUI 2D hand overlay and 3D finger drawing
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from mocap.config import load_config
from mocap.export.bvh import fk_from_parsed, parse_bvh
from mocap.export.bvh import write_bvh
from mocap.skeleton.definition import from_config
from mocap.skeleton.fit import fit_rotations
from mocap.skeleton.hand_fit import (
    _clamp_flex_abduct, _clamp_hinge, _limits_for, apply_hands, extended_skeleton,
)
from mocap.skeleton.hand_model import (
    all_finger_joints, default_hand_local, frame_from_forearm, hand_frame,
    local_to_world,
)
from mocap.skeleton.head_fit import apply_face
from mocap.tracking.crops import hand_crop_spec, head_crop_spec, square_crop
from mocap.tracking.face import (
    BLENDSHAPE_NAMES, FACE_STATE_FADED, FACE_STATE_HELD, FACE_STATE_RELAXED,
    FACE_STATE_TRACKED, FACE_STATE_TURNED_AWAY, postprocess_face, write_face_files,
)
from mocap.tracking.hands import (
    STATE_BLEND, STATE_FADED, STATE_PREDICTED, STATE_RELAXED, STATE_TRACKED,
    HandTracker, hand_plausibility, postprocess_hand,
)


# ---------------------------------------------------------------- helpers
def _rest_targets(skel):
    pts = {
        "pelvis": [0, 0.95, 0], "spine": [0, 1.15, 0], "thorax": [0, 1.30, 0],
        "neck": [0, 1.45, 0], "head": [0, 1.57, 0], "head_top": [0, 1.67, 0],
        "l_shoulder": [0.18, 1.38, 0], "l_elbow": [0.28, 1.08, 0], "l_wrist": [0.32, 0.81, 0],
        "r_shoulder": [-0.18, 1.38, 0], "r_elbow": [-0.28, 1.08, 0], "r_wrist": [-0.32, 0.81, 0],
        "l_hip": [0.10, 0.90, 0], "l_knee": [0.10, 0.45, 0], "l_ankle": [0.09, 0.07, 0],
        "l_heel": [0.09, 0.015, -0.06], "l_toe": [0.09, 0.015, 0.17],
        "r_hip": [-0.10, 0.90, 0], "r_knee": [-0.10, 0.45, 0], "r_ankle": [-0.09, 0.07, 0],
        "r_heel": [-0.09, 0.015, -0.06], "r_toe": [-0.09, 0.015, 0.17],
        "hand_l": [0.33, 0.71, 0], "hand_r": [-0.33, 0.71, 0],
    }
    return np.array([pts[n] for n in skel.joints], dtype=float)


def _body_fit(cfg, T=8):
    skel = from_config(cfg["skeleton"])
    tgt = np.stack([_rest_targets(skel) for _ in range(T)])
    # small pelvis drift so the fit is not degenerate
    tgt[:, :, 0] += np.linspace(0.0, 0.05, T)[:, None]
    return fit_rotations(tgt, skel), skel


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _camera_matrix_for_world_rotation(R_world, world_axes=(0, -1, -2)):
    """Inverse of the pipeline axis conversion D @ R @ D for permutation 012."""
    assert [abs(a) for a in world_axes] == [0, 1, 2]
    D = np.diag([-1.0 if a < 0 else 1.0 for a in world_axes])
    return D @ R_world @ D


def _hand_records(cfg, fit, skel, T=8, twist_deg=0.0):
    """Synthetic tracked hand stream: open hand with a small finger curl,
    optionally rotated about the forearm axis by twist_deg (world axes)."""
    axes = tuple(int(a) for a in cfg["skeleton"]["world_axes"])
    idx = {n: i for i, n in enumerate(skel.joints)}
    raw = []
    body_wrist = {}
    for side in ("l", "r"):
        w_i, e_i = idx[f"{side}_wrist"], idx[f"{side}_elbow"]
        u = fit.rest[w_i] - fit.rest[e_i]
        u = u / np.linalg.norm(u)
        F = frame_from_forearm(u)
        if twist_deg:
            th = np.radians(twist_deg)
            K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
            R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
            F = R @ F
        local = default_hand_local(side, 20.0)
        world_rel = local_to_world(local, F, np.zeros(3))
        # camera-axes version so postprocess converts back to world_rel
        world_axes = axes
        D = np.diag([-1.0 if a < 0 else 1.0 for a in world_axes])
        wc = world_rel @ D.T if [abs(a) for a in world_axes] == [0, 1, 2] else world_rel
        body_wrist[side] = np.tile(np.array([220.0 if side == "l" else 320.0, 480.0]), (T, 1))
        # 2D points in FULL-res pixels: body wrist (output frame) * 2 + metres->px
        scale = 150.0 / 0.085
        pts = body_wrist[side][0] * 2.0 + (world_rel[:, :2] * scale) * np.array([1, -1])
        rec = {"pts_full": pts, "world_cam": wc, "score": 0.92,
               "label": "Right" if side == "l" else "Left",  # wrong on purpose
               "hand_size": 150.0, "crop_side": 375.0, "crop_box": [0, 0, 375],
               "redetect": False}
        for t in range(T):
            if len(raw) <= t:
                raw.append({})
            raw[t][side] = rec
    return raw, body_wrist


# ---------------------------------------------------------------- crops
def test_square_crop_border_replication_and_mapping():
    img = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    c = square_crop(img, cx=5, cy=5, side=40)
    assert c.image.shape == (40, 40, 3)
    assert c.side == 40
    # origin may be negative (crop padded at the border); outside is replicated
    assert (c.origin[0], c.origin[1]) == (-15.0, -15.0)
    assert np.array_equal(c.image[0, 0], img[0, 0])
    assert np.array_equal(c.image[15, 15], img[0, 0])
    # crop pixel (15,15) maps to full (0,0); crop pixel (0,0) maps to the padded origin
    p = c.to_full(np.array([[15.0, 15.0], [0.0, 0.0]]) / 40.0)
    assert np.allclose(p[0], [0.0, 0.0])
    assert np.allclose(p[1], [-15.0, -15.0])
    # bottom-right corner also padded/clamped, shape is still square
    c2 = square_crop(img, cx=195, cy=95, side=40)
    assert c2.image.shape == (40, 40, 3)
    assert c2.origin[0] >= 0 and c2.origin[1] >= 0


def test_hand_and_head_crop_specs_full_res():
    cfg = load_config()
    skel = cfg["skeleton"]
    names = list(skel["joints"])
    idx = {n: i for i, n in enumerate(names)}
    kp = np.zeros((24, 2))
    conf = np.ones(24)
    # body ~ 1000 px tall (head to toe), shoulder width ~ 250 px
    kp[idx["head"]] = [500, 150]
    kp[idx["l_shoulder"]] = [620, 300]
    kp[idx["r_shoulder"]] = [380, 300]
    kp[idx["l_elbow"]] = [680, 500]
    kp[idx["l_wrist"]] = [700, 700]
    kp[idx["r_elbow"]] = [320, 500]
    kp[idx["r_wrist"]] = [300, 700]
    kp[idx["l_ankle"]] = [580, 1050]
    kp[idx["r_ankle"]] = [420, 1050]
    spec = hand_crop_spec(kp, conf, "l", cfg["tracking"]["hands"])
    assert spec is not None
    fore = np.linalg.norm(kp[idx["l_wrist"]] - kp[idx["l_elbow"]])
    expected_size = cfg["tracking"]["hands"]["hand_size_forearm_ratio"] * fore
    assert np.isclose(spec["hand_size"], expected_size)
    assert np.isclose(spec["crop_side"], cfg["tracking"]["hands"]["crop_scale"] * expected_size)
    d = kp[idx["l_wrist"]] - kp[idx["l_elbow"]]
    d = d / np.linalg.norm(d)
    exp_c = kp[idx["l_wrist"]] + 0.35 * expected_size * d
    assert np.allclose([spec["cx"], spec["cy"]], exp_c)
    # low wrist confidence -> no crop
    c2 = conf.copy()
    c2[idx["l_wrist"]] = 0.01
    assert hand_crop_spec(kp, c2, "l", cfg["tracking"]["hands"]) is None
    h = head_crop_spec(kp, conf, cfg["tracking"]["face"])
    assert h is not None and h["crop_side"] > 0
    assert np.allclose([h["cx"], h["cy"]], kp[idx["head"]])


# ---------------------------------------------------------------- hand assign
def _plausible_hit(full_pts: np.ndarray, score: float = 0.9, label: str = "Left",
                   world: np.ndarray | None = None) -> dict:
    """A hand-shaped 21-landmark hit already in FULL-res pixel coordinates."""
    return {"pts_full": full_pts, "world": world, "score": score, "label": label}


def _hand_shape(cx: float, cy: float, s: float = 100.0) -> np.ndarray:
    """A plausible open right-like hand: wrist at (cx, cy), fingers pointing
    down (+y), thumb on the -x side, finger lengths ~0.6-0.8 s."""
    p = np.zeros((21, 2))
    p[0] = [cx, cy]
    p[1] = [cx - 0.35 * s, cy + 0.15 * s]
    p[2] = [cx - 0.55 * s, cy + 0.35 * s]
    p[3] = [cx - 0.65 * s, cy + 0.55 * s]
    p[4] = [cx - 0.70 * s, cy + 0.70 * s]
    base = {5: (-0.35, 0.85), 9: (-0.10, 0.95), 13: (0.12, 0.92), 17: (0.32, 0.82)}
    for k, (mcp, tip) in enumerate(((5, 8), (9, 12), (13, 16), (17, 20))):
        bx, by = base[mcp]
        p[mcp] = [cx + bx * s, cy + by * s]
        p[mcp + 1] = [cx + bx * s, cy + (by + 0.28) * s]
        p[mcp + 2] = [cx + bx * s, cy + (by + 0.50) * s]
        p[mcp + 3] = [cx + bx * s, cy + (by + 0.70) * s]
    return p


def _mirror(p: np.ndarray) -> np.ndarray:
    q = p.copy()
    q[:, 0] = 2 * q[0, 0] - q[:, 0]
    # swapping index/pinky MCPs keeps the same chirality as the original
    for a, b in ((5, 17), (6, 18), (7, 19), (8, 20)):
        q[[a, b]] = q[[b, a]]
    return q


class _StubHands(HandTracker):
    """HandTracker with the landmarker replaced by a scripted list of hits.

    Each scripted hit is either None (miss), a (crop, hand_size) callable
    returning a plausible/invalid hit, or a full-res array."""

    def __init__(self, cfg, hits):
        self.cfg = (cfg.get("tracking") or {}).get("hands") or {}
        self.min_conf = float(self.cfg.get("min_confidence", 0.5))
        self.min_validated = float(self.cfg.get("min_confidence_validated", 0.5))
        self.time_s = 0.0
        self.calls = 0
        self.frames = 0
        self.duplicate_dropped = 0
        self.rejected = 0
        self.flagged = 0
        self.redetects = 0
        self.orient = [float(a) for a in (self.cfg.get("orientations") or [0, 90, 180, 270])]
        self.rotate_upright = bool(self.cfg.get("rotate_upright", False))
        self.use_predict = bool(self.cfg.get("predict_center", False))
        self.max_retry_extra = int(self.cfg.get("max_orientation_retries", 3))
        self.redetect_scale = float(self.cfg.get("redetect_scale", 1.6))
        self._last_ts = [0, 0, 0]
        self._prev_pts = {"l": None, "r": None}
        self._world_axes = tuple(int(a) for a in cfg["skeleton"].get("world_axes", (0, -1, -2)))
        self.max_wrist_offset_frac = float(self.cfg.get("max_wrist_offset_frac", 0.75))
        self.wrong_hand_rejected = 0
        self._hits = list(hits)
        self._crops = []

    def _run_crop(self, crop, side, timestamp):
        self.calls += 1
        self._crops.append((crop, side))
        if not self._hits:
            return None
        h = self._hits.pop(0)
        if h is None:
            return None
        if callable(h):
            return h(crop)
        full = np.asarray(h, dtype=float)
        loc = (full - np.array([crop.cx, crop.cy])) @ crop.R + crop.side / 2.0
        return {"pts": loc, "world": None, "score": 0.9, "label": "Left"}


def _to_crop(full: np.ndarray):
    def f(crop):
        loc = (full - np.array([crop.cx, crop.cy])) @ crop.R + crop.side / 2.0
        return {"pts": loc, "world": None, "score": 0.9, "label": "Right"}
    return f


def _body_frame(cfg):
    names = list(cfg["skeleton"]["joints"])
    idx = {n: i for i, n in enumerate(names)}
    kp = np.zeros((24, 2))
    conf = np.ones(24)
    kp[idx["l_elbow"]], kp[idx["l_wrist"]] = [100, 100], [100, 300]
    kp[idx["r_elbow"]], kp[idx["r_wrist"]] = [900, 100], [900, 300]
    return kp, conf, idx


def test_hand_side_from_crop_not_label_and_duplicate_dropped():
    cfg = load_config()
    kp, conf, idx = _body_frame(cfg)
    img = np.zeros((1200, 1000, 3), dtype=np.uint8)
    hcfg = cfg["tracking"]["hands"]
    spec_l = hand_crop_spec(kp, conf, "l", hcfg)
    spec_r = hand_crop_spec(kp, conf, "r", hcfg)
    # both hands detected at the SAME full-res place (one physical hand):
    # wrists close together (crossed hands) so both hits pass the
    # wrong-hand wrist-offset gate and reach the duplicate check
    kp_x = kp.copy()
    kp_x[idx["l_elbow"]], kp_x[idx["l_wrist"]] = [480, 200], [480, 400]
    kp_x[idx["r_elbow"]], kp_x[idx["r_wrist"]] = [520, 200], [520, 400]
    spec_x = hand_crop_spec(kp_x, conf, "l", hcfg)
    same_l = _hand_shape(500, 400, 0.5 * spec_x["hand_size"])
    same_r = _mirror(same_l)
    tr = _StubHands(cfg, [_to_crop(same_l), _to_crop(same_r)])
    out = tr.detect(img, kp_x, conf, 0.0)
    assert out["l"] is not None and out["r"] is None
    assert tr.duplicate_dropped == 1
    # label was "Right" for the left crop but it is still assigned to "l"
    assert out["l"]["label"] == "Right"
    # separated wrists -> both kept, labels ignored for assignment
    sep_l = _hand_shape(200, 300, 0.5 * spec_l["hand_size"])
    sep_r = _mirror(_hand_shape(800, 300, 0.5 * spec_r["hand_size"]))
    tr = _StubHands(cfg, [_to_crop(sep_l), _to_crop(sep_r)])
    out = tr.detect(img, kp, conf, 0.0)
    assert out["l"] is not None and out["r"] is not None
    assert tr.duplicate_dropped == 0
    # first orientation misses -> second (90 deg) hit, flagged as redetect
    tr = _StubHands(cfg, [None, _to_crop(sep_l), None, _to_crop(sep_r)])
    tr.orient = [0.0, 90.0]
    tr.max_retry_extra = 3
    out = tr.detect(img, kp, conf, 0.0)
    assert out["l"] is not None and out["l"]["redetect"] and out["l"]["angle"] == pytest.approx(90.0)
    assert out["r"] is not None and out["r"]["redetect"]
    assert tr.calls == 4
    # with retries disabled (default), a miss on the first orientation is a miss
    tr = _StubHands(cfg, [None, _to_crop(sep_r)])
    out = tr.detect(img, kp, conf, 0.0)
    assert out["l"] is None and out["r"] is not None and not out["r"]["redetect"]
    assert tr.calls == 2
    # implausible garbage at high score is kept but flagged; low score is rejected
    garbage = np.zeros((21, 2))
    garbage[:, 0] = np.linspace(110, 150, 21)
    garbage[:, 1] = 330.0

    def high_garbage(crop):
        loc = (garbage - np.array([crop.cx, crop.cy])) @ crop.R + crop.side / 2.0
        return {"pts": loc, "world": None, "score": 0.99, "label": "Left"}

    tr = _StubHands(cfg, [high_garbage])
    tr.max_retry_extra = 0
    out = tr.detect(img, kp, conf, 0.0)
    assert out["l"] is not None and out["l"]["plausible"] is False and out["l"]["reasons"]
    assert tr.flagged == 1 and tr.rejected == 0
    tr = _StubHands(cfg, [lambda crop: {**high_garbage(crop), "score": 0.2}])
    tr.max_retry_extra = 0
    out = tr.detect(img, kp, conf, 0.0)
    assert out["l"] is None and tr.rejected == 1


def test_wrong_hand_hit_rejected_by_wrist_offset_gate():
    cfg = load_config()
    kp, conf, idx = _body_frame(cfg)
    img = np.zeros((1200, 1000, 3), dtype=np.uint8)
    hcfg = cfg["tracking"]["hands"]
    spec_l = hand_crop_spec(kp, conf, "l", hcfg)
    # a plausible hand shape at the OTHER wrist (the classic wrong-hand hit:
    # the other hand inside a large crop) must be rejected, not assigned
    wrong = _hand_shape(900, 300, 0.5 * spec_l["hand_size"])
    tr = _StubHands(cfg, [_to_crop(wrong)])
    tr.max_retry_extra = 0
    out = tr.detect(img, kp, conf, 0.0)
    assert out["l"] is None and tr.wrong_hand_rejected == 1
    # control: the same shape near the body wrist is kept
    right = _hand_shape(120, 300, 0.5 * spec_l["hand_size"])
    tr = _StubHands(cfg, [_to_crop(right)])
    tr.max_retry_extra = 0
    out = tr.detect(img, kp, conf, 0.0)
    assert out["l"] is not None and tr.wrong_hand_rejected == 0


def test_hand_crop_elbow_confidence_threshold():
    cfg = load_config()
    hcfg = cfg["tracking"]["hands"]
    idx = {n: i for i, n in enumerate(cfg["skeleton"]["joints"])}
    kp = np.zeros((24, 2))
    conf = np.ones(24)
    kp[idx["head"]] = [500, 150]
    kp[idx["l_shoulder"]] = [620, 300]
    kp[idx["r_shoulder"]] = [380, 300]
    kp[idx["l_elbow"]] = [680, 500]
    kp[idx["l_wrist"]] = [700, 700]
    kp[idx["r_elbow"]] = [320, 500]
    kp[idx["r_wrist"]] = [300, 700]
    kp[idx["l_ankle"]] = [580, 1050]
    kp[idx["r_ankle"]] = [420, 1050]
    # elbow confident -> forearm direction and forearm-based size
    spec = hand_crop_spec(kp, conf, "r", hcfg)
    assert spec["source"] == "forearm"
    d = kp[idx["r_wrist"]] - kp[idx["r_elbow"]]
    assert np.allclose(spec["dir"], d / np.linalg.norm(d))
    # elbow between the cleanup gate (0.3) and min_elbow_confidence (0.5):
    # it still tracks the arm, but the crop is aimed shoulder->wrist and
    # sized from body height instead of the uncertain forearm
    conf2 = conf.copy()
    conf2[idx["r_elbow"]] = 0.4
    spec = hand_crop_spec(kp, conf2, "r", hcfg)
    assert spec is not None and spec["source"] == "body_height"
    sw = kp[idx["r_wrist"]] - kp[idx["r_shoulder"]]
    sw = sw / np.linalg.norm(sw)
    assert np.allclose(spec["dir"], sw)
    exp_c = kp[idx["r_wrist"]] + 0.35 * spec["hand_size"] * sw
    assert np.allclose([spec["cx"], spec["cy"]], exp_c)
    # forearm projected short (arm pointing at the camera) with a confident
    # elbow: the forearm-based size collapses, so the body-height floor wins
    # (measured on samples/real/DOOOOM.mp4 arm-forward segment)
    kp_f = kp.copy()
    kp_f[idx["r_elbow"]] = [305, 655]
    spec = hand_crop_spec(kp_f, conf, "r", hcfg)
    assert spec is not None and spec["source"] == "body_height"
    flen_f = float(np.linalg.norm(kp_f[idx["r_wrist"]] - kp_f[idx["r_elbow"]]))
    assert spec["hand_size"] > float(hcfg["hand_size_forearm_ratio"]) * flen_f


def test_postprocess_repairs_swapped_hands_and_rejects_far_wrist():
    from mocap.tracking.hands import postprocess_hand

    cfg = load_config()
    n = 4
    bw = {"l": np.tile([100.0, 100.0], (n, 1)), "r": np.tile([300.0, 100.0], (n, 1))}
    pl = _hand_shape(100, 100, 80.0)
    pr = _hand_shape(300, 100, 80.0)
    raw = [{"l": _hand_rec(pr, "l"), "r": _hand_rec(pl, "r")} for _ in range(n)]
    out = postprocess_hand(raw, n, cfg, 30.0, (500, 300), (500, 300), bw)
    assert out["report"]["hand_swaps_corrected"] >= 1
    assert out["l"]["detected"].all() and out["r"]["detected"].all()
    assert np.allclose(out["l"]["pts2d"][:, 0], bw["l"][0], atol=1.0)
    assert np.allclose(out["r"]["pts2d"][:, 0], bw["r"][0], atol=1.0)
    # a record implausibly far from its body wrist is dropped, not tracked
    raw2 = [{"r": _hand_rec(_hand_shape(430, 260, 80.0), "r")}]
    bw2 = {"l": np.zeros((1, 2)), "r": np.array([[300.0, 100.0]])}
    out2 = postprocess_hand(raw2, 1, cfg, 30.0, (500, 300), (500, 300), bw2)
    assert not out2["r"]["detected"][0]
    assert out2["report"]["r"]["wrong_wrist_rejected"] == 1


def test_hand_plausibility_checks():
    hcfg = load_config()["tracking"]["hands"]
    good = _hand_shape(100, 100, 100.0)
    ok, why = hand_plausibility(good, 100.0, None, hcfg)
    assert ok, why
    # nonfinite
    bad = good.copy()
    bad[3, 0] = np.nan
    assert not hand_plausibility(bad, 100.0, None, hcfg)[0]
    # size ratio: hand way too large for the estimate
    assert not hand_plausibility(good, 25.0, None, hcfg)[0]
    # finger bone too long vs palm
    bad = good.copy()
    bad[8] = bad[7] + (bad[7] - bad[6]) * 12.0
    assert "finger_too_long" in hand_plausibility(bad, 100.0, None, hcfg)[1]
    # collapsed palm: index and pinky MCPs coincide
    bad = good.copy()
    bad[17] = bad[5]
    assert "palm_collapsed" in hand_plausibility(bad, 100.0, None, hcfg)[1]
    # fingertip X-crossing of non-adjacent fingers: the index tip bone and
    # the pinky tip bone cross at (260, 190) with 1/3 along each
    bad = good.copy()
    bad[7] = [260.0, 170.0]
    bad[8] = [260.0, 230.0]
    bad[19] = [100.0, 190.0]
    bad[20] = [400.0, 190.0]
    bad[17] = [250.0, 150.0]
    bad[18] = [250.0, 180.0]
    ok_x, why_x = hand_plausibility(bad, 100.0, None, hcfg)
    assert not ok_x and "self_intersection" in " ".join(why_x), (ok_x, why_x)
    # adjacent fingers touching sides does not count as garbage
    touching = good.copy()
    touching[10] = good[6] + np.array([6.0, 0.0])
    touching[11] = good[7] + np.array([6.0, 0.0])
    touching[12] = good[8] + np.array([6.0, 0.0])
    assert hand_plausibility(touching, 100.0, None, hcfg)[0]
    # 3D edge-on palm normal (world axes: palm normal along the view axis)
    w = np.zeros((21, 3))
    w[0] = [0, 0, 0]
    w[9] = [0, 0.09, 0]
    w[5] = [-0.03, 0.08, 0.0]
    w[17] = [0.03, 0.08, 0.0]
    # cross(y, x) = -z -> |z| = 1 -> fine; rotate palm so the normal is along x
    w2 = w.copy()
    w2[:, 0] = w[:, 2]
    w2[:, 2] = w[:, 0]
    ok2, why2 = hand_plausibility(good, 100.0, w2, hcfg)
    assert not ok2 and "palm_edge_on" in why2


class _RecordingHands(HandTracker):
    def __init__(self, cfg):
        self.cfg = (cfg.get("tracking") or {}).get("hands") or {}
        self.min_conf = float(self.cfg.get("min_confidence", 0.5))
        self.min_validated = float(self.cfg.get("min_confidence_validated", 0.5))
        self.time_s = 0.0
        self.calls = 0
        self.frames = 0
        self.duplicate_dropped = 0
        self.rejected = 0
        self.flagged = 0
        self.redetects = 0
        self.orient = [float(a) for a in (self.cfg.get("orientations") or [0, 90, 180, 270])]
        self.rotate_upright = bool(self.cfg.get("rotate_upright", False))
        self.use_predict = bool(self.cfg.get("predict_center", False))
        self.max_retry_extra = int(self.cfg.get("max_orientation_retries", 3))
        self.redetect_scale = float(self.cfg.get("redetect_scale", 1.6))
        self._last_ts = [0, 0, 0]
        self._prev_pts = {"l": None, "r": None}
        self._world_axes = tuple(int(a) for a in cfg["skeleton"].get("world_axes", (0, -1, -2)))
        self.max_wrist_offset_frac = float(self.cfg.get("max_wrist_offset_frac", 0.75))
        self.wrong_hand_rejected = 0
        self._crops = []

    def _run_crop(self, crop, side, timestamp):
        self.calls += 1
        self._crops.append((crop, side))
        return None


# ---------------------------------------------------------------- temporal
def test_hand_temporal_predict_fade_blend_and_labels_ignored():
    cfg = load_config()
    hcfg = cfg["tracking"]["hands"]
    pred = int(hcfg["predict_frames"])
    blend = int(hcfg["blend_frames"])
    fade = max(int(hcfg["fade_frames"]), 1)
    T = 2 + pred + fade + 3 + blend + 4
    raw = [{k: None for k in ("l", "r")} for _ in range(T)]
    body_wrist = {"l": np.tile([100.0, 200.0], (T, 1)), "r": np.tile([300.0, 200.0], (T, 1))}
    gap = pred + fade + 3
    ret = 2 + gap
    for side in ("l", "r"):
        pts = np.zeros((21, 2))
        pts[:, 0] = np.linspace(0, 60, 21)
        pts[:, 1] = np.linspace(0, -60, 21)
        w = np.zeros((21, 3))
        w[:, 1] = np.linspace(0, 0.17, 21)
        rec = {"pts_full": (body_wrist[side][0] + pts) * 2, "world_cam": w, "score": 0.9,
               "label": "Right" if side == "l" else "Left",  # wrong on purpose
               "hand_size": 130.0, "crop_side": 325.0, "crop_box": [0, 0, 325],
               "redetect": False}
        raw[0][side] = rec
        raw[1][side] = rec
        for t in range(2, ret):
            raw[t][side] = None
        for t in range(ret, T):
            raw[t][side] = rec
    tracks = postprocess_hand(raw, T, cfg, 30.0, (540, 960), (1080, 1920), body_wrist)
    for side in ("l", "r"):
        tr = tracks[side]
        st = tr["state"]
        assert st[0] == STATE_TRACKED and st[1] == STATE_TRACKED
        # gaps 1..predict_frames are PREDICTED (offline prediction, not frozen)
        for g in range(1, pred + 1):
            assert st[1 + g] == STATE_PREDICTED
        # then FADED for fade_frames, then RELAXED
        assert st[2 + pred] == STATE_FADED
        assert st[1 + pred + fade] == STATE_FADED
        assert st[2 + pred + fade] == STATE_RELAXED
        # tracking returns after the hand relaxed: blend-in frames then tracked
        assert st[ret] == STATE_BLEND
        assert tr["weight"][ret] < 1.0
        assert st[ret + blend - 1] == STATE_TRACKED
        assert np.isclose(tr["weight"][ret + blend - 1], 1.0)
        assert tr["weight"][2 + pred] < 1.0
        # handedness label mismatch recorded but never used for assignment
        rep = tracks["report"][side]
        assert rep["handedness_label_mismatch"] == 2 + (T - ret)
        assert rep["detected_frames"] == 2 + (T - ret)
        assert rep["mean_score"] == pytest.approx(0.9)
        assert 0.0 < rep["detection_rate"] < 1.0
        # predicted/faded 2D anchored at body wrist
        assert np.allclose(tr["pts2d"][0, 0], body_wrist[side][0])
        # predicted frames interpolate between the neighbours: with identical
        # neighbours the pose equals the neighbours (no teleport to rest)
        assert np.allclose(tr["world_rel"][3], tr["world_rel"][0], atol=1e-9)
    # all-missing hand stays relaxed with the default rest hand
    tracks2 = postprocess_hand([{} for _ in range(10)], 10, cfg, 30.0,
                               (540, 960), (1080, 1920), body_wrist)
    for side in ("l", "r"):
        assert (tracks2[side]["state"] == STATE_RELAXED).all()
        assert np.allclose(tracks2[side]["world_rel"][0],
                           default_hand_local(side, hcfg["relaxed_flex_deg"]))


def test_hand_prediction_interpolates_both_sides_offline():
    """A gap between two different detections is interpolated (uses the future
    frame too), and a hand that returns after a gap blends from the predicted
    pose so there is no pop."""
    cfg = load_config()
    hcfg = cfg["tracking"]["hands"]
    pred = int(hcfg["predict_frames"])
    blend = int(hcfg["blend_frames"])
    T = pred + 2 + blend + 2
    raw = [{k: None for k in ("l", "r")} for _ in range(T)]
    body_wrist = {"l": np.tile([100.0, 200.0], (T, 1)), "r": np.tile([300.0, 200.0], (T, 1))}
    side = "l"
    w0 = np.zeros((21, 3))
    w0[:, 1] = np.linspace(0, 0.17, 21)
    w1 = w0.copy()
    w1[:, 0] = np.linspace(0, 0.05, 21)
    for t, w in ((0, w0), (pred + 1, w1), (pred + 1 + blend, w1)):
        raw[t][side] = {"pts_full": (body_wrist[side][0] + w[:, :2] * 200) * 2, "world_cam": w,
                        "score": 0.9, "label": "Left", "hand_size": 130.0,
                        "crop_side": 325.0, "crop_box": [0, 0, 325], "redetect": False}
    tracks = postprocess_hand(raw, T, cfg, 30.0, (540, 960), (1080, 1920), body_wrist)
    tr = tracks[side]
    st = tr["state"]
    mid = 1 + pred // 2
    assert st[mid] == STATE_PREDICTED
    # interpolation uses the later detection: somewhere between w0 and w1
    assert not np.allclose(tr["world_rel"][mid], w0)
    assert not np.allclose(tr["world_rel"][mid], w1)
    # returning frame blends from the predicted pose (weight < 1, pose shifted)
    ret = pred + 1 + blend
    assert st[ret] == STATE_BLEND
    assert 0.0 < tr["weight"][ret] < 1.0
    # the predicted pose right before the return is close to the next pose
    # (short gap), so the return step is small
    step = np.abs(tr["world_rel"][ret] - tr["world_rel"][ret - 1]).max()
    assert step < np.abs(w1 - w0).max()


# ---------------------------------------------------------------- fit/BVH
def test_extended_skeleton_and_apply_hands_fingers_bvh_roundtrip(tmp_path):
    cfg = load_config()
    fit, skel = _body_fit(cfg, T=10)
    T = 10
    raw, body_wrist = _hand_records(cfg, fit, skel, T=T)
    tracks = postprocess_hand(raw, T, cfg, 30.0, (540, 960), (1080, 1920), body_wrist)
    fit2, rep = apply_hands(fit, tracks, cfg, 30.0, cfg["skeleton"], skel)
    skel_ext = extended_skeleton(cfg["skeleton"])
    assert skel_ext.n == 64 and len(all_finger_joints()) == 40
    assert rep["n_joints"] == 64
    assert len(fit2.hand_report["joints"]) == 64
    assert fit2.offsets.shape == (64, 3)
    assert fit2.euler.shape == (T, 64, 3)
    assert fit2.positions.shape == (T, 64, 3)
    assert np.isfinite(fit2.euler).all()
    # finger offsets are non-zero and body wrist positions stay anchored
    assert np.linalg.norm(fit2.offsets[24:], axis=1).min() > 1e-4
    idx0 = {n: i for i, n in enumerate(skel.joints)}
    assert np.allclose(fit2.positions[:, idx0["l_wrist"]], fit.positions[:, idx0["l_wrist"]])
    assert np.allclose(fit2.positions[:, idx0["r_wrist"]], fit.positions[:, idx0["r_wrist"]])
    # fitted hand should be near the (consistent, open-hand) tracked landmarks
    assert fit2.hand_report["fit_error_cm"]["l"] is not None
    assert fit2.hand_report["fit_error_cm"]["l"] < 15.0
    # stretch ratio of the extended target (should be ~1 for consistent bones)
    assert 0.8 < fit2.stretch_ratio < 1.2
    # export with the extended hierarchy in the standard BVH convention and
    # FK round trip (frame0 rest: the fitted rest offsets are the rest skeleton)
    from mocap.export.bvh import fk_standard
    from mocap.export.rest import to_standard

    out = tmp_path / "hands.bvh"
    names = fit2.hand_report["joints"]
    F = np.asarray(fit2.offsets, dtype=np.float64)
    eu = to_standard(fit2.euler, F, F, fit2.hand_report["parents"], names, skel.channels)
    write_bvh(str(out), F, eu, fit2.hand_report["parents"],
              names, fps=30.0, root_translation=fit2.root_translation,
              channels=skel.channels)
    d = parse_bvh(str(out))
    assert len(d["names"]) == 64 and d["n_frames"] == T
    perm = [names.index(n) for n in d["names"]]
    fk = fk_from_parsed(d)
    exp = fk_standard(F, eu, fit2.hand_report["parents"], fit2.root_translation, skel.channels)
    assert np.abs(fk - exp[:, perm]).max() < 1e-5
    # stays close to the fit's own positions (measured on this synthetic hand
    # test: mean ~0.2 cm; multi-child wrist/root/thorax take a rigid compromise)
    err = np.linalg.norm(fk - fit2.positions[:, perm, :], axis=2) * 100.0
    assert err.mean() < 1.0 and err.max() < 8.0
    # parents order: hand joints before finger joints, body order unchanged
    assert names[:24] == list(skel.joints)
    assert fit2.hand_report["parents"][:1] == [-1]


def test_hand_return_after_long_gap_respects_step_cap(tmp_path):
    """A hand that disappears (> predict_frames) and comes back with a
    different pose must not pop: the return blend and wrist frame obey the
    configured max_step_deg cap (checked on the fitted local rotations, where
    the cap is applied)."""
    from mocap.skeleton.hand_model import all_finger_joints
    from mocap.skeleton.rotations import euler_to_matrix
    from mocap.tracking.hands import (
        STATE_BLEND, STATE_FADED, STATE_PREDICTED, STATE_RELAXED, STATE_TRACKED,
    )

    cfg = load_config()
    T = 24
    fit, skel = _body_fit(cfg, T=T)
    raw_a, body_wrist = _hand_records(cfg, fit, skel, T=T)
    raw_b, _ = _hand_records(cfg, fit, skel, T=T, twist_deg=35.0)
    raw = []
    for t in range(T):
        if t <= 3:
            raw.append(raw_a[t])
        elif t >= 18:
            raw.append(raw_b[t])
        else:
            raw.append({})
    tracks = postprocess_hand(raw, T, cfg, 30.0, (540, 960), (1080, 1920), body_wrist)
    st = tracks["l"]["state"]
    assert st[0] == STATE_TRACKED
    assert np.any(st == STATE_PREDICTED)
    assert np.any(st == STATE_FADED)
    assert st[18] == STATE_BLEND
    fit2, rep = apply_hands(fit, tracks, cfg, 30.0, cfg["skeleton"], skel)
    names = fit2.hand_report["joints"]
    R = euler_to_matrix(fit2.euler, skel.channels)          # (T, J, 3, 3)
    dR = np.matmul(R[1:].transpose(0, 1, 3, 2), R[:-1])
    tr = dR[..., 0, 0] + dR[..., 1, 1] + dR[..., 2, 2]
    per = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    hand_joints = {f"hand_{s}" for s in ("l", "r")} | {j[0] for j in all_finger_joints()}
    max_step = float(cfg["tracking"]["hands"]["smooth"]["max_step_deg"])
    wrist_step = float(cfg["tracking"]["hands"]["wrist"]["max_step_deg"])
    checked = 0
    for j, n in enumerate(names):
        if n in hand_joints:
            checked += 1
            cap = wrist_step if n in ("hand_l", "hand_r") else max_step
            assert float(np.nanmax(per[:, j])) <= cap + 1e0, (n, float(np.nanmax(per[:, j])))
    assert checked > 40


def test_apply_hands_palm_mode_relaxed_fingers_follow_palm():
    """Default mode (fingers: false): tracked palm orientation on hand_l/r
    plus constant relaxed finger curl on the 64-joint skeleton.  The wrist
    joint itself is NOT twisted (the old palm-only mode twisted it, and the
    standard-BVH conversion moved that twist onto the exported elbow)."""
    cfg = load_config()
    assert cfg["tracking"]["hands"]["enabled"] is True
    assert cfg["tracking"]["hands"]["fingers"] is False
    assert cfg["tracking"]["hands"]["min_confidence_validated"] >= 0.99
    cfg2 = load_config()
    cfg2["tracking"]["hands"]["fingers"] = False
    fit, skel = _body_fit(cfg2, T=8)
    raw, body_wrist = _hand_records(cfg2, fit, skel, T=8, twist_deg=0.0)
    tracks = postprocess_hand(raw, 8, cfg2, 30.0, (540, 960), (1080, 1920), body_wrist)
    fit_no, rep = apply_hands(fit, tracks, cfg2, 30.0, cfg2["skeleton"], skel)
    assert fit_no.euler.shape == (8, 64, 3)
    assert not rep["fingers"]
    names = fit_no.hand_report["joints"]
    idx = {n: i for i, n in enumerate(names)}
    bidx = {n: i for i, n in enumerate(skel.joints)}
    # wrist positions and wrist-joint rotations unchanged from the body fit
    for side in ("l", "r"):
        w = idx[f"{side}_wrist"]
        assert np.allclose(fit_no.positions[:, w], fit.positions[:, bidx[f"{side}_wrist"]])
        assert np.allclose(fit_no.euler[:, w], fit.euler[:, bidx[f"{side}_wrist"]])
    # finger rotations are the constant relaxed pose: identical every frame,
    # with real curl (not identity / stiff straight fingers)
    fing = [idx[d[0]] for d in all_finger_joints()]
    assert np.allclose(fit_no.euler[:, fing], fit_no.euler[0:1, fing])
    assert np.abs(fit_no.euler[0, fing]).max() > 0.15  # radians: real curl
    # a 40 deg palm twist changes the hand_l rotation (palm orientation),
    # not the wrist/elbow rotations
    raw_r, bw_r = _hand_records(cfg2, fit, skel, T=8, twist_deg=40.0)
    tracks_r = postprocess_hand(raw_r, 8, cfg2, 30.0, (540, 960), (1080, 1920), bw_r)
    fit_r, rep_r = apply_hands(fit, tracks_r, cfg2, 30.0, cfg2["skeleton"], skel)
    assert not np.allclose(fit_r.euler[:, idx["hand_l"]], fit_no.euler[:, idx["hand_l"]])
    assert np.allclose(fit_r.euler[:, idx["l_wrist"]], fit_no.euler[:, idx["l_wrist"]])
    assert np.allclose(fit_r.euler[:, idx["l_elbow"]], fit_no.euler[:, idx["l_elbow"]])
    assert rep_r["sides"]["l"]["twist_max_deg"] > 1.0

def test_anatomical_limit_helpers():
    lim = load_config()["tracking"]["hands"]["limits"]
    # non-thumb: mcp and pip nodes carry MCP limits; dip carries PIP; tip DIP
    for seg in ("mcp", "pip"):
        kind, l = _limits_for(seg, "index", lim)
        assert kind == "fa" and tuple(l[0]) == tuple(lim["finger_mcp_flex"])
        assert tuple(l[1]) == tuple(lim["finger_mcp_abduct"])
    kind, l = _limits_for("dip", "ring", lim)
    assert kind == "hinge" and tuple(l) == tuple(lim["finger_pip_flex"])
    kind, l = _limits_for("tip", "pinky", lim)
    assert kind == "hinge" and tuple(l) == tuple(lim["finger_dip_flex"])
    # thumb: cmc/mcp nodes carry CMC limits; ip carries MCP; tip carries IP
    kind, l = _limits_for("cmc", "thumb", lim)
    assert kind == "fa" and tuple(l[0]) == tuple(lim["thumb_cmc_flex"])
    kind, l = _limits_for("mcp", "thumb", lim)
    assert kind == "fa" and tuple(l[0]) == tuple(lim["thumb_cmc_flex"])
    kind, l = _limits_for("ip", "thumb", lim)
    assert kind == "hinge" and tuple(l) == tuple(lim["thumb_mcp_flex"])
    kind, l = _limits_for("tip", "thumb", lim)
    assert kind == "hinge" and tuple(l) == tuple(lim["thumb_ip_flex"])
    # clamps obey the configured ranges
    R_bad = _rot_x(np.radians(-170.0))
    Rc = _clamp_hinge(R_bad, -5.0, 80.0)
    f = np.degrees(np.arctan2(Rc[2, 1], Rc[1, 1]))
    assert -5.0 - 1e-6 <= f <= 80.0 + 1e-6
    R_bad2 = _rot_x(np.radians(150.0))
    Rc2 = _clamp_flex_abduct(R_bad2, (-20.0, 90.0), (-25.0, 25.0))
    # decompose back through the helper's own convention (z then x)
    f2 = np.degrees(np.arcsin(np.clip(Rc2[2, 1], -1, 1)))
    assert -20.0 - 1e-6 <= f2 <= 90.0 + 1e-6


# ---------------------------------------------------------------- face
def _face_rec(matrix_cam, value=1.0):
    bs = np.zeros(len(BLENDSHAPE_NAMES))
    bs[BLENDSHAPE_NAMES.index("jawOpen")] = value
    return {"matrix": np.vstack([np.hstack([matrix_cam, np.zeros((3, 1))]), [0, 0, 0, 1]]),
            "blendshapes": bs, "blendshape_names": list(BLENDSHAPE_NAMES),
            "pts_full": np.zeros((478, 2)), "crop_box": [0, 0, 100], "score": 1.0}


def test_face_gating_hidden_hold_fade_and_turned_away():
    cfg = load_config()
    fcfg = cfg["tracking"]["face"]
    fcfg = dict(fcfg)
    fcfg["hold_frames"] = 2
    fcfg["fade_frames"] = 2
    fcfg["max_yaw_deg"] = 60.0
    fcfg["max_pitch_deg"] = 40.0
    cfg["tracking"]["face"] = fcfg
    R30 = _rot_y(np.radians(30.0))
    R80 = _rot_y(np.radians(80.0))
    raw = [
        _face_rec(_camera_matrix_for_world_rotation(R30)),  # 0 tracked
        _face_rec(_camera_matrix_for_world_rotation(R30)),  # 1 tracked
        None, None, None, None, None,                     # 2-6 hidden
        _face_rec(_camera_matrix_for_world_rotation(R80)),  # 7 turned away
    ]
    out = postprocess_face(raw, len(raw), cfg, 30.0)
    st = out["state"]
    assert st[0] == FACE_STATE_TRACKED and st[1] == FACE_STATE_TRACKED
    assert st[2] == FACE_STATE_HELD and st[3] == FACE_STATE_HELD
    assert st[4] == FACE_STATE_FADED and st[5] == FACE_STATE_FADED
    assert st[6] == FACE_STATE_RELAXED
    assert out["weight"][2] == 1.0
    assert 0.0 < out["weight"][4] < 1.0
    assert np.allclose(out["weight"][5:], 0.0)
    # blendshape held then faded to zero
    jaw = BLENDSHAPE_NAMES.index("jawOpen")
    assert out["blendshapes"][2, jaw] == pytest.approx(1.0)
    assert 0.0 < out["blendshapes"][4, jaw] < 1.0
    assert out["blendshapes"][5, jaw] == pytest.approx(0.0)
    # turned away at 80 deg after the face relaxed: gated, and the stale head
    # rotation is NOT resurrected (weight stays 0)
    assert st[7] == FACE_STATE_TURNED_AWAY
    assert out["report"]["turned_away_frames"] == 1
    assert out["report"]["hidden_frames"] == 5
    assert out["weight"][7] == 0.0
    assert out["blendshapes"][7, jaw] == pytest.approx(0.0)
    # turned away right after a valid frame: head rotation held, expression faded
    raw_ta = [_face_rec(_camera_matrix_for_world_rotation(R30)),
              _face_rec(_camera_matrix_for_world_rotation(R80))]
    out_ta = postprocess_face(raw_ta, 2, cfg, 30.0)
    assert out_ta["state"][1] == FACE_STATE_TURNED_AWAY
    assert out_ta["weight"][1] == 1.0
    assert 0.0 <= out_ta["blendshapes"][1, jaw] < 1.0
    # facing away for a new sequence with no prior face -> gated, no crash
    out2 = postprocess_face([_face_rec(_camera_matrix_for_world_rotation(R80))], 1, cfg, 30.0)
    assert out2["state"][0] == FACE_STATE_TURNED_AWAY
    assert out2["weight"][0] == 0.0
    # matrix rotation is the world rotation (yaw ~30 deg where tracked)
    assert out["yaw"][0] == pytest.approx(30.0, abs=2.0)
    assert out["pitch"][0] == pytest.approx(0.0, abs=2.0)


def test_face_export_files(tmp_path):
    cfg = load_config()
    R = _rot_y(np.radians(10.0))
    raw = [_face_rec(_camera_matrix_for_world_rotation(R), value=0.7) for _ in range(4)]
    out = postprocess_face(raw, 4, cfg, 25.0)
    bvh = tmp_path / "clip.bvh"
    files = write_face_files(bvh, out, 25.0)
    assert len(files) == 2
    jp = tmp_path / "clip.face.json"
    cp = tmp_path / "clip.face.csv"
    data = json.loads(jp.read_text(encoding="utf-8"))
    assert data["format"] == "light_mocap_face_blendshapes_v1"
    assert data["n_frames"] == 4 and len(data["blendshape_names"]) == 52
    assert len(data["blendshapes"]) == 4 and len(data["blendshapes"][0]) == 52
    assert data["blendshapes"][0][BLENDSHAPE_NAMES.index("jawOpen")] == pytest.approx(0.7)
    lines = cp.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("frame,time,_neutral,browDownLeft")
    assert len(lines[0].split(",")) == 2 + 52
    assert len(lines) == 5


def test_apply_face_preserves_neck_head_positions_and_twists():
    cfg = load_config()
    fit, skel = _body_fit(cfg, T=5)
    idx = {n: i for i, n in enumerate(skel.joints)}
    R = _rot_x(np.radians(20.0)) @ _rot_y(np.radians(25.0))
    face = {"rotation": np.tile(R, (5, 1, 1)), "weight": np.ones(5)}
    fit2, rep = apply_face(fit, face, cfg, skel)
    assert rep["rotation_override_frames"] == 5
    assert rep["max_twist_deg"] > 1.0
    # twist is capped by tracking.face.max_twist_deg
    cap = float(cfg["tracking"]["face"]["max_twist_deg"])
    assert rep["max_twist_deg"] <= cap + 1e-6
    # an axial 180-deg ambiguity (head facing away) is clamped to the cap
    R180 = np.eye(3)
    R180[0, 0] = -1.0
    R180[1, 1] = -1.0
    face180 = {"rotation": np.tile(R180, (5, 1, 1)), "weight": np.ones(5)}
    _f180, rep180 = apply_face(fit, face180, cfg, skel)
    assert rep180["max_twist_deg"] <= cap + 1e-6
    # neck and head positions are preserved (twists are about their rest bone axes)
    for name in ("neck", "head"):
        j = idx[name]
        assert np.allclose(fit2.positions[:, j], fit.positions[:, j], atol=1e-5)
    # head_top follows the face pitch/roll, so it moves for a pitched face
    top = idx["head_top"]
    assert np.linalg.norm(fit2.positions[:, top] - fit.positions[:, top], axis=1).max() > 1e-3
    # head rotation actually changed
    assert not np.allclose(fit2.euler[:, idx["head"]], fit.euler[:, idx["head"]])
    assert not np.allclose(fit2.euler[:, idx["neck"]], fit.euler[:, idx["neck"]])
    # weight 0 leaves the fit unchanged
    face0 = {"rotation": np.tile(np.eye(3), (5, 1, 1)), "weight": np.zeros(5)}
    fit0, rep0 = apply_face(fit, face0, cfg, skel)
    assert rep0["rotation_override_frames"] == 0
    assert np.allclose(fit0.positions, fit.positions)
    assert np.allclose(fit0.euler, fit.euler)


# ---------------------------------------------------------------- GUI helpers
def test_gui_settings_map_hands_and_face():
    from mocap.gui.settings import DEFAULTS, apply_settings, sanitize, settings_to_dict

    assert DEFAULTS["hands_enabled"] is True  # on by default since 2026-12-25
    assert DEFAULTS["face_enabled"] is False
    cfg = load_config()
    c = apply_settings(cfg, {"hands_enabled": True, "face_enabled": True})
    assert c["tracking"]["hands"]["enabled"] is True
    assert c["tracking"]["face"]["enabled"] is True
    # defaults: hands on, face off until validated
    c0 = apply_settings(cfg, {})
    assert c0["tracking"]["hands"]["enabled"] is True
    assert c0["tracking"]["face"]["enabled"] is False
    s = sanitize({"hands_enabled": 1, "face_enabled": 0})
    assert s["hands_enabled"] is True and s["face_enabled"] is False
    d = settings_to_dict({"hands_enabled": True, "face_enabled": True})
    assert d["mapped"]["tracking.hands.enabled"] is True
    assert d["mapped"]["tracking.face.enabled"] is True


def test_hands_from_npz_and_quality_fill(tmp_path):
    from mocap.gui.preview import hands_from_npz

    p = tmp_path / "x.kp2d.npz"
    pts = np.zeros((3, 21, 2), dtype=np.float32)
    np.savez_compressed(p, kp=np.zeros((3, 24, 2)), conf=np.ones((3, 24)),
                        hand_l=pts, hand_l_conf=np.ones(3), hand_l_state=np.ones(3, dtype=np.int8))
    z = np.load(p)
    h = hands_from_npz(z)
    assert h is not None and "l" in h and "r" not in h
    assert h["l"]["pts"].shape == (3, 21, 2)
    # no hand arrays -> None
    p2 = tmp_path / "y.kp2d.npz"
    np.savez_compressed(p2, kp=np.zeros((3, 24, 2)), conf=np.ones((3, 24)))
    assert hands_from_npz(np.load(p2)) is None


def test_draw_hands_overlay_and_3d_fingers():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from mocap.gui.preview import HAND_COLORS, draw_hands_frame
    from mocap.gui.skeleton3d import SkeletonView

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    pts = np.zeros((21, 2))
    pts[:, 0] = np.linspace(50, 150, 21)
    pts[:, 1] = np.linspace(50, 150, 21)
    hands = {"l": {"pts": pts[None], "conf": np.array([0.9]), "state": np.array([1])}}
    out = draw_hands_frame(img, hands, 0)
    assert out is not img
    # left hand colour appears on the line
    assert np.any(np.all(out.reshape(-1, 3) == np.array(HAND_COLORS["l"]), axis=1))
    # predicted / relaxed states are drawn dashed in a different colour
    from mocap.gui.preview import RELAXED_COLOR, hand_state_style
    hands_pred = {"l": {"pts": pts[None], "conf": np.array([0.9]), "state": np.array([2])}}
    out_pred = draw_hands_frame(img, hands_pred, 0)
    assert out_pred is not img
    col_p, dashed_p, _ = hand_state_style("l", 2)
    assert dashed_p and col_p != HAND_COLORS["l"]
    assert np.any(np.all(out_pred.reshape(-1, 3) == np.array(col_p), axis=1))
    # the solid tracked colour must NOT appear on a predicted frame
    assert not np.any(np.all(out_pred.reshape(-1, 3) == np.array(HAND_COLORS["l"]), axis=1))
    hands_off = {"l": {"pts": pts[None], "conf": np.array([0.9]), "state": np.array([0])}}
    out_off = draw_hands_frame(img, hands_off, 0)
    assert out_off is not img
    col_r, dashed_r, _ = hand_state_style("l", 0)
    assert dashed_r and col_r == RELAXED_COLOR
    assert np.any(np.all(out_off.reshape(-1, 3) == np.array(RELAXED_COLOR), axis=1))
    # face outline is drawn on a copy when landmarks are present
    from mocap.gui.face_panel import FACE_COLOR
    from mocap.gui.preview import draw_face_frame
    fpts = np.zeros((478, 2))
    for k, chain in enumerate(([127, 132, 58, 172], [70, 63, 105, 66])):
        for i, idx in enumerate(chain):
            fpts[idx] = [40 + 20 * i, 40 + 15 * k]
    face = {"pts": fpts[None], "state": np.array([1])}
    out_f = draw_face_frame(img, face, 0)
    assert out_f is not img
    assert np.any(np.all(out_f.reshape(-1, 3) == np.array(FACE_COLOR), axis=1))
    # skeleton view accepts the extended 64-joint skeleton and draws fingers
    pytest.importorskip("PySide6.QtWidgets")  # QtWidgets, not PySide6: skip when system Qt libs (libEGL) are missing
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    skel_names = list(load_config()["skeleton"]["joints"])
    names = skel_names + [n for n, *_ in all_finger_joints()]
    pos = np.zeros((2, len(names), 3))
    pos[:, :, 1] = 1.0
    pos[:, :, 0] = np.linspace(-0.3, 0.3, len(names))
    sv = SkeletonView()
    sv.set_skeleton(names, pos, None)
    assert len(sv._extra_bones) == 40
    img3 = sv.render_to_image(240, 240)
    assert img3.width() == 240 and img3.height() == 240
    # body-only skeleton has no extra bones
    sv.set_skeleton(skel_names, pos[:, :24], None)
    assert sv._extra_bones == []
    # 3D head preview: with head rotations supplied, the head gizmo is drawn
    # and a rotated head changes the rendered pixels
    head_rot = np.tile(np.eye(3), (2, 1, 1))
    sv.set_skeleton(skel_names, pos[:, :24], None, head_rot=head_rot)
    img_a = sv.render_to_image(240, 240)
    R = _rot_y(np.radians(60.0))
    head_rot2 = np.tile(R, (2, 1, 1))
    sv.set_skeleton(skel_names, pos[:, :24], None, head_rot=head_rot2)
    img_b = sv.render_to_image(240, 240)
    assert img_a != img_b
    sv.set_skeleton(skel_names, pos[:, :24], None, head_rot=None)
    img_c = sv.render_to_image(240, 240)
    assert img_c != img_a

    # face overlay + blendshape panel + hand state strip widgets paint without error
    from mocap.gui.face_panel import FacePanel, HandStateStrip

    fp = FacePanel()
    bs = np.zeros((4, len(BLENDSHAPE_NAMES)))
    bs[:, BLENDSHAPE_NAMES.index("jawOpen")] = np.linspace(0.0, 0.8, 4)
    fp.set_data(list(BLENDSHAPE_NAMES), bs, np.ones(4, dtype=int))
    fp.set_frame(2)
    fp.resize(260, 150)
    assert not fp.grab().isNull()
    fp_frames = [fp._frame]
    fp.set_frame(3)
    assert fp._frame == 3 and fp_frames == [2]
    st = HandStateStrip()
    st.set_data(hands={"l": {"state": np.array([1, 1, 2, 3, 0, 4, 1])},
                       "r": {"state": np.array([1, 2, 2, 2, 2, 1, 1])}}, n_frames=7)
    st.set_frame(3)
    st.resize(400, 50)
    img_strip = st.grab().toImage()
    assert not img_strip.isNull()
    app.processEvents()


def test_tracking_model_status_and_missing_model_refusal(tmp_path):
    from mocap.gui import main_window as mw
    from mocap.gui.preview import face_from_npz, hands_from_npz
    from mocap.real_clips import tracking_model_message, tracking_model_status

    cfg = load_config()
    st = tracking_model_status(cfg)
    assert set(st) == {"hands", "face"}
    for key in ("hands", "face"):
        assert st[key]["download"] == f"python scripts/download_models.py --only {key}"
        assert "enabled" in st[key] and "found" in st[key] and st[key]["model"]
    msg = tracking_model_message(st)
    assert "Hands: ON" in msg and "Face: OFF" in msg  # hands on by default and "model" in msg.lower()
    # point the model at a non-existing file: found False, message says missing
    cfg2 = load_config()
    cfg2["tracking"]["hands"]["model"] = str(tmp_path / "nope.task")
    cfg2["tracking"]["hands"]["enabled"] = True
    st2 = tracking_model_status(cfg2)
    assert st2["hands"]["found"] is False and st2["hands"]["enabled"] is True
    assert "Hands: ON (MODEL MISSING)" in tracking_model_message(st2)
    # GUI: header shows status, and the missing-model list drives the refusal
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")  # QtWidgets, not PySide6: skip when system Qt libs (libEGL) are missing
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    w = mw.MainWindow(settings_path=tmp_path / "s.json", auto_check=False)
    try:
        txt = w.track_status.text()
        assert "Hands: ON" in txt and "Face: OFF" in txt
        w.w_hands.setChecked(True)
        w.w_face.setChecked(False)
        w.cfg["tracking"]["hands"]["model"] = str(tmp_path / "missing.task")
        missing = w._tracking_missing_models()
        assert len(missing) == 1 and missing[0][0] == "hands"
        assert "--only hands" in missing[0][1]
        # startup check reports the missing model in the warning list + Quality row
        w._startup_check()
        warns = [w.warn_list.item(i).text() for i in range(w.warn_list.count())]
        assert any("model file missing" in t and "--only hands" in t for t in warns)
        assert w.quality_labels["hands"].text().startswith("model missing")
        assert "MODEL MISSING" in w.track_status.text()
        w.cfg["tracking"]["hands"]["model"] = str(load_config()["tracking"]["hands"]["model"])
        # header reflects the checkbox state (not just the config)
        w._update_tracking_status()
        assert "Hands: ON" in w.track_status.text()
    finally:
        w.close()
    # face sidecar arrays round-trip through the npz helpers
    ft = {"pts2d": np.zeros((3, 478, 2)), "blendshapes": np.zeros((3, 52)),
          "blendshape_names": list(BLENDSHAPE_NAMES), "state": np.ones(3, dtype=np.int8)}
    npz = tmp_path / "x.npz"
    np.savez_compressed(npz, kp=np.zeros((3, 24, 2)), conf=np.ones((3, 24)),
                        face_pts=ft["pts2d"], face_blendshapes=ft["blendshapes"],
                        face_names=np.asarray(ft["blendshape_names"], dtype="U32"),
                        face_state=ft["state"])
    z = np.load(npz)
    face = face_from_npz(z)
    assert face is not None and face["pts"].shape == (3, 478, 2)
    assert len(face["names"]) == 52 and face["state"][0] == 1
    assert hands_from_npz(z) is None
    app.processEvents()


def test_blender_face_script_helpers_and_apply(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import types

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "blender_apply_face.py"
    spec = importlib.util.spec_from_file_location("blender_apply_face", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # ARKit name matching: exact, Blender .L/.R and underscore variants
    keys = ["mouthSmile.L", "jawOpen", "browInnerUp"]
    assert mod.match_shape_key("mouthSmileLeft", keys) == "mouthSmile.L"
    assert mod.match_shape_key("jawOpen", keys) == "jawOpen"
    assert mod.match_shape_key("browInnerUp", keys) == "browInnerUp"
    assert mod.match_shape_key("mouthSmileLeft", ["mouthSmile_L"], "underscore") == "mouthSmile_L"
    assert mod.match_shape_key("mouthSmileLeft", ["mouthSmile.L"], "none") is None
    # face file round trip + rows_to_keys
    fp = tmp_path / "clip.face.json"
    fp.write_text(json.dumps({
        "format": "light_mocap_face_blendshapes_v1", "fps": 30.0, "n_frames": 3,
        "blendshape_names": ["jawOpen", "mouthSmileLeft"],
        "blendshapes": [[0.0, 0.1], [0.4, 0.2], [0.8, 0.3]],
        "states": ["tracked", "tracked", "tracked"]}), encoding="utf-8")
    face = mod.load_face(fp)
    assert face["names"] == ["jawOpen", "mouthSmileLeft"] and face["n_frames"] == 3
    assert mod.rows_to_keys(face) == 3
    # apply_face against a tiny fake bpy: creates missing keys, reuses matched ones
    keyed: list[tuple[str, int, float]] = []

    class _KB:
        def __init__(self, name):
            self.name = name
            self.value = 0.0

        def keyframe_insert(self, data_path, frame):
            keyed.append((self.name, int(frame), float(self.value)))

    class _FC:
        def __init__(self):
            self.keyframe_points = []

    class _Action:
        def __init__(self):
            self.fcurves = [_FC()]

    class _Anim:
        def __init__(self):
            self.action = _Action()

    class _Keys:
        def __init__(self, mesh):
            self._mesh = mesh
            self.animation_data = None

        @property
        def key_blocks(self):
            return self._mesh._blocks

    class _Mesh:
        def __init__(self, obj):
            self._obj = obj
            self._blocks = [_KB("Basis"), _KB("mouthSmile.L")]
            self.shape_keys = None

        def shape_key_add(self, name, from_mix=False):
            kb = _KB(name)
            self._blocks.append(kb)
            return kb

    class _Obj:
        def __init__(self, name):
            self.name = name
            self.type = "MESH"
            self.data = _Mesh(self)

        def shape_key_add(self, name, from_mix=False):
            kb = _KB(name)
            self.data._blocks.append(kb)
            self.data.shape_keys = _Keys(self.data)
            return kb

        @property
        def data_keys(self):
            return self.data.shape_keys

    obj = _Obj("FaceMesh")
    obj.data.shape_keys = _Keys(obj.data)
    obj.data.shape_keys.animation_data = _Anim()
    data = types.SimpleNamespace(objects={"FaceMesh": obj})
    context = types.SimpleNamespace(scene=types.SimpleNamespace(render=types.SimpleNamespace(fps=30)))
    fake_bpy = types.SimpleNamespace(data=data, context=context)
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    rep = mod.apply_face(face, mesh_name="FaceMesh", start_frame=1, quiet=True)
    assert rep["mesh"] == "FaceMesh"
    assert set(rep["keyed"]) == {"jawOpen", "mouthSmile.L"}
    assert "jawOpen" in rep["created"] and "mouthSmile.L" not in rep["created"]
    assert rep["n_frames"] == 3 and rep["end_frame"] == 3
    # every frame keyed with the right value
    jaw = [(f, v) for n, f, v in keyed if n == "jawOpen"]
    smile = [(f, v) for n, f, v in keyed if n == "mouthSmile.L"]
    assert jaw == [(1, 0.0), (2, 0.4), (3, 0.8)]
    assert smile == [(1, 0.1), (2, 0.2), (3, 0.3)]
    # no-create-missing reports missing keys instead of adding them
    obj2 = _Obj("PlainFace")
    obj2.data.shape_keys = _Keys(obj2.data)
    fake_bpy.data.objects["PlainFace"] = obj2
    rep2 = mod.apply_face(face, mesh_name="PlainFace", create_missing=False, quiet=True)
    assert set(rep2["keyed"]) == {"mouthSmile.L"}
    assert rep2["missing"] == ["jawOpen"]
    # CLI parser works without bpy
    ns = mod.parse_args(["--face", str(fp), "--mesh", "FaceMesh", "--start-frame", "5"])
    assert ns.face == str(fp) and ns.mesh == "FaceMesh" and ns.start_frame == 5
    assert ns.create_missing is True
    ns2 = mod.parse_args(["--face", str(fp), "--no-create-missing"])
    assert ns2.create_missing is False


# ------------------------------------------------------- step 8: fists / curl
def _synthetic_hand_px(flex_deg: float, side: str = "r") -> np.ndarray:
    """default_hand_local projected to 2D pixels around (200, 200)."""
    h = default_hand_local(side, flex_deg)
    return h[:, :2] * 1000.0 + np.array([200.0, 200.0])


def _hand_rec(pts_full: np.ndarray, side: str = "r", fist: bool | None = None) -> dict:
    from mocap.tracking.hands import hand_curl_metrics

    cfg = load_config()["tracking"]["hands"]
    m = hand_curl_metrics(pts_full, cfg)
    return {"pts_full": pts_full, "world_cam": None, "score": 0.95,
            "label": "Right" if side == "r" else "Left", "hand_size": 85.0,
            "plausible": True, "fist": bool(m["fist"]) if fist is None else fist,
            "curl": m}


def test_curl_metrics_open_fist_and_partial():
    from mocap.tracking.hands import hand_curl_metrics

    hcfg = load_config()["tracking"]["hands"]
    open_m = hand_curl_metrics(_synthetic_hand_px(0.0), hcfg)
    assert open_m["fist"] is False
    assert open_m["n_curled"] == 0
    assert set(open_m["extended"]) == {"thumb", "index", "middle", "ring", "pinky"}
    assert all(v == "extended" for v in open_m["state"].values())
    fist_m = hand_curl_metrics(_synthetic_hand_px(65.0), hcfg)
    assert fist_m["fist"] is True
    assert fist_m["n_curled"] == 4
    for f in ("index", "middle", "ring", "pinky"):
        assert fist_m["state"][f] == "curled"
        assert fist_m["bend_deg"][f] >= 90.0
        assert fist_m["chord"][f] <= 0.8
    # relaxed flex (15 deg) is not a fist
    rel_m = hand_curl_metrics(_synthetic_hand_px(15.0), hcfg)
    assert rel_m["fist"] is False
    # degenerate / non-finite input is handled without raising
    bad = hand_curl_metrics(np.full((21, 2), np.nan), hcfg)
    assert bad["fist"] is False and bad["curled"] == []


def test_fist_aware_gap_predicts_and_fades_toward_fist():
    import copy
    from mocap.tracking.hands import postprocess_hand

    n = 12
    raw_on = [{} for _ in range(n)]
    raw_off = [{} for _ in range(n)]
    p_open = _synthetic_hand_px(0.0)
    p_fist = _synthetic_hand_px(70.0)
    # detections: frame 0 open, frame 5 fist; gaps 1..4 and 6..11
    for raw, check in ((raw_on, True), (raw_off, False)):
        raw[0] = {"r": _hand_rec(p_open, "r", fist=False)}
        raw[5] = {"r": _hand_rec(p_fist, "r", fist=check)}
    cfg = load_config()
    cfg = copy.deepcopy(cfg)
    cfg["tracking"]["hands"].update({"predict_frames": 2, "fade_frames": 3,
                                     "blend_frames": 1, "fist_flex_deg": 65.0})
    # body wrist at the synthetic hand root (200, 200): postprocess now
    # rejects records implausibly far from their body wrist
    bw = {"l": np.tile([200.0, 200.0], (n, 1)), "r": np.tile([200.0, 200.0], (n, 1))}
    out_on = postprocess_hand(raw_on, n, cfg, 30.0, (400, 400), (400, 400), bw)
    out_off = postprocess_hand(raw_off, n, cfg, 30.0, (400, 400), (400, 400), bw)
    tr_on, tr_off = out_on["r"], out_off["r"]
    assert tr_on["state"][7] == STATE_PREDICTED
    assert bool(tr_on["fist"][7]) is True
    assert bool(tr_off["fist"][7]) is False
    # clip-end prediction after a fist keeps the fist shape (no open drift)
    fist_shape = tr_on["pts2d"][5] - np.zeros((21, 2))  # wrist at (0,0) in this setup? compare relative
    rel_on = tr_on["pts2d"][7] - tr_on["pts2d"][7][0]
    rel_fist = p_fist[:, :2] - p_fist[0, :2]
    assert np.allclose(rel_on, rel_fist, atol=0.5)
    rel_off = tr_off["pts2d"][7] - tr_off["pts2d"][7][0]
    assert float(np.linalg.norm(rel_off - rel_fist)) > 1.0
    # long gap after the fist: fade target is the fist pose (not relaxed open)
    assert tr_on["state"][10] == STATE_FADED or tr_on["state"][10] == STATE_RELAXED
    rel10_on = tr_on["pts2d"][10] - tr_on["pts2d"][10][0]
    rel10_off = tr_off["pts2d"][10] - tr_off["pts2d"][10][0]
    assert float(np.linalg.norm(rel10_on - rel_fist)) < float(np.linalg.norm(rel10_off - rel_fist))
    # after predict+fade (gap > 5) the hand falls back to relaxed open
    assert tr_on["state"][11] == STATE_RELAXED and bool(tr_on["fist"][11]) is False
    assert out_on["report"]["r"]["fist_detected_frames"] == 1
    assert out_on["report"]["r"]["fist_output_frames"] >= 3


def test_propagation_disabled_and_shape_metric():
    import copy
    from mocap.tracking.hands import _shape_diff_deg, propagate_hands

    cfg = copy.deepcopy(load_config())
    cfg["tracking"]["hands"]["propagation"]["enabled"] = False
    raw = [{"l": None, "r": None} for _ in range(4)]
    out, rep = propagate_hands("missing.mp4", raw, 4, cfg, (100, 100))
    assert out is raw and rep["enabled"] is False
    p0 = _synthetic_hand_px(0.0)
    p1 = _synthetic_hand_px(70.0)
    assert _shape_diff_deg(p0, p0) < 1e-6
    assert _shape_diff_deg(p0, p1) > 20.0


# --------------------------------------------------------- step 8: glTF export
def test_gltf_export_roundtrip_and_morph_weights(tmp_path):
    from types import SimpleNamespace

    from mocap.export.gltf import ARKIT_52, read_glb, verify_glb, write_gltf

    T = 6
    offsets = np.array([[0.0, 0.0, 0.0], [0.0, 0.8, 0.0], [0.2, 0.3, 0.0]])
    parents = [-1, 0, 1]
    names = ["root", "mid", "tip"]
    rng = np.random.default_rng(3)
    euler = rng.uniform(-0.4, 0.4, size=(T, 3, 3))
    root_tr = np.stack([np.linspace(0, 1, T), np.zeros(T), np.zeros(T)], axis=1)
    fit = SimpleNamespace(offsets=offsets, euler=euler, root_translation=root_tr)
    bs = rng.uniform(0, 1, size=(T, len(ARKIT_52)))
    face_tracks = {"blendshapes": bs, "blendshape_names": list(ARKIT_52)}
    glb = tmp_path / "rig.glb"
    info = write_gltf(fit, names, parents, glb, fps=30.0, face_tracks=face_tracks)
    assert glb.is_file() and info["joints"] == 3
    assert info["face"]["morph_targets"] == 52
    gl = read_glb(glb)
    js = gl["json"]
    assert js["asset"]["version"] == "2.0"
    assert js["skins"][0]["joints"] == [0, 1, 2]
    assert len(js["animations"]) == 1
    # 3 joint rotation channels + 1 root translation channel (non-root node
    # translations are constant rest offsets) + 1 face weights channel
    assert len(js["animations"][0]["channels"]) == 5
    for k in range(1, 3):
        assert np.allclose(js["nodes"][k]["translation"], offsets[k], atol=1e-9)
    anim = js["animations"][0]
    root_tr_ch = [c for c in anim["channels"]
                  if c["target"]["node"] == 0 and c["target"]["path"] == "translation"]
    assert len(root_tr_ch) == 1
    out_tr = gl["arrays"][anim["samplers"][root_tr_ch[0]["sampler"]]["output"]]
    assert np.allclose(out_tr, root_tr, atol=1e-6)
    face_mesh = [m for m in js["meshes"] if m["name"] == "face_head"][0]
    assert len(face_mesh["primitives"][0]["targets"]) == 52
    assert face_mesh["extras"]["targetNames"] == list(ARKIT_52)
    # write matching BVH + face JSON and check the read-back error
    bvh = tmp_path / "rig.bvh"
    write_bvh(str(bvh), offsets, euler, parents, names, fps=30.0,
              root_translation=root_tr, channels="ZXY")
    face_json = tmp_path / "rig.face.json"
    face_json.write_text(json.dumps({"blendshapes": bs.tolist(),
                                     "blendshape_names": list(ARKIT_52)}), encoding="utf-8")
    rt = verify_glb(glb, bvh, face_json)
    assert rt["frames_compared"] == T
    assert rt["position_error_mm"]["max"] < 0.01
    assert rt["rotation_error_deg"]["max"] < 0.01
    assert rt["face_weight_error"]["max_abs"] < 1e-6
    assert rt["face_weight_error"]["names_match"] is True
    assert rt["n_morph_targets"] == 52


def test_retarget_maps_cover_targets_and_fingers():
    from mocap.retarget import build_retarget_maps

    base = list(load_config()["skeleton"]["joints"])
    finger_names = [d[0] for d in all_finger_joints()]
    maps = build_retarget_maps(base + finger_names)["maps"]
    for t in ("mixamo", "rigify", "unity_humanoid", "unreal"):
        assert t in maps
        assert maps[t]["joints"].get("pelvis")
        assert "hand_l" in maps[t]["unmapped_source"]
    # neutral-offset warning measured on a skinned character retarget
    for t in maps:
        assert "median delta" in maps[t]["notes"]
    assert maps["mixamo"]["joints"]["l_index_mcp"] == "mixamorig:LeftHandIndex1"
    assert maps["rigify"]["joints"]["l_index_mcp"] == "index.01.L"
    assert maps["unity_humanoid"]["joints"]["l_index_mcp"] == "Left Index Proximal"
    assert maps["unreal"]["joints"]["l_index_mcp"] == "index_01_l"
    # finger tips are leaves with no target bone
    assert "l_index_tip" in maps["mixamo"]["unmapped_source"]


# --------------------------------------------------- step 8: validation tooling
def test_validation_gesture_classifier_and_face_signals():
    import importlib.util

    from mocap.export.gltf import ARKIT_52

    spec = importlib.util.spec_from_file_location(
        "validate_hands_face", Path(__file__).resolve().parents[1] /
        "scripts" / "validate_hands_face.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ext = {f: "extended" for f in mod.FINGERS}
    fist = {f: "curled" for f in mod.FINGERS}
    peace = {"thumb": "partial", "index": "extended", "middle": "extended",
             "ring": "curled", "pinky": "curled"}
    assert mod.classify_gesture(ext)[0] == "open_palm"
    assert "count_5" in mod.classify_gesture(ext)[1]
    assert mod.classify_gesture(fist)[0] == "fist"
    assert mod.classify_gesture(peace)[0] == "peace"
    assert mod.template_violations(peace, mod.TEMPLATES["peace"]) == (0, 4)
    assert mod.classify_gesture({"thumb": "partial", "index": "extended",
                                 "middle": "partial", "ring": "curled",
                                 "pinky": "curled"})[0] == "unclear"
    assert mod.norm_gesture("peace_sign") == "peace"
    assert mod.norm_expression("jaw_open") == "mouth_open"

    bs = np.zeros((5, len(ARKIT_52)))
    bs[:, ARKIT_52.index("jawOpen")] = [0.1, 0.2, 0.8, 0.2, 0.1]
    bs[:, ARKIT_52.index("mouthSmileLeft")] = [0, 0.1, 0.4, 0.1, 0]
    bs[:, ARKIT_52.index("mouthSmileRight")] = [0, 0.1, 0.4, 0.1, 0]
    sig = mod.face_signals({"blendshapes": bs, "blendshape_names": list(ARKIT_52),
                            "yaw": np.array([0, 0, 15, 0, 0], dtype=float)})
    assert np.allclose(sig["jawOpen"], [0.1, 0.2, 0.8, 0.2, 0.1])
    assert np.allclose(sig["mouthSmile"], [0, 0.1, 0.4, 0.1, 0])
    assert sig["yaw"][2] == 15


def test_fist_neighbour_gap_uses_fist_rest_pose():
    import copy
    from mocap.tracking.hands import postprocess_hand

    n = 20
    raw = [{} for _ in range(n)]
    p_fist = _synthetic_hand_px(70.0)
    raw[2] = {"r": _hand_rec(p_fist, "r", fist=True)}
    cfg = copy.deepcopy(load_config())
    cfg["tracking"]["hands"].update({"predict_frames": 8, "fade_frames": 6, "blend_frames": 4})
    # body wrist at the synthetic hand root (see above)
    bw = {"l": np.tile([200.0, 200.0], (n, 1)), "r": np.tile([200.0, 200.0], (n, 1))}
    out = postprocess_hand(raw, n, cfg, 30.0, (400, 400), (400, 400), bw)
    tr = out["r"]
    # gap of 13 frames after the fist: predicted 8, faded 5, then the clip
    # end extrapolates the last detection (fist) instead of relaxing to open
    assert tr["state"][10] == STATE_PREDICTED
    assert tr["state"][15] == STATE_FADED
    rel15 = tr["pts2d"][15] - tr["pts2d"][15][0]
    rel_fist = p_fist - p_fist[0]
    # the faded hand stays closer to the fist shape than to the relaxed open
    from mocap.skeleton.hand_model import default_hand_local
    open_rel = default_hand_local("r", 15.0)[:, :2]
    open_rel = open_rel / np.linalg.norm(open_rel[9]) * np.linalg.norm(rel_fist[9])
    assert np.linalg.norm(rel15 - rel_fist) < np.linalg.norm(rel15 - open_rel)
    # states before any detection are relaxed (no backward fill without a seed)
    assert tr["state"][0] == STATE_RELAXED


def test_long_hand_gap_propagation_is_bounded(tmp_path):
    """The propagation buffer only takes the frames near the seeds, so a long
    gap (a person leaving the frame) does not buffer the whole video."""
    import copy
    import mocap.tracking.hands as hm

    cfg = copy.deepcopy(load_config())
    cfg["tracking"]["hands"]["propagation"].update({"enabled": True, "max_gap": 45,
                                                    "fwd_frames": 3, "bwd_frames": 2})
    # the landmarker is faked below; only the existence check needs a file
    dummy = tmp_path / "hand_landmarker.task"
    dummy.write_bytes(b"fake")
    cfg["tracking"]["hands"]["model"] = str(dummy)
    n = 60
    p = _synthetic_hand_px(0.0)
    rec = _hand_rec(p, "r")
    raw = [{"l": None, "r": None} for _ in range(n)]
    raw[5] = {"l": None, "r": rec}
    raw[40] = {"l": None, "r": rec}
    # gap frames 6..39: only frames 6,7,8 (fwd) and 38,39 (bwd) should be wanted
    seen: dict = {}

    def fake_buffer(video_path, wanted, cfg_, max_mb):
        seen["wanted"] = sorted(wanted)
        return {}, {"frames": 0, "mb": 0.0, "truncated": 0, "time_s": 0.0}

    orig = hm._buffer_gap_frames
    hm._buffer_gap_frames = fake_buffer

    class _FakeLM:
        def detect(self, img):
            raise AssertionError("no detection expected: no frames buffered")

        def close(self):
            pass

    class _Opts:
        def __init__(self, **kw):
            pass

    orig_lm = None
    try:
        import mediapipe
        from mediapipe.tasks.python.vision import HandLandmarker
        orig_lm = HandLandmarker.create_from_options
        HandLandmarker.create_from_options = staticmethod(lambda opts: _FakeLM())
        out, rep = hm.propagate_hands("missing.mp4", raw, n, cfg, (100, 100))
    finally:
        hm._buffer_gap_frames = orig
        if orig_lm is not None:
            from mediapipe.tasks.python.vision import HandLandmarker
            HandLandmarker.create_from_options = staticmethod(orig_lm)
    # gap 6..39 limited to 6,7,8 (fwd 3) and 38,39 (bwd 2); the clip-start gap
    # 0..4 limited to the 2 frames before the seed (3, 4); the clip-end gap
    # 41..59 limited to 3 frames after the seed (41, 42, 43)
    assert seen["wanted"] == [3, 4, 6, 7, 8, 38, 39, 41, 42, 43]
    assert rep["enabled"] is True and rep["accepted"] == 0
