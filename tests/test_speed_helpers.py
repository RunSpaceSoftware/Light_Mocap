"""Regression tests for the Part D3 vectorised helpers.

The speed work replaced per-frame / per-joint Python loops with vectorised
versions; every helper must reproduce the scalar reference it replaced to
floating-point noise (1e-12).  Also checks that the per-hand fit of
`apply_hands` is independent of the other side (a real bug found while
vectorising: a loop variable leaking between left and right).
"""
from __future__ import annotations

import numpy as np
import pytest

from mocap.config import load_config
from mocap.skeleton.definition import from_config
from mocap.skeleton.fit import _fk, _fk_batch, _min_rot, _twist_align
from mocap.skeleton.rotations import continuous_euler, euler_to_matrix
from mocap.skeleton.wrist_fit import _median_outlier


def _rand_rot(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def test_fk_batch_matches_scalar_fk():
    cfg = load_config()
    skel = from_config(cfg["skeleton"])
    rng = np.random.default_rng(0)
    T = 25
    euler = rng.uniform(-np.pi, np.pi, size=(T, skel.n, 3))
    offsets = rng.uniform(0.02, 0.5, size=(skel.n, 3))
    offsets[0] = 0.0   # BVH convention: the root has no parent offset
    root = rng.uniform(-1, 1, size=(T, 3))
    batch = _fk_batch(euler, offsets, skel, root)
    ref = np.stack([_fk(euler[t], offsets, skel, root[t]) for t in range(T)])
    assert np.abs(batch - ref).max() < 1e-12


def test_min_rot_and_twist_align_vectorised_match_scalar():
    from mocap.skeleton.fit import _min_rot_v, _twist_align_v

    rng = np.random.default_rng(1)
    n = 40
    a = rng.normal(size=(n, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.normal(size=(n, 3))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    Rv = _min_rot_v(a, b)
    Rs = np.stack([_min_rot(a[i], b[i]) for i in range(n)])
    assert np.abs(Rv - Rs).max() < 1e-12
    f0 = rng.normal(size=(3,))
    f0 /= np.linalg.norm(f0)
    f1 = rng.normal(size=(n, 3))
    f1 /= np.linalg.norm(f1, axis=1, keepdims=True)
    Tv = _twist_align_v(Rv, f0[None, :], f1, b)
    Ts = np.stack([_twist_align(Rs[i], f0, f1[i], b[i]) for i in range(n)])
    assert np.abs(Tv - Ts).max() < 1e-12


def test_hand_clamp_helpers_vectorised_match_scalar():
    from mocap.skeleton.hand_fit import (_cap_flex_deg, _cap_flex_deg_v, _clamp_flex_abduct,
                                         _clamp_flex_abduct_v, _clamp_hinge, _clamp_hinge_v)

    rng = np.random.default_rng(2)
    R = _rand_rot(rng, 60)
    lim_fa = ((-80.0, 80.0), (-30.0, 20.0))
    assert np.abs(_clamp_hinge_v(R, -90.0, 10.0) - np.stack(
        [_clamp_hinge(R[i], -90.0, 10.0) for i in range(len(R))])).max() < 1e-12
    assert np.abs(_clamp_flex_abduct_v(R, lim_fa[0], lim_fa[1]) - np.stack(
        [_clamp_flex_abduct(R[i], lim_fa[0], lim_fa[1]) for i in range(len(R))])).max() < 1e-12
    assert np.abs(_cap_flex_deg_v(R, "hinge", 25.0) - np.stack(
        [_cap_flex_deg(R[i], "hinge", 25.0) for i in range(len(R))])).max() < 1e-12
    assert np.abs(_cap_flex_deg_v(R, "fa", 25.0) - np.stack(
        [_cap_flex_deg(R[i], "fa", 25.0) for i in range(len(R))])).max() < 1e-12


def test_continuous_euler_vector_path_matches_scalar_path():
    rng = np.random.default_rng(3)
    T, J = 60, 12
    angles = rng.uniform(-np.pi, np.pi, size=(T, J, 3))
    # inject wrap jumps / gimbal-ish values so the DP and the unwrap both run
    angles[10:20, 2, 1] = np.pi / 2 - 1e-3
    angles[30:40, 5, 0] += 2.0 * np.pi
    out_vec = continuous_euler(angles, "ZXY")
    # scalar path: one joint at a time (n = 1 < 8 takes the per-joint loop)
    out_sca = np.empty_like(angles)
    for j in range(J):
        out_sca[:, j] = continuous_euler(angles[:, j:j + 1], "ZXY")[:, 0]
    assert np.abs(out_vec - out_sca).max() < 1e-12
    # both encode the same rotations as the input
    for out in (out_vec, out_sca):
        assert np.abs(euler_to_matrix(out, "ZXY") - euler_to_matrix(angles, "ZXY")).max() < 1e-9


def test_median_outlier_fast_matches_reference():
    rng = np.random.default_rng(4)
    for trial in range(20):
        n = 120
        a = rng.normal(scale=30.0, size=n)
        a[rng.integers(0, n, size=4)] += 180.0          # outliers to replace
        active = rng.random(n) > 0.2
        window = int(rng.choice([3, 5, 6, 10]))
        thresh = float(rng.choice([10.0, 30.0, 60.0]))
        got = _median_outlier(a, window, thresh, active)

        # naive reference: the committed per-frame median implementation
        w = window if window % 2 else window + 1
        half = w // 2
        ref = a.copy()
        for t in range(n):
            if not active[t]:
                continue
            lo, hi = max(0, t - half), min(n, t + half + 1)
            vals = a[lo:hi][active[lo:hi]]
            if len(vals) == 0:
                continue
            med = float(np.median(vals))
            if abs(a[t] - med) > thresh:
                ref[t] = med
        assert np.abs(got - ref).max() < 1e-12, f"trial {trial}"


def test_apply_hands_side_independence():
    """The finger fit of one hand must not depend on the other hand's data.

    A vectorisation bug made the left hand read the right hand's wrist
    rotation and foreshortening ratio; changing the right side must leave the
    left-side joints bit-identical (and vice versa).
    """
    import test_hand_orientation as TH

    import mocap.skeleton.hand_fit as H

    cfg = load_config()
    cfg["tracking"]["hands"]["fingers"] = True
    T = 50
    fit, skel_body = TH._body_fit(cfg, T=T)
    W_body = TH._body_world_rotations(fit, skel_body)
    base_idx = {n: i for i, n in enumerate(skel_body.joints)}
    t = np.arange(T)
    twist = 80.0 * np.sin(2.0 * np.pi * 1.25 * t / T)
    dev = 5.0 * np.sin(2.0 * np.pi * 0.5 * t / T)
    flex = 12.0 * np.sin(2.0 * np.pi * 0.75 * t / T)

    def make_tracks(flip_side: str | None = None):
        rng = np.random.default_rng(7)   # same noise for both calls
        tracks = {}
        for side in ("l", "r"):
            w_i, e_i = base_idx[f"{side}_wrist"], base_idx[f"{side}_elbow"]
            forearm_rest = fit.rest[w_i] - fit.rest[e_i]
            forearm_rest /= np.linalg.norm(forearm_rest)
            F_rest = TH.frame_from_forearm(forearm_rest)
            G = np.empty((T, 3, 3))
            for k in range(T):
                ut = fit.positions[k, w_i] - fit.positions[k, e_i]
                ut = ut / max(float(np.linalg.norm(ut)), 1e-9)
                pred = W_body[k, w_i] @ F_rest[:, 2]
                z = pred - ut * float(np.dot(ut, pred))
                z = z / max(float(np.linalg.norm(z)), 1e-9)
                x = np.cross(ut, z)
                x = x / max(float(np.linalg.norm(x)), 1e-9)
                G[k] = np.column_stack([x, ut, z])
            tw, dv, fx = twist, dev, flex
            if side == flip_side:
                tw, dv, fx = -twist + 15.0, -dev + 8.0, flex + 25.0
            wr, pts2d = TH._track_sequence(F_rest, G, dv, fx, tw)
            wr = wr + rng.normal(scale=0.0015, size=wr.shape)
            state = np.ones(T, dtype=np.int8)
            state[20:25] = 3
            detected = state == 1
            tracks[side] = {"state": state, "detected": detected,
                            "weight": np.where(detected, 1.0, 0.5),
                            "score": np.full(T, 0.9), "score_detected": np.full(T, 0.9),
                            "pts2d": pts2d, "world_rel": wr, "fist": np.zeros(T, dtype=bool)}
        return tracks

    f_base, _ = H.apply_hands(fit, make_tracks(), cfg, 30.0, cfg["skeleton"], skel_body)
    f_flip, _ = H.apply_hands(fit, make_tracks("r"), cfg, 30.0, cfg["skeleton"], skel_body)
    f_flipL, _ = H.apply_hands(fit, make_tracks("l"), cfg, 30.0, cfg["skeleton"], skel_body)
    names = list(f_base.hand_report["joints"])
    left = [i for i, n in enumerate(names) if n.startswith("l_") or n == "hand_l"]
    right = [i for i, n in enumerate(names) if n.startswith("r_") or n == "hand_r"]
    # right side changed -> left-side joints unchanged
    assert np.abs(f_base.positions[:, left] - f_flip.positions[:, left]).max() < 1e-12
    assert np.abs(euler_to_matrix(f_base.euler[:, left], "ZXY")
                  - euler_to_matrix(f_flip.euler[:, left], "ZXY")).max() < 1e-12
    # left side changed -> right-side joints unchanged
    assert np.abs(f_base.positions[:, right] - f_flipL.positions[:, right]).max() < 1e-12
    assert np.abs(euler_to_matrix(f_base.euler[:, right], "ZXY")
                  - euler_to_matrix(f_flipL.euler[:, right], "ZXY")).max() < 1e-12
    # and the changed side really did change (the test is not vacuous)
    assert np.abs(f_base.positions[:, right] - f_flip.positions[:, right]).max() > 1e-3
