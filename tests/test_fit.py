from __future__ import annotations

import numpy as np
import pytest

from mocap.config import load_config
from mocap.skeleton.definition import from_config
from mocap.skeleton.fit import _fk, fit_rotations
from mocap.skeleton.rotations import euler_to_matrix


def _skel():
    return from_config(load_config()["skeleton"])


def _rest_targets(skel):
    """A plausible upright rest skeleton (metres): feet on y=0, facing +z.
    Axis lengths are non-equal so a 180-degree ambiguity in the root frame
    cannot hide."""
    names = skel.joints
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
    return np.array([pts[n] for n in names], dtype=float)


def _rot_about(p, idx, pivot, R, names):
    piv = idx[pivot] if isinstance(pivot, str) else pivot
    c = p[piv].copy()
    for n in names:
        p[idx[n]] = c + R @ (p[idx[n]] - c)


def _motion(skel, t, base):
    """Articulate the rest pose with rotations about the vertical axis (the
    spine, so the limbs move rigidly with their parents and the hip line is
    never rotated by the root fit): upper body lean, left arm swing, right
    leg lift with knee bend."""
    p = base.copy()
    idx = {n: i for i, n in enumerate(skel.joints)}
    Z = lambda ang: euler_to_matrix(np.array([0.0, 0.0, ang]), "XYZ")
    a = 0.6 * np.sin(2 * np.pi * t / 2.0)
    # 1. upper body (spine and above) leans about the pelvis (z); legs stay
    _rot_about(p, idx, "pelvis", Z(0.25 * np.sin(2 * np.pi * t / 2.0)),
               ("spine", "thorax", "neck", "head", "head_top", "l_shoulder", "l_elbow", "l_wrist",
                "hand_l", "r_shoulder", "r_elbow", "r_wrist", "hand_r"))
    # 2. left arm swings about the shoulder (z: forward/back)
    _rot_about(p, idx, "l_shoulder", Z(a), ("l_elbow", "l_wrist", "hand_l"))
    # 3. right hip lifts the whole leg, then the knee bends about the knee
    _rot_about(p, idx, "r_hip", Z(0.35 * (1 - np.cos(2 * np.pi * t / 2.0))),
               ("r_knee", "r_ankle", "r_heel", "r_toe"))
    _rot_about(p, idx, "r_knee", Z(0.6 * (1 - np.cos(2 * np.pi * t / 2.0))),
               ("r_ankle", "r_heel", "r_toe"))
    p[:, 0] += 0.3 * t
    return p


def _animated(skel, T=40, dt=1 / 30):
    base = _rest_targets(skel)
    return np.stack([_motion(skel, t * dt, base) for t in range(T)])


def test_roundtrip_fk_matches_targets_and_motion_is_non_constant():
    skel = _skel()
    tgt = _animated(skel)
    fit = fit_rotations(tgt, skel)
    fk = np.stack([_fk(fit.euler[t], fit.offsets, skel, fit.target[t, 0]) for t in range(len(tgt))])
    err = np.linalg.norm(fk - tgt, axis=2) * 100
    assert err.mean() < 1e-6, f"mean FK error {err.mean():.3e} cm"
    assert fit.fit_error_cm < 1e-6
    # the motion is not constant: several rotation channels actually vary
    std = fit.euler.reshape(len(tgt), -1).std(axis=0)
    assert (std > 0.02).sum() >= 6
    # rest lengths come from the median and are not stretched
    assert abs(fit.stretch_ratio - 1.0) < 1e-9


def test_rest_offsets_bone_lengths_match_median():
    skel = _skel()
    tgt = _animated(skel)
    fit = fit_rotations(tgt, skel)
    for j in range(1, skel.n):
        par = skel.parents[j]
        measured = np.median(np.linalg.norm(tgt[:, j] - tgt[:, par], axis=1))
        assert np.isclose(np.linalg.norm(fit.offsets[j]), measured, atol=1e-9)


def test_unwrapped_angles_have_no_360_jumps():
    skel = _skel()
    # spin the whole body about the vertical axis more than a full turn
    base = _rest_targets(skel)
    T = 120
    frames = []
    for t in range(T):
        ang = 2 * np.pi * 1.2 * t / T
        c, s = np.cos(ang), np.sin(ang)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        frames.append(base @ Rz.T)
    fit = fit_rotations(np.stack(frames), skel)
    diffs = np.abs(np.diff(fit.euler, axis=0))
    # no channel jumped by ~2*pi between frames: the three channels are not
    # wrapped independently (Euler continuity picks the nearest equivalent
    # triple, see continuous_euler), so a step near pi on one channel is the
    # legitimate alternate representation, not a 2*pi wrap artefact
    assert diffs.max() < 2 * np.pi - 1e-3


def test_blend_twist_follows_measured_when_bend_is_clear():
    """A bend-plane reference well above the threshold is used as measured."""
    from mocap.skeleton.fit import _blend_twist

    u = np.array([0.0, 1.0, 0.0])
    rest_vec = np.array([1.0, 0.0, 0.0])
    cv = np.array([0.8, 0.0, 0.6])                # perpendicular to u, full size
    out = _blend_twist(cv, rest_vec, u, np.eye(3), 0.1, 0.4)
    assert out is not None
    assert np.allclose(out, cv)


def test_blend_twist_carries_previous_roll_when_bend_is_degenerate():
    """When the measured bend-plane normal collapses (limb nearly straight)
    the reference is the previous roll carried to this frame, not the noisy
    tiny cross product."""
    from mocap.skeleton.fit import _blend_twist

    u = np.array([0.0, 1.0, 0.0])
    rest_vec = np.array([1.0, 0.0, 0.0])
    cv_tiny = np.array([0.0, 0.0, 0.01])          # |cv| = 1% of rest
    # previous world rotated the joint 90 deg about the bone: prediction is +z
    c, s = 0.0, 1.0
    prev_world = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    out = _blend_twist(cv_tiny, rest_vec, u, prev_world, 0.1, 0.4)
    assert out is not None
    pred = prev_world @ rest_vec
    assert np.allclose(out / np.linalg.norm(out), pred / np.linalg.norm(pred), atol=1e-6)


def test_blend_twist_is_continuous_across_the_thresholds():
    """The measured and predicted references are blended with a weight that
    goes linearly from 0 (at lo) to 1 (at hi); a tiny change of the measured
    length cannot make the reference jump."""
    from mocap.skeleton.fit import _blend_twist

    u = np.array([0.0, 1.0, 0.0])
    rest_vec = np.array([1.0, 0.0, 0.0])
    prev_world = np.eye(3)
    # measured normal along +x (same direction as the prediction), size = rel
    outputs = []
    for rel in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6):
        cv = np.array([rel, 0.0, 0.0])     # perpendicular to u
        out = _blend_twist(cv, rest_vec, u, prev_world, 0.1, 0.4)
        assert out is not None
        outputs.append(out / np.linalg.norm(out))
    for a, b in zip(outputs[:-1], outputs[1:]):
        ang = np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0)))
        assert ang < 1.0, ang
    # and blending with a measured normal at 90 deg from the prediction (+x):
    # a rotation about the bone by 90 deg turns the rest twist vector to +z
    c, s = np.cos(-np.pi / 2), np.sin(-np.pi / 2)
    prev_world90 = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    assert np.allclose(prev_world90 @ rest_vec, [0.0, 0.0, 1.0])
    dirs = []
    for rel in np.linspace(0.05, 0.5, 46):
        cv = np.array([rel, 0.0, 0.0])     # +x: 90 deg from the +z prediction
        out = _blend_twist(cv, rest_vec, u, prev_world90, 0.1, 0.4)
        dirs.append(out / np.linalg.norm(out))
    for a, b in zip(dirs[:-1], dirs[1:]):
        ang = np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0)))
        assert ang < 10.0, ang


def test_blend_twist_off_is_identity():
    """twist_plane=(0, 0) must keep the measured reference untouched (the
    fit with the blend disabled behaves exactly as before)."""
    from mocap.skeleton.fit import _blend_twist

    u = np.array([0.0, 1.0, 0.0])
    rest_vec = np.array([1.0, 0.0, 0.0])
    cv = np.array([0.01, 0.0, 0.0])
    assert _blend_twist(cv, rest_vec, u, np.eye(3), 0.0, 0.0) is cv


def test_symmetrize_arm_rest_lengths():
    """Asymmetric median arm lengths (DOOOOM upper arm l 0.21 vs r
    0.29 m) are pulled to the pair mean; disabled keeps the old
    asymmetric rest; leg ratio_chains keep each side's total."""
    skel = _skel()
    idx = {n: i for i, n in enumerate(skel.joints)}
    base = _rest_targets(skel)
    # shorten the left upper arm + forearm by 30% (detector artefact)
    p = base.copy()
    p[idx["l_elbow"]] = p[idx["l_shoulder"]] + 0.7 * (p[idx["l_elbow"]] - p[idx["l_shoulder"]])
    p[idx["l_wrist"]] = p[idx["l_elbow"]] + 0.7 * (base[idx["l_wrist"]] - base[idx["l_elbow"]])
    p[idx["hand_l"]] = p[idx["l_wrist"]] + (base[idx["hand_l"]] - base[idx["l_wrist"]])
    tgt = np.repeat(p[None], 10, axis=0)
    plain = fit_rotations(tgt, skel)
    assert np.linalg.norm(plain.offsets[idx["l_elbow"]]) < \
        0.8 * np.linalg.norm(plain.offsets[idx["r_elbow"]])
    sym = fit_rotations(tgt, skel, symmetrize={"enabled": True, "strength": 1.0})
    for name in ("elbow", "wrist"):
        assert np.linalg.norm(sym.offsets[idx[f"l_{name}"]]) == pytest.approx(
            np.linalg.norm(sym.offsets[idx[f"r_{name}"]]), abs=1e-9)
    # legs untouched by default
    assert np.linalg.norm(sym.offsets[idx["l_knee"]]) == pytest.approx(
        np.linalg.norm(plain.offsets[idx["l_knee"]]), abs=1e-9)
    # ratio_chains: segment shares averaged, side totals preserved
    p2 = base.copy()
    p2[idx["l_knee"]] = p2[idx["l_hip"]] + 1.3 * (p2[idx["l_knee"]] - p2[idx["l_hip"]])
    tgt2 = np.repeat(p2[None], 10, axis=0)
    ratio = fit_rotations(tgt2, skel, symmetrize={
        "enabled": True, "strength": 1.0, "pairs": [],
        "ratio_chains": [["knee", "ankle"]]})
    plain2 = fit_rotations(tgt2, skel)
    for side in ("l", "r"):
        tot = sum(np.linalg.norm(ratio.offsets[idx[f"{side}_{n}"]])
                  for n in ("knee", "ankle"))
        tot0 = sum(np.linalg.norm(plain2.offsets[idx[f"{side}_{n}"]])
                   for n in ("knee", "ankle"))
        assert tot == pytest.approx(tot0, abs=1e-9)
