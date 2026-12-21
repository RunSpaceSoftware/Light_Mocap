from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mocap.config import load_config
from mocap.skeleton.definition import from_config
from mocap.skeleton.fit import fit_rotations
from mocap.skeleton.rotations import (continuous_euler, euler_alternatives, euler_to_matrix,
                                      matrix_to_euler, unwrap_euler)


@pytest.mark.parametrize("order", ["XYZ", "ZXY", "YXZ", "ZYX", "XZY", "YZX"])
def test_euler_to_matrix_matches_scipy(order):
    ang = np.random.default_rng(3).uniform(-1.3, 1.3, size=(50, 3))
    assert np.allclose(euler_to_matrix(ang, order), Rotation.from_euler(order, ang).as_matrix())


@pytest.mark.parametrize("order", ["XYZ", "ZXY", "YXZ", "ZYX", "XZY", "YZX"])
def test_matrix_to_euler_roundtrip(order):
    R = Rotation.random(200, random_state=7).as_matrix()
    ang = matrix_to_euler(R, order)
    assert np.allclose(euler_to_matrix(ang, order), R, atol=1e-6), order
    # also for a non-contiguous (Fortran-ordered) input
    Rf = np.asfortranarray(R)
    assert np.allclose(euler_to_matrix(matrix_to_euler(Rf, order), order), Rf, atol=1e-6), order


def test_zxy_hand_rotation():
    z, x, y = 0.3, -0.5, 1.1
    R = euler_to_matrix(np.array([z, x, y]), "ZXY")
    Rz = Rotation.from_euler("z", z).as_matrix()
    Rx = Rotation.from_euler("x", x).as_matrix()
    Ry = Rotation.from_euler("y", y).as_matrix()
    assert np.allclose(R, Rz @ Rx @ Ry)


def test_unwrap_removes_360_flips():
    t = np.linspace(0, 10, 200)
    true = np.stack([np.sin(t) * 3.0, t * 1.5, np.cos(t) * 0.5], -1)
    wrapped = (true + np.pi) % (2 * np.pi) - np.pi
    un = unwrap_euler(wrapped)
    assert np.allclose(un, true, atol=1e-9)
    assert np.all(np.abs(np.diff(un, axis=0)) < np.pi)


@pytest.mark.parametrize("order", ["XYZ", "ZXY", "YXZ", "ZYX", "XZY", "YZX"])
def test_euler_alternatives_encode_same_rotation(order):
    """Every alternate / shifted triple from euler_alternatives must encode
    the exact same rotation (regression: a sign error in the alternate middle
    channel and +-pi instead of +-2*pi shifts made the 'equivalents' 177 deg
    wrong and the Euler-continuity DP then picked them)."""
    rng = np.random.default_rng(11)
    ang = rng.uniform([-3.1, -1.5, -3.1], [3.1, 1.5, 3.1], size=(100, 3))
    ang[:, 1] = np.clip(ang[:, 1], -1.55, 1.55)
    cand = euler_alternatives(ang, order)                        # (100, 16, 3)
    R = euler_to_matrix(ang, order)
    Rc = euler_to_matrix(cand, order)
    assert np.allclose(Rc, R[:, None], atol=1e-6)
    # candidate 0 is the primary triple itself
    assert np.allclose(cand[:, 0], ang)
    # near gimbal lock (middle channel = +-pi/2) the two branches coincide
    g = np.array([[0.4, np.pi / 2, -0.2], [-1.0, -np.pi / 2, 0.7]])
    cg = euler_alternatives(g, order)
    assert np.allclose(euler_to_matrix(cg, order), euler_to_matrix(g, order)[:, None], atol=1e-6)


def test_continuous_euler_keeps_rotation_and_channel_budget():
    """Raw matrix_to_euler jumps ~180 deg on outer/inner channels when a
    rotation passes gimbal lock (middle channel past pi/2) while the true
    rotation step is tiny.  The continuous output must encode the same
    rotations at every frame and must not contain those branch jumps where
    an equivalent representation allows avoiding them."""
    T = 120
    ang = np.zeros((T, 3))
    ang[:, 0] = np.linspace(0.0, 0.5, T)
    ang[:, 1] = np.linspace(0.5, 2.56, T)                # 30 -> 147 deg: crosses 90
    ang[:, 2] = np.linspace(0.0, 0.3, T)
    R = euler_to_matrix(ang, "ZXY")
    raw = matrix_to_euler(R, "ZXY")
    raw_step_max = float(np.abs(np.diff(np.degrees(raw), axis=0)).max())
    assert raw_step_max > 150.0, "test setup must actually jump"
    # continuous_euler expects (T, joints, 3): frame axis first
    out = continuous_euler(raw[:, None, :], "ZXY", max_half_step_deg=60.0)[:, 0]
    # rotations identical to the input at every frame
    assert np.allclose(euler_to_matrix(out, "ZXY"), R, atol=1e-6)
    steps = np.abs(np.diff(np.degrees(out), axis=0)).max(axis=1)
    n_over = int((steps > 60.0 + 1e-6).sum())
    # the raw encoding has the branch jump on every frame after the pole;
    # with the alternate branch the continuous encoding has at most one
    # unavoidable ramp frame at the exact pole crossing, and never the
    # ~180 deg branch flip
    assert steps.max() < 120.0
    assert n_over <= 1


def test_continuous_euler_branch_flip_avoided():
    """A sequence that flips between the two equivalent representations
    (outer/inner + pi, middle pi - x) while the rotation is almost constant
    must come out flat."""
    T = 60
    ang = np.zeros((T, 3))
    ang[:, 0] = np.linspace(3.0, 3.2, T)
    ang[:, 1] = 0.4
    ang[:, 2] = -2.9
    R = euler_to_matrix(ang, "ZXY")
    raw = matrix_to_euler(R, "ZXY")
    raw2 = raw.copy()
    # force a branch flip in the input at frame 30 (same rotations)
    raw2[30:] = np.stack([raw[30:, 0] + np.pi, np.pi - raw[30:, 1], raw[30:, 2] + np.pi], -1)
    out = continuous_euler(raw2[:, None, :], "ZXY", 60.0)[:, 0]
    assert np.allclose(euler_to_matrix(out, "ZXY"), R, atol=1e-6)
    steps = np.abs(np.diff(np.degrees(out), axis=0)).max(axis=1)
    assert steps.max() < 60.0


def test_continuous_euler_plain_motion_is_unchanged():
    """A smooth sequence that never crosses a branch stays byte-identical
    (the DP's primary preference keeps matrix_to_euler's own triple)."""
    t = np.linspace(0, 1.0, 40)
    ang = np.stack([0.2 * np.sin(t), 0.3 * t, -0.1 * np.cos(t)], -1)[:, None, :]
    out = continuous_euler(ang.copy(), "ZXY", 60.0)
    assert np.allclose(out, ang, atol=1e-12)


def test_rest_reparam_and_zup_keep_rotation_exact_on_calibration(tmp_path):
    """Regression (Part C + standard BVH fix): a T-pose rest export of a
    motion (converted with `to_standard` from the fitter's internal rotation
    convention) writes continuous Euler channels and the Z-up transform is a
    rigid rotation of the Y-up FK (p_z = p_y @ R_up.T, with R_up the correct
    Y-up -> Z-up rotation (x, y, z) -> (x, -z, y)), offsets unchanged.
    Checked on a fitted synthetic motion (a real gimbal-crossing joint
    produced 180 deg branch jumps before the flip-aware unwrap)."""
    from mocap.export.bvh import fk_from_parsed, fk_standard, parse_bvh, write_bvh
    from mocap.export.rest import to_standard, tpose_offsets
    from tests.test_fit import _animated

    names_skel = load_config()["skeleton"]
    skel = from_config(names_skel)
    tgt = _animated(skel)
    fit = fit_rotations(tgt, skel)
    names = list(skel.joints)
    par = list(skel.parents)
    tp = tpose_offsets(fit.offsets, names, par)
    eu = to_standard(fit.euler, fit.offsets, tp, par, names, skel.channels)
    out_y = tmp_path / "y.bvh"
    out_z = tmp_path / "z.bvh"
    write_bvh(str(out_y), tp, eu, par, names, fps=30.0, root_translation=fit.root_translation,
              channels=skel.channels)
    write_bvh(str(out_z), tp, eu, par, names, fps=30.0, root_translation=fit.root_translation,
              channels=skel.channels, axis_convention="Z-up")
    py = fk_from_parsed(parse_bvh(str(out_y)))
    pz = fk_from_parsed(parse_bvh(str(out_z)))
    # the standard export matches the standard FK written from the same
    # (converted) rotations; it is NOT compared with the fitter's own-rotation
    # positions here (this synthetic target has simultaneous spine twist +
    # forward lean, which the rigid sibling constraints of a standard rig
    # cannot reproduce exactly - the deviation is reported as
    # `standard_vs_fit_*` in the export report)
    d = parse_bvh(str(out_y))
    idx = [d["names"].index(n) for n in names]
    p_std = fk_standard(tp, eu, par, fit.root_translation, skel.channels)
    assert np.abs(py[:, idx] - p_std).max() < 1e-5
    # Z-up = Y-up rotated +90 deg about X: (x, y, z) -> (x, -z, y)
    R_up = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    assert np.abs(pz - py @ R_up.T).max() < 1e-5
    # a standing figure's height (old +Y up) becomes +Z up
    assert float(pz[:, 0, 2].mean()) > 0.5
    dz = parse_bvh(str(out_z))
    # offsets are left in the Y-up skeleton frame (they equal the Y-up ones)
    assert np.abs(dz["offsets"] - parse_bvh(str(out_y))["offsets"]).max() < 1e-9
