"""Correction 2: bone-length outlier rejection and quaternion-space smoothing,
plus the regression "no frame-to-frame rotation step above 60 deg" on the
synthetic clip."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mocap.config import load_config, resolve
from mocap.export.bvh import parse_bvh
from mocap.pipeline import export_bvh, run_pipeline
from mocap.skeleton.cleanup import smooth_bone_outliers
from mocap.skeleton.definition import from_config
from mocap.skeleton.fit import fit_rotations
from mocap.skeleton.rotations import euler_to_matrix
from mocap.skeleton.smoothing import (
    align_sign,
    matrix_from_quat,
    one_euro_quat,
    quat_from_matrix,
    savgol_quat,
)

SYNTH = resolve(load_config(), "samples/synthetic_walk.mp4")
needs_clip = pytest.mark.skipif(not SYNTH.is_file(), reason="synthetic clip missing")
needs_model = pytest.mark.skipif(not resolve(load_config(), load_config()["pose2d"]["mediapipe"]["model"]).is_file(),
                               reason="mediapipe model not downloaded")


def _step_deg(euler: np.ndarray) -> np.ndarray:
    """Max geodesic step (deg) of any joint between consecutive frames."""
    R = euler_to_matrix(euler, "ZXY")
    q = align_sign(quat_from_matrix(R), 0)
    dot = np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=-1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


# --------------------------------------------------------------- quaternions
def test_quat_matrix_roundtrip_and_scipy():
    rng = np.random.default_rng(0)
    R = Rotation.random(50, random_state=rng).as_matrix()
    q = quat_from_matrix(R)
    assert np.allclose(matrix_from_quat(q), R, atol=1e-9)
    assert np.allclose(np.abs(q[:, 3]), np.abs(Rotation.from_matrix(R).as_quat()[:, 3]), atol=1e-9)


def test_quat_identity_and_sign():
    q = quat_from_matrix(np.eye(3))
    assert np.allclose(q, [0, 0, 0, 1], atol=1e-12)
    Rz90 = euler_to_matrix(np.array([0.0, 0.0, np.pi / 2]), "ZXY")
    q = quat_from_matrix(Rz90)
    assert np.allclose(matrix_from_quat(q), Rz90, atol=1e-12)
    assert np.allclose(matrix_from_quat(-q), Rz90, atol=1e-12)


def _rot_z(a):
    """Rotation about the Z axis (ZXY with z=a, x=0, y=0)."""
    return euler_to_matrix(np.array([a, 0.0, 0.0]), "ZXY")


def test_one_euro_removes_spike_in_quaternion_space():
    """A single-frame rotation spike is reduced, and the result is a rotation
    sequence (unit quaternions), not Euler channels."""
    T = 60
    rng = np.random.default_rng(1)
    ang = 0.3 * np.sin(np.linspace(0, 4 * np.pi, T)) + 0.01 * rng.standard_normal(T)
    ang[30] += 1.2                                    # ~69 deg spike
    R = np.stack([_rot_z(a) for a in ang])
    q = quat_from_matrix(R)
    qs = one_euro_quat(q, 30.0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    Rs = matrix_from_quat(qs)
    step = np.degrees(np.linalg.norm(
        Rotation.from_matrix(Rs[1:]).as_rotvec() - Rotation.from_matrix(Rs[:-1]).as_rotvec(), axis=1))
    assert step.max() < 20.0
    # the filter keeps the signal (not a constant): end still rotates
    assert np.degrees(np.linalg.norm(Rotation.from_matrix(Rs[-1]).as_rotvec()
                                     - Rotation.from_matrix(Rs[0]).as_rotvec())) > 5.0


def test_savgol_reduces_noise_and_keeps_signal():
    T = 80
    t = np.linspace(0, 2 * np.pi, T)
    ang = 0.6 * np.sin(t)
    rng = np.random.default_rng(2)
    noisy = ang + 0.06 * rng.standard_normal(T)
    R = np.stack([_rot_z(a) for a in noisy])
    qs = savgol_quat(quat_from_matrix(R), window=7, polyorder=2)
    Rs = matrix_from_quat(qs)
    sm = np.array([np.arctan2(m[1, 0], m[0, 0]) for m in Rs])
    err_in = np.sqrt(np.mean((noisy - ang) ** 2))
    err_out = np.sqrt(np.mean((sm - ang) ** 2))
    assert err_out < 0.75 * err_in
    assert np.corrcoef(sm, ang)[0, 1] > 0.99


def test_savgol_isolates_rotations_from_euler_branch_flips():
    """Smoothing R and re-encoding must not create flips even when the raw
    Euler angles jump by ~2pi."""
    T = 40
    ang = np.linspace(-0.2, 3.4, T)
    R = np.stack([_rot_z(a) for a in ang])
    qs = savgol_quat(quat_from_matrix(R), window=7, polyorder=2)
    Rs = matrix_from_quat(qs)
    # rotation path stays monotonic and smooth through +-pi
    out = np.array([np.arctan2(m[1, 0], m[0, 0]) for m in Rs])
    out = np.unwrap(out)
    assert np.allclose(out, ang, atol=0.05)


# ------------------------------------------------------- bone-length outliers
def test_outlier_bone_is_flagged_and_filled():
    T = 30
    p = np.zeros((T, 4, 3))
    p[:, 1] = [1.0, 0.0, 0.0]                     # root -> 1: fixed length 1
    p[:, 2] = [1.0, 1.0, 0.0]
    p[:, 3] = [1.0, 1.0, 1.0]
    p[10, 1] = [0.2, 0.0, 0.0]                    # collapse 80% at frame 10
    parents = [-1, 0, 0, 2]
    names = ["root", "a", "b", "c"]
    out, rep = smooth_bone_outliers(p, parents, names, max_rel_dev=0.25)
    assert rep["total_flagged"] >= 1 and "a" in rep["flagged"]
    assert np.allclose(out[10, 1], [1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(out[:, 1], p[:, 1], atol=1e-12) or np.allclose(out[10, 1], [1.0, 0.0, 0.0])
    # genuinely long bones (moved root-relative geometry) are not touched
    assert np.allclose(out[5], p[5])


def test_fit_cleanup_removes_collapsed_thigh_spike():
    """A frame where the measured thigh collapses (the synthetic clip's frame
    70) must not make the thigh rotation flip by ~150 deg."""
    cfg = load_config()
    skel = from_config(cfg["skeleton"])
    names = list(skel.joints)
    idx = {n: i for i, n in enumerate(names)}
    T = 40
    p = np.zeros((T, len(names), 3))
    # an upright skeleton with the left thigh swinging in the X/Y plane
    # (no rotation about the vertical axis, so the swing is well defined)
    for t in range(T):
        th = 1.0 * np.sin(t / 5)                  # thigh angle, radians
        p[t, idx["pelvis"]] = [0, 0, 0]
        p[t, idx["l_hip"]] = [0.1, 0, 0]
        p[t, idx["r_hip"]] = [-0.1, 0, 0]
        p[t, idx["thorax"]] = [0, 0.3, 0]
        p[t, idx["l_knee"]] = [0.1, -0.4 * np.cos(th), -0.4 * np.sin(th)]
        p[t, idx["l_ankle"]] = [0.1, -0.4 * np.cos(th) - 0.4, -0.4 * np.sin(th)]
        p[t, idx["l_heel"]] = [0.1, -0.4 * np.cos(th) - 0.45, -0.4 * np.sin(th)]
        p[t, idx["l_toe"]] = [0.1, -0.4 * np.cos(th) - 0.45, -0.4 * np.sin(th) + 0.15]
    # frame 20: the measured thigh collapses to 15% of its length and points
    # the opposite way (the l_knee slope is steep there: th ~ 0.93 rad)
    p[20, idx["l_knee"]] = p[20, idx["l_hip"]] + 0.15 * (p[20, idx["l_hip"]] - p[20, idx["l_knee"]])
    no_clean = fit_rotations(p, skel, fps=30.0, smooth=None)
    clean = fit_rotations(p, skel, fps=30.0, cleanup={"max_rel_dev": 0.25}, smooth=None)
    s0 = _step_deg(no_clean.euler)[:, idx["l_knee"]].max()
    s1 = _step_deg(clean.euler)[:, idx["l_knee"]].max()
    assert s0 > 30.0, f"collapsed thigh did not flip the knee (max step {s0:.1f} deg)"
    assert s1 < s0 * 0.5
    assert "l_knee" in clean.cleanup.get("flagged", {})


# ------------------------------------------------------ synthetic clip gate
@needs_model
@needs_clip
def test_synthetic_clip_no_step_above_60_degrees(tmp_path):
    cfg = load_config()
    cfg["tracking"]["hands"]["enabled"] = False  # body rotation-step test
    # before the correction (M1.5 pipeline: no 2D cleanup, no bone-length
    # cleanup, no smoothing): 7 pairs > 90 deg, max 155.7 deg (frame 70)
    raw_cfg = load_config()
    raw_cfg["tracking"]["hands"]["enabled"] = False
    raw_cfg["cleanup"]["enabled"] = False
    raw_cfg["skeleton_fit"]["cleanup"]["enabled"] = False
    raw_cfg["skeleton_fit"]["smooth"]["type"] = "none"
    r_raw = run_pipeline(SYNTH, raw_cfg)
    plain = fit_rotations(r_raw.positions3d, from_config(raw_cfg["skeleton"]), fps=r_raw.fps)
    before = _step_deg(plain.euler).max(axis=1)
    assert int((before > 60).sum()) >= 5 and before.max() > 90.0
    r = run_pipeline(SYNTH, cfg)
    out = tmp_path / "walk.bvh"
    export_bvh(r, cfg, out)
    d = parse_bvh(str(out))
    after = _step_deg(d["euler"]).max(axis=1)
    assert int((after > 60).sum()) == 0, f"{int((after > 60).sum())} pairs over 60 deg, max {after.max():.1f}"
    assert after.max() < 60.0
    # the motion is still there and the fit is not degraded beyond the
    # deliberate arm-symmetrization cost: skeleton_fit.symmetrize pulls
    # the rest arm lengths to their pair mean (detector median upper
    # arm l 0.19 vs r 0.26 m on this clip), which raised fit fidelity
    # error 2.48 -> 2.79 cm while making the rest rig symmetric; the
    # rotation-step assertions above are unchanged.
    assert r.fit.fit_error_cm < 3.0
    assert r.fit.cleanup.get("total_flagged", 0) > 0
    eu = np.degrees(d["euler"]).reshape(len(after) + 1, -1)
    assert int((eu.std(axis=0) > 1.0).sum()) >= 20


@needs_model
@needs_clip
def test_root_motion_estimate_and_axes(tmp_path):
    """Root path from 2D hips + body scale: x/z vary; with M4 on the floor is
    at Y=0 so the root Y is the pelvis height above the floor (root motion
    itself does not estimate Y); the path is smooth and the BVH root channels
    match.  With M4 off the root Y stays 0."""
    import copy

    cfg = load_config()
    r = run_pipeline(SYNTH, cfg)
    out = tmp_path / "walk.bvh"
    export_bvh(r, cfg, out)
    d = parse_bvh(str(out))
    root = d["root"]
    assert np.ptp(root[:, 0]) > 0.0 and np.ptp(root[:, 2]) > 0.0
    assert root[:, 1].min() > 0.5                    # pelvis above the floor
    # smooth: no jump bigger than 5 cm per frame on a 30 fps walking clip
    steps = np.linalg.norm(np.diff(root, axis=0), axis=1)
    assert steps.max() < 0.05
    assert "drift" in r.root_motion and "fov_deg" in r.root_motion
    assert r.root_motion["fov_deg"] == 60.0
    # M4 off: root Y is not estimated (stays 0)
    cfg_off = copy.deepcopy(cfg)
    cfg_off["m4"]["enabled"] = False
    r2 = run_pipeline(SYNTH, cfg_off)
    out2 = tmp_path / "walk_off.bvh"
    export_bvh(r2, cfg_off, out2)
    root2 = parse_bvh(str(out2))["root"]
    assert np.allclose(root2[:, 1], 0.0, atol=1e-6)


def test_camera_motion_warning_triggers_when_body_scale_drifts():
    """If the apparent body size changes > 12% (camera zoom/pan), a warning
    is produced."""
    from mocap.rootmotion import estimate_root_motion

    T = 30
    kp = np.zeros((T, 8, 2))
    conf = np.ones((T, 8))
    for t in range(T):
        s = 100.0 * (1.0 + 0.4 * t / T)          # body appears 40% larger
        kp[t, :, 0] = 320
        kp[t, :, 1] = np.linspace(50 * s / 100, 50 * s / 100 + s, 8)
    rm = estimate_root_motion(kp, conf, 640, 480, 30.0, {}, detected=np.ones(T, bool))
    assert rm.report["warning"] is not None and "Camera may be moving" in rm.report["warning"]
    assert rm.report["drift"] > 0.12


def test_camera_motion_warning_ignores_gait_oscillation():
    """Apparent body size oscillating +-10% with the gait (static camera,
    walking in place) is not camera motion.  The old p95-p5 spread metric
    fired on 9/9 static-camera synthetic clips (13-20%); the drift metric
    is now the first-vs-last-decile trend."""
    from mocap.rootmotion import estimate_root_motion

    T = 180
    kp = np.zeros((T, 8, 2))
    conf = np.ones((T, 8))
    for t in range(T):
        s = 100.0 * (1.0 + 0.10 * np.sin(2 * np.pi * t / 30.0))
        kp[t, :, 0] = 320
        kp[t, :, 1] = np.linspace(50 * s / 100, 50 * s / 100 + s, 8)
    rm = estimate_root_motion(kp, conf, 640, 480, 30.0, {}, detected=np.ones(T, bool))
    assert rm.report["drift"] < 0.12
    assert rm.report["warning"] is None


def test_root_motion_finite_with_sparse_detection():
    """Regression: detection on only ~1 frame in 4 (real 1894 clip, 70/300
    frames) produced a NaN root path and BVH export failed with 'root
    translation contains NaN'.  The median filter spreads finite scale
    into undetected frames where hip_x is NaN, and _fill interpolated
    from those NaN anchors."""
    from mocap.config import load_config
    from mocap.rootmotion import estimate_root_motion

    cfg = load_config()
    skel = cfg["skeleton"]
    joints = list(skel["joints"])
    idx = {n: i for i, n in enumerate(joints)}
    parents = [joints.index(skel["parents"][j]) if skel["parents"][j] != -1 else -1
               for j in joints]
    T, J = 120, len(joints)
    base = np.zeros((J, 2))
    ys = {"pelvis": 260, "spine": 215, "thorax": 170, "neck": 130, "head": 95,
          "l_hip": 260, "r_hip": 260, "l_knee": 390, "r_knee": 390,
          "l_ankle": 520, "r_ankle": 520, "l_shoulder": 175, "r_shoulder": 175,
          "l_elbow": 260, "r_elbow": 260, "l_wrist": 330, "r_wrist": 330}
    for n, y in ys.items():
        base[idx[n]] = [480 + (30 if n.startswith("l") else -30), y]
    kp = np.tile(base, (T, 1, 1))
    conf = np.ones((T, J))
    detected = np.zeros(T, bool)
    detected[::4] = True
    detected[40:80] = False          # long gap in the middle too
    rm = estimate_root_motion(kp, conf, 960, 540, 30.0, idx,
                              detected=detected, bone_parents=parents)
    assert np.isfinite(rm.path).all()


def test_root_motion_stable_when_leg_confidence_decays():
    """DOOOOM regression: legs/ankles drop below the confidence gate for a
    stretch while the subject stands still.  The y-span estimator collapses
    and the root slides ~1.6 m in depth; the torso+leg bone-ratio scale
    must keep the depth path flat."""
    from mocap.config import load_config
    from mocap.rootmotion import estimate_root_motion

    cfg = load_config()
    skel = cfg["skeleton"]
    joints = list(skel["joints"])
    idx = {n: i for i, n in enumerate(joints)}
    parents = [joints.index(skel["parents"][j]) if skel["parents"][j] != -1 else -1
               for j in joints]
    T, J = 60, len(joints)
    # static standing pose (pixels, 960x540): torso chain + legs
    base = np.zeros((J, 2))
    ys = {"pelvis": 260, "spine": 215, "thorax": 170, "neck": 130, "head": 95,
          "l_hip": 260, "r_hip": 260, "l_knee": 390, "r_knee": 390,
          "l_ankle": 520, "r_ankle": 520, "l_shoulder": 175, "r_shoulder": 175,
          "l_elbow": 260, "r_elbow": 260, "l_wrist": 330, "r_wrist": 330}
    for n, y in ys.items():
        base[idx[n]] = [480 + (30 if n.startswith("l") else -30), y]
    kp = np.tile(base, (T, 1, 1))
    conf = np.ones((T, J))
    legs = [idx[n] for n in ("l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel")]
    conf[25:40, legs] = 0.1           # leg confidence decay window
    rm = estimate_root_motion(kp, conf, 960, 540, 30.0, idx,
                              detected=np.ones(T, bool), bone_parents=parents)
    z = rm.path[:, 2]
    assert float(np.ptp(z)) < 0.05, f"depth wandered {np.ptp(z):.3f} m on a static subject"
