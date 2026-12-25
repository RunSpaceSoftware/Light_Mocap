"""Step 9 Part B regression tests: anatomical wrist model (twist/flex/dev),
palm-normal sign continuity, foreshortening handling, step caps, and the
hand diagnostics.  Synthetic sequences with KNOWN wrist rotations, including
sweeps that pass through palm edge-on, must produce no twist wrap flips, no
palm sign flips, twist within the anatomical range, and no per-frame step
above the configured caps (20 deg/frame wrist and finger, 12 deg/frame on
foreshortened frames)."""
from __future__ import annotations

import numpy as np
import pytest

from mocap.config import load_config
from mocap.hand_diag import diagnose_capture, plot_capture
from mocap.skeleton.definition import SkeletonDef, from_config
from mocap.skeleton.fit import fit_rotations
from mocap.skeleton.hand_fit import apply_hands, extended_skeleton
from mocap.skeleton.hand_model import (
    FINGER_LANDMARKS,
    all_finger_joints,
    default_hand_local,
    frame_from_forearm,
    hand_frame,
    local_to_world,
)
from mocap.skeleton.rotations import euler_to_matrix
from mocap.skeleton.wrist_fit import (
    compose_wrist,
    decompose_wrist,
    finger_foreshorten,
    fit_wrist_series,
    limit_steps,
    neutral_palm_normal,
    wrist_cfg,
)

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


# ----------------------------------------------------------------- helpers
def _rest_targets(skel: SkeletonDef) -> np.ndarray:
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


def _body_fit(cfg, T: int = 8):
    skel = from_config(cfg["skeleton"])
    tgt = np.stack([_rest_targets(skel) for _ in range(T)])
    tgt[:, :, 0] += np.linspace(0.0, 0.05, T)[:, None]
    return fit_rotations(tgt, skel), skel


def _body_world_rotations(fit, skel: SkeletonDef) -> np.ndarray:
    T, J = fit.euler.shape[:2]
    W = np.empty((T, J, 3, 3))
    parents = list(skel.parents)
    for t in range(T):
        for j in range(J):
            loc = euler_to_matrix(fit.euler[t, j], skel.channels)
            p = parents[j]
            W[t, j] = loc if p < 0 else W[t, p] @ loc
    return W


def _rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Absolute rotation angle (deg) of Ra^T Rb for (..., 3, 3)."""
    rel = np.matmul(np.swapaxes(Ra, -1, -2), Rb)
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def _wrist_inputs(T: int = 120):
    """Static body forearm (hanging down), body-pose wrist frame = rest frame,
    palm normal predicted towards +Z, lateral outward +x (left-hand-like)."""
    F_rest = frame_from_forearm(np.array([0.0, -1.0, 0.0]))
    W_body = np.tile(np.eye(3), (T, 1, 1))
    u = np.tile(F_rest[:, 1], (T, 1))
    wrist_pos = np.tile(F_rest[:, 0] * 0.3 + np.array([0.0, 1.2, 0.0]), (T, 1))
    body_center = np.tile(np.array([0.0, 1.2, 0.0]), (T, 1))
    return F_rest, W_body, u, wrist_pos, body_center


def _sweep_measured(F_rest, dev_deg, flex_deg, twist_deg) -> np.ndarray:
    T = len(twist_deg)
    F = np.empty((T, 3, 3))
    for t in range(T):
        L = compose_wrist(np.radians(dev_deg[t]), np.radians(flex_deg[t]), np.radians(twist_deg[t]))
        F[t] = F_rest @ L
    return F


def _track_sequence(F_rest, G, dev_deg, flex_deg, twist_deg, local_deg: float = 15.0,
                    noise_deg: float = 0.0, seed: int = 0, side: str = "l"):
    """Per-frame measured hand frames (G @ L) -> world_rel landmarks and 2D."""
    rng = np.random.default_rng(seed)
    T = len(twist_deg)
    world_rel = np.zeros((T, 21, 3))
    pts2d = np.zeros((T, 21, 2))
    scale = 150.0 / 0.085
    for t in range(T):
        tw = twist_deg[t] + (rng.normal(0.0, noise_deg) if noise_deg else 0.0)
        L = compose_wrist(np.radians(dev_deg[t]), np.radians(flex_deg[t]), np.radians(tw))
        F = G[t] @ L
        local = default_hand_local(side, local_deg)
        wr = local_to_world(local, F, np.zeros(3))
        world_rel[t] = wr
        pts2d[t] = wr[:, :2] * scale * np.array([1.0, -1.0])
    return world_rel, pts2d


# ----------------------------------------------------------------- tests
def test_decompose_compose_roundtrip():
    rng = np.random.default_rng(1)
    n = 300
    dev = np.radians(rng.uniform(-29.0, 19.0, n))
    flex = np.radians(rng.uniform(-79.0, 79.0, n))
    twist = np.radians(rng.uniform(-179.0, 179.0, n))
    L = compose_wrist(dev, flex, twist)
    d2, f2, t2 = decompose_wrist(L)
    assert np.allclose(d2, dev, atol=1e-9)
    assert np.allclose(f2, flex, atol=1e-9)
    assert np.allclose(((t2 - twist + np.pi) % (2 * np.pi)) - np.pi, 0.0, atol=1e-9)
    # vectorised over a leading axis
    Ls = compose_wrist(dev[:5, None], flex[:5, None], twist[:5, None])
    d3, f3, t3 = decompose_wrist(Ls)
    assert d3.shape == (5, 1) and np.allclose(d3[:, 0], dev[:5], atol=1e-9)


def test_wrist_sweep_through_edge_on_is_smooth_and_bounded():
    T = 120
    t = np.arange(T)
    twist = 100.0 * np.sin(2.0 * np.pi * 1.5 * t / T)   # crosses +-90 (edge-on) 6 times
    dev = 8.0 * np.sin(2.0 * np.pi * 0.5 * t / T)
    flex = 20.0 * np.sin(2.0 * np.pi * 0.75 * t / T + 0.4)
    F_rest, W_body, u, wrist_pos, body_center = _wrist_inputs(T)
    F_meas = _sweep_measured(F_rest, dev, flex, twist)
    # palm edge-on where |palm normal . camera axis| < 0.25 -> |cos(twist)| < 0.25
    edge_on = np.abs(F_meas[:, 2, 2]) < 0.25
    assert edge_on.sum() >= 6
    ratio = np.ones(T)   # fingers in the image plane: not foreshortened
    w = fit_wrist_series(
        F_meas, F_rest, W_body, u, np.ones(T), np.ones(T, bool), np.ones(T, int),
        ratio, wrist_pos, body_center, {})
    cfg = wrist_cfg({})
    psi = w["psi_deg"]
    assert np.max(np.abs(psi)) <= cfg["max_twist_deg"] + 0.5
    assert w["flags"]["sign_flip_frames"] == 0
    # no twist wrap jump between consecutive frames
    assert np.max(np.abs(np.diff(psi))) <= cfg["max_step_deg"] + 0.5
    # hand joint local rotation: no step above the cap
    steps = _rot_angle_deg(w["hand_local"][:-1], w["hand_local"][1:])
    assert float(np.max(steps)) <= cfg["max_step_deg"] + 1e-2
    # across the edge-on frames the fitted twist stays close to the measured
    # branch (the low-confidence frames are interpolated, not zeroed)
    ok = (np.abs(twist) <= 60.0)
    err = np.abs(((psi - twist + 180.0) % 360.0) - 180.0)
    assert float(np.median(err[ok])) < 12.0
    # edge-on frames are flagged low-confidence
    assert w["flags"]["low_edge_on_frames"] == int(edge_on.sum())


def test_wrist_noise_and_outlier_spikes_do_not_flip_or_jump():
    T = 90
    t = np.arange(T)
    twist = 70.0 * np.sin(2.0 * np.pi * 1.0 * t / T)
    dev = np.zeros(T)
    flex = 10.0 * np.sin(2.0 * np.pi * 0.5 * t / T)
    F_rest, W_body, u, wrist_pos, body_center = _wrist_inputs(T)
    rng = np.random.default_rng(7)
    twist_noisy = twist + rng.normal(0.0, 4.0, T)
    spikes = np.array([12, 31, 50, 68, 80])
    twist_noisy[spikes] += 165.0
    F_meas = _sweep_measured(F_rest, dev, flex, twist_noisy)
    w = fit_wrist_series(
        F_meas, F_rest, W_body, u, np.ones(T), np.ones(T, bool), np.ones(T, int),
        np.ones(T), wrist_pos, body_center, {})
    cfg = wrist_cfg({})
    psi = w["psi_deg"]
    assert np.max(np.abs(psi)) <= cfg["max_twist_deg"] + 0.5
    assert np.max(np.abs(np.diff(psi))) <= cfg["max_step_deg"] + 0.5
    assert w["flags"]["sign_flip_frames"] == 0
    steps = _rot_angle_deg(w["hand_local"][:-1], w["hand_local"][1:])
    assert float(np.max(steps)) <= cfg["max_step_deg"] + 1e-2
    # spikes are rejected by the median filter: output stays near the clean sweep
    err = np.abs(((psi - twist + 180.0) % 360.0) - 180.0)
    assert float(np.median(err)) < 15.0
    assert float(np.max(err[spikes])) < 25.0


def test_limit_steps_pairwise_caps():
    T = 12
    ang = np.linspace(0.0, 60.0, T)
    loc = np.stack([compose_wrist(0.0, 0.0, np.radians(a)) for a in ang])
    cap = np.full(T, 20.0)
    cap[4:7] = 12.0
    out = limit_steps(loc, cap)
    steps = _rot_angle_deg(out[:-1], out[1:])
    for t in range(1, T):
        lim = min(cap[t], cap[t - 1])
        assert steps[t - 1] <= lim + 1e-6, (t, steps[t - 1], lim)


def test_finger_foreshorten_flags_fingers_at_camera():
    local = default_hand_local("l", 0.0)
    F_plane = frame_from_forearm(np.array([0.0, 1.0, 0.0]))       # fingers up, in the image plane
    F_cam = F_plane @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # fingers at +Z
    scale = 150.0 / 0.085
    wr = []
    p2 = []
    for F in (F_plane, F_cam):
        w = local_to_world(local, F, np.zeros(3))
        wr.append(w)
        p2.append(w[:, :2] * scale * np.array([1.0, -1.0]))
    wr = np.stack(wr)
    p2 = np.stack(p2)
    ratio, raw = finger_foreshorten(p2, wr)
    assert ratio.shape == (2,)
    # fingers at the camera: 2D chain much shorter than the 3D chain
    assert raw[1] < 0.35 * raw[0]
    assert ratio[1] < 0.45 < ratio[0] + 1e-9
    assert ratio[0] > 0.95


def test_apply_hands_synthetic_sweep_monotone_and_capped(tmp_path):
    """Full apply_hands path (64 joints, fingers on): known wrist sweep
    through edge-on must yield bounded twist, no wraps, no steps above cap,
    and the hand diagnostics must report zero jump frames."""
    cfg = load_config()
    cfg["tracking"]["hands"]["fingers"] = True
    T = 90
    t = np.arange(T)
    twist_true = 85.0 * np.sin(2.0 * np.pi * 1.25 * t / T)
    dev_true = 5.0 * np.sin(2.0 * np.pi * 0.5 * t / T)
    flex_true = 12.0 * np.sin(2.0 * np.pi * 0.75 * t / T)
    fit, skel_body = _body_fit(cfg, T=T)
    W_body = _body_world_rotations(fit, skel_body)
    base_idx = {n: i for i, n in enumerate(skel_body.joints)}
    skel_ext = extended_skeleton(cfg["skeleton"])
    wcfg = wrist_cfg(cfg["tracking"]["hands"])
    max_step = float(wcfg["max_step_deg"])
    tracks = {}
    true_fit = {}
    for side in ("l", "r"):
        w_i, e_i = base_idx[f"{side}_wrist"], base_idx[f"{side}_elbow"]
        forearm_rest = fit.rest[w_i] - fit.rest[e_i]
        forearm_rest /= np.linalg.norm(forearm_rest)
        F_rest = frame_from_forearm(forearm_rest)
        # anatomical-neutral forearm frame per frame (same construction as
        # the fit: palm to midline, not the body-fit wrist roll)
        s_i = base_idx[f"{side}_shoulder"]
        tri = base_idx["thorax"]
        G = np.empty((T, 3, 3))
        for k in range(T):
            ut = fit.positions[k, w_i] - fit.positions[k, e_i]
            ut = ut / max(float(np.linalg.norm(ut)), 1e-9)
            z = neutral_palm_normal(ut, side, fit.positions[k, e_i] - fit.positions[k, s_i],
                                    fit.positions[k, w_i], fit.positions[k, tri])
            x = np.cross(ut, z)
            x = x / max(float(np.linalg.norm(x)), 1e-9)
            G[k] = np.column_stack([x, ut, z])
        # fingers in the image plane: 2D hand points from the same world_rel
        wr, pts2d = _track_sequence(F_rest, G, dev_true, flex_true, twist_true, side=side)
        world = np.zeros((T, 21, 3))
        scale = 150.0 / 0.085
        wp = fit.positions[:, w_i]
        for k in range(T):
            # 3D landmarks around the fitted wrist position; 2D = image-plane
            # projection of those 3D landmarks (fingers not foreshortened)
            world[k] = wp[k] + wr[k]
            pts2d[k] = (wp[k][:2] + wr[k][:, :2]) * scale * np.array([1.0, -1.0])
        tracks[side] = {
            "state": np.ones(T, dtype=np.int8),      # STATE_TRACKED
            "detected": np.ones(T, dtype=bool),
            "weight": np.ones(T),
            "score": np.full(T, 0.9),
            "score_detected": np.full(T, 0.9),
            "pts2d": pts2d,
            "world_rel": wr,
            "fist": np.zeros(T, dtype=bool),
        }
        true_fit[side] = (G, F_rest, w_i)
    fit2, rep = apply_hands(fit, tracks, cfg, 30.0, cfg["skeleton"], skel_body)
    assert fit2.euler.shape == (T, 64, 3)
    W_fit = _body_world_rotations(fit2, skel_ext)
    names = fit2.hand_report["joints"]
    idx = {n: i for i, n in enumerate(names)}
    for side in ("l", "r"):
        G, F_rest, w_i = true_fit[side]
        hand_i = idx[f"hand_{side}"]
        # fitted hand frame = W_hand @ F_rest ; twist = twist of G^T F_fit
        twist_fit = np.zeros(T)
        for k in range(T):
            F_fit = W_fit[k, hand_i] @ F_rest
            L = G[k].T @ F_fit
            d_, f_, tw_ = decompose_wrist(L)
            twist_fit[k] = np.degrees(tw_)
        assert float(np.max(np.abs(twist_fit))) <= wcfg["max_twist_deg"] + 1.0
        # no twist wrap flips (no 180 deg branch jumps)
        assert float(np.max(np.abs(np.diff(twist_fit)))) < 90.0
        # local rotation steps of hand + every finger joint respect the cap
        for nm in [f"hand_{side}"] + [d[0] for d in all_finger_joints() if d[0].startswith(side + "_")]:
            j = idx[nm]
            R = euler_to_matrix(fit2.euler[:, j], skel_ext.channels)
            steps = _rot_angle_deg(R[:-1], R[1:])
            assert float(np.max(steps)) <= max_step + 1e-2, (nm, float(np.max(steps)))
        # fitted twist follows the true sweep in the confident interior
        ok = np.abs(twist_true) <= 55.0
        err = np.abs(((twist_fit - twist_true + 180.0) % 360.0) - 180.0)
        assert float(np.median(err[ok])) < 20.0
    # diagnostics on the fitted result: zero jump frames, smooth finger steps
    arr = {"fps": np.array(30.0), "width": np.array(960), "height": np.array(540),
           "euler": fit2.euler, "offsets": fit2.offsets, "positions": fit2.positions,
           "names": np.array(names), "parents": np.array(fit2.hand_report["parents"])}
    for side in ("l", "r"):
        tr = tracks[side]
        for k in ("state", "detected", "score", "score_detected", "pts2d", "world_rel", "weight", "fist"):
            arr[f"{side}_{k}"] = tr[k]
    diag = diagnose_capture(arr, {}, jump_deg=20.0)
    for side in ("l", "r"):
        sm = diag[side]["summary"]
        assert sm["jump_frames"] == 0, sm["worst20"][:3]
        assert sm["twist_wrap_flips"] == 0
        assert sm["max_twist_abs_deg"] <= wcfg["max_twist_deg"] + 1.5
        assert sm["wrist_step_max_deg"] <= max_step + 1e-2
        assert sm["finger_step_max_deg"] <= max_step + 1e-2
    plots = plot_capture(diag, tmp_path, stem="synthetic", fps=30.0)
    for side in ("l", "r"):
        assert (tmp_path / f"synthetic_{side}.png").is_file()
        assert (tmp_path / f"synthetic_{side}.png").stat().st_size > 5000
    assert set(plots) == {"l", "r"}


def test_apply_hands_foreshortened_sweep_limits_finger_steps(tmp_path):
    """Fingers pointing at the camera (2D chain heavily foreshortened): the
    finger swing on those frames is capped at the lower foreshortened step and
    the wrist stays bounded."""
    cfg = load_config()
    cfg["tracking"]["hands"]["fingers"] = True
    T = 50
    t = np.arange(T)
    fit, skel_body = _body_fit(cfg, T=T)
    W_body = _body_world_rotations(fit, skel_body)
    base_idx = {n: i for i, n in enumerate(skel_body.joints)}
    skel_ext = extended_skeleton(cfg["skeleton"])
    wcfg = wrist_cfg(cfg["tracking"]["hands"])
    fore_step = float(wcfg["foreshorten_step_deg"])
    tracks = {}
    for side in ("l", "r"):
        w_i, e_i = base_idx[f"{side}_wrist"], base_idx[f"{side}_elbow"]
        forearm_rest = fit.rest[w_i] - fit.rest[e_i]
        forearm_rest /= np.linalg.norm(forearm_rest)
        F_rest = frame_from_forearm(forearm_rest)
        G = np.tile(F_rest, (T, 1, 1))
        twist = 15.0 * np.sin(2.0 * np.pi * t / T)
        dev = np.zeros(T)
        flex = np.zeros(T)
        wr, _ = _track_sequence(F_rest, G, dev, flex, twist)
        # fingers at the camera: the hand frame is pitched so the finger axis
        # is near the view axis; 2D landmarks are the projection of 3D
        F_cam = G[0] @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        flex_sig = 70.0 * np.sin(2.0 * np.pi * 1.5 * t / T)     # sharp curl changes
        wr = np.zeros((T, 21, 3))
        pts2d = np.zeros((T, 21, 2))
        scale = 150.0 / 0.085
        wp = fit.positions[:, w_i]
        for k in range(T):
            Fk = F_cam @ compose_wrist(0.0, 0.0, np.radians(twist[k]))
            local = default_hand_local(side, float(flex_sig[k]))
            wr[k] = local_to_world(local, Fk, np.zeros(3))
            pts2d[k] = (wp[k][:2] + wr[k][:, :2]) * scale * np.array([1.0, -1.0])
        tracks[side] = {
            "state": np.ones(T, dtype=np.int8), "detected": np.ones(T, dtype=bool),
            "weight": np.ones(T), "score": np.full(T, 0.9),
            "score_detected": np.full(T, 0.9), "pts2d": pts2d, "world_rel": wr,
            "fist": np.zeros(T, dtype=bool),
        }
    fit2, rep = apply_hands(fit, tracks, cfg, 30.0, cfg["skeleton"], skel_body)
    names = fit2.hand_report["joints"]
    idx = {n: i for i, n in enumerate(names)}
    for side in ("l", "r"):
        ratio, raw = finger_foreshorten(tracks[side]["pts2d"], tracks[side]["world_rel"])
        # straight-finger camera-pointing frames are flagged as foreshortened
        # (bent fingers show their curl in the image plane, so the ratio rises)
        assert int((ratio < 0.45).sum()) >= 4, ratio
        cap = np.where(ratio < 0.45, fore_step, float(wcfg["max_step_deg"]))
        pair_lim = np.minimum(cap[:-1], cap[1:])
        # the synthetic fingers straighten/curl faster than the foreshortened
        # cap: the fitted finger joints must stay within 12 deg/frame on
        # foreshortened frames and 20 deg/frame elsewhere
        max_finger_step = 0.0
        for nm in [d[0] for d in all_finger_joints() if d[0].startswith(side + "_")]:
            j = idx[nm]
            R = euler_to_matrix(fit2.euler[:, j], skel_ext.channels)
            steps = _rot_angle_deg(R[:-1], R[1:])
            max_finger_step = max(max_finger_step, float(np.max(steps)))
            over = steps > pair_lim + 1e-2
            assert not over.any(), (nm, float(steps[over].max()), int(np.argmax(steps - pair_lim)))
        assert max_finger_step > 1.0     # there was real finger motion to cap


def test_hand_frame_palm_normal_sign_both_sides():
    """Palm to camera (+Z), fingers up (+Y): z must point OUT of the palm
    (+Z) for both hands, thumb on the palmar side, finger curl toward +z.
    Regression: SIDE_SIGN was inverted, so z pointed out of the back of the
    hand, flexion measured negative and was clamped away, and exported
    palms faced backwards on a skinned character."""
    for side in ("l", "r"):
        local = default_hand_local(side, 45.0)
        # local frame itself: thumb CMC palmar (+z), tips curl toward +z,
        # index on the thumb side of the pinky
        assert local[1, 2] > 0
        assert local[12, 2] > local[9, 2] + 0.01
        # place palm to camera, fingers up: x = cross(y, z) = +X
        F = np.column_stack([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
        wr = local_to_world(local, F, np.zeros(3))
        Fm = hand_frame(wr, side)
        assert Fm[2, 2] > 0.9, (side, Fm)
        assert Fm[1, 1] > 0.9
        # thumb sits on the palm side of the knuckle plane
        pc = wr[[0, 5, 9, 13, 17]].mean(axis=0)
        assert float(np.dot(wr[1] - pc, Fm[:, 2])) > 0


def test_neutral_palm_normal_and_pronated_extension():
    """Forearm forward, elbow bent: neutral palm faces the midline.
    Pronated (palm down) wrist extension (fingers up) must decompose as
    twist ~+-90 + flex ~-70, NOT as >100 deg deviation (old Rz Rx Ry
    order), or the deviation clamp destroys the pose."""
    from mocap.skeleton.wrist_fit import neutral_palm_normal
    for side, palm_in in (("l", -1.0), ("r", 1.0)):
        u = np.array([0.0, 0.0, 1.0])            # forearm toward camera
        a = np.array([0.0, -1.0, 0.0])           # upper arm down
        wrist = np.array([palm_in * -0.3, 1.1, 0.3])
        z0 = neutral_palm_normal(u, side, a, wrist, np.array([0.0, 1.3, 0.0]))
        assert z0[0] * palm_in > 0.8, (side, z0)  # palm to midline
        x = np.cross(u, z0); x /= np.linalg.norm(x)
        G = np.column_stack([x, u, z0])
        # measured: palm to camera, fingers up (pronated extension)
        F = np.column_stack([[-palm_in, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
        if np.linalg.det(F) < 0:
            F[:, 0] *= -1
        dev, flex, twist = np.degrees(decompose_wrist(G.T @ F))
        assert abs(abs(twist) - 90) < 25, (side, dev, flex, twist)
        assert flex < -45, (side, dev, flex, twist)
        assert abs(dev) < 45, (side, dev, flex, twist)


def test_sign_choice_not_trapped_by_one_flipped_frame():
    """One landmark depth-flip frame must not trap the twist+180 branch
    for the following stretch (greedy choice did; DP + flip penalty)."""
    T = 60
    F_rest = frame_from_forearm(np.array([0.0, -1.0, 0.0]))
    # forearm forward, neutral palm inward (left): G columns x/y/z
    u = np.array([0.0, 0.0, 1.0]); z0 = np.array([-1.0, 0, 0])
    x = np.cross(u, z0); G = np.column_stack([x, u, z0])
    twist_true = np.full(T, 80.0)
    F_meas = np.stack([G @ compose_wrist(0.0, np.radians(-20.0), np.radians(tw))
                       for tw in twist_true])
    F_meas[30] = G @ compose_wrist(0.0, np.radians(-20.0), np.radians(-18.0))
    w = fit_wrist_series(
        F_meas, F_rest, np.tile(np.eye(3), (T, 1, 1)),
        np.tile(u, (T, 1)), np.ones(T), np.ones(T, bool), np.ones(T, int),
        np.ones(T), np.tile(np.array([0.3, 1.1, 0.3]), (T, 1)),
        np.tile(np.array([0.0, 1.3, 0.0]), (T, 1)), {},
        side="l", upper_dir=np.tile(np.array([0.0, -1.0, 0.0]), (T, 1)))
    psi = w["psi_deg"]
    assert np.median(psi[35:]) > 45, psi[35:]
    assert np.median(psi[:25]) > 45, psi[:25]
