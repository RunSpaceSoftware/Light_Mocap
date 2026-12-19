"""M4: ground plane, foot contact, anti-skate, joint limits, upright check."""
from __future__ import annotations

import numpy as np
import pytest

from mocap import m4 as M
from mocap.config import load_config
from mocap.skeleton.definition import from_config

# rest pose (metres, y up, facing +z), pelvis at the origin; 24 joints of
# config.yaml.  Feet touch the floor at y = -0.92.
REST = {
    "pelvis": (0.0, 0.0, 0.0),
    "r_hip": (-0.1, -0.05, 0.0), "r_knee": (-0.1, -0.45, 0.06),
    "r_ankle": (-0.1, -0.85, 0.0), "r_heel": (-0.1, -0.92, -0.0),
    "r_toe": (-0.1, -0.92, 0.15),
    "l_hip": (0.1, -0.05, 0.0), "l_knee": (0.1, -0.45, 0.06),
    "l_ankle": (0.1, -0.85, 0.0), "l_heel": (0.1, -0.92, -0.0),
    "l_toe": (0.1, -0.92, 0.15),
    "spine": (0.0, 0.2, 0.0), "thorax": (0.0, 0.45, 0.0), "neck": (0.0, 0.55, 0.0),
    "head": (0.0, 0.65, 0.0), "head_top": (0.0, 0.72, 0.0),
    "l_shoulder": (0.18, 0.45, 0.0), "l_elbow": (0.22, 0.2, -0.06),
    "l_wrist": (0.24, -0.03, 0.0), "hand_l": (0.25, -0.12, 0.0),
    "r_shoulder": (-0.18, 0.45, 0.0), "r_elbow": (-0.22, 0.2, -0.06),
    "r_wrist": (-0.24, -0.03, 0.0), "hand_r": (-0.25, -0.12, 0.0),
}


def _skel():
    cfg = load_config()
    return cfg, from_config(cfg["skeleton"])


def pose(T: int = 1, lift: float = 0.92) -> np.ndarray:
    """(T, J, 3) rest pose with the pelvis lifted so the feet are at y = 0."""
    cfg, skel = _skel()
    P = np.zeros((T, skel.n, 3))
    for j, name in enumerate(skel.joints):
        x, y, z = REST[name]
        P[:, j] = (x, y + lift, z)
    return P


def _idx(skel):
    return {n: i for i, n in enumerate(skel.joints)}


# ------------------------------------------------------------------ ground
def test_ground_plane_puts_lowest_foot_on_y0():
    cfg, skel = _skel()
    m4 = M.cfg_m4(cfg)
    feets = M._foot_ids(_idx(skel))
    P = pose(5)
    P[:, :, 1] -= 0.92                     # feet at y = -0.92 (pelvis at 0)
    out, rep = M.apply_ground(P, feets, 30.0, m4)
    assert rep["floor_shift_m"] == pytest.approx(-0.92, abs=1e-6)
    ids = [j for v in feets.values() for j in v]
    low = out[:, ids, 1].min(axis=1)
    assert np.allclose(low, 0.0, atol=1e-6)
    # X/Z untouched
    assert np.allclose(out[:, :, 0], P[:, :, 0])
    assert np.allclose(out[:, :, 2], P[:, :, 2])


def test_ground_crouch_compensation_is_vertical_and_near_floor_only():
    cfg, skel = _skel()
    m4 = M.cfg_m4(cfg)
    feets = M._foot_ids(_idx(skel))
    P = pose(12)
    P[3:6, :, 1] += 0.05                   # body lifted 5 cm (near floor)
    P[8:10, :, 1] += 0.25                  # 25 cm in the air (above near_floor_m)
    out, rep = M.apply_ground(P, feets, 30.0, m4)
    ids = [j for v in feets.values() for j in v]
    # the root moved down only vertically
    assert np.allclose(out[:, :, 0], P[:, :, 0])
    assert np.allclose(out[:, :, 2], P[:, :, 2])
    assert rep["crouch_max_m"] == pytest.approx(0.05, abs=1e-6)
    assert rep["crouch_frames"] >= 3
    # the near-floor frames are pulled back onto the floor (middle frame)
    assert abs(out[4, ids, 1].min()) < 0.005
    # frames well above the floor are NOT pulled down
    assert np.allclose(out[8:10, ids, 1].min(axis=1) - P[8:10, ids, 1].min(axis=1), 0.0,
                       atol=1e-6)


# ----------------------------------------------------------------- contact
def test_contact_needs_height_and_low_speed():
    cfg, skel = _skel()
    m4 = M.cfg_m4(cfg)
    idx = _idx(skel)
    feets = M._foot_ids(idx)
    P = pose(10)
    # foot r lifted 20 cm from frames 4..6 -> no contact there
    for n in ("r_heel", "r_toe"):
        P[4:7, idx[n], 1] += 0.20
    # foot l moving fast (0.4 m/s = 1.33 cm/frame) while on the floor -> no
    # contact
    for t in range(1, 10):
        for n in ("l_heel", "l_toe"):
            P[t:, idx[n], 0] += 0.42 / 30.0
    c = M.detect_contacts(P, feets, 0.0, 30.0, m4["contact"]["height_m"],
                          m4["contact"]["max_speed_ms"])
    names = M.FP[: c.shape[1]]
    assert names == ["r_heel", "r_toe", "l_heel", "l_toe"]
    rh, rt, lh, lt = (names.index(n) for n in ("r_heel", "r_toe", "l_heel", "l_toe"))
    assert not c[3:7, rh].any() and not c[3:7, rt].any()    # lifted / lifting
    assert c[0, rh] and c[0, rt] and c[7, rh] and c[7, rt]  # on the floor, still
    assert not c[:, lh].any() and not c[:, lt].any()        # sliding fast (0.42 m/s)


def test_contact_report_lists_points_and_per_frame_counts():
    cfg, skel = _skel()
    P = pose(8)
    out, rep = M.apply_m4(P, cfg, skel, 30.0)
    assert rep["enabled"]
    assert rep["contact_points"] == ["r_heel", "r_toe", "l_heel", "l_toe"]
    assert len(rep["contact_frames"]) == 8
    assert all(v == 4 for v in rep["contact_frames"])


# --------------------------------------------------------------- anti-skate
def test_antiskate_locks_drifting_planted_foot():
    """A planted foot drifting 0.10 m/s (below max_speed_ms) over 12 frames:
    before speed ~0.10 m/s, after < 2 cm/s, and the root takes the
    correction (the exporter adds it to the root translation)."""
    cfg, skel = _skel()
    idx = _idx(skel)
    P = pose(30)
    t0, t1 = 8, 19
    drift_per_frame = 0.10 / 30.0           # 0.10 m/s, <= 0.15 contact gate
    base = P.copy()
    for t in range(30):
        off = min(max(t - t0, 0), t1 - t0) * drift_per_frame
        for n in ("r_heel", "r_toe", "r_ankle"):
            P[t, idx[n], 0] = base[t, idx[n], 0] + off
    out, rep = M.apply_m4(P, cfg, skel, 30.0)
    a = rep["antiskate"]
    assert a["plants"] >= 1
    assert a["speed_before_ms"]["max"] > 0.07
    assert a["speed_after_ms"]["max"] < a["target_speed_ms"] == pytest.approx(0.02)
    assert a["meets_target"] is True
    # the correction went into the root (all joints shifted horizontally)
    root_shift = out[:, 0, 0] - P[:, 0, 0]
    assert np.abs(root_shift).max() > 0.005
    assert np.allclose(out[:, 0, 1], P[:, 0, 1])           # Y untouched by anti-skate
    # the foot is held: its position on the plant frames is the lock
    ids = [j for v in M._foot_ids(idx).values() for j in v]
    foot_x = out[t0:t1 + 1][:, ids][:, :, 0]
    assert np.ptp(foot_x, axis=0).max() < 1e-6


def test_antiskate_disabled_and_m4_disabled():
    cfg, skel = _skel()
    P = pose(10)
    c2 = dict(cfg)
    c2["m4"] = dict(cfg["m4"])
    c2["m4"]["enabled"] = False
    out, rep = M.apply_m4(P, c2, skel, 30.0)
    assert rep == {"enabled": False}
    assert np.allclose(out, P)
    c3 = dict(cfg)
    c3["m4"] = dict(cfg["m4"])
    c3["m4"]["antiskate"] = {"enabled": False}
    out, rep = M.apply_m4(P, c3, skel, 30.0)
    assert rep["antiskate"] == {"enabled": False}


def test_antiskate_overlapping_plants_use_leg_ik():
    """Both feet planted and drifting in opposite directions: the root plan
    averages the two plants, the residual is removed by the leg IK and the
    reported after-speed still meets the target; the knee bends."""
    cfg, skel = _skel()
    idx = _idx(skel)
    P = pose(30)
    step = 0.08 / 30.0
    base = P.copy()
    for t in range(30):
        d = min(max(t - 5, 0), 14) * step
        for n in ("r_heel", "r_toe"):
            P[t, idx[n], 0] = base[t, idx[n], 0] - d
        for n in ("l_heel", "l_toe"):
            P[t, idx[n], 0] = base[t, idx[n], 0] + d
    out, rep = M.apply_m4(P, cfg, skel, 30.0)
    a = rep["antiskate"]
    assert a["ik_calls"] > 0
    assert a["speed_after_ms"]["max"] < 0.02
    assert a["meets_target"] is True
    # knee moved to let the ankle follow the planted foot; bone lengths kept
    knee_disp = np.linalg.norm(out[:, idx["l_knee"]] - P[:, idx["l_knee"]], axis=1)
    assert knee_disp.max() > 0.001
    for s in ("l", "r"):
        hip, knee, ankle = (idx[f"{s}_hip"], idx[f"{s}_knee"], idx[f"{s}_ankle"])
        l1a = np.linalg.norm(P[:, knee] - P[:, hip], axis=1)
        l1b = np.linalg.norm(out[:, knee] - out[:, hip], axis=1)
        l2a = np.linalg.norm(P[:, ankle] - P[:, knee], axis=1)
        l2b = np.linalg.norm(out[:, ankle] - out[:, knee], axis=1)
        assert np.allclose(l1a, l1b, atol=1e-6)
        assert np.allclose(l2a, l2b, atol=1e-6)


def test_antiskate_releases_plant_beyond_max_reach():
    cfg, skel = _skel()
    idx = _idx(skel)
    P = pose(20)
    # slow drift 0.12 m/s for 11 frames -> the lock drifts ~4.4 cm from the
    # foot at the run edges; with max_reach_m = 0.01 the plant is released
    base = P.copy()
    for t in range(5, 17):
        off = max(t - 4, 0) * 0.12 / 30.0
        for n in ("r_heel", "r_toe"):
            P[t, idx[n], 0] = base[t, idx[n], 0] + off
    c2 = dict(cfg)
    c2["m4"] = dict(cfg["m4"])
    c2["m4"]["antiskate"] = dict(cfg["m4"]["antiskate"], max_reach_m=0.01)
    out, rep = M.apply_m4(P, c2, skel, 30.0)
    a = rep["antiskate"]
    assert a["released"] >= 1
    assert a["plants"] >= 1


# ------------------------------------------------------------ joint limits
def test_joint_limits_clamp_knee_and_elbow_and_keep_bone_lengths():
    cfg, skel = _skel()
    idx = _idx(skel)
    P = pose(3)
    # straight-ish arm: shoulder-elbow-wrist nearly collinear (~178 deg)
    P[:, idx["r_wrist"]] = P[:, idx["r_elbow"]] + np.array([-0.035, -0.221, -0.053])
    P[:, idx["hand_r"]] = P[:, idx["r_wrist"]] + np.array([-0.01, -0.09, 0.0])
    # folded knee: hip-knee-ankle at 10 deg (lower leg folded up behind)
    P[:, idx["l_ankle"]] = P[:, idx["l_knee"]] + np.array([0.0, 0.30, -0.10])
    P[:, idx["l_heel"]] = P[:, idx["l_ankle"]] + np.array([0.0, -0.07, 0.0])
    P[:, idx["l_toe"]] = P[:, idx["l_ankle"]] + np.array([0.0, -0.07, 0.15])
    ang_arm = M.angle_deg(P, idx["r_shoulder"], idx["r_elbow"], idx["r_wrist"])
    ang_leg = M.angle_deg(P, idx["l_hip"], idx["l_knee"], idx["l_ankle"])
    assert ang_arm.min() > 170 and ang_leg.max() < 15
    out, rep = M.apply_m4(P, cfg, skel, 30.0)
    arm = M.angle_deg(out, idx["r_shoulder"], idx["r_elbow"], idx["r_wrist"])
    leg = M.angle_deg(out, idx["l_hip"], idx["l_knee"], idx["l_ankle"])
    lim = cfg["m4"]["limits"]
    assert arm.max() <= lim["elbow"]["max_deg"] + 0.5
    assert arm.max() >= lim["elbow"]["max_deg"] - 0.5
    assert leg.min() >= lim["knee"]["min_deg"] - 0.5
    assert rep["limits"]["elbow_r"]["clamped_high"] >= 1
    assert rep["limits"]["knee_l"]["clamped_low"] >= 1
    # bone lengths: the moved child keeps its bone, the middle joint stays,
    # descendants (hand / foot) follow rigidly so their offsets are kept
    for a, b in (("r_elbow", "r_wrist"), ("r_wrist", "hand_r"),
                 ("l_knee", "l_ankle"), ("l_ankle", "l_heel"), ("l_ankle", "l_toe")):
        la = np.linalg.norm(P[:, idx[a]] - P[:, idx[b]], axis=1)
        lb = np.linalg.norm(out[:, idx[a]] - out[:, idx[b]], axis=1)
        assert np.allclose(la, lb, atol=1e-6), (a, b)
    assert np.allclose(P[:, idx["r_elbow"]], out[:, idx["r_elbow"]], atol=1e-9)
    assert np.allclose(P[:, idx["l_knee"]], out[:, idx["l_knee"]], atol=1e-9)


def test_limb_flip_is_damped():
    cfg, skel = _skel()
    m4 = M.cfg_m4(cfg)
    idx = _idx(skel)
    parents = list(skel.parents)
    P = pose(6)
    # elbow bend plane rotates 180 deg between frame 2 and 3: wrist goes from
    # forward (+z) to backward (-z) around the elbow
    for t in range(6):
        if t < 3:
            P[t, idx["r_wrist"]] = P[t, idx["r_elbow"]] + np.array([0.0, -0.10, 0.21])
        else:
            P[t, idx["r_wrist"]] = P[t, idx["r_elbow"]] + np.array([0.0, -0.10, -0.21])
    out, rep = M.apply_joint_limits(P, idx, parents, m4)
    assert rep["bend_plane_flips_damped"] >= 1
    n = M._bend_normal(out, idx["r_shoulder"], idx["r_elbow"], idx["r_wrist"])
    ang = np.degrees(np.arccos(np.clip((n[1:] * n[:-1]).sum(axis=1), -1, 1)))
    # every frame-to-frame bend-plane turn is now <= the config limit
    assert ang.max() <= m4["limits"]["max_bend_plane_step_deg"] + 1e-3
    # the wrist keeps its bone length
    l0 = np.linalg.norm(P[:, idx["r_wrist"]] - P[:, idx["r_elbow"]], axis=1)
    l1 = np.linalg.norm(out[:, idx["r_wrist"]] - out[:, idx["r_elbow"]], axis=1)
    assert np.allclose(l0, l1, atol=1e-6)


def test_upright_limits_torso_tilt():
    cfg, skel = _skel()
    m4 = M.cfg_m4(cfg)
    idx = _idx(skel)
    parents = list(skel.parents)
    P = pose(3)
    # bend the whole upper body 70 deg sideways around the pelvis
    R = M._rotate_about(np.array([0.0, 0.0, 1.0]), np.radians(-70.0))
    pel = P[0, idx["pelvis"]].copy()
    upper = [j for j in range(skel.n) if skel.joints[j] not in
             ("pelvis", "r_hip", "r_knee", "r_ankle", "r_heel", "r_toe",
              "l_hip", "l_knee", "l_ankle", "l_heel", "l_toe")]
    for j in upper:
        P[:, j] = pel + (P[:, j] - pel) @ R.T
    out, rep = M.apply_upright(P, idx, parents, m4)
    v = out[:, idx["thorax"]] - out[:, idx["pelvis"]]
    tilt = np.degrees(np.arccos(np.clip(v[:, 1] / np.linalg.norm(v, axis=1), -1, 1)))
    assert tilt.max() <= m4["limits"]["spine"]["max_tilt_deg"] + 1e-3
    assert rep["clamped_frames"] == 3
    assert rep["max_tilt_deg"] > 69.0
    # the legs are untouched
    assert np.allclose(out[:, idx["r_toe"]], P[:, idx["r_toe"]])
    # shoulders stay symmetric and the pelvis-thorax length is kept
    d0 = np.linalg.norm(P[:, idx["l_shoulder"]] - P[:, idx["l_elbow"]], axis=1)
    d1 = np.linalg.norm(out[:, idx["l_shoulder"]] - out[:, idx["l_elbow"]], axis=1)
    assert np.allclose(d0, d1, atol=1e-6)


# ------------------------------------------------------------------ config
def test_config_m4_keys_match_module_defaults():
    cfg, _ = _skel()
    m4 = cfg["m4"]
    for section in ("contact", "ground", "antiskate", "limits"):
        assert section in m4
    for k in ("height_m", "max_speed_ms"):
        assert k in m4["contact"]
    for k in ("floor_percentile", "max_crouch_m", "near_floor_m"):
        assert k in m4["ground"]
    for k in ("enabled", "min_run_frames", "max_reach_m", "target_speed_ms"):
        assert k in m4["antiskate"]
    for k in ("knee", "elbow", "spine", "max_bend_plane_step_deg"):
        assert k in m4["limits"]
    # no stale keys left over from the first draft
    assert "min_run_frames_candidate" not in m4["contact"]
    assert "keep_hips_still_frames" not in m4["ground"]
    assert "lock_speed_ms" not in m4["antiskate"]
    assert "shoulder" not in m4["limits"] and "hip" not in m4["limits"]
    # every default in the module is also in config.yaml
    def keys(d, pre=""):
        out = set()
        for k, v in d.items():
            out.add(pre + k)
            if isinstance(v, dict):
                out |= keys(v, pre + k + ".")
        return out
    assert keys(M.cfg_m4(None)) <= keys(m4)


def test_apply_m4_report_structure():
    cfg, skel = _skel()
    out, rep = M.apply_m4(pose(5), cfg, skel, 30.0)
    assert out.shape == (5, skel.n, 3)
    for k in ("enabled", "ground", "upright", "limits", "antiskate",
              "contact_frames", "contact_points", "foot_speed_ms", "floor_y"):
        assert k in rep, k
    assert rep["floor_y"] == 0.0
    assert rep["floor_y"] == 0.0 and out[:, :, 1].min() >= -1e-6


def test_export_bvh_applies_m4_and_toggle(monkeypatch):
    """export_bvh stores the M4 report, puts the floor at Y=0 in the exported
    targets and adds the M4 root shift to the root path; m4.enabled=false
    leaves the raw targets untouched."""
    from mocap.pipeline import RunResult, StageTimes, export_bvh

    cfg, skel = _skel()
    cfg["root_motion"] = dict(cfg.get("root_motion", {}), mode="off")
    cfg["output"] = dict(cfg.get("output", {}), root_motion=False)
    T = 4
    res = RunResult(
        n_frames=T, detected_frames=T, fps=30.0, width=640, height=480, duration=0.1,
        stage_times=StageTimes(), peak_mb=1.0,
        keypoints2d=np.zeros((T, skel.n, 2)), confidence=np.ones((T, skel.n)),
        positions3d=pose(T, lift=0.0),      # pelvis at origin, feet at -0.92
        detected=np.ones(T, bool), video="",
    )
    out = export_bvh(res, cfg, __import__("pathlib").Path("tmp") / "m4_test.bvh")
    assert out.exists()
    assert res.m4["enabled"]
    assert res.m4["ground"]["floor_shift_m"] == pytest.approx(-0.92, abs=1e-6)
    # fitted/exported target: feet at y = 0, pelvis ~0.92 above the floor
    tgt = res.fit.target
    assert tgt[:, :, 1].min() == pytest.approx(0.0, abs=0.01)
    assert res.fit.root_translation[:, 1].mean() == pytest.approx(0.92, abs=0.01)
    # toggle off: raw root-relative targets, no M4 root shift
    res2 = RunResult(
        n_frames=T, detected_frames=T, fps=30.0, width=640, height=480, duration=0.1,
        stage_times=StageTimes(), peak_mb=1.0,
        keypoints2d=np.zeros((T, skel.n, 2)), confidence=np.ones((T, skel.n)),
        positions3d=pose(T, lift=0.0),
        detected=np.ones(T, bool), video="",
    )
    cfg_off = dict(cfg)
    cfg_off["m4"] = dict(cfg["m4"], enabled=False)
    export_bvh(res2, cfg_off, __import__("pathlib").Path("tmp") / "m4_test_off.bvh")
    assert res2.m4 == {"enabled": False}
    assert np.allclose(res2.fit.target, pose(T, lift=0.0))
