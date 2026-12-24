"""Tests for the M2 additions: 2D cleanup module, lifting, compare metrics,
and the RTMPose mirror-glitch repair (pure functions, no model inference)."""
from __future__ import annotations

import numpy as np

from mocap.cleanup import (CleanupStats, cleanup_series, limb_swap_groups, one_euro,
                           repair_label_swaps)
from mocap.pose2d.rtmpose_backend import WHOLEBODY, wholebody_to_halpe26
from mocap.config import load_config
from mocap.compare import bone_length_variance, format_report, jitter_score, CompareRow
from mocap.skeleton.lifting import lift_2d


def _line(n, fps=30.0, slope=2.0, step=0.0):
    t = np.arange(n, dtype=float)
    x = 100.0 + slope * t
    y = 200.0 + 0.5 * slope * t
    kp = np.stack([x, y], axis=1)[:, None, :].repeat(2, axis=1)
    kp = kp + step
    conf = np.ones((n, 2))
    return kp, conf


def test_one_euro_smooths_noise_and_tracks_ramp():
    rng = np.random.default_rng(0)
    t = np.arange(120, dtype=float)
    x = 0.5 * t + rng.normal(0, 2.0, 120)
    out = one_euro(x, 30.0, min_cutoff=1.0, beta=0.05)
    assert out.shape == x.shape
    # noise variance reduced, slope kept roughly
    noise_in = np.std(np.diff(x, 2))
    noise_out = np.std(np.diff(out, 2))
    assert noise_out < 0.5 * noise_in
    assert abs((out[-1] - out[0]) - 0.5 * 119) < 15.0


def test_cleanup_series_gap_fill_and_outliers():
    n = 60
    kp, conf = _line(n)
    conf[20:26, 0] = 0.0                 # 6-frame gap -> cubic fill
    kp[40, 1, 0] += 200.0                # outlier jump -> rejected + filled
    out, clean_conf, stats = cleanup_series(kp, conf, 30.0, conf_gate=0.3,
                                            gap_frames=8, min_cutoff=1.0, beta=0.05)
    assert isinstance(stats, CleanupStats)
    assert stats.low_conf_joint_frames == 6
    assert stats.outlier_joint_frames >= 1
    assert stats.long_gaps == 0
    # the gap is filled smoothly (no NaN, close to the line)
    assert np.isfinite(out).all()
    assert abs(out[23, 0, 0] - (100.0 + 2.0 * 23)) < 6.0
    # the outlier is not far from the line after cleanup
    assert abs(out[40, 1, 0] - (100.0 + 2.0 * 40)) < 15.0


def test_cleanup_series_excursion_segment_flagged_and_filled():
    # a 4-frame excursion that jumps away and returns (left/right label-swap
    # burst): the step test alone flags only entry/exit, the interior must
    # be flagged too or it flickers between the two positions
    n = 60
    kp, conf = _line(n)
    kp[20:24, 1, 0] += 150.0
    out, clean_conf, stats = cleanup_series(kp, conf, 30.0, conf_gate=0.3,
                                            gap_frames=8, min_cutoff=1.0, beta=0.05)
    assert np.isfinite(out).all()
    for t in range(20, 24):
        assert abs(out[t, 1, 0] - (100.0 + 2.0 * t)) < 15.0, t
    # the return frame and neighbours stay on the line
    assert abs(out[24, 1, 0] - (100.0 + 2.0 * 24)) < 15.0


def test_cleanup_series_long_gap_flag():
    n = 40
    kp, conf = _line(n)
    conf[10:30, 0] = 0.0                 # 20-frame gap > 8
    out, clean_conf, stats = cleanup_series(kp, conf, 30.0, gap_frames=8)
    assert stats.long_gaps >= 1
    # still filled (held nearest) so downstream gets finite data
    assert np.isfinite(out).all()


def test_cleanup_series_rescues_consistent_low_conf():
    # sub-gate confidence with smooth, plausible positions (DOOOOM legs:
    # visibility decays below the gate while the track stays put): the
    # points are accepted instead of freezing the joint; wild sub-gate
    # points are still rejected and filled.
    n = 60
    kp, conf = _line(n)
    conf[10:30, 0] = 0.2                 # 20-frame sub-gate run, positions on the line
    conf[10:16, 1] = 0.2                 # 6-frame sub-gate run, wild positions
    kp[10:16, 1] += np.array([300.0, -200.0])
    out, clean_conf, stats = cleanup_series(kp, conf, 30.0, conf_gate=0.3,
                                            gap_frames=8, min_cutoff=1.0, beta=0.05)
    assert stats.rescued_joint_frames >= 20
    assert (clean_conf[10:30, 0] > 0).all()
    for t in (15, 25, 29):
        assert abs(out[t, 0, 0] - (100.0 + 2.0 * t)) < 6.0, t
    # wild run not rescued: cleaned confidence stays 0 and positions are filled
    assert (clean_conf[10:16, 1] == 0).all()
    for t in range(10, 16):
        assert abs(out[t, 1, 0] - (100.0 + 2.0 * t)) < 15.0, t


def test_repair_label_swaps_unswaps_limb_and_follows_motion():
    # whole-arm l/r labels swapped for frames 15-19 while the genuine arms
    # keep moving down: repair against the first-pass cleaned reference
    # must un-swap them so the second cleanup follows the motion instead
    # of freezing at the pre-swap anchor (DOOOOM f91-108).
    joints = list(load_config()["skeleton"]["joints"])
    idx = {name: i for i, name in enumerate(joints)}
    n = 40
    kp = np.tile(np.array([320.0, 300.0]), (n, len(joints), 1))
    conf = np.ones((n, len(joints)))
    genuine = {}
    for side, x0 in (("l", 460.0), ("r", 240.0)):
        kp[:, idx[f"{side}_shoulder"]] = [x0, 150.0]
        kp[:, idx[f"{side}_elbow"]] = np.stack([np.full(n, x0), 220.0 - 0.5 * np.arange(n)], axis=1)
        kp[:, idx[f"{side}_wrist"]] = np.stack([np.full(n, x0),
                                                 280.0 - 1.5 * np.arange(n)], axis=1)
        genuine[side] = kp[:, idx[f"{side}_wrist"]].copy()
    # swap the elbow+wrist labels for frames 15-19
    for a, b in (("l_elbow", "r_elbow"), ("l_wrist", "r_wrist")):
        tmp = kp[15:20, idx[a]].copy()
        kp[15:20, idx[a]] = kp[15:20, idx[b]]
        kp[15:20, idx[b]] = tmp
    ref, _, _ = cleanup_series(kp, conf, 30.0, conf_gate=0.3, gap_frames=8)
    groups = limb_swap_groups(joints)
    kp_r, _conf_r, masks, nswap = repair_label_swaps(kp, conf, ref, groups,
                                                     conf_gate=0.3, ratio=0.5,
                                                     min_improve_px=20.0)
    assert nswap >= 5
    assert masks[(idx["l_wrist"], idx["r_wrist"])][15:20].all()
    assert masks[(idx["l_elbow"], idx["r_elbow"])][15:20].all()
    # the correctly labelled shoulders must not be swapped
    assert not masks[(idx["l_shoulder"], idx["r_shoulder"])].any()
    for side in ("l", "r"):
        j = idx[f"{side}_wrist"]
        assert np.allclose(kp_r[15:20, j], genuine[side][15:20], atol=1e-9)
    out, _, _ = cleanup_series(kp_r, conf, 30.0, conf_gate=0.3, gap_frames=8)
    for side in ("l", "r"):
        j = idx[f"{side}_wrist"]
        # cleaned wrist follows the genuine (moving) track through the swap
        assert np.allclose(out[15:20, j], genuine[side][15:20], atol=8.0)


def test_lift_2d_produces_body_sized_3d():
    n = 10
    kp = np.zeros((n, 24, 2))
    # a stick figure 400 px tall at x=320, y from 100 (head) to 500 (feet)
    ys = [200, 300, 350, 400, 405, 410, 300, 350, 400, 405, 410,
          150, 180, 190, 110, 170, 250, 270, 170, 250, 270, 280, 280, 95]
    xs = [320, 330, 340, 350, 350, 360, 310, 300, 290, 290, 280,
          330, 330, 330, 320, 300, 280, 270, 340, 360, 370, 380, 380, 320]
    for j in range(24):
        kp[:, j, 0] = xs[j]
        kp[:, j, 1] = ys[j]
    conf = np.ones((n, 24))
    from mocap.config import load_config
    from mocap.skeleton.definition import from_config
    skel = from_config(load_config()["skeleton"])
    parents = list(skel.parents)
    out = lift_2d(kp, conf, parents, 640, 720, width=640, height=720,
                  fov_deg=60.0, body_height_m=1.6)
    assert out.shape == (n, 24, 3)
    assert np.isfinite(out).all()
    # body height in 3D is near the assumed 1.6 m (span 95-5 percentile ~ 400 px)
    span_m = out[0, :, 1].max() - out[0, :, 1].min()
    assert 1.0 < span_m < 2.2
    # root at origin
    assert np.allclose(out[0, 0], 0.0, atol=1e-6)


def test_jitter_score_constant_vs_noisy():
    # two joints 300 px apart vertically, both perfectly still
    n = 30
    kp = np.zeros((n, 2, 2))
    kp[:, 0] = [320.0, 100.0]
    kp[:, 1] = [320.0, 400.0]
    conf = np.ones((n, 2))
    j0 = jitter_score(kp, conf)
    assert j0 < 1e-6
    rng = np.random.default_rng(1)
    noisy = kp + rng.normal(0, 3.0, kp.shape)
    j1 = jitter_score(noisy, conf)
    assert j1 > 0.1


def test_bone_length_variance_rigid_vs_stretched():
    T, J = 20, 4
    pos = np.zeros((T, J, 3))
    pos[:, 1, 0] = 0.5                     # constant bone 0->1
    pos[:, 2, 0] = 1.0                     # constant bone 1->2
    pos[:, 3, 0] = 1.0 + np.linspace(0, 0.3, T)   # stretching bone 2->3
    parents = [-1, 0, 1, 2]
    v = bone_length_variance(pos, parents)
    assert v["per_bone"][1] == 0.0
    assert v["per_bone"][3] > 0.1


def test_format_report_contains_backends():
    m = {"backend": "x", "frames": 10, "fps": 30.0, "resolution": [640, 480],
         "detected_frames": 9, "detection_rate": 0.9,
         "jitter_2d_raw_pct_body": 1.0, "jitter_2d_clean_pct_body": 0.5,
         "bone_length_cv_mean": 0.1, "bone_length_cv_max": 0.2,
         "bone_length_cv_raw_mean": 0.15, "bone_length_cv_raw_max": 0.3,
         "fit_error_cm": 1.0, "stretch_ratio": 1.0, "model_load_s": 0.5,
         "pose_s": 1.0, "decode_wait_s": 0.0, "loop_s": 1.1, "wall_s": 1.2,
         "pose_fps": 50.0, "peak_mb": 200.0,
         "cleanup": {"outlier_joint_frames": 1, "filled_joint_frames": 2, "long_gaps": 0},
         "warnings": []}
    rows = [CompareRow("mediapipe", m), CompareRow("rtmpose", dict(m, backend="rtmpose"))]
    rep = format_report(rows, "clip.mp4")
    assert "mediapipe" in rep and "rtmpose" in rep and "detection rate" in rep
    assert "NOT accuracy against ground truth" in rep


def test_rtmpose_mirror_glitch_repair_unit():
    """The RTMPose mirror glitch: a whole mirrored pose (left/right swapped
    against the previous frame) is reflected back about the body centre."""
    from mocap.pose2d.rtmpose_backend import HALPE, RTMPoseBackend

    H = HALPE
    good = np.zeros((26, 2))
    good[H["l_shoulder"], 0], good[H["r_shoulder"], 0] = 380, 270
    good[H["l_hip"], 0], good[H["r_hip"], 0] = 354, 290
    good[H["l_wrist"], 0], good[H["r_wrist"], 0] = 420, 240
    good[:, 1] = 300
    sc = np.full(26, 0.8)
    mir = good.copy()
    cx = float(np.mean(good[[H["l_shoulder"], H["r_shoulder"], H["l_hip"], H["r_hip"]], 0]))
    mir[:, 0] = 2.0 * cx - mir[:, 0]

    class _Stub:
        _lr_side = -1
        _lr_flips = 0
        _last_kp_halpe = good.copy()
        _clamp_to_box = staticmethod(RTMPoseBackend._clamp_to_box)
        _fix_lr_glitch = RTMPoseBackend._fix_lr_glitch

    s = _Stub()
    out, out_s = s._fix_lr_glitch(mir, sc, None, 720, 640)
    # flipped back to the reference side
    assert out[H["l_shoulder"], 0] - out[H["r_shoulder"], 0] > 50.0
    assert out[H["l_hip"], 0] - out[H["r_hip"], 0] > 30.0
    assert s._lr_flips == 1
    assert np.isfinite(out).all()


def test_rtmpose_mirror_glitch_passthrough():
    from mocap.pose2d.rtmpose_backend import HALPE, RTMPoseBackend

    H = HALPE
    good = np.zeros((26, 2))
    good[H["l_shoulder"], 0], good[H["r_shoulder"], 0] = 380, 270
    good[H["l_hip"], 0], good[H["r_hip"], 0] = 354, 290
    good[:, 1] = 300
    sc = np.full(26, 0.8)

    class _Stub:
        _lr_side = -1
        _lr_flips = 0
        _last_kp_halpe = good.copy()
        _clamp_to_box = staticmethod(RTMPoseBackend._clamp_to_box)
        _fix_lr_glitch = RTMPoseBackend._fix_lr_glitch

    s = _Stub()
    out, _ = s._fix_lr_glitch(good.copy(), sc, None, 720, 640)
    assert out is not None and np.allclose(out, good)
    assert s._lr_flips == 0


def test_wholebody_to_halpe26_conversion():
    kp = np.stack([np.arange(133) * 10.0, np.arange(133) * 3.0], axis=1)
    sc = np.full(133, 0.9)
    out, out_s = wholebody_to_halpe26(kp, sc)
    assert out.shape == (26, 2)
    # body 0-16 identical (COCO-17 order shared with Halpe)
    assert np.allclose(out[0:17], kp[0:17])
    # feet remapped: Halpe r_bigtoe/r_smalltoe/r_heel, l_smalltoe/l_bigtoe/l_heel
    assert np.allclose(out[20], kp[20]) and np.allclose(out[21], kp[21])
    assert np.allclose(out[22], kp[22])
    assert np.allclose(out[23], kp[18]) and np.allclose(out[24], kp[17])
    assert np.allclose(out[25], kp[19])
    # derived: neck = shoulder midpoint, pelvis = hip midpoint
    assert np.allclose(out[18], 0.5 * (kp[5] + kp[6]))
    assert np.allclose(out[19], 0.5 * (kp[11] + kp[12]))
    assert np.allclose(out_s[18], 0.9)


def test_rtmw_map_derives_skeleton_and_mirror_passthrough():
    from mocap.config import load_config as _lc
    from mocap.pose2d.rtmpose_backend import RTMWBackend

    cfg = _lc()
    joints = list(cfg["skeleton"]["joints"])
    idx = {n: i for i, n in enumerate(joints)}
    be = RTMWBackend.__new__(RTMWBackend)
    be._joints = joints
    be._map = cfg["skeleton"]["rtmw_map"]
    be._lr = dict(WHOLEBODY)
    kp = np.stack([np.arange(133) * 10.0, np.full(133, 100.0)], axis=1)
    sc = np.full(133, 0.8)
    out, conf = be._halpe_to_skeleton(kp, sc)
    # hand points: Halpe rule wrist + 0.25*(wrist - elbow) (kp90=90.0 etc.)
    assert np.allclose(out[idx["hand_l"]], kp[9] + 0.25 * (kp[9] - kp[7]))
    assert np.allclose(out[idx["hand_r"]], kp[10] + 0.25 * (kp[10] - kp[8]))
    assert np.allclose(out[idx["l_heel"]], kp[19])
    assert np.allclose(out[idx["l_toe"]], kp[17])
    assert np.allclose(out[idx["pelvis"]], 0.5 * (kp[11] + kp[12]))
    assert conf.max() > 0.5
    # mirror-glitch helper uses whole-body indices and passes a consistent pose
    good = np.zeros((133, 2))
    good[WHOLEBODY["l_shoulder"], 0], good[WHOLEBODY["r_shoulder"], 0] = 380, 270
    good[WHOLEBODY["l_hip"], 0], good[WHOLEBODY["r_hip"], 0] = 354, 290
    good[:, 1] = 300

    class _Stub:
        _lr = dict(WHOLEBODY)
        _lr_side = -1
        _lr_flips = 0
        _last_kp_halpe = good.copy()
        _clamp_to_box = staticmethod(RTMWBackend._clamp_to_box)
        _fix_lr_glitch = RTMWBackend._fix_lr_glitch

    s = _Stub()
    out2, _ = s._fix_lr_glitch(good.copy(), sc, None, 720, 640)
    assert np.allclose(out2, good)
    assert s._lr_flips == 0


def test_rtmpose_backend_missing_rtmlib_error_is_actionable(monkeypatch):
    """rtmlib is a declared dependency, but if it is missing/broken,
    selecting RTMPose/RTMW must get a clear MocapError with the install
    command, not a ModuleNotFoundError."""
    import sys

    import pytest

    from mocap.errors import MocapError
    from mocap.pose2d.rtmpose_backend import RTMPoseBackend

    monkeypatch.setitem(sys.modules, "rtmlib", None)
    with pytest.raises(MocapError, match="pip install rtmlib"):
        RTMPoseBackend("pose.onnx", "det.onnx", ["pelvis"])


def test_rtmlib_is_declared_dependency():
    """Owner-approved 2026-12-25: rtmlib (Apache-2.0, ONNX-only) is a
    declared runtime dependency so RTMPose/RTMW work on a fresh install."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert '"rtmlib' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "rtmlib" in (root / "THIRD_PARTY.md").read_text(encoding="utf-8")
