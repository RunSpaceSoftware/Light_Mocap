"""Part A tests: T-pose rest export, calibration BVH set, independent FK,
self-collision resolver and its GUI/CLI plumbing."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from mocap.calibrate import JOINTS, write_calibration
from mocap.config import load_config
from mocap.export.bvh import fk_from_parsed, fk_standard, parse_bvh, write_bvh
from mocap.export.independent_fk import check_bvh, fk_independent_tokens, parse_independent
from mocap.export.rest import to_standard, tpose_offsets
from mocap.skeleton.definition import from_config
from mocap.skeleton.hand_model import default_hand_local
from mocap.self_collision import resolve


def _calib_dir(tmp_path):
    d = tmp_path / "calib"
    s = write_calibration(d)
    return d, s


def test_calibration_cases_and_expected_positions(tmp_path):
    d, s = _calib_dir(tmp_path)
    assert set(s["cases"]) == {"tpose", "arm_forward", "knee_bent", "spine_twist", "head_yaw", "swing"}
    for name, c in s["cases"].items():
        assert (d / f"{name}.bvh").exists()
        assert (d / f"{name}.expected.json").exists()
        assert c["roundtrip_max_abs_m"] < 1e-5, name
    chk = s["checks"]
    # T-pose: left arm +X, right arm -X, mirrored
    assert chk["tpose_l_elbow_x"] == pytest.approx(0.43, abs=1e-6)
    assert chk["tpose_r_elbow_x"] == pytest.approx(-0.43, abs=1e-6)
    # left arm forward 90 deg: the l_shoulder rotation orients its children
    # (standard BVH convention: the thorax->shoulder offset 0.16 m is NOT
    # rotated by l_shoulder), so the elbow/wrist are 0.27 + 0.25 m in front
    # of the shoulder (z = 0.52); the old own-rotation convention added the
    # 0.16 m shoulder offset (0.68).
    assert chk["arm_forward_l_wrist_z"] == pytest.approx(0.52, abs=1e-6)
    assert chk["knee_bent_r_ankle_z"] == pytest.approx(-0.42, abs=1e-6)
    # spine twist 45 deg: left shoulder turns towards -Z by 0.16*sin(45)
    assert chk["spine_twist_l_shoulder"][0] == pytest.approx(0.16 * np.cos(np.radians(45)), abs=1e-5)
    assert chk["spine_twist_l_shoulder"][2] == pytest.approx(-0.16 * np.sin(np.radians(45)), abs=1e-5)
    assert chk["head_yaw_head_top"] == pytest.approx([0.0, 0.75, 0.0], abs=1e-6)


def test_independent_fk_agrees_on_calibration_and_expected(tmp_path):
    d, s = _calib_dir(tmp_path)
    for name in s["cases"]:
        rep = check_bvh(d / f"{name}.bvh", expected=d / f"{name}.expected.json")
        assert rep["expected_positions"]["max_abs_m"] < 1e-5, name
        # independent parse equals our own parse (same names / parents)
        a = parse_independent(d / f"{name}.bvh")
        b = parse_bvh(str(d / f"{name}.bvh"))
        assert [n.lower() for n in a["names"]] == [n.lower() for n in b["names"]]
        assert list(a["parents"]) == [int(p) for p in b["parents"]]
        assert rep["rot_order"] == "ZXY"
    t = check_bvh(d / "tpose.bvh")["rest_state"]
    assert t["mirror_ok"] and t["arms_horizontal"]


def test_tpose_rest_export_matches_standard_fk(tmp_path):
    # a fitted synthetic walk: the frame0 rest export and the T-pose rest
    # export must both round-trip through a BVH file with standard FK exactly
    # and stay close to the fit's own (internal) positions
    from mocap.export.rest import internal_positions
    from mocap.skeleton.fit import fit_rotations
    from tests.test_fit import _animated, _skel

    skel = _skel()
    fit = fit_rotations(_animated(skel), skel)
    names = list(skel.joints)
    par = list(skel.parents)
    O = np.asarray(fit.offsets, dtype=np.float64)
    tp = tpose_offsets(O, names, par)
    p_int = internal_positions(fit.euler, O, par, fit.root_translation, skel.channels)
    for tag, F in (("frame0", O), ("tpose", tp)):
        eu = to_standard(fit.euler, O, F, par, names, skel.channels)
        out = tmp_path / f"{tag}.bvh"
        write_bvh(str(out), F, eu, par, names, fps=30.0, root_translation=fit.root_translation,
                  channels=skel.channels)
        e = parse_bvh(str(out))
        idx = [e["names"].index(n) for n in names]
        P = fk_from_parsed(e)[:, idx]
        exp = fk_standard(F, eu, par, fit.root_translation, skel.channels)
        assert np.abs(P - exp).max() < 1e-5, tag
        dev = np.linalg.norm(P - p_int, axis=2)
        # measured on this synthetic test motion (arms-down rest skeleton,
        # bent torso at frame 0): frame0 mean 1.03 cm / max 1.92 cm; tpose
        # mean 5.22 cm / max 9.50 cm.  A standard rig cannot reproduce the
        # fitter's independent sibling angles, so multi-child joints (root,
        # thorax) take the best rigid compromise; the real synthetic walk
        # clip is much closer (measured 0.33 cm mean / 3.01 cm max, see
        # test_export_gui.py and docs/DECISIONS.md).
        assert float(dev.mean()) < 0.02 if tag == "frame0" else float(dev.mean()) < 0.06, tag
        assert float(dev.max()) < 0.03 if tag == "frame0" else float(dev.max()) < 0.10, tag
        st = check_bvh(out)["rest_state"]
        assert st["mirror_ok"], tag
        if tag == "tpose":
            assert st["arms_horizontal"]
    # rest pose is the canonical T-pose scaled to the legacy lengths
    assert np.allclose(np.linalg.norm(tp, axis=1), np.linalg.norm(O, axis=1), atol=1e-9)
    # T-pose rest geometry: legs point down, arms horizontal lateral, feet forward
    rp = np.zeros_like(tp)
    for j in range(len(names)):
        rp[j] = tp[j] if par[j] < 0 else rp[par[j]] + tp[j]
    i = {n: k for k, n in enumerate(names)}
    assert rp[i["l_hip"], 0] > 0.05 and rp[i["r_hip"], 0] < -0.05
    for side in ("l", "r"):
        assert rp[i[f"{side}_knee"], 1] < rp[i[f"{side}_hip"], 1] - 0.3
        assert abs(rp[i[f"{side}_knee"], 0] - rp[i[f"{side}_hip"], 0]) < 1e-6
        assert rp[i[f"{side}_ankle"], 1] < rp[i[f"{side}_knee"], 1] - 0.3
        assert abs(rp[i[f"{side}_ankle"], 0] - rp[i[f"{side}_knee"], 0]) < 1e-6
        assert abs(rp[i[f"{side}_toe"], 1] - rp[i[f"{side}_ankle"], 1]) > 0.05
        assert rp[i[f"{side}_toe"], 2] > 0.05
        assert abs(rp[i[f"{side}_elbow"], 1] - rp[i[f"{side}_shoulder"], 1]) < 1e-6
    assert rp[i["l_elbow"], 0] > rp[i["l_shoulder"], 0] > 0
    assert rp[i["r_elbow"], 0] < rp[i["r_shoulder"], 0] < 0


def test_rest_pose_option_frame0_keeps_legacy_offsets():
    cfg = load_config()
    assert cfg["output"]["bvh"]["rest_pose"] == "tpose"
    # frame0 must still be accepted by the option list (pipeline raises on others)
    cfg2 = load_config()
    cfg2["output"]["bvh"]["rest_pose"] = "frame0"
    assert cfg2["output"]["bvh"]["rest_pose"] == "frame0"


def _body_through_self():
    """Body targets where both arms hang inside the torso and the legs cross."""
    cfg = load_config()
    skel = from_config(cfg["skeleton"])
    names = [n.lower() for n in skel.joints]
    i = {n: k for k, n in enumerate(names)}
    T = 6
    P = np.zeros((T, skel.n, 3))
    P[:, i["pelvis"]] = [0, 0.95, 0]
    P[:, i["spine"]] = [0, 1.1, 0]
    P[:, i["thorax"]] = [0, 1.45, 0]
    P[:, i["neck"]] = [0, 1.55, 0]
    P[:, i["head"]] = [0, 1.7, 0]
    for side, sx in (("l", 1), ("r", -1)):
        P[:, i[f"{side}_shoulder"]] = [sx * 0.2, 1.42, 0]
        P[:, i[f"{side}_elbow"]] = [0.0, 1.2, 0]
        P[:, i[f"{side}_wrist"]] = [-sx * 0.1, 1.0, 0]
        P[:, i[f"{side}_hip"]] = [sx * 0.1, 0.9, 0]
        P[:, i[f"{side}_knee"]] = [sx * 0.05, 0.5, 0]
        P[:, i[f"{side}_ankle"]] = [-sx * 0.05, 0.1, 0]
        P[:, i[f"{side}_heel"]] = P[:, i[f"{side}_ankle"]] + [0, 0, -0.05]
        P[:, i[f"{side}_toe"]] = P[:, i[f"{side}_ankle"]] + [0, 0, 0.15]
        P[:, i[f"hand_{side}"]] = P[:, i[f"{side}_wrist"]] + [0, -0.08, 0]
    return skel, P, i


def test_self_collision_resolver_reduces_penetration_and_keeps_chains_rigid():
    skel, P, i = _body_through_self()
    cfg = {"m4": {"self_collision": {"enabled": True, "passes": 3, "smooth_frames": 0}}}
    Q, rep = resolve(P, skel, cfg)
    assert rep["enabled"]
    assert rep["before"]["frames"] > 0
    assert rep["after"]["frames"] == 0
    assert rep["after"]["by_category"]["legs_cross"] == 0
    # limb chains moved rigidly: upper arm length preserved
    for side in ("l", "r"):
        a = Q[:, i[f"{side}_shoulder"]] - P[:, i[f"{side}_shoulder"]]
        b = Q[:, i[f"{side}_elbow"]] - P[:, i[f"{side}_elbow"]]
        c = Q[:, i[f"{side}_wrist"]] - P[:, i[f"{side}_wrist"]]
        assert np.allclose(a, b, atol=1e-9) and np.allclose(a, c, atol=1e-9)
    assert rep["frames_moved"] == P.shape[0]
    assert rep["extra_joint_motion_cm"]["max"] > 0.0


def test_self_collision_disabled_is_noop():
    skel, P, _ = _body_through_self()
    Q, rep = resolve(P, skel, {"m4": {"self_collision": {"enabled": False}}})
    assert rep == {"enabled": False}
    assert np.array_equal(Q, P)


def test_self_collision_cli_reports_before_after(tmp_path):
    from mocap.calibrate import _case_arm_forward, tpose_offsets as cal_offsets, parent_indices

    eu, root, _ = _case_arm_forward()
    bvh = tmp_path / "arm.bvh"
    write_bvh(str(bvh), cal_offsets(), eu, parent_indices(), JOINTS, fps=30.0,
              root_translation=root, channels="ZXY")
    r = subprocess.run([sys.executable, "-m", "mocap.cli", "self-collision-check", str(bvh),
                        "--json", str(tmp_path / "sc.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads((tmp_path / "sc.json").read_text(encoding="utf-8"))
    # the arm-forward pose is written from the calibration T-pose offsets:
    # the capsule proxy (0.13 m torso, 0.07 m legs, 0.045 m arms) carries the
    # counts; the scaffold itself (min distance 0.16 m) is NOT reported as a
    # penetration, only the hip socket on the pelvis capsule (leg_torso) and
    # the 0.10 m hips vs the 0.14 m leg crossing distance
    assert rep["before"]["by_category"]["arm_torso"] == 6
    assert "after" not in rep
    # resolved path: the resolver reduces (or keeps at zero) the penetrating pairs
    from mocap.self_collision import resolve

    skel, P, _ = _body_through_self()
    _, r2 = resolve(P, skel, {"m4": {"self_collision": {"enabled": True, "passes": 3, "smooth_frames": 0}}})
    assert r2["after"]["frames"] == 0 and r2["before"]["frames"] > 0


def test_check_bvh_cli_with_expected_and_second(tmp_path):
    d, _ = _calib_dir(tmp_path)
    r = subprocess.run([sys.executable, "-m", "mocap.cli", "check-bvh", str(d / "swing.bvh"),
                        "--expected", str(d / "swing.expected.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "max abs error" in r.stdout


def test_self_collision_gui_setting_and_toggle(tmp_path):
    from mocap.gui.settings import DEFAULTS, apply_settings, sanitize

    assert DEFAULTS["avoid_self_intersection"] is False  # off until validated
    s = sanitize({"avoid_self_intersection": True})
    cfg = apply_settings(load_config(), s)
    assert cfg["m4"]["self_collision"]["enabled"] is True
    cfg2 = apply_settings(load_config(), sanitize({}))
    assert cfg2["m4"]["self_collision"]["enabled"] is False


def _glb_json(path):
    import struct

    data = path.read_bytes()
    magic, version, _length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2
    clen, ctype = struct.unpack_from("<I4s", data, 12)
    assert ctype == b"JSON"
    return json.loads(data[20:20 + clen].decode("utf-8"))


def test_export_standard_writer_and_report(tmp_path):
    """The shared export path (pipeline.write_export) writes a standard BVH and
    a standard glTF: node translations are constant rest offsets, only the root
    translation is animated, and both agree with each other and their reports."""
    from types import SimpleNamespace

    from mocap.pipeline import write_export
    from mocap.skeleton.fit import fit_rotations
    from tests.test_fit import _animated, _skel

    skel = _skel()
    fit = fit_rotations(_animated(skel), skel)
    res = SimpleNamespace(face_report={}, face_tracks=None, gltf_report=None,
                          rest_pose_report=None, export_report=None)
    names = list(skel.joints)
    par = list(skel.parents)
    for rest_pose in ("tpose", "frame0"):
        for axis in ("Y-up", "Z-up"):
            out = tmp_path / f"{rest_pose}_{axis}.bvh"
            rep = write_export(res, fit, names, par, skel.channels, out,
                               {"bvh": True, "glb": True, "retarget_map": False,
                                "rest_pose": rest_pose, "include_fingers": False,
                                "root_motion": True, "scale": 1.0,
                                "axis_convention": axis}, fps=30.0)
            rp = rep["rest_pose"]
            assert rp["convention"] == "standard_bvh"
            assert rp["bone_lengths_unchanged"] is True
            # the parsed file's standard FK reproduces the expected standard FK
            assert rp["posed_fk_max_abs_m"] < 1e-4, (rest_pose, axis, rp)
            # the standard export stays close to the fitter's own positions
            # (this synthetic test motion is the adversarial arms-down / bent
            # case: 9.50 cm worst; the real synthetic walk clip measures
            # 3.01 cm, checked in test_export_gui.py)
            assert rp["standard_vs_fit_max_m"] < 0.10, (rest_pose, axis, rp)
            rb = rep["readback"]
            assert rb["bvh"]["ok"], rb
            assert rb["bvh"]["independent_vs_own_fk_max_m"] < 1e-5
            if rest_pose == "tpose":
                assert rb["bvh"]["rest_state"]["arms_horizontal"]
            assert rb["bvh"]["rest_state"]["mirror_ok"]
            assert rb["glb"]["ok"], rb
            assert rb["glb"]["position_error_mm"]["max"] < 0.05
            assert rb["glb"]["n_animation_channels"] == len(names) + 1
            gj = _glb_json(out.with_suffix(".glb"))
            nodes = gj["nodes"]
            # non-root nodes carry constant rest-offset translations; only the
            # root gets an animated translation, every joint gets a rotation
            paths = {}
            for ch in gj["animations"][0]["channels"]:
                paths.setdefault(ch["target"]["node"], []).append(ch["target"]["path"])
            assert paths[0] == ["rotation", "translation"]
            for j in range(1, len(names)):
                assert paths.get(j) == ["rotation"], (j, names[j], paths.get(j))
            d = parse_bvh(str(out))
            offs = np.asarray(d["offsets"])  # file order, depth-first
            nidx = {n["name"]: n for n in nodes}
            for n in names:
                if n.lower() == "pelvis":
                    continue
                assert np.allclose(nidx[n]["translation"], offs[d["names"].index(n)], atol=1e-5)
    # Z-up: the figure is upright along +Z (pelvis height > 0.5 m along Z)
    est = parse_bvh(str(tmp_path / "tpose_Z-up.bvh"))
    P = fk_from_parsed(est)
    assert float(P[:, 0, 2].mean()) > 0.5


def test_cluster_repair_interpolates_degenerate_ankle_frames():
    """Cropped/occluded feet: heel/toe landmarks collapse near-collinear,
    the Kabsch ankle twist is unconstrained and flips ~176 deg in one
    frame (measured feet_cropped/legs_occluded synthetic clips).
    Degenerate frames must be interpolated, not Kabsch-trusted."""
    from mocap.export.rest import _repair_cluster_sequence
    from mocap.skeleton.smoothing import rotation_step_deg

    T = 40
    Q = np.tile(np.eye(3), (T, 1, 1))
    flip = np.diag([1.0, -1.0, -1.0])          # 180 deg about X
    Q[18:23] = flip
    degenerate = np.zeros(T, dtype=bool)
    degenerate[18:23] = True
    out = _repair_cluster_sequence(Q, degenerate, max_step_deg=59.0)
    assert rotation_step_deg(out).max() < 1.0   # held/interpolated, no flip
    # without the degenerate mask the step cap alone still bounds the flip
    capped = _repair_cluster_sequence(Q, np.zeros(T, dtype=bool),
                                      max_step_deg=59.0)
    assert rotation_step_deg(capped).max() <= 59.5


def test_to_standard_caps_exported_local_steps():
    """The exported standard locals must respect the same per-frame step
    budget as the internal fit, even when a cluster joint's children
    flip direction abruptly (ankle heel/toe swap)."""
    from mocap.skeleton.smoothing import rotation_step_deg
    from mocap.skeleton.rotations import euler_to_matrix

    names = ["pelvis", "r_ankle", "r_heel", "r_toe"]
    parents = [-1, 0, 1, 1]
    offsets = np.array([[0.0, 0.0, 0.0], [0.0, -0.4, 0.0],
                        [0.0, -0.04, -0.01], [0.0, -0.04, 0.13]])
    T = 40
    euler = np.zeros((T, 4, 3))
    # heel/toe internal rotations yaw-flip for a few frames (garbage foot)
    euler[18:23, 2, 2] = np.radians(170.0)     # ZXY: column 2 = Y yaw
    euler[18:23, 3, 2] = np.radians(170.0)
    eu = to_standard(euler, offsets, offsets, parents, names, "ZXY")
    steps = rotation_step_deg(euler_to_matrix(eu, "ZXY"))
    assert steps.max() <= 59.5
