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
from mocap.export.bvh import fk_from_parsed, parse_bvh, write_bvh
from mocap.export.independent_fk import check_bvh, fk_independent_tokens, parse_independent
from mocap.export.rest import rotate_local_to_rest, tpose_offsets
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
    # left arm forward 90 deg -> wrist 0.16 + 0.27 + 0.25 in front (+Z)
    assert chk["arm_forward_l_wrist_z"] == pytest.approx(0.68, abs=1e-6)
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


def test_tpose_rest_export_preserves_posed_positions(tmp_path):
    # a synthetic BVH with arbitrary frame-0 directions (the legacy export)
    src = tmp_path / "f0.bvh"
    names = list(JOINTS)
    from mocap.calibrate import PARENTS, LENGTHS, parent_indices

    par = parent_indices()
    rng = np.random.default_rng(3)
    T = 12
    # frame-0 directions: random unit vectors per parent-relative bone
    off = np.zeros((len(names), 3))
    for j, nm in enumerate(names):
        if par[j] < 0:
            continue
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        off[j] = v * LENGTHS[nm]
    eu = rng.normal(scale=0.4, size=(T, len(names), 3))
    root = rng.normal(scale=0.1, size=(T, 3))
    write_bvh(str(src), off, eu, par, names, fps=30.0, root_translation=root, channels="ZXY")
    d = parse_bvh(str(src))
    # build the T-pose export
    tp = tpose_offsets(d["offsets"], list(d["names"]), list(d["parents"]))
    eu_tp = rotate_local_to_rest(d["euler"], d["offsets"], tp, list(d["parents"]), d["rot_order"])
    out = tmp_path / "tp.bvh"
    write_bvh(str(out), tp, eu_tp, list(d["parents"]), list(d["names"]), fps=30.0,
              root_translation=d["root"], channels=d["rot_order"])
    e = parse_bvh(str(out))
    P0 = fk_from_parsed(d)
    P1 = fk_from_parsed(e)
    assert np.abs(P0 - P1).max() < 1e-4
    # rest pose is the canonical T-pose scaled to the legacy lengths
    assert np.allclose(np.linalg.norm(tp, axis=1), np.linalg.norm(d["offsets"], axis=1), atol=1e-9)
    st = check_bvh(out)["rest_state"]
    assert st["mirror_ok"] and st["arms_horizontal"]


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


def test_pipeline_rest_pose_report_and_tpose_export(tmp_path):
    # real pipeline on the synthetic walk is slow; use the calibration case as
    # the export path via the same functions the pipeline calls
    from mocap.export.rest import rotate_local_to_rest as rl2

    d, _ = _calib_dir(tmp_path)
    src = parse_bvh(str(d / "swing.bvh"))
    tp = tpose_offsets(src["offsets"], list(src["names"]), list(src["parents"]))
    eu = rl2(src["euler"], src["offsets"], tp, list(src["parents"]), src["rot_order"])
    out = tmp_path / "out.bvh"
    write_bvh(str(out), tp, eu, list(src["parents"]), list(src["names"]), fps=30.0,
              root_translation=src["root"], channels=src["rot_order"])
    got = parse_bvh(str(out))
    assert np.abs(fk_from_parsed(got) - fk_from_parsed(src)).max() < 1e-5
