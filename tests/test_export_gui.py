"""Step 9 Part C tests: Export section in the GUI Export & Compare tab,
shared export options in settings, pipeline.write_export (BVH / glTF /
retarget map, rest pose, fingers, root motion, units, axis, base name),
read-back verification, and the Batch queue exporting .glb."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform.startswith("win"):
    _fonts = os.path.join(os.environ.get("WINDIR", r"C:\\Windows"), "Fonts")
    if os.path.isdir(_fonts):
        os.environ.setdefault("QT_QPA_FONTDIR", _fonts)

import numpy as np
import pytest

from mocap.config import load_config, resolve
from mocap.export.bvh import fk_from_parsed, parse_bvh
from mocap.export.gltf import read_glb, verify_glb
from mocap.gui import settings as gs
from mocap.pipeline import export_bvh, run_pipeline, write_export
from mocap.skeleton.definition import from_config

SYNTH = Path(__file__).resolve().parents[1] / "samples" / "synthetic_walk.mp4"
MEDIAPIPE_MODEL = resolve(load_config(), load_config()["pose2d"]["mediapipe"]["model"])
needs_model = pytest.mark.skipif(not MEDIAPIPE_MODEL.is_file() or not SYNTH.is_file(),
                                 reason="mediapipe model or synthetic clip missing")


# ------------------------------------------------------------ settings
def test_export_settings_defaults_and_mapping():
    s = gs.sanitize({})
    assert s["export_bvh"] is True and s["export_glb"] is True
    assert s["export_retarget_map"] is True and s["export_rest_pose"] == "tpose"
    assert s["export_include_fingers"] is True and s["export_base_name"] == ""
    opt = gs.export_options(s)
    assert opt == {"bvh": True, "glb": True, "retarget_map": True, "rest_pose": "tpose",
                   "include_fingers": True, "root_motion": True, "scale": 1.0,
                   "axis_convention": "Y-up", "base_name": None}
    # base name is sanitised to a plain name (no path components)
    assert gs.sanitize({"export_base_name": "../evil/clip"})["export_base_name"] == "clip"
    # rest pose / axis / units are validated
    s2 = gs.sanitize({"export_rest_pose": "weird", "export_base_name": "my clip"})
    assert s2["export_rest_pose"] == "tpose"
    assert gs.output_base({"output_folder": str(Path("x")), "export_base_name": "my clip"}, "a/b.mp4").name == "my clip"
    assert gs.output_base({"output_folder": "", "export_base_name": ""}, "a/b.mp4").name == "b"
    # both formats off -> BVH still written
    opt2 = gs.export_options({"export_bvh": False, "export_glb": False})
    assert opt2["bvh"] is True
    # root motion off maps to output.root_motion False
    c = gs.apply_settings(load_config(), gs.sanitize({"root_motion": False, "scale": 0.01,
                                                      "axis_convention": "Z-up"}))
    assert c["output"]["root_motion"] is False and c["output"]["scale"] == 0.01
    assert c["output"]["axis_convention"] == "Z-up"
    assert gs.settings_to_dict(gs.sanitize({}))["mapped"]["output.bvh.rest_pose"] == "tpose"


# ------------------------------------------------------- pipeline export
@pytest.fixture(scope="module")
def synth_run():
    """One pipeline run on the synthetic walk (body only) shared by the export tests."""
    if not MEDIAPIPE_MODEL.is_file() or not SYNTH.is_file():
        pytest.skip("mediapipe model or synthetic clip missing")
    cfg = load_config()
    cfg["video"]["constant_fps"] = 30
    cfg["tracking"]["hands"]["enabled"] = False  # body-only fixture
    res = run_pipeline(str(SYNTH), cfg)
    skel = from_config(cfg["skeleton"])
    export_bvh(res, cfg, Path(tempfile.mkdtemp(prefix="lm_partc_")) / "base.bvh")
    return res, skel, cfg


def _opts(**kw):
    o = {"bvh": True, "glb": True, "retarget_map": True, "rest_pose": "tpose",
         "include_fingers": True, "root_motion": True, "scale": 1.0,
         "axis_convention": "Y-up", "base_name": None}
    o.update(kw)
    return o


@needs_model
def test_write_export_all_formats_and_readback(synth_run, tmp_path):
    res, skel, _ = synth_run
    out = tmp_path / "clip.bvh"
    rep = write_export(res, res.fit, skel.joints, skel.parents, skel.channels, out,
                       _opts(), fps=res.fps)
    kinds = {f["kind"]: Path(f["path"]) for f in rep["files"]}
    assert set(kinds) == {"bvh", "gltf", "retarget_map"}
    for k, p in kinds.items():
        assert p.is_file() and p.stat().st_size > 1000, k
        assert p.name.startswith("clip.")
    # sizes in the report match the files
    for f in rep["files"]:
        assert f["bytes"] == Path(f["path"]).stat().st_size
        assert f["frames"] == res.n_frames
    # BVH read-back: independent parser + FK, T-pose rest
    rb = rep["readback"]
    assert rb["bvh"]["ok"] and rb["bvh"]["joints"] == 24
    assert rb["bvh"]["independent_vs_own_fk_max_m"] == 0.0
    assert rb["bvh"]["rest_state"]["arms_horizontal"] is True
    assert rb["bvh"]["rest_state"]["mirror_ok"] is True
    # glTF read-back against the BVH
    gl = rb["glb"]
    # one rotation channel per joint + one root translation channel (the other
    # node translations are the constant rest offsets)
    assert gl["ok"] and gl["n_nodes"] == 25 and gl["n_animation_channels"] == 25
    assert gl["n_frames"] == res.n_frames and gl["n_morph_targets"] == 0
    assert gl["position_error_mm"]["max"] < 0.01
    assert gl["rotation_error_deg"]["max"] < 0.01
    assert gl["bvh_joints"] == 24
    j = json.loads(kinds["retarget_map"].read_text(encoding="utf-8"))
    assert set(j["maps"]) >= {"mixamo", "rigify", "unity_humanoid", "unreal"}
    # the .glb parses independently
    glb = read_glb(kinds["gltf"])
    assert glb["json"]["asset"]["version"] == "2.0"
    # standard export: the parsed file's standard FK reproduces the expected
    # standard motion (round-trip < 0.1 mm) and stays close to the fitter's
    # own positions (measured on this synthetic walk: 0.33 cm mean / 3.01 cm
    # max for the T-pose rest - the standard rig's multi-child joints take a
    # rigid compromise; an exact re-expression is impossible)
    rp = rep["rest_pose"]
    assert rp["convention"] == "standard_bvh"
    assert rp["posed_fk_max_abs_m"] < 1e-4
    assert rp["standard_vs_fit_mean_m"] < 0.01
    assert rp["standard_vs_fit_max_m"] < 0.035
    d = parse_bvh(str(kinds["bvh"]))
    _idx = [d["names"].index(n) for n in skel.joints]
    assert np.abs(fk_from_parsed(d)[:, _idx] - res.fit.positions).max() < 0.035


@needs_model
def test_write_export_options_rest_pose_fingers_root_units_axis(synth_run, tmp_path):
    res, skel, _ = synth_run
    T = res.n_frames

    def _go(name, **kw):
        rep = write_export(res, res.fit, skel.joints, skel.parents, skel.channels,
                           tmp_path / f"{name}.bvh", _opts(**kw), fps=res.fps)
        return rep, parse_bvh(str(tmp_path / f"{name}.bvh"))

    # rest pose frame0: legacy frame-0 bone directions (arms not horizontal),
    # same posed positions, glTF still agrees with the BVH
    rep, d = _go("f0", rest_pose="frame0")
    assert rep["readback"]["bvh"]["rest_state"]["arms_horizontal"] is False
    assert rep["readback"]["glb"]["ok"] and rep["readback"]["glb"]["position_error_mm"]["max"] < 0.01
    # T-pose default
    rep_tp, d_tp = _go("tp", rest_pose="tpose")
    assert rep_tp["readback"]["bvh"]["rest_state"]["arms_horizontal"] is True
    # both rest modes are standard-convention exports that round-trip exactly
    # through their own standard FK; their posed positions differ only by the
    # standard-rig restriction (measured max 1.6 cm on this synthetic walk)
    for r in (rep, rep_tp):
        assert r["rest_pose"]["posed_fk_max_abs_m"] < 1e-4
        assert r["rest_pose"]["standard_vs_fit_max_m"] < 0.035
    assert np.abs(fk_from_parsed(d) - fk_from_parsed(d_tp)).max() < 0.03
    # root motion off: root stays at the origin
    rep, d = _go("noroot", root_motion=False)
    assert np.abs(d["root"]).max() < 1e-9
    assert rep["readback"]["glb"]["ok"] and rep["readback"]["glb"]["position_error_mm"]["max"] < 0.01
    # root motion on: root moves
    rep, d = _go("root", root_motion=True)
    assert np.ptp(d["root"], axis=0).max() > 1e-3
    # units cm: offsets and root scaled by 0.01, same shape
    rep, d = _go("cm", scale=0.01)
    d_m = parse_bvh(str(tmp_path / "root.bvh"))
    # BVH writer: motion (root translation) and OFFSETs are scaled; the .glb
    # carries the scale in its node translations / rest positions
    assert np.allclose(d["root"], d_m["root"] * 0.01, atol=2e-6)
    assert np.allclose(d["offsets"], d_m["offsets"] * 0.01, atol=1e-6)
    assert rep["readback"]["bvh"]["ok"] and rep["readback"]["glb"]["ok"]
    gl = read_glb(tmp_path / "cm.glb")
    # pelvis root translation in the .glb (cm) is 0.01 x the metres BVH root
    anim = gl["json"]["animations"][0]
    tr = [c for c in anim["channels"] if c["target"]["node"] == 0 and c["target"]["path"] == "translation"][0]
    out = gl["arrays"][anim["samplers"][tr["sampler"]]["output"]]
    assert np.allclose(out, d_m["root"] * 0.01, atol=1e-5)
    # Z-up: Y-up -> Z-up rotation +90 deg about X: (x, y, z) -> (x, -z, y);
    # a Y-up pelvis height (+0.82 m) becomes +Z, glTF read-back still agrees
    rep, d_z = _go("zup", axis_convention="Z-up")
    p_z = fk_from_parsed(d_z)
    d_o = parse_bvh(str(tmp_path / "root.bvh"))
    R_up = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    # Z-up: the BVH positions are the Y-up positions rotated +90 deg about X
    # (p_z = p_y @ R_up.T), offsets unchanged; the .glb matches the BVH
    assert np.abs(p_z - fk_from_parsed(d_o) @ R_up.T).max() < 1e-3
    assert float(p_z[:, 0, 2].mean()) > 0.5
    assert rep["readback"]["glb"]["ok"] and rep["readback"]["glb"]["position_error_mm"]["max"] < 0.01
    assert rep["readback"]["glb"]["rotation_error_deg"]["max"] < 0.01
    # base name changes the .glb / retarget map names but not the BVH path
    rep = write_export(res, res.fit, skel.joints, skel.parents, skel.channels,
                       tmp_path / "keep.bvh", _opts(base_name="renamed"), fps=res.fps)
    names = {f["kind"]: Path(f["path"]).name for f in rep["files"]}
    assert names == {"bvh": "keep.bvh", "gltf": "renamed.glb", "retarget_map": "renamed.retarget.json"}
    # only the BVH / only the glb
    rep = write_export(res, res.fit, skel.joints, skel.parents, skel.channels,
                       tmp_path / "onlybvh.bvh", _opts(glb=False), fps=res.fps)
    assert {f["kind"] for f in rep["files"]} == {"bvh", "retarget_map"}
    rep = write_export(res, res.fit, skel.joints, skel.parents, skel.channels,
                       tmp_path / "onlyglb.bvh", _opts(bvh=False), fps=res.fps)
    assert {f["kind"] for f in rep["files"]} == {"gltf", "retarget_map"}
    assert rep["readback"]["glb"]["ok"]
    assert T > 0


@needs_model
def test_preview_orients_z_up_bvh_upright_facing_viewer(synth_run, tmp_path, qtbot):
    """Regression: a Z-up BVH played back in the GUI 3D preview showed the
    figure upside down / backwards (SkeletonView draws Y-up world axes,
    the file's up axis is +Z).  PreviewData must rotate a Z-up file back
    to Y-up for display - reset_view itself is unchanged (yaw/pitch 0) and
    the BVH file on disk is untouched - even when cfg.axis_convention
    disagrees with the file (detection is from the pelvis->head vector)."""
    from mocap.gui.preview import PreviewData
    from mocap.gui.skeleton3d import SkeletonView

    res, skel, cfg = synth_run
    yup, zup = tmp_path / "yup.bvh", tmp_path / "zup.bvh"
    for out, axis in ((yup, "Y-up"), (zup, "Z-up")):
        write_export(res, res.fit, skel.joints, skel.parents, skel.channels, out,
                     _opts(axis_convention=axis, glb=False, retarget_map=False), fps=res.fps)
        assert out.is_file()
    py = PreviewData(str(SYNTH), str(yup), cfg, None, None)   # cfg here says Y-up
    pz = PreviewData(str(SYNTH), str(zup), cfg, None, None)
    try:
        assert py.file_axis_convention == "Y-up"
        assert pz.file_axis_convention == "Z-up"
        assert pz.names == py.names
        # same motion, display-rotated back: positions and root trail agree
        assert np.abs(pz.frames - py.frames).max() < 1e-3
        assert np.abs(pz.root - py.root).max() < 1e-3
        idx = {n: i for i, n in enumerate(pz.names)}
        # upright: head above pelvis in +Y over the clip
        assert float(np.median(pz.frames[:, idx["head"], 1] - pz.frames[:, idx["pelvis"], 1])) > 0.3
        # facing the viewer: the synthetic figure faces the camera, so its
        # anatomical left wrist is on the viewer's right (+X)
        assert float(np.median(pz.frames[:, idx["l_wrist"], 0] - pz.frames[:, idx["r_wrist"], 0])) > 0.1
        # reset view (unchanged yaw/pitch 0): head above pelvis on screen
        sv = SkeletonView()
        sv.resize(640, 480)
        sv.set_skeleton(pz.names, pz.frames, pz.root, parents=pz.parents)
        sv.reset_view()
        assert (sv.yaw, sv.pitch) == (0.0, 0.0)
        sp, _ = sv._project(pz.frames[0])
        assert sp[idx["head"], 1] < sp[idx["pelvis"], 1]
    finally:
        py.close()
        pz.close()


@needs_model
def test_include_fingers_false_drops_the_finger_joints(tmp_path):
    cfg = load_config()
    cfg["video"]["constant_fps"] = 30
    cfg["tracking"]["hands"]["enabled"] = True
    res = run_pipeline(str(SYNTH), cfg)
    export_bvh(res, cfg, tmp_path / "run" / "hands.bvh")
    names = res.fit.hand_report["joints"]
    parents = res.fit.hand_report["parents"]
    assert len(names) == 64
    skel = from_config(cfg["skeleton"])
    rep = write_export(res, res.fit, names, parents, skel.channels, tmp_path / "h.bvh",
                       _opts(include_fingers=True), fps=res.fps)
    assert rep["joints"] == 64 and rep["readback"]["bvh"]["joints"] == 64
    assert rep["readback"]["bvh"]["ok"] and rep["readback"]["glb"]["ok"]
    rep2 = write_export(res, res.fit, names, parents, skel.channels, tmp_path / "h2.bvh",
                        _opts(include_fingers=False), fps=res.fps)
    d = parse_bvh(str(tmp_path / "h2.bvh"))
    # the extended skeleton is 24 body joints + hand_l + hand_r + 40 finger
    # joints (64); without fingers the 40 finger joints go and the 24 body
    # joints (which include hand_l / hand_r) stay
    assert len(d["names"]) == 24 and rep2["joints"] == 24
    assert "hand_l" in d["names"] and "l_index_tip" not in d["names"]
    # same 24 joints as the base skeleton, in the extended skeleton's order
    # (head_top is listed right after head there)
    assert set(d["names"]) == set(skel.joints) and len(d["names"]) == len(skel.joints)
    # the body joints keep their posed positions; compare by joint name
    # (the 64-joint and the 24-joint skeleton list head_top at different
    # positions)
    d_full = parse_bvh(str(tmp_path / "h.bvh"))
    p_full = fk_from_parsed(d_full)
    p_24 = fk_from_parsed(d)
    for k, nm in enumerate(d["names"]):
        j = d_full["names"].index(nm)
        assert np.abs(p_24[:, k] - p_full[:, j]).max() < 1e-4, nm
    assert rep2["readback"]["bvh"]["ok"] and rep2["readback"]["glb"]["ok"]
    assert rep2["readback"]["glb"]["bvh_joints"] == 24


@needs_model
def test_cfg_export_options_applied_by_export_bvh(synth_run, tmp_path):
    res, skel, cfg = synth_run
    cfg2 = json.loads(json.dumps({"skeleton": cfg["skeleton"], "output": cfg["output"],
                                  "export": {"glb": True, "rest_pose": "frame0",
                                             "root_motion": False, "scale": 0.01}}))
    # export_bvh only needs these sections
    from mocap.pipeline import RunResult
    import dataclasses

    r2 = dataclasses.replace(res, warnings=[], export_report={}, gltf_report={}, fit=res.fit)
    out = tmp_path / "cfgopt.bvh"
    export_bvh(r2, cfg2, out)
    names = [f["kind"] for f in r2.export_report["files"]]
    assert "gltf" in names and "bvh" in names
    assert r2.export_report["readback"]["glb"]["ok"]
    d = parse_bvh(str(out))
    assert np.abs(d["root"]).max() < 1e-9
    assert r2.rest_pose_report["rest_pose"] == "frame0" and r2.rest_pose_report["joints"] == 24


@needs_model
def test_export_bvh_output_gltf_enabled_wins_over_config_export_glb_false(synth_run, tmp_path):
    """`run --gltf` sets output.gltf.enabled=True; the config `export:` block
    has glb: false by default and must not override that request."""
    import dataclasses

    res, skel, cfg = synth_run
    cfg2 = json.loads(json.dumps({"skeleton": cfg["skeleton"], "output": cfg["output"],
                                  "export": {"glb": False}}))
    cfg2["output"]["gltf"] = dict(cfg2["output"].get("gltf") or {})
    cfg2["output"]["gltf"]["enabled"] = True
    r2 = dataclasses.replace(res, warnings=[], export_report={}, gltf_report={}, fit=res.fit)
    out = tmp_path / "cli_gltf.bvh"
    export_bvh(r2, cfg2, out)
    kinds = {f["kind"] for f in r2.export_report["files"]}
    assert "gltf" in kinds and out.with_suffix(".glb").is_file()
    assert r2.export_report["readback"]["glb"]["ok"]


# --------------------------------------------------------------- GUI
def _gui():
    pytest.importorskip("PySide6.QtWidgets")  # QtWidgets, not PySide6: skip when system Qt libs (libEGL) are missing
    from PySide6.QtWidgets import QApplication, QMessageBox
    from mocap.gui.main_window import MainWindow

    QMessageBox.critical = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    QMessageBox.exec = lambda self: 0
    return MainWindow, (QApplication.instance() or QApplication([]))


def test_gui_export_section_widgets_and_settings_roundtrip(tmp_path):
    MainWindow, app = _gui()
    w = MainWindow(settings_path=tmp_path / "settings.json", auto_check=False)
    try:
        w.resize(1366, 768)
        w.show()
        app.processEvents()
        # the Export section lives in the Export & Compare tab (index 1)
        tab_names = [w.tabs.tabText(i) for i in range(w.tabs.count())]
        assert tab_names[1] == "Export & Compare"
        assert w.btn_export.text() == "Export selected" and w.btn_exp_open.text() == "Open output folder"
        for wid in (w.w_exp_bvh, w.w_exp_glb, w.w_exp_rt, w.w_exp_rest, w.w_exp_fingers,
                    w.w_exp_rootmotion, w.w_exp_units, w.w_exp_axis, w.w_exp_folder,
                    w.w_exp_base, w.export_files_label, w.export_summary):
            assert wid is not None
        # tab page geometry inside 1366x768: the tab is on screen
        w.tabs.setCurrentIndex(1)
        app.processEvents()
        top_left = w.tabs.mapTo(w, w.tabs.rect().topLeft())
        assert top_left.x() + w.tabs.width() <= 1366 and top_left.y() + w.tabs.height() <= 768
        assert w.btn_export.isVisible() and w.btn_exp_open.isVisible()
        # defaults: all three formats checked, T-pose, fingers, root motion, m, Y-up
        s = w.collect_settings()
        assert s["export_bvh"] and s["export_glb"] and s["export_retarget_map"]
        assert s["export_rest_pose"] == "tpose" and s["export_include_fingers"] is True
        assert s["scale"] == 1.0 and s["axis_convention"] == "Y-up"
        # change options in the Export section -> collect + save + reload
        w.w_exp_glb.setChecked(True)
        w.w_exp_rest.setCurrentIndex(1)
        w.w_exp_fingers.setChecked(False)
        w.w_exp_rootmotion.setChecked(False)
        w.w_exp_units.setCurrentIndex(1)
        w.w_exp_axis.setCurrentText("Z-up")
        w.w_exp_base.setText("myclip")
        w.w_exp_folder.setText(str(tmp_path / "exp"))
        app.processEvents()
        s2 = w.collect_settings()
        assert s2["export_rest_pose"] == "frame0" and s2["export_include_fingers"] is False
        assert s2["root_motion"] is False and s2["scale"] == 0.01 and s2["axis_convention"] == "Z-up"
        assert s2["export_base_name"] == "myclip" and s2["output_folder"] == str(tmp_path / "exp")
        # shared with the Settings panel
        assert w.w_root.isChecked() is False and w.w_out_base.text() == "myclip"
        assert w.w_axis.currentText() == "Z-up" and w.w_scale.currentIndex() == 1
        opt = w.export_options()
        assert opt["glb"] is True and opt["rest_pose"] == "frame0" and opt["include_fingers"] is False
        assert opt["scale"] == 0.01 and opt["axis_convention"] == "Z-up" and opt["base_name"] == "myclip"
        assert opt["output_folder"] == str(tmp_path / "exp")
        assert "myclip{.bvh, .glb, .retarget.json}" in w.export_summary.text()
        w._save_settings()
        back = gs.load_settings(tmp_path / "settings.json")
        for k in ("export_rest_pose", "export_include_fingers", "root_motion", "scale",
                  "axis_convention", "export_base_name", "output_folder", "export_glb"):
            assert back[k] == s2[k], k
        # the output path uses folder + base name
        p = w._output_bvh_path("C:/videos/dance.mp4", s2)
        assert Path(p) == tmp_path / "exp" / "myclip.bvh"
        # reset returns to defaults
        w._reset_settings()
        assert w.collect_settings()["export_rest_pose"] == "tpose"
    finally:
        w.close()


@needs_model
def test_gui_export_button_writes_glb_and_reports_readback(qtbot, tmp_path):
    MainWindow, app = _gui()
    import pytest as _pytest

    mp = _pytest.MonkeyPatch()
    try:
        w = MainWindow(settings_path=tmp_path / "settings.json", auto_check=False)
        qtbot.addWidget(w)
        out = tmp_path / "out"
        w.set_export_folder(str(out))
        w.w_exp_base.setText("shot")
        w.w_exp_rest.setCurrentIndex(0)
        w.w_exp_fingers.setChecked(True)
        w.w_exp_rootmotion.setChecked(True)
        w.open_video(str(SYNTH))
        w.tabs.setCurrentIndex(1)
        w.export_current_bvh()
        end = time.time() + 300
        while time.time() < end:
            app.processEvents()
            if w._worker is None and w._current_item is not None and w._current_item.status in ("done", "error"):
                break
            qtbot.wait(30)
        assert w._current_item.status == "done", w._current_item.message
        for ext in (".bvh", ".glb", ".retarget.json"):
            f = out / ("shot" + ext)
            assert f.is_file() and f.stat().st_size > 1000, ext
        rep = w._current_item.metrics["export"]
        assert rep["readback"]["glb"]["ok"] and rep["readback"]["bvh"]["ok"]
        # read-back result is in the Export section's files label
        txt = w.export_files_label.text()
        assert "shot.glb" in txt and "glTF read-back OK" in txt and "BVH read-back OK" in txt
        assert "pos max" in txt and "mm" in txt and "rot max" in txt and "deg" in txt
        # the .glb on disk really reads back against the BVH
        vr = verify_glb(out / "shot.glb", out / "shot.bvh")
        assert vr["position_error_mm"]["max"] < 0.01
        # output folder button resolves to the export folder
        assert w._output_folder() == out
        w.close()
    finally:
        mp.undo()


@needs_model
def test_batch_queue_can_export_glb(qtbot, tmp_path):
    MainWindow, app = _gui()
    import pytest as _pytest

    mp = _pytest.MonkeyPatch()
    try:
        w = MainWindow(settings_path=tmp_path / "settings.json", auto_check=False)
        qtbot.addWidget(w)
        out = tmp_path / "batch_out"
        w.set_export_folder(str(out))
        els = tmp_path / "entry"
        els.mkdir()
        entry = els / "walk.mp4"
        # copy the synthetic clip under a fresh name so the output files are new
        import shutil

        shutil.copyfile(SYNTH, entry)
        w.open_video(str(entry))
        # default: the batch GLB toggle is opt-in (off); turn it on for this test
        assert not w.w_batch_glb.isChecked()
        w.w_batch_glb.setChecked(True)
        w.add_batch_files([str(entry)])
        assert len(w._batch) == 1
        it = w._batch[0]
        assert it.settings["export_glb"] is True
        w.run_queue()
        end = time.time() + 300
        while time.time() < end:
            app.processEvents()
            if w._worker is None and w._batch[0].status in ("done", "error"):
                break
            qtbot.wait(30)
        assert w._batch[0].status == "done", w._batch[0].message
        assert (out / "walk.bvh").is_file() and (out / "walk.glb").is_file()
        assert (out / "walk.retarget.json").is_file()
        # batch entry with the toggle off writes only the BVH
        w.w_batch_glb.setChecked(False)
        w._on_clear_finished()
        w.add_batch_files([str(entry)])
        it2 = w._batch[0]
        assert it2.settings["export_glb"] is False
        w.close()
    finally:
        mp.undo()
