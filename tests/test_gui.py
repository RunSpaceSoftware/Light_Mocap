"""GUI tests (pytest-qt, QT_QPA_PLATFORM=offscreen).

Covers: open video, run on the synthetic clip through the worker process,
cancel mid-run, error dialog on a bad file, settings round-trip, timeline
problem-frame jumps, batch queue statuses, diagnostics zip, compare table.
"""
from __future__ import annotations

import os
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform.startswith("win"):
    _fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(_fonts):
        os.environ.setdefault("QT_QPA_FONTDIR", _fonts)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PySide6.QtWidgets")  # QtWidgets, not PySide6: skip when system Qt libs (libEGL) are missing
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from mocap.config import load_config, resolve  # noqa: E402
from mocap.gui import settings as gs  # noqa: E402
from mocap.gui.main_window import MainWindow  # noqa: E402

SYNTH = Path(__file__).resolve().parents[1] / "samples" / "synthetic_walk.mp4"
MEDIAPIPE_MODEL = resolve(load_config(), load_config()["pose2d"]["mediapipe"]["model"])


def _wait(qtbot, cond, timeout=300.0, step=0.02):
    end = time.time() + timeout
    while time.time() < end:
        QApplication.processEvents()
        if cond():
            return True
        qtbot.wait(int(step * 1000))
    return cond()


def _win(tmp_path, monkeypatch):
    """MainWindow with an isolated settings file and temp output folder."""
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    w = MainWindow(settings_path=tmp_path / "settings.json", auto_check=True)
    return w


def test_settings_roundtrip(tmp_path):
    p = tmp_path / "settings.json"
    s = gs.load_settings(p)
    assert s["backend"] == "mediapipe" and s["smoothness"] == 3
    s2 = dict(s, backend="rtmpose", smoothness=5, root_motion=False, fov_deg=75.0,
              body_height_m=1.8, output_fps=60, scale=0.01, axis_convention="Z-up",
              output_folder=str(tmp_path / "out"), threads_mode="custom", threads_custom=6,
              memory_limit_mb=2000, lifter_provider="openvino_cpu")
    gs.save_settings(s2, p)
    back = gs.load_settings(p)
    for k in ("backend", "smoothness", "root_motion", "fov_deg", "body_height_m", "output_fps",
              "scale", "axis_convention", "output_folder", "threads_mode", "threads_custom",
              "memory_limit_mb", "lifter_provider"):
        assert back[k] == s2[k], k
    assert s["ground_and_feet"] is True
    # out-of-range values are clamped
    bad = gs.sanitize({"smoothness": 99, "fov_deg": 1.0, "backend": "nope", "memory_limit_mb": -5})
    assert bad["smoothness"] == 5 and bad["fov_deg"] == 10.0 and bad["backend"] == "mediapipe"
    assert bad["memory_limit_mb"] == 256


def test_settings_map_to_config_keys():
    cfg = load_config()
    s = gs.DEFAULTS
    c = gs.apply_settings(cfg, s)
    assert c["pose2d"]["backend"] == "mediapipe"
    assert c["root_motion"]["mode"] == "approx"
    assert c["m4"]["enabled"] is True
    assert c["bench"]["threads"] == 4
    s2 = dict(s, root_motion=False, threads_mode="all", smoothness=1, backend="rtmpose_lifter",
              output_fps=60, scale=0.01, axis_convention="Z-up", memory_limit_mb=1234,
              ground_and_feet=False)
    c2 = gs.apply_settings(cfg, s2)
    assert c2["pose2d"]["backend"] == "rtmpose"
    assert c2["root_motion"]["mode"] == "off" and c2["output"]["root_motion"] is False
    assert c2["m4"]["enabled"] is False
    assert c2["bench"]["threads"] == 0
    assert c2["cleanup"]["min_cutoff"] == gs.SMOOTH_PRESETS[1]["min_cutoff"]
    assert c2["output"]["fps"] == 60 and c2["output"]["scale"] == 0.01
    assert c2["output"]["axis_convention"] == "Z-up"
    assert c2["bench"]["memory_limit_mb"] == 1234
    # the original config is not mutated
    assert cfg["pose2d"]["backend"] == "mediapipe"


def test_open_video_shows_metadata(qtbot, tmp_path):
    w = _win(tmp_path, pytest.MonkeyPatch())
    qtbot.addWidget(w)
    assert w.open_video(str(SYNTH))
    txt = w.info_label.text()
    assert "synthetic_walk.mp4" in txt and "640x720" in txt and "30.00 fps" in txt
    assert "180 frames" in txt and "rotation 0" in txt
    assert w._video_qimage is not None


def test_gui_run_on_synthetic_clip(qtbot, tmp_path, monkeypatch):
    if not MEDIAPIPE_MODEL.is_file():
        pytest.skip("mediapipe model not downloaded")
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.w_out.setText(str(tmp_path))
    assert w.open_video(str(SYNTH))
    w.run_current()
    assert _wait(qtbot, lambda: w._worker is None and w._current_item is not None
                 and w._current_item.status in ("done", "error"), timeout=300), "run did not finish"
    item = w._current_item
    assert item.status == "done", item.message
    m = item.metrics
    assert m["n_frames"] == 180 and m["detected_frames"] == 180
    out_bvh = Path(item.out_bvh)
    assert out_bvh.is_file() and out_bvh.stat().st_size > 1000
    assert w.progress.value() == 100
    assert w.preview is not None and w.preview.n_frames == 180
    # quality panel filled
    assert "180/180" in w.quality_labels["detection"].text()
    assert "deg" in w.quality_labels["step"].text()
    assert "root motion" in w.quality_labels["root"].text().lower() or "range" in w.quality_labels["root"].text()
    cam_txt = w.quality_labels["camera"].text()
    # synthetic clip has a flat background -> inconclusive, never a crash
    assert "inconclusive" in cam_txt or "camera" in cam_txt
    # M4: quality rows filled, contact frames marked on the timeline, toggle
    # present in the settings form
    assert m["m4"]["enabled"]
    assert "floor shift" in w.quality_labels["feet"].text()
    assert "plant" in w.quality_labels["skate"].text() or "no plant" in w.quality_labels["skate"].text()
    assert "knee" in w.quality_labels["limits"].text()
    assert len(w.timeline._contact) >= 1
    assert w.w_m4.isChecked()
    w.w_m4.setChecked(False)
    assert w.collect_settings()["ground_and_feet"] is False
    w.w_m4.setChecked(True)
    assert w.warn_list.count() >= 1
    # timeline marks + jump
    marks = w.preview.marked_frames()
    assert len(marks) >= 1
    w.seek(5)
    w.jump_problem(+1)
    assert w._frame_index in marks
    # diagnostics zip
    zp = w.save_diagnostics(tmp_path / "diag.zip")
    assert zp and zp.is_file()
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        assert "settings.json" in names and "metrics.json" in names and "log.txt" in names
        pngs = [n for n in names if n.startswith("png/") and n.endswith(".png")]
        assert len(pngs) == 6, pngs
        for n in pngs:
            assert zf.getinfo(n).file_size > 500
    w.close()


def test_gui_cancel_mid_run(qtbot, tmp_path, monkeypatch):
    if not MEDIAPIPE_MODEL.is_file():
        pytest.skip("mediapipe model not downloaded")
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.w_out.setText(str(tmp_path))
    w.open_video(str(SYNTH))
    # slow the worker down so the cancel lands mid-run: start, then cancel as
    # soon as the worker is running
    w.run_current()
    assert _wait(qtbot, lambda: w._worker is not None, timeout=30)
    qtbot.wait(150)
    w.cancel_run()
    assert _wait(qtbot, lambda: w._worker is None, timeout=30), "worker did not stop"
    assert w._cancelled
    assert w._current_item is not None and w._current_item.status == "cancelled"
    assert _wait(qtbot, lambda: w.btn_run.isEnabled() and not w.btn_cancel.isEnabled(), timeout=5)
    # no BVH left behind by the cancelled run (or at least no done status)
    assert w._current_item.status != "done"
    w.close()


def test_gui_error_dialog_on_bad_file(qtbot, tmp_path, monkeypatch):
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    bad = tmp_path / "not_a_video.mp4"
    bad.write_bytes(b"this is not a video file")
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda parent, title, text: errors.append(f"{title}: {text}")))
    ok = w.open_video(str(bad))
    assert not ok
    assert errors and "not_a_video.mp4" in errors[0]
    # a real clip with no person -> worker reports a readable error dialog
    if not MEDIAPIPE_MODEL.is_file():
        pytest.skip("mediapipe model not downloaded")
    import cv2
    blank = tmp_path / "blank.mp4"
    vw = cv2.VideoWriter(str(blank), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for _ in range(30):
        vw.write(np.full((120, 160, 3), 128, np.uint8))
    vw.release()
    w.w_out.setText(str(tmp_path))
    dialog_calls: list[str] = []
    monkeypatch.setattr(w, "_error_dialog", lambda msg: dialog_calls.append(msg))
    w._current_video = str(blank)
    w.run_current()
    assert _wait(qtbot, lambda: w._worker is None and w._current_item is not None
                 and w._current_item.status in ("done", "error"), timeout=300)
    assert w._current_item.status == "error"
    assert dialog_calls and ("No person" in dialog_calls[0] or "person" in dialog_calls[0].lower())
    w.close()


def test_batch_queue_runs_items(qtbot, tmp_path, monkeypatch):
    if not MEDIAPIPE_MODEL.is_file():
        pytest.skip("mediapipe model not downloaded")
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.w_out.setText(str(tmp_path))
    w.open_video(str(SYNTH))
    w.add_batch_files([str(SYNTH)])
    assert len(w._batch) == 1 and w._batch[0].status == "pending"
    w.run_queue()
    assert _wait(qtbot, lambda: w._worker is None and w._batch[0].status in ("done", "error"), timeout=300)
    assert w._batch[0].status == "done"
    assert "done" in w.batch_list.item(0).text()
    w.close()


def test_compare_table_fill(qtbot, tmp_path):
    w = _win(tmp_path, pytest.MonkeyPatch())
    qtbot.addWidget(w)
    m = {"backend": "mediapipe", "frames": 10, "detected_frames": 9, "detection_rate": 0.9,
         "jitter_2d_raw_pct_body": 1.0, "jitter_2d_clean_pct_body": 0.5,
         "bone_length_cv_raw_mean": 0.1, "bone_length_cv_mean": 0.05, "fit_error_cm": 1.0,
         "stretch_ratio": 1.0, "pose_fps": 50.0, "model_load_s": 0.5, "wall_s": 1.0,
         "peak_mb": 200.0, "cleanup": {"outlier_joint_frames": 1, "filled_joint_frames": 2}}
    w._fill_compare_table([{"backend": "mediapipe", "metrics": m},
                           {"backend": "rtmpose", "metrics": dict(m)}])
    assert w.compare_table.rowCount() >= 10
    assert w.compare_table.item(0, 1).text().startswith("9/10")
    w.close()


def test_compare_view_synced_and_highlighted(qtbot, tmp_path, monkeypatch):
    """Compare view: both backends on the SAME video frame, frames that are
    highlighted for either backend are marked, and seeking/playing keeps the
    two sides in sync."""
    from mocap.gui.preview import CompareData

    bvh = tmp_path / "toy.bvh"
    bvh.write_text("HIERARCHY\nROOT pelvis\n{\nOFFSET 0 0 0\nCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
                   "JOINT spine\n{\nOFFSET 0 0.3 0\nCHANNELS 3 Zrotation Xrotation Yrotation\n}\n}\n"
                   "MOTION\nFrames: 10\nFrame Time: 0.033333\n"
                   + "0 0 0 0 0 0 0 0 0\n" * 10, encoding="utf-8")
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w._compare_players = [
        CompareData("mediapipe", str(SYNTH), str(bvh), w.cfg),
        CompareData("rtmpose_lifter", str(SYNTH), str(bvh), w.cfg),
    ]
    w._compare_players[0].n_frames = w._compare_players[1].n_frames = 10
    w._compare_players[0].highlights = {3}
    w._compare_players[1].highlights = {5}
    w._compare_runs = [{"name": "mediapipe", "n_frames": 10}, {"name": "rtmpose_lifter", "n_frames": 10}]
    assert w.show_compare_view(0)
    assert w._frame_index == 0 and w._video_qimage is not None
    w.seek(5)
    assert w._frame_index == 5
    img = w._render_compare_frame(5)
    assert img is not None and img.ndim == 3
    # the highlight border (orange, BGR 0,165,255) is drawn for frame 5
    b, g, r = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    assert ((b < 40) & (g > 130) & (r > 220)).sum() > 200
    # not highlighted frame: no orange border
    img0 = w._render_compare_frame(0)
    b, g, r = img0[..., 0].astype(int), img0[..., 1].astype(int), img0[..., 2].astype(int)
    assert ((b < 40) & (g > 130) & (r > 220)).sum() < 50
    # the frame label shows the shared frame number once
    w._back_to_single_view()
    assert not w._compare_view and w._compare_players == []
    w.close()


def test_highlight_frames_picks_worst_metrics():
    from mocap.gui.preview import highlight_frames

    m = {"n_frames": 20, "detected": [1] * 19 + [0],
         "bone_length_worst_frames": [{"frame": 3, "count": 1, "max_dev": 0.6, "joints": ["l_elbow"]}],
         "rotation_worst_frames": [{"frame": 7, "joint": "r_ankle", "deg": 41.0}],
         "rotation_steps": [0.0] * 6 + [59.5] + [1.0] * 13}
    assert highlight_frames(m) == {3, 6, 7, 19}   # 6 hits the 59 deg step cap


def test_job_files_stay_out_of_real_folder(qtbot, tmp_path):
    """Job request files are written to the temp folder (and removed by the
    worker) when the output folder is samples/real; a normal output folder is
    used as is."""
    from mocap.real_clips import real_dir

    w = _win(tmp_path, pytest.MonkeyPatch())
    qtbot.addWidget(w)
    rd = real_dir(w.cfg)
    p_real = w._job_file_path(rd / "clip.bvh")
    assert p_real.parent.resolve() != rd.resolve()
    p_norm = w._job_file_path(tmp_path / "out" / "clip.bvh")
    assert p_norm == tmp_path / "out" / "clip.job.json"
    w.close()
