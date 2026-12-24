"""Person selection and identity continuity (Step 9 Part D2).

Covers: box/point helpers, PersonTracker (selection, continuity, loss,
re-acquisition), the two-person clip through MediaPipe and RTMPose, the
identity-lost warning, `mocap people` / `run --person`, and the GUI
click-to-track preview.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from mocap.config import load_config, resolve
from mocap.person import (
    PersonTracker,
    box_center,
    box_iou,
    keypoints_box,
    match_candidate,
    pick_candidate,
    to_analysis_point,
    to_display_point,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform.startswith("win"):
    _fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(_fonts):
        os.environ.setdefault("QT_QPA_FONTDIR", _fonts)

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "samples" / "synthetic_walk.mp4"
MEDIAPIPE_MODEL = resolve(load_config(), load_config()["pose2d"]["mediapipe"]["model"])
RTM_DET = resolve(load_config(), load_config()["pose2d"]["rtmpose"]["det_model"])
needs_mediapipe = pytest.mark.skipif(not MEDIAPIPE_MODEL.is_file(),
                                     reason="mediapipe model not downloaded")
import importlib.util as _ilu

needs_rtmpose = pytest.mark.skipif(
    not (RTM_DET.is_file() and resolve(load_config(), load_config()["pose2d"]["rtmpose"]["model"]).is_file())
    or _ilu.find_spec("rtmlib") is None,
    reason="rtmpose / yolox models not downloaded or rtmlib not installed")
needs_clip = pytest.mark.skipif(not SYNTH.is_file(), reason="synthetic clip missing")

# synthetic_walk: 640x720, the mannequin's centre is around (328, 274)
PERSON_PT = (328, 274)


# ---------------------------------------------------------------- helpers
def _write_clip(frames, dst: Path, fps: float = 30.0) -> Path:
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return dst


def _two_person_frames(src: Path, n: int = 30, drop_right: tuple[int, int] | None = None):
    """Side-by-side copy of `src` (two identical walkers, 1280x720)."""
    cap = cv2.VideoCapture(str(src))
    frames = []
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        w = cv2.hconcat([f, f])
        if drop_right is not None and drop_right[0] <= i < drop_right[1]:
            w[:, f.shape[1]:] = 0
        frames.append(w)
    cap.release()
    return frames


# ------------------------------------------------------------- pure helpers
def test_box_point_helpers():
    boxes = np.array([[10, 10, 50, 90], [100, 10, 160, 90]], dtype=float)
    assert box_iou(boxes[0], boxes[0]) == pytest.approx(1.0)
    assert box_iou(boxes[0], boxes[1]) == pytest.approx(0.0)
    assert box_center(boxes[0]) == pytest.approx((30.0, 50.0))
    # a point inside a box picks that box, even when its centre is farther
    assert pick_candidate(boxes, (105, 50)) == 1
    assert pick_candidate(boxes, (12, 12)) == 0
    # outside every box: nearest centre
    assert pick_candidate(boxes, (95, 50)) == 1
    # keypoints box uses confident keypoints only, padded
    kp = np.array([[0, 0], [100, 0], [50, 200], [500, 500]], dtype=float)
    conf = np.array([1.0, 1.0, 1.0, 0.0])
    b = keypoints_box(kp, conf, min_conf=0.3, pad=0.0)
    assert b == pytest.approx((0.0, 0.0, 100.0, 200.0))
    assert keypoints_box(np.zeros((0, 2)), None) is None
    # match: small move accepted, far box rejected
    idx, _ = match_candidate(boxes, [12, 12, 52, 92])
    assert idx == 0
    idx, _ = match_candidate(boxes, [400, 400, 450, 500])
    assert idx is None


def test_display_and_analysis_point_roundtrip():
    info = SimpleNamespace(width=1280, height=720, out_width=960, out_height=540)
    ax, ay = to_analysis_point((640, 360), info)
    assert (ax, ay) == pytest.approx((480.0, 270.0))
    dx, dy = to_display_point((ax, ay), info)
    assert (dx, dy) == pytest.approx((640.0, 360.0))
    # no scaling when the clip is already <= max_side
    info2 = SimpleNamespace(width=640, height=720, out_width=640, out_height=720)
    assert to_analysis_point((100, 200), info2) == pytest.approx((100.0, 200.0))


def test_tracker_selection_continuity_loss_and_reacquire():
    tr = PersonTracker(reacquire_after=2)
    tr.select((120, 50))
    boxes = np.array([[10, 10, 50, 90], [100, 10, 160, 90]], dtype=float)
    idx, state, box = tr.observe(boxes)
    assert idx == 1 and state == "selected"
    tr.count_frame(state)
    # the selected person moves 8 px; identity follows it
    idx, state, box = tr.observe(boxes + [8, 0, 8, 0])
    assert idx == 1 and state == "tracking"
    tr.count_frame(state)
    # the selected person disappears: first miss -> lost, no candidate taken
    idx, state, box = tr.observe(boxes[:1])
    assert idx is None and state == "lost"
    tr.count_frame(state)
    # second miss -> nearest candidate re-acquired (identity NOT verified)
    idx, state, box = tr.observe(boxes[:1])
    assert idx == 0 and state == "reacquired"
    tr.count_frame(state)
    s = tr.summary()
    assert s["frames"] == 4 and s["frames_lost"] == 1 and s["frames_reacquired"] == 1
    assert s["frames_tracked"] == 2 and s["reacquisitions"] == 1
    assert s["state_counts"] == {"selected": 1, "tracking": 1, "lost": 1, "reacquired": 1}
    assert s["max_lost_run_observations"] == 2


def test_tracker_auto_keeps_identity_when_another_person_becomes_larger():
    tr = PersonTracker()
    small = [100, 10, 150, 90]
    big = [10, 10, 60, 100]
    idx, state, _ = tr.observe([small, big])
    assert state == "auto" and idx == 1             # largest first
    # the tracked person is now the smaller box; a new huge box appears
    huge = [300, 0, 420, 150]
    idx, state, _ = tr.observe([small, [12, 12, 62, 102], huge])
    assert idx == 1 and state == "tracking"          # still the same person
    # nothing present -> lost, then reacquire after 2 misses
    idx, state, _ = tr.observe([])
    assert idx is None and state == "lost"
    idx, state, _ = tr.observe([])
    assert idx is None and state == "lost"
    idx, state, _ = tr.observe([huge])
    assert idx == 0 and state == "reacquired"


# ------------------------------------------------------------ two-person run
@needs_mediapipe
@needs_clip
def test_two_person_clip_selection_mediapipe(tmp_path):
    from mocap.pipeline import detect_people, run_pipeline

    clip = _write_clip(_two_person_frames(SYNTH, 30), tmp_path / "two.mp4")
    cfg = load_config()
    cfg["video"]["constant_fps"] = 30
    rep = detect_people(cfg, clip)
    assert rep["video_size"] == [1280, 720]
    assert rep["analysis_size"] == [960, 540]
    cands = rep["candidates"]
    assert len(cands) >= 2, cands
    cs = sorted(cands, key=lambda c: c["center_display"][0])
    left, right = cs[0], cs[-1]
    assert left["center_display"][0] < 640 < right["center_display"][0]
    half = rep["analysis_size"][0] / 2

    r_right = run_pipeline(clip, cfg, person=tuple(right["center_display"]))
    pr = r_right.person_report
    assert pr["selected_display"] == pytest.approx(list(right["center_display"]), abs=0.2)
    assert pr["first_candidates"] >= 2
    assert pr["frames_lost"] == 0 and pr["reacquisitions"] == 0
    assert pr["frames_tracked"] == r_right.n_frames
    assert float(np.nanmean(r_right.keypoints2d[:, :, 0])) > half

    r_left = run_pipeline(clip, cfg, person=tuple(left["center_display"]))
    assert r_left.person_report["frames_lost"] == 0
    assert float(np.nanmean(r_left.keypoints2d[:, :, 0])) < half
    # the two runs tracked different people
    assert abs(float(np.nanmean(r_right.keypoints2d[:, :, 0]))
               - float(np.nanmean(r_left.keypoints2d[:, :, 0]))) > 100.0


@needs_mediapipe
@needs_clip
def test_lost_identity_is_flagged_when_the_selected_person_disappears(tmp_path):
    from mocap.pipeline import detect_people, run_pipeline

    clip0 = _write_clip(_two_person_frames(SYNTH, 30), tmp_path / "two.mp4")
    cfg = load_config()
    cfg["video"]["constant_fps"] = 30
    cands = detect_people(cfg, clip0)["candidates"]
    right = max(cands, key=lambda c: c["center_display"][0])
    # the right person is blacked out on frames 8..19
    clip = _write_clip(_two_person_frames(SYNTH, 30, drop_right=(8, 20)), tmp_path / "drop.mp4")
    r = run_pipeline(clip, cfg, person=tuple(right["center_display"]))
    pr = r.person_report
    assert pr["first_candidates"] >= 2
    assert pr["frames_lost"] >= 1, pr
    assert pr["reacquisitions"] >= 1, pr
    assert pr["frames_reacquired"] >= 1
    msgs = [str(w) for w in r.warnings]
    assert any("Person identity" in m and "could not be matched" in m for m in msgs), msgs
    assert any("Person identity" in m and "re-acquired" in m for m in msgs), msgs


@needs_rtmpose
@needs_clip
def test_two_person_selection_rtmpose(tmp_path):
    from mocap.pipeline import detect_people, run_pipeline

    clip = _write_clip(_two_person_frames(SYNTH, 30), tmp_path / "two.mp4")
    cfg = load_config()
    cfg["video"]["constant_fps"] = 30
    rep = detect_people(cfg, clip, backend_name="rtmpose")
    assert rep["backend"] == "rtmpose"
    cands = rep["candidates"]
    assert len(cands) >= 2, cands
    right = max(cands, key=lambda c: c["center_display"][0])
    r = run_pipeline(clip, cfg, backend_name="rtmpose_lifter", person=tuple(right["center_display"]))
    pr = r.person_report
    assert pr["backend"] == "rtmpose"
    assert pr["first_candidates"] >= 2
    assert pr["frames_lost"] == 0 and pr["reacquisitions"] == 0
    assert pr["frames_tracked"] == r.n_frames
    half = rep["analysis_size"][0] / 2
    assert float(np.nanmean(r.keypoints2d[:, :, 0])) > half


@needs_mediapipe
@needs_clip
def test_cli_people_and_run_person(tmp_path, capsys):
    from mocap.cli import _parse_person, main

    assert _parse_person("10,20") == (10.0, 20.0)
    assert _parse_person(None) is None
    with pytest.raises(ValueError):
        _parse_person("not-a-point")
    clip = _write_clip(_two_person_frames(SYNTH, 20), tmp_path / "two.mp4")
    js = tmp_path / "people.json"
    assert main(["people", str(clip), "--json", str(js)]) == 0
    out = capsys.readouterr().out
    assert "2 person(s)" in out
    rep = json.loads(js.read_text(encoding="utf-8"))
    cx, cy = rep["candidates"][0]["center_display"]
    out_bvh = tmp_path / "p.bvh"
    assert main(["run", str(clip), "-o", str(out_bvh), "--person", f"{cx:.0f},{cy:.0f}"]) == 0
    assert out_bvh.is_file() and out_bvh.stat().st_size > 100
    # a malformed --person is a clean exit code 2, not a traceback
    assert main(["run", str(clip), "--person", "oops"]) == 2
    err = capsys.readouterr().err
    assert "--person" in err


# ------------------------------------------------------------------- GUI
@needs_mediapipe
@needs_clip
def test_gui_shows_people_and_click_selects(tmp_path, monkeypatch, qtbot):
    pytest.importorskip("PySide6.QtWidgets")  # QtWidgets, not PySide6: skip when system Qt libs (libEGL) are missing
    from PySide6.QtWidgets import QMessageBox

    from mocap.gui.main_window import BatchItem, MainWindow

    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    w = MainWindow(settings_path=tmp_path / "settings.json", auto_check=True)
    qtbot.addWidget(w)
    try:
        w.w_out.setText(str(tmp_path))
        assert w.open_video(str(SYNTH))
        qtbot.waitUntil(lambda: len(w._people_candidates) > 0, timeout=90000)
        cands = w._people_candidates
        assert len(cands) >= 1, "people on frame 0 not detected"
        c = cands[0]
        # click in image coordinates (same as the analysis frame of this clip)
        w.video_label.clicked.emit(float(c["center"][0]), float(c["center"][1]))
        assert w._person_cand == 0
        assert w._person_sel == pytest.approx(tuple(c["center_display"]), abs=0.2)
        assert "#1" in w.person_label.text()
        # a click on an empty corner still selects the nearest person
        w._on_video_click(5.0, 5.0)
        assert w._person_cand == 0
        # a job for the current selection carries the display-pixel point
        w._person_sel = (333.0, 222.0)
        item = BatchItem(video=str(SYNTH), out_bvh=str(tmp_path / "out.bvh"),
                         settings=w.collect_settings(), person=w._person_sel)
        job_path = w._make_job(item)
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        assert job["person"] == [333.0, 222.0]
        assert job["task"] == "pipeline"
        # clearing goes back to auto
        w.clear_person()
        assert w._person_sel is None and "auto" in w.person_label.text()
        item2 = BatchItem(video=str(SYNTH), out_bvh=str(tmp_path / "out2.bvh"),
                          settings=w.collect_settings(), person=w._person_sel)
        job2 = json.loads(Path(w._make_job(item2)).read_text(encoding="utf-8"))
        assert job2["person"] is None
    finally:
        w.close()
