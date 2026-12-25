from __future__ import annotations

import numpy as np
import pytest

from mocap.config import load_config, resolve
from mocap.errors import MemoryLimitError, NoPersonError
from mocap.pipeline import make_backend, run_pipeline
from mocap.pose2d.base import FramePose, PoseBackend

MODEL = resolve(load_config(), load_config()["pose2d"]["mediapipe"]["model"])
needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="mediapipe model not downloaded")


class _Stub(PoseBackend):
    """Deterministic backend: every frame has a fixed pose; frame 3 is missing."""

    def __init__(self, **kw):
        self.n = 0

    def detect(self, image_bgr, timestamp=0.0):
        self.n += 1
        J = 24
        if self.n == 3:
            self.last_detected = False
            return FramePose(np.zeros((J, 2), np.float32), np.zeros(J, np.float32), None)
        self.last_detected = True
        k2 = np.arange(2 * J, dtype=np.float32).reshape(J, 2)
        k3 = np.arange(3 * J, dtype=np.float32).reshape(J, 3) * 0.01
        return FramePose(k2, np.ones(J, np.float32), k3)


def _cfg():
    cfg = load_config()
    cfg["tracking"]["hands"]["enabled"] = False  # body-only stub tests
    cfg["output"]["root_motion"] = True
    cfg["video"]["constant_fps"] = None  # keep the fixture's 10 fps timeline
    return cfg


def test_stub_fills_missing_frame_by_repeating_neighbour(gradient_video, monkeypatch):
    monkeypatch.setattr("mocap.pipeline.make_backend", lambda cfg: _Stub())
    r = run_pipeline(gradient_video, _cfg())
    assert r.n_frames == 20
    assert r.detected_frames == 19
    assert len(r.warnings) == 1 and "repeat" in str(r.warnings[0])
    root = r.positions3d[:, 0, :]
    assert np.allclose(root, 0)  # root centred
    # missing frame 2 repeats frame 1
    assert np.allclose(r.positions3d[2], r.positions3d[1])
    # joints keep their relative offsets (applied through the configured
    # world axes: x right, y up (-y), z towards the camera (-z))
    root = np.arange(3, dtype=np.float32) * 0.01
    expected = (np.arange(9, 12, dtype=np.float32) * 0.01) - root
    expected = expected * np.array([1.0, -1.0, -1.0], dtype=np.float32)
    assert np.allclose(r.positions3d[0, 3], expected)


def test_memory_guard_stops_run(gradient_video, monkeypatch):
    monkeypatch.setattr("mocap.pipeline.make_backend", lambda cfg: _Stub())
    cfg = _cfg()
    cfg["bench"]["memory_limit_mb"] = 0.0001
    with pytest.raises(MemoryLimitError):
        run_pipeline(gradient_video, cfg)


def test_missing_model_gives_actionable_error(tmp_path):
    from mocap.errors import MissingModelError
    from mocap.pose2d.mediapipe_backend import MediaPipeBackend

    cfg = load_config()
    with pytest.raises(MissingModelError, match="download_models"):
        MediaPipeBackend(tmp_path / "nope.task", skeleton=cfg["skeleton"])


@needs_model
def test_mediapipe_backend_detects_synthetic_pose(tmp_path):
    """A black silhouette on white must yield a pose (or at least not crash)."""
    import cv2

    img = np.full((240, 320, 3), 255, np.uint8)
    # crude stick figure: head, torso, arms, legs
    cv2.circle(img, (160, 50), 22, (0, 0, 0), -1)
    cv2.rectangle(img, (140, 75), (180, 150), (0, 0, 0), -1)
    cv2.line(img, (140, 90), (100, 140), (0, 0, 0), 10)
    cv2.line(img, (180, 90), (220, 140), (0, 0, 0), 10)
    cv2.line(img, (148, 150), (140, 230), (0, 0, 0), 14)
    cv2.line(img, (172, 150), (180, 230), (0, 0, 0), 14)
    cfg = load_config()
    b = make_backend(cfg)
    try:
        pose = b.detect(img, 0.0)
    finally:
        b.close()
    assert pose.keypoints2d.shape == (24, 2)
    assert pose.confidence.shape == (24,)
    # whether MediaPipe sees the stick figure or not, it must return sane data
    assert pose.confidence.max() >= 0.0
    assert (b.last_detected is False) or np.isfinite(pose.keypoints2d).all()


@needs_model
def test_no_person_on_blank(blank_video):
    with pytest.raises(NoPersonError):
        run_pipeline(blank_video, _cfg())


def test_quality_warning_can_be_created_with_message_only():
    from mocap.errors import QualityWarning

    w = QualityWarning("Camera may be moving: test")
    assert str(w) == "Camera may be moving: test"
    assert w.missing_frames == 0 and w.total_frames == 0
    w2 = QualityWarning("low confidence", missing_frames=3, total_frames=10)
    assert w2.missing_frames == 3 and w2.total_frames == 10


def test_export_bvh_appends_root_motion_warning(gradient_video, tmp_path, monkeypatch):
    """Regression: a root-motion warning (camera may be moving) used to crash
    export_bvh with TypeError (QualityWarning missing keyword-only args)."""
    from types import SimpleNamespace

    from mocap.pipeline import export_bvh

    monkeypatch.setattr("mocap.pipeline.make_backend", lambda cfg: _Stub())
    r = run_pipeline(gradient_video, _cfg())
    fake_rm = SimpleNamespace(
        path=np.zeros((r.n_frames, 3), np.float32),
        report={"warning": "Camera may be moving: apparent body size changes by 14%",
                "drift": 0.14, "root_range_m": [0.0, 0.0, 0.0]},
    )
    monkeypatch.setattr("mocap.rootmotion.estimate_root_motion", lambda *a, **k: fake_rm)
    out = tmp_path / "out.bvh"
    export_bvh(r, _cfg(), out)
    assert out.is_file() and out.stat().st_size > 100
    assert any("Camera may be moving" in str(w) for w in r.warnings)
    # calling again does not duplicate the warning
    export_bvh(r, _cfg(), out)
    assert sum("Camera may be moving" in str(w) for w in r.warnings) == 1


def test_export_bvh_warns_on_limb_flip(gradient_video, tmp_path, monkeypatch):
    """A true local rotation step over rotation_limit_deg in the exported
    BVH (measured 87-176 deg on feet-cropped/occluded clips, previously
    with no warning at all) must surface as a quality warning naming the
    joint and frame."""
    from mocap.pipeline import export_bvh

    monkeypatch.setattr("mocap.pipeline.make_backend", lambda cfg: _Stub())
    r = run_pipeline(gradient_video, _cfg())

    def fake_steps(d):
        steps = np.zeros((r.n_frames, len(d["names"])))
        steps[5, 3] = 170.0
        return steps

    monkeypatch.setattr("mocap.export.bvh.rotation_steps_per_joint", fake_steps)
    export_bvh(r, _cfg(), tmp_path / "out.bvh")
    assert r.rotation_report["max_step_deg"] == 170.0
    assert r.rotation_report["worst_frame"] == 5
    assert r.rotation_report["frames_over_limit"] == 1
    msgs = [str(w) for w in r.warnings]
    assert any("Limb flip suspected" in m and "frame 5" in m for m in msgs), msgs
