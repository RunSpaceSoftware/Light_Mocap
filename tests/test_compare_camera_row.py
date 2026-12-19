"""Camera-motion metrics plumbing: compare report row and pipeline metrics."""
from __future__ import annotations

import numpy as np

from mocap.compare import CompareRow, _camera_cell, format_report
from mocap.pipeline import RunResult


def _row(backend: str, cm: dict, m4: dict | None = None) -> CompareRow:
    m = {
        "frames": 10, "fps": 30.0, "resolution": [320, 240], "detected_frames": 10,
        "detection_rate": 1.0, "jitter_2d_raw_pct_body": 0.1, "jitter_2d_clean_pct_body": 0.1,
        "jitter_3d_raw_pct_body": 0.1, "jitter_3d_pct_body": 0.1,
        "bone_length_cv_raw_mean": 0.1, "bone_length_cv_raw_max": 0.2,
        "bone_length_cv_mean": 0.1, "bone_length_cv_max": 0.2,
        "fit_error_cm": 2.0, "stretch_ratio": 1.0, "rotation_max_step_deg": 10.0,
        "rotation_steps_gt_50": 0, "rotation_steps_gt_60": 0, "rotation_steps_gt_90": 0,
        "rotation_frames": 9, "model_load_s": 0.1, "pose_s": 1.0, "decode_wait_s": 0.0,
        "loop_s": 1.0, "wall_s": 1.2, "pose_fps": 10.0, "peak_mb": 100.0,
        "cleanup": {"outlier_joint_frames": 0, "filled_joint_frames": 0, "long_gaps": 0},
        "warnings": [], "camera_motion": cm, "m4": m4 or {},
    }
    return CompareRow(backend=backend, metrics=m)


def test_camera_cell_variants():
    assert _camera_cell({}) == "n/a"
    assert _camera_cell({"available": False, "skipped": True}) == "off"
    assert _camera_cell({"available": False, "error": "x"}) == "unavailable"
    assert "inconclusive" in _camera_cell({"available": True, "inconclusive": True})
    s = _camera_cell({"available": True, "camera_moved": False, "pan_frac": 0.039,
                      "zoom_change": 0.004, "rotation_max_deg": 0.38})
    assert s.startswith("static") and "3.9%" in s


def test_report_has_camera_row():
    cm = {"available": True, "camera_moved": False, "pan_frac": 0.039, "zoom_change": 0.004,
          "rotation_max_deg": 0.38}
    rows = [_row("mediapipe", cm), _row("rtmpose+video", {"available": True, "camera_moved": True,
                                                           "pan_frac": 0.14, "zoom_change": 0.06,
                                                           "rotation_max_deg": 1.9})]
    txt = format_report(rows, "clip.mp4")
    lines = [ln for ln in txt.splitlines() if ln.startswith("| camera motion")]
    assert len(lines) == 1
    assert "static (pan 3.9% w" in lines[0] and "moving (pan 14.0% w" in lines[0]


def test_worker_pipeline_metrics_includes_camera_motion():
    from mocap.gui.worker import pipeline_metrics
    from mocap.pipeline import StageTimes

    res = RunResult(n_frames=2, detected_frames=2, fps=30.0, width=320, height=240, duration=0.07,
                    stage_times=StageTimes(), peak_mb=1.0, keypoints2d=np.zeros((2, 24, 2)),
                    confidence=np.ones((2, 24)), positions3d=np.zeros((2, 24, 3)),
                    warnings=[], detected=np.array([True, True]))
    res.video = "clip.mp4"
    res.camera_motion = {"available": True, "camera_moved": False, "pan_frac": 0.01}
    m = pipeline_metrics(res, "out.bvh", "mediapipe", 1.0)
    assert m["video"] == "clip.mp4"
    assert m["camera_motion"]["camera_moved"] is False


def test_m4_cells_and_report_rows():
    from mocap.compare import _m4_contact_cell, _m4_ground_cell, _m4_limits_cell, _m4_skate_cell

    m4 = {
        "enabled": True,
        "ground": {"floor_shift_m": -0.87, "crouch_max_m": 0.11},
        "contact_frames": [0, 1, 2, 0],
        "antiskate": {
            "enabled": True, "plants": 3, "plant_frames": 8,
            "speed_before_ms": {"median": 0.10, "max": 0.15},
            "speed_after_ms": {"median": 0.0, "max": 0.0},
            "target_speed_ms": 0.02, "meets_target": True,
            "contact_by_point": {"r_toe": 2, "l_toe": 1},
        },
        "limits": {
            "bend_plane_flips_damped": 0,
            "knee_r": {"min_deg": 100.0, "max_deg": 168.0, "clamped_low": 0, "clamped_high": 0},
            "elbow_r": {"min_deg": 40.0, "max_deg": 160.0, "clamped_low": 0, "clamped_high": 0},
            "knee_l": {"min_deg": 100.0, "max_deg": 168.0, "clamped_low": 0, "clamped_high": 0},
            "elbow_l": {"min_deg": 40.0, "max_deg": 160.0, "clamped_low": 0, "clamped_high": 0},
        },
        "upright": {"max_tilt_deg": 22.0, "clamped_frames": 0},
    }
    assert "floor shift -0.87 m" in _m4_ground_cell(m4)
    assert "2 frame(s)" in _m4_contact_cell(m4) and "r_toe 2" in _m4_contact_cell(m4)
    sk = _m4_skate_cell(m4)
    assert "0.100/0.150 -> 0.000/0.000" in sk and "met" in sk and "3 plant(s)" in sk
    lc = _m4_limits_cell(m4)
    assert "r knee 100-168" in lc and "flips damped 0" in lc and "torso tilt max 22.0" in lc
    assert _m4_ground_cell({}) == "n/a"
    assert _m4_ground_cell({"enabled": False}) == "off"
    assert _m4_skate_cell({"enabled": True, "antiskate": {"enabled": True}}) == "no plant frames"
    rows = [_row("mediapipe", {}, m4), _row("rtmpose+video", {}, {"enabled": False})]
    txt = format_report(rows, "clip.mp4")
    for key in ("| M4 ground", "| M4 foot contact", "| M4 anti-skate", "| M4 joint limits"):
        line = [ln for ln in txt.splitlines() if ln.startswith(key)]
        assert len(line) == 1, key
        assert "| off |" in line[0]


def test_worker_pipeline_metrics_includes_m4():
    from mocap.gui.worker import pipeline_metrics
    from mocap.pipeline import StageTimes

    res = RunResult(n_frames=2, detected_frames=2, fps=30.0, width=320, height=240, duration=0.07,
                    stage_times=StageTimes(), peak_mb=1.0, keypoints2d=np.zeros((2, 24, 2)),
                    confidence=np.ones((2, 24)), positions3d=np.zeros((2, 24, 3)),
                    warnings=[], detected=np.array([True, True]))
    res.m4 = {"enabled": True, "contact_frames": [1, 0]}
    m = pipeline_metrics(res, "out.bvh", "mediapipe", 1.0)
    assert m["m4"]["enabled"] is True and m["m4"]["contact_frames"] == [1, 0]
