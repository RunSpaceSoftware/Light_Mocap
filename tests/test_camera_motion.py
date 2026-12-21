"""Tests for the camera-motion diagnostic (mocap/camera_motion.py)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from mocap.camera_motion import (apply_camera_warnings, camera_summary,
                                 estimate_camera_motion)
from mocap.errors import QualityWarning

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "samples" / "synthetic_walk.mp4"
REAL = ROOT / "samples" / "real" / "dance_street.mp4"
CFG = {"video": {"max_side": 960, "constant_fps": None},
       "camera_motion": {"work_size": 320, "enabled": True}}


def _tex_bg(w: int = 320, h: int = 240, seed: int = 0) -> np.ndarray:
    """Textured synthetic background with many corners."""
    rng = np.random.default_rng(seed)
    bg = np.full((h, w, 3), 120, np.uint8)
    for _ in range(140):
        x, y = int(rng.integers(0, w - 12)), int(rng.integers(0, h - 12))
        s = int(rng.integers(6, 22))
        col = tuple(int(c) for c in rng.integers(20, 235, 3))
        if rng.random() < 0.5:
            cv2.rectangle(bg, (x, y), (x + s, y + s), col, -1)
        else:
            cv2.circle(bg, (x, y), max(2, s // 2), col, -1)
    return bg


def _write_moving_clip(path: Path, n: int = 60, pan_px: float = 24.0, zoom: float = 1.06,
                       static: bool = False, w: int = 320, h: int = 240, fps: int = 30) -> None:
    """Background with a known pan + zoom (or static when `static`)."""
    bg = _tex_bg(w + 120, h + 120)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert vw.isOpened()
    for i in range(n):
        a = 0.0 if static else i / max(n - 1, 1)
        k = 1.0 + (zoom - 1.0) * a
        M = cv2.getRotationMatrix2D((bg.shape[1] / 2, bg.shape[0] / 2), 0.0, k)
        M[0, 2] += -pan_px * a - (bg.shape[1] - w) / 2
        M[1, 2] += -(bg.shape[0] - h) / 2
        vw.write(cv2.warpAffine(bg, M, (w, h)))
    vw.release()


@pytest.fixture(scope="module")
def moving_clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("cam") / "moving.mp4"
    _write_moving_clip(p, pan_px=24.0, zoom=1.06)
    return p


@pytest.fixture(scope="module")
def static_clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("cam") / "static.mp4"
    _write_moving_clip(p, static=True)
    return p


def test_static_clip_is_static(static_clip):
    cm = estimate_camera_motion(static_clip, CFG, out_shape=(320, 240))
    assert cm["available"]
    assert cm["texture_ok"]
    assert cm["camera_moved"] is False and cm["static"] is True
    assert cm["pan_frac"] < 0.05 and cm["zoom_change"] < 0.04


def test_moving_clip_is_detected(moving_clip):
    cm = estimate_camera_motion(moving_clip, CFG, out_shape=(320, 240))
    assert cm["available"] and cm["texture_ok"]
    assert cm["camera_moved"] is True and cm["static"] is False
    # pan 24 px of 320 = 7.5% of width; zoom 6%
    assert cm["pan_frac"] >= 0.05
    assert cm["zoom_change"] >= 0.04
    # per-frame curves have one entry per frame
    assert len(cm["pan_x_px"]) == cm["frames"] == len(cm["zoom"]) == len(cm["rotation_deg"])


def test_flat_background_is_inconclusive():
    cm = estimate_camera_motion(SYNTH, CFG)
    assert cm["available"]
    assert cm["texture_ok"] is False and cm["inconclusive"] is True
    assert cm["camera_moved"] is False and cm["static"] is False
    assert "inconclusive" in camera_summary(cm)


def test_disabled_and_missing():
    cm = estimate_camera_motion(SYNTH, {"camera_motion": {"enabled": False}})
    assert cm["available"] is False and cm["skipped"] is True
    cm = estimate_camera_motion(ROOT / "does_not_exist.mp4", CFG)
    assert cm["available"] is False and "error" in cm


class _Res:
    def __init__(self):
        self.warnings = [QualityWarning("Camera may be moving: apparent body size changes by 14% over the clip "
                                        "(root motion is approximate and may be wrong)")]
        self.root_motion = {"drift": 0.14}


def test_warning_replaced_when_camera_static():
    res = _Res()
    apply_camera_warnings(res, {"available": True, "inconclusive": False, "camera_moved": False,
                                "pan_frac": 0.039, "zoom_change": 0.004, "rotation_max_deg": 0.38})
    assert len(res.warnings) == 1
    msg = str(res.warnings[0])
    assert "Camera static" in msg and "subject's own motion" in msg and "14%" in msg
    assert res.warnings[0].category == "camera_static"


def test_warning_kept_when_camera_moving():
    res = _Res()
    apply_camera_warnings(res, {"available": True, "inconclusive": False, "camera_moved": True,
                                "pan_frac": 0.14, "zoom_change": 0.063, "rotation_max_deg": 1.9})
    assert len(res.warnings) == 1
    msg = str(res.warnings[0])
    assert "Camera moving" in msg and "14.0%" in msg
    assert res.warnings[0].category == "camera"
    assert "Camera may be moving" not in msg


def test_warning_untouched_when_inconclusive():
    res = _Res()
    before = list(res.warnings)
    apply_camera_warnings(res, {"available": True, "inconclusive": True, "camera_moved": False})
    assert res.warnings == before


def test_summary_text_variants():
    assert "disabled" in camera_summary({"available": False, "skipped": True})
    assert "unavailable" in camera_summary({"available": False, "error": "boom"})
    s = camera_summary({"available": True, "camera_moved": False, "pan_frac": 0.03, "zoom_change": 0.004,
                        "rotation_max_deg": 0.3, "pan_max_px": 16.0, "valid_frames": 100, "frames": 100})
    assert s.startswith("camera static") and "3.0%" in s


@pytest.mark.skipif(not REAL.with_suffix(".kp2d.npz").is_file(),
                    reason="real clip cache (dance_street.kp2d.npz) not present")
def test_real_clip_measured_static():
    """dance_street.mp4: background judged static (0->N matching: <0.5 px, 0.1%)."""
    kpz = np.load(REAL.with_suffix(".kp2d.npz"))
    cm = estimate_camera_motion(REAL, {"video": {"max_side": 960},
                                      "camera_motion": {"enabled": True}},
                                kpz["kp"], kpz["conf"], (540, 960))
    assert cm["available"] and cm["texture_ok"]
    assert cm["camera_moved"] is False, camera_summary(cm)
    assert cm["pan_frac"] < 0.05 and cm["zoom_change"] < 0.04 and cm["rotation_max_deg"] < 1.5
