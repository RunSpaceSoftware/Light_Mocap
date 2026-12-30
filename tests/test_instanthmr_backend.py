"""InstantHMR backend: mapping/preprocessing units + config/download wiring.

No model files needed: the ONNX graphs are optional downloads, so these
tests cover the pure helpers and that the default backend is unchanged.
"""
import numpy as np

from mocap.config import load_config
from mocap.model_download import GROUPS, model_entries
from mocap.pose2d.instanthmr_backend import cliff_vector, crop_square, map_mhr70, normalise

JOINTS = load_config()["skeleton"]["joints"]


def test_map_mhr70_shapes_and_derived_spine():
    pts = np.arange(70 * 3, dtype=np.float32).reshape(70, 3)
    out = map_mhr70(pts, JOINTS)
    assert out.shape == (len(JOINTS), 3)
    hips, sh = pts[[9, 10]].mean(0), pts[[5, 6]].mean(0)
    assert np.allclose(out[JOINTS.index("spine")], hips + 0.25 * (sh - hips))
    assert np.allclose(out[JOINTS.index("pelvis")], hips)
    assert np.allclose(out[JOINTS.index("l_wrist")], pts[62])
    assert np.allclose(out[JOINTS.index("hand_l")], pts[[49, 61]].mean(0))


def test_cliff_and_crop_and_normalise():
    box = np.array([100, 50, 300, 450], np.float32)
    cliff = cliff_vector(box, 540, 960, 1000.0)
    assert cliff.shape == (3,) and abs(cliff[2] - 0.4) < 1e-6
    img = np.full((540, 960, 3), 128, np.uint8)
    crop, sq = crop_square(img, box, 288)
    assert crop.shape == (288, 288, 3) and sq[2] == sq[3]
    n = normalise(crop)
    assert n.shape == (3, 288, 288) and np.isfinite(n).all()


def test_default_backend_unchanged_and_download_group():
    cfg = load_config()
    assert cfg["pose2d"]["backend"] == "mediapipe"  # InstantHMR is opt-in only
    assert "medium-commercial" in cfg["pose2d"]["instanthmr"]["model"]
    assert "instanthmr" in GROUPS
    names = [e["name"] for e in model_entries(cfg, only="instanthmr")]
    assert names == ["instanthmr-medium-commercial", "mhr-body"]
