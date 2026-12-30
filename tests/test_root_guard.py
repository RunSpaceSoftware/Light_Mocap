"""Root-jitter guard + model root + leaf step cap (2026-12-26).

Annabelle/InstantHMR root path was 11.69 m on a stage dance: the
approximate 2D-scale root wandered in depth.  The backend's own
cam_trans root, robustly cleaned, replaces it; constant-velocity travel
must pass through the cleanup unchanged (moonwalk/synthetic travel is
real and must not be smoothed away).
"""
import numpy as np

from mocap.rootmotion import clean_root_path, model_root_path


def test_clean_root_path_preserves_constant_velocity_travel():
    t = np.arange(270) / 30.0
    path = np.stack([0.8 * t, np.zeros_like(t), -0.3 * t], axis=1)
    out, rep = clean_root_path(path, 30.0)
    # interior: exact; endpoints may bend slightly (filter edges)
    assert np.abs(out[10:-10] - path[10:-10]).max() < 1e-6
    length = np.linalg.norm(np.diff(out, axis=0), axis=1).sum()
    assert abs(length - np.linalg.norm(path[-1] - path[0])) < 0.05
    assert rep["spikes_rejected"] == 0


def test_clean_root_path_rejects_spike():
    path = np.zeros((90, 3))
    path[45, 0] = 0.5  # one-frame 15 m/s spike
    out, rep = clean_root_path(path, 30.0)
    assert rep["spikes_rejected"] >= 1
    assert np.abs(out).max() < 0.05


def test_model_root_path_axes_and_centring():
    rc = np.tile(np.array([0.1, 0.2, 3.0]), (60, 1))
    rc[:, 2] += np.linspace(0, 1.0, 60)  # walks away from camera
    res = model_root_path(rc, 30.0, world_axes=(0, -1, -2))
    assert res is not None
    assert res.report["source"] == "model_cam"
    assert np.allclose(res.path[:, 1], 0.0)
    # world z towards camera: walking away = z decreases, range ~1 m
    assert res.path[5, 2] > res.path[-5, 2]
    assert abs(np.ptp(res.path[:, 2]) - 1.0) < 0.1


def test_model_root_path_low_coverage_falls_back():
    rc = np.full((60, 3), np.nan)
    rc[:10] = [0.0, 0.0, 3.0]
    assert model_root_path(rc, 30.0) is None


def test_leaf_step_cap_bounds_heel_flip():
    from mocap.export.rest import to_standard
    # 3-joint chain pelvis -> ankle -> heel; heel flips 170 deg at f15
    T = 30
    euler = np.zeros((T, 3, 3))
    euler[15:, 2, 0] = np.radians(170.0)
    offsets = np.array([[0, 0, 0], [0, -0.4, 0], [0, -0.05, 0.1]], float)
    out = to_standard(euler, offsets, offsets, [-1, 0, 1],
                      ["pelvis", "l_ankle", "l_heel"])
    from mocap.skeleton.rotations import euler_to_matrix
    R = euler_to_matrix(out, "ZXY")
    dot = np.clip(np.abs(np.einsum("tij,tij->t", R[:-1, 2], R[1:, 2])) , -1, 1)
    # trace-based angle
    rel = np.matmul(np.swapaxes(R[:-1, 2], -1, -2), R[1:, 2])
    ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    assert ang.max() <= 35.5
