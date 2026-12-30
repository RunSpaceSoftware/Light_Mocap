"""Arm depth fusion: foreshortening magnitude, sign DP, guards."""
import numpy as np

from mocap.skeleton.depth_fusion import _sign_dp, fuse_arm_depth

JOINTS = ["pelvis", "l_shoulder", "l_elbow", "l_wrist", "hand_l",
          "r_shoulder", "r_elbow", "r_wrist", "hand_r"]


def _clip(T=60, reach=True):
    """Left arm: in-plane extended, then forearm points at camera (+z).
    Model z is compressed to 30% of truth, as MediaPipe does."""
    pos = np.zeros((T, len(JOINTS), 3))
    kp = np.zeros((T, len(JOINTS), 2))
    conf = np.ones((T, len(JOINTS)))
    idx = {n: i for i, n in enumerate(JOINTS)}
    L1 = L2 = 0.30
    scale = 0.002  # m/px
    for t in range(T):
        f = t / (T - 1)
        # forearm angle from image plane: 0 -> 80 deg (toward camera)
        ang = np.radians(80 * f) if reach else np.zeros(())
        sh = np.array([0.2, 1.4, 0.0])
        el = sh + np.array([L1, 0, 0])
        wr_true = el + L2 * np.array([np.cos(ang), 0, np.sin(ang)])
        wr_model = el + L2 * np.array([np.cos(ang), 0, 0.3 * np.sin(ang)])
        pos[t, idx["l_shoulder"]], pos[t, idx["l_elbow"]] = sh, el
        pos[t, idx["l_wrist"]] = wr_model
        pos[t, idx["hand_l"]] = wr_model + [0.08 * np.cos(ang), 0, 0.3 * 0.08 * np.sin(ang)]
        for name, p in (("l_shoulder", sh), ("l_elbow", el),
                        ("l_wrist", wr_true), ("hand_l", wr_true + [0.08 * np.cos(ang), 0, 0])):
            kp[t, idx[name]] = [p[0] / scale, -p[1] / scale]
        # hand grows as it nears the camera
        kp[t, idx["hand_l"], 0] += 20 * np.sin(ang)
        # right arm static in-plane
        pos[t, idx["r_shoulder"]] = [-0.2, 1.4, 0]
        pos[t, idx["r_elbow"]] = [-0.5, 1.4, 0]
        pos[t, idx["r_wrist"]] = [-0.8, 1.4, 0]
        pos[t, idx["hand_r"]] = [-0.88, 1.4, 0]
        for name in ("r_shoulder", "r_elbow", "r_wrist", "hand_r"):
            p = pos[t, idx[name]]
            kp[t, idx[name]] = [p[0] / scale, -p[1] / scale]
    return pos.astype(np.float32), kp, conf, idx


def test_reaching_wrist_depth_recovered():
    pos, kp, conf, idx = _clip()
    out, rep = fuse_arm_depth(pos, kp, conf, JOINTS, weight=0.75,
                              bone_lengths={"l_elbow": 0.30, "l_wrist": 0.30})
    z_before = pos[-1, idx["l_wrist"], 2] - pos[-1, idx["l_elbow"], 2]
    z_after = out[-1, idx["l_wrist"], 2] - out[-1, idx["l_elbow"], 2]
    truth = 0.30 * np.sin(np.radians(80))
    assert z_before < 0.4 * truth
    assert z_after > 0.65 * truth          # fused toward foreshortening
    assert rep["segments"]["l_wrist"]["calibrated"]
    assert rep["segments"]["l_wrist"]["sign_flips"] <= 1  # no flip-flopping


def test_in_plane_arm_untouched():
    pos, kp, conf, idx = _clip(reach=False)
    out, _ = fuse_arm_depth(pos, kp, conf, JOINTS)
    assert np.max(np.abs(out - pos)) < 0.01


def test_xy_and_other_joints_untouched():
    pos, kp, conf, idx = _clip()
    out, _ = fuse_arm_depth(pos, kp, conf, JOINTS)
    assert np.allclose(out[:, :, :2], pos[:, :, :2])
    assert np.allclose(out[:, idx["pelvis"]], pos[:, idx["pelvis"]])
    assert np.allclose(out[:, idx["r_wrist"]], pos[:, idx["r_wrist"]], atol=0.01)


def test_low_confidence_keeps_model_z():
    pos, kp, conf, idx = _clip()
    conf[:] = 0.0
    out, rep = fuse_arm_depth(pos, kp, conf, JOINTS)
    assert np.allclose(out, pos)
    assert all(s.get("skipped") for s in rep["segments"].values())


def test_sign_dp_no_flip_on_noise_flip_on_sustained():
    ev = np.concatenate([np.ones(30), -0.2 * np.ones(3), np.ones(27)])
    assert (_sign_dp(ev, 1.0) > 0).all()
    ev2 = np.concatenate([np.ones(30), -np.ones(30)])
    s = _sign_dp(ev2, 1.0)
    assert (s[:25] > 0).all() and (s[35:] < 0).all()
    assert np.sum(s[1:] != s[:-1]) == 1


def test_delta_capped():
    pos, kp, conf, idx = _clip()
    kp[:, idx["l_wrist"]] = kp[:, idx["l_elbow"]]  # p=0, max foreshortening
    out, _ = fuse_arm_depth(pos, kp, conf, JOINTS,
                            bone_lengths={"l_wrist": 0.30}, max_delta_m=0.10)
    assert np.max(np.abs(out[:, idx["l_wrist"], 2] - pos[:, idx["l_wrist"], 2])) <= 0.101
