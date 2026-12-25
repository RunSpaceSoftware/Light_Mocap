"""One-time calibration intake: profile build/validation, fit overrides,
no-profile regression (previous behaviour unchanged)."""
import numpy as np
import pytest

from mocap.calibration import (CalibrationError, apply_profile, bone_length_overrides,
                               build_profile, load_profile, save_profile,
                               validate_measurements)
from mocap.config import load_config
from mocap.skeleton.definition import from_config
from mocap.skeleton.fit import fit_rotations

CFG = load_config()
JOINTS = list(CFG["skeleton"]["joints"])
PARENTS = [JOINTS.index(CFG["skeleton"]["parents"][j])
           if CFG["skeleton"]["parents"][j] != -1 else -1 for j in JOINTS]
IDX = {n: i for i, n in enumerate(JOINTS)}
MEAS = {"height_cm": 180.0, "arm_cm": 62.0, "leg_cm": 92.0, "finger_cm": 9.0}


def apose(T=90, height=1.80, arm=0.62, leg=0.92, noise=0.001, seed=0):
    """Synthetic held A-pose, Y-up, pelvis at origin.  Known proportions:
    thigh=shin=leg/2, upper=forearm=arm/2, arms 45 deg from torso-down."""
    rng = np.random.default_rng(seed)
    P = np.zeros((T, len(JOINTS), 3))
    pelvis_h = leg + 0.08                      # ankle height 8 cm
    top = height - pelvis_h                    # head_top above pelvis
    def put(name, x, y, z=0.0):
        P[:, IDX[name]] = (x, y, z)
    put("pelvis", 0, 0)
    put("spine", 0, 0.12); put("thorax", 0, 0.42); put("neck", 0, 0.55)
    put("head", 0, top - 0.12); put("head_top", 0, top)
    for side, s in (("l", 1), ("r", -1)):
        put(f"{side}_shoulder", s * 0.21, 0.50)
        d = np.array([s * np.sin(np.radians(45)), -np.cos(np.radians(45)), 0])
        elbow = np.array([s * 0.21, 0.50, 0]) + d * (arm / 2)
        wrist = elbow + d * (arm / 2)
        P[:, IDX[f"{side}_elbow"]] = elbow
        P[:, IDX[f"{side}_wrist"]] = wrist
        P[:, IDX[f"hand_{side}"]] = wrist + d * 0.08
        put(f"{side}_hip", s * 0.10, -0.02)
        put(f"{side}_knee", s * 0.11, -0.02 - leg / 2)
        put(f"{side}_ankle", s * 0.11, -0.02 - leg)
        put(f"{side}_heel", s * 0.11, -pelvis_h, -0.05)
        put(f"{side}_toe", s * 0.11, -pelvis_h, 0.16)
    return P + rng.normal(0, noise, P.shape)


def test_measurements_validation():
    m = validate_measurements(MEAS)
    assert m["height_cm"] == pytest.approx(1.80)
    with pytest.raises(CalibrationError, match="missing measurement finger_cm"):
        validate_measurements({"height_cm": 180, "arm_cm": 62, "leg_cm": 92})
    with pytest.raises(CalibrationError, match="outside the plausible range"):
        validate_measurements({**MEAS, "height_cm": 1.8})  # metres, not cm
    with pytest.raises(CalibrationError, match="re-measure"):
        validate_measurements({**MEAS, "upper_arm_cm": 20, "forearm_cm": 20})


def test_build_profile_recovers_proportions():
    prof = build_profile(apose(), JOINTS, PARENTS, MEAS, name="test")
    d = prof["derived"]
    assert d["height_m"] == pytest.approx(1.80)
    assert d["shoulder_width_m"] == pytest.approx(0.42, abs=0.01)
    assert d["hip_width_m"] == pytest.approx(0.20, abs=0.01)
    assert d["pelvis_height_m"] == pytest.approx(1.00, abs=0.01)
    bl = d["bone_lengths_m"]
    assert bl["l_elbow"] + bl["l_wrist"] == pytest.approx(0.62, abs=0.005)
    assert bl["l_knee"] + bl["l_ankle"] == pytest.approx(0.92, abs=0.005)
    assert prof["quality"]["good_frac"] > 0.9


def test_build_profile_scales_detector_bias():
    # detector reports a 1.62 m person (10% small); measured 1.80 m must win
    prof = build_profile(apose(height=1.62, arm=0.558, leg=0.828),
                         JOINTS, PARENTS, MEAS)
    assert prof["derived"]["scale_applied"] == pytest.approx(1.80 / 1.62, rel=0.02)
    bl = prof["derived"]["bone_lengths_m"]
    assert bl["l_knee"] + bl["l_ankle"] == pytest.approx(0.92, abs=0.005)


def test_bad_apose_rejected_with_guidance():
    P = apose()
    P[:, IDX["l_elbow"]] = P[:, IDX["l_shoulder"]] + (0, -0.31, 0)  # arm down
    P[:, IDX["l_wrist"]] = P[:, IDX["l_elbow"]] + (0, -0.31, 0)
    with pytest.raises(CalibrationError, match="A-pose"):
        build_profile(P, JOINTS, PARENTS, MEAS)
    with pytest.raises(CalibrationError, match="too short"):
        build_profile(apose(T=10), JOINTS, PARENTS, MEAS)
    conf = np.full((90, len(JOINTS)), 0.1)
    with pytest.raises(CalibrationError, match="not clearly visible"):
        build_profile(apose(), JOINTS, PARENTS, MEAS, confidence=conf)


def test_profile_roundtrip_and_apply(tmp_path):
    prof = build_profile(apose(), JOINTS, PARENTS, MEAS)
    path = save_profile(prof, tmp_path / "p.json")
    loaded = load_profile(path)
    cfg = apply_profile(load_config(), loaded)
    assert cfg["pose2d"]["rtmpose"]["body_height_m"] == pytest.approx(1.80)
    assert cfg["root_motion"]["body_height_m"] == pytest.approx(1.80)
    assert cfg["calibration"]["finger_m"] == pytest.approx(0.09)
    assert bone_length_overrides(loaded)["l_knee"] == pytest.approx(0.46, abs=0.01)
    with pytest.raises(CalibrationError, match="not found"):
        load_profile(tmp_path / "nope.json")


def test_fit_overrides_and_no_profile_regression():
    skel = from_config(CFG["skeleton"])
    P = apose(T=30)
    base = fit_rotations(P, skel)
    again = fit_rotations(P, skel, bone_lengths=None)
    assert np.allclose(base.offsets, again.offsets)  # no profile = unchanged
    prof = build_profile(apose(), JOINTS, PARENTS,
                         {**MEAS, "leg_cm": 80.0, "arm_cm": 50.0})
    cal = fit_rotations(P, skel, bone_lengths=bone_length_overrides(prof))
    off = {n: np.linalg.norm(cal.offsets[IDX[n]]) for n in JOINTS}
    assert off["l_knee"] + off["l_ankle"] == pytest.approx(0.80, abs=0.005)
    assert off["l_elbow"] + off["l_wrist"] == pytest.approx(0.50, abs=0.005)


def test_measurements_only_profile():
    from mocap.calibration import build_measurements_only_profile
    prof = build_measurements_only_profile(MEAS, name="interim")
    assert prof["source"] == "measurements_only"
    d = prof["derived"]
    assert d["height_m"] == pytest.approx(1.80)
    assert d["finger_m"] == pytest.approx(0.09)
    # A-pose-derived fields stay unset, not guessed
    assert d["shoulder_width_m"] is None and d["pelvis_height_m"] is None
    bl = d["bone_lengths_m"]
    # only arm/leg segments overridden; torso/head/widths stay clip-estimated
    assert set(bl) == {"l_elbow", "l_wrist", "r_elbow", "r_wrist",
                       "l_knee", "l_ankle", "r_knee", "r_ankle"}
    assert bl["l_elbow"] + bl["l_wrist"] == pytest.approx(0.62)
    assert bl["l_knee"] + bl["l_ankle"] == pytest.approx(0.92)
    assert bl["l_elbow"] > bl["l_wrist"]  # upper arm is the longer segment
    # explicit segment measurements win over the ratio split
    prof2 = build_measurements_only_profile(
        {**MEAS, "upper_arm_cm": 30.0, "forearm_cm": 32.0,
         "thigh_cm": 50.0, "shin_cm": 42.0})
    bl2 = prof2["derived"]["bone_lengths_m"]
    assert bl2["l_elbow"] == pytest.approx(0.30)
    assert bl2["l_ankle"] == pytest.approx(0.42)
    # applies like a full profile (height + finger + overrides)
    cfg = apply_profile(load_config(), prof)
    assert cfg["root_motion"]["body_height_m"] == pytest.approx(1.80)
    assert cfg["calibration"]["finger_m"] == pytest.approx(0.09)
    with pytest.raises(CalibrationError, match="missing measurement"):
        build_measurements_only_profile({"height_cm": 180})


def test_photo_profile_single_and_multi():
    # one photo = one detection; no held-pose stability requirement
    prof = build_profile(apose(T=1, noise=0.0), JOINTS, PARENTS, MEAS,
                         source_type="photo", source_files=["me.jpg"])
    assert prof["source"] == "photo" and prof["source_files"] == ["me.jpg"]
    assert prof["quality"]["single_detection_risk"] is True
    assert prof["derived"]["shoulder_width_m"] == pytest.approx(0.42, abs=0.01)
    # three photos medianed; one bad (arm down) is dropped, not fatal
    good1, good2 = apose(T=1, noise=0.0), apose(T=1, noise=0.002, seed=3)
    bad = apose(T=1, noise=0.0)
    bad[:, IDX["l_elbow"]] = bad[:, IDX["l_shoulder"]] + (0, -0.31, 0)
    bad[:, IDX["l_wrist"]] = bad[:, IDX["l_elbow"]] + (0, -0.31, 0)
    prof3 = build_profile(np.concatenate([good1, bad, good2]), JOINTS, PARENTS,
                          MEAS, source_type="photos",
                          source_files=["a.jpg", "b.jpg", "c.jpg"])
    assert prof3["source"] == "photos"
    assert prof3["quality"]["good_frames"] == 2
    assert prof3["derived"]["bone_lengths_m"]["l_knee"] == pytest.approx(0.46, abs=0.01)
    # single bad photo rejected with re-take guidance
    with pytest.raises(CalibrationError, match="re-take"):
        build_profile(bad, JOINTS, PARENTS, MEAS, source_type="photo")
    conf = np.full((1, len(JOINTS)), 0.1)
    with pytest.raises(CalibrationError, match="not clearly visible"):
        build_profile(apose(T=1), JOINTS, PARENTS, MEAS, confidence=conf,
                       source_type="photo")


def test_classify_inputs():
    from mocap.calibration import classify_inputs
    assert classify_inputs(["a.jpg"]) == "photo"
    assert classify_inputs(["a.JPG", "b.png", "c.webp"]) == "photos"
    assert classify_inputs(["a.mp4"]) == "video"
    with pytest.raises(CalibrationError, match="not a mix"):
        classify_inputs(["a.jpg", "b.mp4"])
    with pytest.raises(CalibrationError, match="unsupported"):
        classify_inputs(["a.gif"])
    with pytest.raises(CalibrationError, match="no calibration"):
        classify_inputs([])


def test_detect_apose_photos_fake_backend(tmp_path, monkeypatch):
    import cv2

    import mocap.calibration as cal
    from mocap.pose2d.base import FramePose

    img = tmp_path / "apose.png"
    cv2.imwrite(str(img), np.full((480, 640, 3), 128, np.uint8))
    P = apose(T=1, noise=0.0)[0]
    cam = P.copy(); cam[:, 1] *= -1; cam[:, 2] *= -1   # to camera space

    class FakeBackend:
        def detect(self, image, ts=0.0):
            return FramePose(keypoints2d=np.zeros((len(JOINTS), 2)),
                             confidence=np.ones(len(JOINTS)),
                             keypoints3d=cam.copy())
        def close(self):
            pass

    monkeypatch.setattr("mocap.pipeline.make_backend", lambda cfg: FakeBackend())
    pos, conf, kp, size = cal.detect_apose_photos([img], load_config())
    assert pos.shape == (1, len(JOINTS), 3) and size == (640, 480)
    assert np.allclose(pos[0], P, atol=1e-9)   # world axes round-trip
    prof = build_profile(pos, JOINTS, PARENTS, MEAS, confidence=conf,
                         source_type="photo", source_files=["apose.png"])
    assert prof["derived"]["height_m"] == pytest.approx(1.80)
    # unreadable / missing image errors say how to fix it
    junk = tmp_path / "junk.jpg"; junk.write_bytes(b"not an image")
    with pytest.raises(CalibrationError, match="could not read"):
        cal.detect_apose_photos([junk], load_config())
    with pytest.raises(CalibrationError, match="not found"):
        cal.detect_apose_photos([tmp_path / "nope.jpg"], load_config())
