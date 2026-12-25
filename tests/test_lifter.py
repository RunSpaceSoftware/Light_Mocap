"""M3 tests: temporal lifter helpers, windowing, provider selection/fallback,
pipeline fallback when the lifter is unavailable, and licence flags.

Pure functions / fake sessions: no ONNX model inference here (the real
models are exercised by scripts/gui_smoke.py and `mocap compare`)."""
from __future__ import annotations

import numpy as np
import pytest

from mocap.config import load_config
from mocap.pipeline import make_backend, run_pipeline
from mocap.pose2d.base import FramePose, PoseBackend
from mocap.skeleton import lifter as L
from mocap.skeleton.lifter import (
    TemporalLifter,
    _cosine_weights,
    _windows,
    halpe_to_h36m,
    normalize_window,
    unified_to_h36m,
)


# ------------------------------------------------------------- mapping
def test_halpe_to_h36m_mapping():
    T = 3
    kp = np.zeros((T, 26, 2), dtype=np.float32)
    for i in range(26):
        kp[:, i, 0] = i
        kp[:, i, 1] = -i
    out = halpe_to_h36m(kp)
    assert out.shape == (T, 17, 2)
    # H36M order: 0 pelvis, 3 r_ankle, 4 l_hip, 5 l_knee, 6 l_ankle,
    # 7 spine (mid neck-hip), 8 thorax, 9 head_top, 10 head(nose), 11 l_shoulder,
    # 13 l_wrist, 14 r_shoulder, 16 r_wrist
    assert np.allclose(out[:, 0], kp[:, 19])
    assert np.allclose(out[:, 1], kp[:, 12])
    assert np.allclose(out[:, 3], kp[:, 16])
    assert np.allclose(out[:, 4], kp[:, 11])
    assert np.allclose(out[:, 5], kp[:, 13])
    assert np.allclose(out[:, 6], kp[:, 15])
    assert np.allclose(out[:, 7], 0.5 * (kp[:, 18] + kp[:, 19]))
    assert np.allclose(out[:, 8], kp[:, 18])
    assert np.allclose(out[:, 9], kp[:, 17])
    assert np.allclose(out[:, 10], kp[:, 0])
    assert np.allclose(out[:, 11], kp[:, 5])
    assert np.allclose(out[:, 13], kp[:, 9])
    assert np.allclose(out[:, 14], kp[:, 6])
    assert np.allclose(out[:, 16], kp[:, 10])
    # works for a single confidence channel too
    cf = halpe_to_h36m(kp[..., :1])
    assert cf.shape == (T, 17, 1)


def test_unified_to_h36m_uses_joint_names():
    joints = ["pelvis", "r_hip", "r_knee", "r_ankle", "r_hip", "l_knee", "l_ankle",
              "spine", "thorax", "head_top", "head", "l_shoulder", "l_elbow", "l_wrist",
              "r_shoulder", "r_elbow", "r_wrist", "hand_l", "hand_r", "l_heel", "l_toe",
              "r_heel", "r_toe", "extra"]
    T, J = 5, len(joints)
    kp = np.arange(T * J * 2, dtype=np.float64).reshape(T, J, 2)
    conf = np.ones((T, J))
    kp17, cf17 = unified_to_h36m(kp, conf, joints)
    assert kp17.shape == (T, 17, 2) and cf17.shape == (T, 17)
    assert np.allclose(kp17[:, 0], kp[:, 0]) and np.allclose(kp17[:, 9], kp[:, 9])
    assert np.allclose(kp17[:, 13], kp[:, 13]) and np.allclose(kp17[:, 16], kp[:, 16])
    assert np.allclose(cf17[:, 13], 1.0)


# --------------------------------------------------------- normalisation
def test_normalize_window_modes():
    kp = np.zeros((2, 17, 2))
    cf = np.ones((2, 17))
    # four joints at the corners of a 100x100 box, the rest in the middle
    kp[:, 0] = [0, 0]
    kp[:, 1] = [100, 0]
    kp[:, 2] = [0, 100]
    kp[:, 3] = [100, 100]
    kp[:, 4:] = [50, 50]
    out3 = normalize_window(kp, cf, "crop_scale")
    assert out3.shape == (2, 17, 3)
    assert out3.dtype == np.float32
    # corners map to +-1, centre to 0, confidence column is 1
    assert np.allclose(out3[:, 0, :2], [-1, -1], atol=1e-5)
    assert np.allclose(out3[:, 3, :2], [1, 1], atol=1e-5)
    assert np.allclose(out3[:, 4, :2], [0, 0], atol=1e-5)
    assert np.allclose(out3[:, :, 2], 1.0)
    out2 = normalize_window(kp, cf, "screen")
    assert out2.shape == (2, 17, 2)
    assert np.allclose(out2, out3[:, :, :2])
    # unseen joints (conf 0) get 0 in the confidence column
    cf2 = cf.copy()
    cf2[:, 5] = 0.0
    out3b = normalize_window(kp, cf2, "crop_scale")
    assert np.allclose(out3b[:, 5, 2], 0.0)
    # all-low confidence falls back to using every joint
    out3c = normalize_window(kp, np.zeros_like(cf), "crop_scale")
    assert np.isfinite(out3c).all() and np.allclose(out3c[:, 0, :2], [-1, -1], atol=1e-5)


# ---------------------------------------------------------------- windows
def test_windows_cover_clip_with_half_overlap():
    spans = _windows(500, 243, 121)
    assert spans[0] == (0, 243)
    assert spans[1] == (121, 364)
    assert spans[-1][1] == 500
    covered = np.zeros(500, dtype=int)
    for a, b in spans:
        assert 0 <= a < b <= 500
        assert b - a <= 243
        covered[a:b] += 1
    assert (covered >= 1).all()
    assert (covered == 2).sum() > 0        # overlap exists
    # short clip: single span covering everything
    assert _windows(50, 243, 121) == [(0, 50)]
    assert _windows(243, 243, 121) == [(0, 243)]


def test_cosine_weights_edges_and_centre():
    w = _cosine_weights(101, first=False, last=False, window=243)
    assert w.shape == (101,)
    assert w[0] < 1e-6 and w[-1] < 1e-6          # blended overlap edges
    assert np.all(w[1:-1] > 0)
    assert np.allclose(w[60:-60], 1.0, atol=1e-6)
    # first/last spans keep full weight at the clip boundary
    wf = _cosine_weights(101, first=True, last=False, window=243)
    assert wf[0] == 1.0 and wf[-1] < 0.01
    wl = _cosine_weights(101, first=False, last=True, window=243)
    assert wl[-1] == 1.0 and wl[0] < 0.01
    # tiny span does not crash
    assert _cosine_weights(3, first=False, last=False, window=243).shape == (3,)


# ------------------------------------------------------ TemporalLifter
class _FakeInput:
    def __init__(self, name="inp"):
        self.name = name


class _FakeSession:
    """Records input feeds and returns a constant 3D pose (or `value` fn)."""

    def __init__(self, kind, value=None):
        self.kind = kind
        self.calls: list[tuple] = []
        self.value = value

    def get_inputs(self):
        return [_FakeInput()]

    def run(self, outputs, feeds):
        x = feeds["inp"]
        self.calls.append(tuple(x.shape))
        T = x.shape[1]
        out_T = 243 if self.kind == "videopose3d" else T
        y = np.zeros((1, out_T, 17, 3), np.float32)
        if self.value is None:
            # constant pose: model-space pelvis->head span = 1 m, y down
            y[0, :, 3] = [0.0, 0.5, 0.0]      # r_ankle 0.5 m below pelvis
            y[0, :, 6] = [0.0, 0.5, 0.0]      # l_ankle 0.5 m below pelvis
            y[0, :, 9] = [0.0, -0.5, 0.0]     # head_top 0.5 m above pelvis
            y[0, :, 10] = [0.0, -0.45, 0.0]
        else:
            y = self.value(x, out_T)
        return [y]


def _fake_lifter(monkeypatch, kind, window, stride, **session_kw):
    fake = _FakeSession(kind, **session_kw)
    monkeypatch.setattr("mocap.runtime.provider_bench.get_session",
                        lambda *a, **k: (fake, "fake", "openvino_gpu"))
    lf = TemporalLifter("dummy.onnx", kind=kind, threads=1, provider="auto",
                        window=window, stride=stride)
    return lf, fake


def _make_kp(T=20, H=400.0):
    kp26 = np.zeros((T, 26, 2), dtype=np.float32)
    # a simple upright figure 400 px tall
    ys = {"nose": 0.1, "neck": 0.2, "hip": 0.55, "r_hip": 0.55, "l_hip": 0.55,
          "r_knee": 0.75, "l_knee": 0.75, "r_ankle": 0.95, "l_ankle": 0.95,
          "r_bigtoe": 0.97, "l_bigtoe": 0.97, "r_heel": 0.96, "l_heel": 0.96,
          "l_shoulder": 0.22, "r_shoulder": 0.22, "l_elbow": 0.35, "r_elbow": 0.35,
          "l_wrist": 0.48, "r_wrist": 0.48, "head_top": 0.02}
    for j in range(26):
        kp26[:, j] = [320.0, H]      # default
    # coordinates in pixels: 320 centre x, y = frac * 600
    px = {
        0: (320, 60), 1: (312, 50), 2: (328, 50), 3: (304, 55), 4: (336, 55),
        5: (275, 130), 6: (365, 130), 7: (250, 210), 8: (390, 210),
        9: (230, 290), 10: (410, 290), 11: (290, 330), 12: (350, 330),
        13: (285, 450), 14: (355, 450), 15: (280, 560), 16: (360, 560),
        17: (320, 20), 18: (320, 110), 19: (320, 340),
        20: (270, 580), 21: (265, 575), 22: (270, 570), 23: (270, 560),
        24: (370, 580), 25: (375, 575),
    }
    for j, (x, y) in px.items():
        kp26[:, j, 0] = x + 5.0 * np.sin(np.arange(T) / 3.0)
        kp26[:, j, 1] = y
    return kp26


def test_motionbert_input_shape_and_windowing(monkeypatch):
    lf, fake = _fake_lifter(monkeypatch, "motionbert_lite", window=8, stride=4)
    kp26 = _make_kp(20)
    kp17 = halpe_to_h36m(kp26)
    cf17 = np.ones((20, 17))
    pos, rep = lf.infer_h36m(kp17, cf17)
    assert pos.shape == (20, 17, 3)
    assert np.isfinite(pos).all()
    # MotionBERT: 3 channels, fixed window = 8 for every window
    assert fake.calls == [(1, 8, 17, 3)] * len(fake.calls)
    assert len(fake.calls) == len(_windows(20, 8, 4))
    assert rep["windows"] == len(fake.calls) and rep["window"] == 8
    assert rep["lifter"] == "motionbert_lite" and rep["provider"] == "openvino_gpu"
    # constant model output -> constant blended output
    assert np.allclose(pos[:, 3], [0.0, 0.5, 0.0], atol=1e-6)
    assert np.allclose(pos[:, 9], [0.0, -0.5, 0.0], atol=1e-6)


def test_videopose3d_input_shape_and_slicing(monkeypatch):
    window, stride = 8, 4
    lf, fake = _fake_lifter(monkeypatch, "videopose3d", window=window, stride=stride)
    T = 20
    kp26 = _make_kp(T)
    pos, rep = lf.infer_h36m(halpe_to_h36m(kp26), np.ones((T, 17)))
    assert pos.shape == (T, 17, 3)
    assert np.isfinite(pos).all()
    n_in = window + 2 * 121
    assert fake.calls and all(c == (1, n_in, 17, 2) for c in fake.calls)
    assert rep["windows"] == len(fake.calls)
    assert np.allclose(pos[:, 3], [0.0, 0.5, 0.0], atol=1e-6)


def test_videopose3d_window_offsets_line_up(monkeypatch):
    """Each output frame must come from the right position of the 243-frame
    model output (a ramp along the output frame index stays monotonic)."""
    window, stride = 8, 4
    T = 12

    def value(x, out_T):
        y = np.zeros((1, out_T, 17, 3), np.float32)
        y[0, :, :, 0] = np.arange(out_T, dtype=np.float32)[:, None]   # frame index
        return y

    lf, fake = _fake_lifter(monkeypatch, "videopose3d", window=window, stride=stride,
                            value=value)
    pos, rep = lf.infer_h36m(np.zeros((T, 17, 2)), np.ones((T, 17)))
    # Every window shifts lo to max(0, min(a - pad, T - n_in)) = 0 here, so
    # start_out = a and out = [a .. b) -> blended x equals the frame index.
    assert np.allclose(pos[:, 0, 0], np.arange(T), atol=1e-4)


def test_lift_scales_and_attaches_missing_joints(monkeypatch):
    """lift() maps H36M-17 into the unified skeleton, scales to metres via the
    pinhole body height and attaches feet/hands to the model's parents."""
    lf, fake = _fake_lifter(monkeypatch, "motionbert_lite", window=8, stride=4)
    T = 12
    kp26 = _make_kp(T)
    sk = load_config()["skeleton"]
    joints = list(sk["joints"])
    parents = [joints.index(sk["parents"][n]) if sk["parents"][n] != -1 else -1
               for n in joints]
    # unified 24 kp from the same stick figure (only used by lift_2d for the
    # feet/hand attachments; the model path uses the Halpe-26 array above)
    pts = {
        "pelvis": (320, 340), "r_hip": (350, 330), "r_knee": (355, 450),
        "r_ankle": (360, 560), "r_heel": (365, 575), "r_toe": (370, 580),
        "l_hip": (290, 330), "l_knee": (285, 450), "l_ankle": (280, 560),
        "l_heel": (275, 575), "l_toe": (270, 580), "spine": (320, 250),
        "thorax": (320, 110), "head_top": (320, 20), "head": (320, 60),
        "l_shoulder": (275, 130), "l_elbow": (250, 210), "l_wrist": (230, 290),
        "r_shoulder": (365, 130), "r_elbow": (390, 210), "r_wrist": (410, 290),
        "hand_l": (225, 300), "hand_r": (415, 300),
    }
    kp2d = np.zeros((T, len(joints), 2), dtype=np.float64)
    for j, name in enumerate(joints):
        x, y = pts.get(name, (320, 340))
        kp2d[:, j, 0] = x
        kp2d[:, j, 1] = y
    conf = np.ones((T, len(joints)))
    res = lf.lift(kp2d, conf, 640, 720, parents, joints,
                  kp26=kp26, conf26=np.ones((T, 26)))
    pos = res.positions
    assert pos.shape == (T, len(joints), 3)
    assert np.isfinite(pos).all()
    assert res.report["lifter"] == "motionbert_lite" and "scale" in res.report
    idx = {n: i for i, n in enumerate(joints)}
    # root at origin
    assert np.allclose(pos[:, idx["pelvis"]], 0.0, atol=1e-6)
    # model is y-down: head above pelvis means smaller y
    assert (pos[:, idx["head_top"], 1] < 0).all()
    assert (pos[:, idx["l_ankle"], 1] > 0).all()
    # metric scale: pelvis -> head_top is ~0.5 m * scale, and feet are attached
    # rigidly to the ankle (constant small bone length, not 1 m jumps)
    d_toe = np.linalg.norm(pos[:, idx["l_toe"]] - pos[:, idx["l_ankle"]], axis=1)
    med = float(np.median(d_toe))
    assert 0.01 < med < 0.35
    d_hand = np.linalg.norm(pos[:, idx["hand_l"]] - pos[:, idx["l_wrist"]], axis=1)
    assert 0.01 < float(np.median(d_hand)) < 0.4
    # report wants json-safe types
    assert isinstance(res.report["scale"], float)


# ---------------------------------------------------- provider fallback
def test_provider_auto_benchmarks_and_picks_fastest(monkeypatch, tmp_path):
    from mocap.runtime import provider_bench as pb

    model = tmp_path / "m.onnx"
    model.write_bytes(b"x" * 16)
    monkeypatch.setattr(pb, "_cache_path", lambda: tmp_path / "cache.json")
    pb._OPEN_SESSIONS.clear()
    calls = []
    times = {"openvino_gpu": 0.030, "openvino_cpu": 0.020, "cpu": 0.010}

    class Fake:
        def __init__(self, cand):
            self.backend = "fake"
            self.device = cand
            self._in = _FakeInput()

        def get_inputs(self):
            return [self._in]

        def run(self, outputs, feeds):
            calls.append(self.device)

    cur = {"cand": None, "t": 0.0}

    def fake_make(path, cand, threads, kind):
        cur["cand"] = cand
        return Fake(cand)

    def clock():
        # virtual time advances by each candidate's cost per call
        cur["t"] += times.get(cur["cand"], 0.0) + 1e-6
        return cur["t"]

    monkeypatch.setattr(pb, "_make_session", fake_make)
    monkeypatch.setattr(pb.time, "perf_counter", clock)
    sess, backend, used = pb.get_session(str(model), provider="auto", threads=2,
                                         kind="motionbert_lite")
    assert used == "cpu"                 # the fastest (fake clock ordered by calls)
    assert backend == "fake"
    # all three candidates were benchmarked in the fresh auto run
    assert {"openvino_gpu", "openvino_cpu", "cpu"} <= set(calls)
    assert (tmp_path / "cache.json").is_file()
    # second call uses the cached choice first and does not re-benchmark all
    pb._OPEN_SESSIONS.clear()
    calls.clear()
    _, _, used2 = pb.get_session(str(model), provider="auto", threads=2,
                                 kind="motionbert_lite")
    assert used2 == "cpu"
    assert set(calls) == {"cpu"}         # cached choice: no other candidate tried


def test_provider_fallback_when_gpu_fails(monkeypatch, tmp_path):
    from mocap.runtime import provider_bench as pb

    model = tmp_path / "m.onnx"
    model.write_bytes(b"x" * 16)
    monkeypatch.setattr(pb, "_cache_path", lambda: tmp_path / "cache.json")
    pb._OPEN_SESSIONS.clear()
    tried = []

    class Fake:
        backend = "onnxruntime"
        device = "cpu"

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, outputs, feeds):
            return []

    def fake_make(path, cand, threads, kind):
        tried.append(cand)
        if cand in ("openvino_gpu", "openvino_cpu"):
            raise RuntimeError(f"{cand} plugin not available")
        if cand == "cpu":
            return Fake()
        raise AssertionError(cand)

    monkeypatch.setattr(pb, "_make_session", fake_make)
    sess, backend, used = pb.get_session(str(model), provider="openvino_gpu",
                                         threads=2, kind="motionbert_lite")
    # request GPU -> falls back to OpenVINO CPU -> falls back to ORT CPU
    assert tried == ["openvino_gpu", "openvino_cpu", "cpu"]
    assert used == "cpu" and backend == "onnxruntime"
    # explicit cpu request never tries openvino
    tried.clear()
    pb._OPEN_SESSIONS.clear()
    _, _, used2 = pb.get_session(str(model), provider="cpu", threads=2,
                                 kind="motionbert_lite")
    assert tried == ["cpu"] and used2 == "cpu"


def test_provider_all_fail_raises_clear_error(monkeypatch, tmp_path):
    from mocap.runtime import provider_bench as pb

    model = tmp_path / "m.onnx"
    model.write_bytes(b"x" * 16)
    monkeypatch.setattr(pb, "_cache_path", lambda: tmp_path / "cache.json")
    pb._OPEN_SESSIONS.clear()
    monkeypatch.setattr(pb, "_make_session",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="no ONNX execution provider"):
        pb.get_session(str(model), provider="auto", threads=2, kind="motionbert_lite")


# ------------------------------------------------ pipeline fallback path
class _Stub2D(PoseBackend):
    """2D-only backend (no keypoints3d) with a static figure."""

    name = "rtmpose"

    def __init__(self, **kw):
        self.n = 0

    def detect(self, image_bgr, timestamp=0.0):
        self.n += 1
        joints = list(load_config()["skeleton"]["joints"])
        J = len(joints)
        k2 = np.zeros((J, 2), np.float32)
        y = np.linspace(40, 200, J, dtype=np.float32)
        k2[:, 0] = 100.0
        k2[:, 1] = y
        k3 = np.zeros((J, 3), np.float32)
        k3[:, 1] = y
        return FramePose(k2, np.ones(J, np.float32), None,
                         raw_keypoints2d=np.zeros((26, 2), np.float32),
                         raw_confidence=np.ones(26, np.float32))


def test_pipeline_falls_back_to_pinhole_when_lifter_missing(gradient_video, monkeypatch):
    cfg = load_config()
    cfg["output"]["root_motion"] = True
    cfg["video"]["constant_fps"] = None
    cfg["tracking"]["hands"]["enabled"] = False  # lifter/body test
    cfg["pose2d"]["backend"] = "rtmpose"
    cfg["pose2d"]["lifter"]["enabled"] = True
    cfg["pose2d"]["lifter"]["kind"] = "motionbert_lite"
    cfg["pose2d"]["lifter"]["model"] = "models/definitely_missing.onnx"
    monkeypatch.setattr("mocap.pipeline.make_backend", lambda cfg, *a, **k: _Stub2D())
    r = run_pipeline(gradient_video, cfg, backend_name="rtmpose_lifter")
    assert r.backend == "rtmpose"            # fell back to the pinhole lift
    assert any("lifter" in str(w) and "pinhole" in str(w) for w in r.warnings)
    assert r.positions3d.shape[0] == 20 and np.isfinite(r.positions3d).all()
    assert r.lifter_report == {}


def test_pipeline_uses_lifter_when_available(gradient_video, monkeypatch, tmp_path):
    cfg = load_config()
    cfg["output"]["root_motion"] = True
    cfg["video"]["constant_fps"] = None
    cfg["tracking"]["hands"]["enabled"] = False  # lifter/body test
    cfg["pose2d"]["backend"] = "rtmpose"
    cfg["pose2d"]["lifter"]["enabled"] = True
    cfg["pose2d"]["lifter"]["kind"] = "motionbert_lite"
    # TemporalLifter is faked below; only the existence check needs a file
    dummy = tmp_path / "motionbert_lite.onnx"
    dummy.write_bytes(b"fake")
    cfg["pose2d"]["lifter"]["model"] = str(dummy)
    monkeypatch.setattr("mocap.pipeline.make_backend", lambda cfg, *a, **k: _Stub2D())

    lf, fake = _fake_lifter(monkeypatch, "motionbert_lite", window=8, stride=4)
    monkeypatch.setattr("mocap.skeleton.lifter.TemporalLifter", lambda *a, **k: lf)
    r = run_pipeline(gradient_video, cfg, backend_name="rtmpose_lifter")
    assert r.backend == "rtmpose+motionbert_lite"
    assert r.lifter_report.get("lifter") == "motionbert_lite"
    assert not any("3D lifter" in str(w) for w in r.warnings)
    assert r.positions3d.shape[0] == 20 and np.isfinite(r.positions3d).all()
    # raw lifted 3D (before 3D cleanup) is kept for compare metrics
    assert r.raw_positions3d is not None and r.raw_positions3d.shape == r.positions3d.shape
    assert fake.calls, "lifter session was not called"


# --------------------------------------------- compare metrics / licences
def test_jitter3d_and_rotation_stats(tmp_path):
    from mocap.compare import jitter3d_score, rotation_step_stats

    n = 30
    still = np.zeros((n, 3, 3))
    still[:, 1, 1] = 0.5
    still[:, 2, 1] = 1.0
    assert jitter3d_score(still) < 1e-9
    rng = np.random.default_rng(2)
    noisy = still + rng.normal(0, 0.02, still.shape)
    assert jitter3d_score(noisy) > 1.0
    assert np.isnan(jitter3d_score(still[:2]))
    # tiny BVH: one root joint, Z rotation steps 10 deg then 20 deg
    bvh = tmp_path / "tiny.bvh"
    bvh.write_text(
        "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n"
        "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
        "  End Site\n  {\n    OFFSET 0 0 10\n  }\n}\nMOTION\n"
        "Frames: 3\nFrame Time: 0.033333\n"
        "0 0 0 0 0 0\n0 0 0 0 0 10\n0 0 0 0 0 30\n",
        encoding="utf-8")
    st = rotation_step_stats(bvh)
    assert st["rotation_frames"] == 3
    assert st["rotation_steps_gt_50"] == 0 and st["rotation_steps_gt_60"] == 0
    assert st["rotation_steps_gt_90"] == 0
    assert st["rotation_max_step_deg"] == pytest.approx(20.0, abs=0.1)
    assert rotation_step_stats(tmp_path / "nope.bvh") == {}


def test_licenses_flag_research_only_models():
    from mocap.licenses import license_entries, license_summary

    entries = {e["name"]: e for e in license_entries()}
    assert entries["MotionBERT-Lite (lifter)"]["research_only"] is True
    assert entries["VideoPose3D (lifter)"]["research_only"] is True
    assert entries["MediaPipe Pose Landmarker"]["research_only"] is False
    s = license_summary()
    assert "RESEARCH ONLY (Human3.6M)" in s and "MotionBERT" in s and "VideoPose3D" in s
    # project licence (owner's decision, Step 9 Part F)
    from mocap.licenses import APP_LICENSE

    assert APP_LICENSE == "Apache-2.0"
    assert "Apache-2.0" in s


def test_project_license_is_apache_2_and_third_party_footage_is_removed():
    """Owner's decision (Step 9 Part F): the project is Apache-2.0 and the
    third-party sample clips / real-footage screenshots are not in the repo."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    lic = (root / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic and "Version 2.0" in lic
    for name in ("walk_6s.mp4", "walk_6s_rot.mov", "walk_18s.mp4", "demo.mp4"):
        assert not (root / "samples" / name).exists(), name
    for name in ("09_compare_real_clip.png", "10_compare_real_highlight.png",
                 "11_compare_real_table.png", "20_gui_quality_m4.png"):
        assert not (root / "docs" / "screenshots" / name).exists(), name
    assert (root / "samples" / "synthetic_walk.mp4").is_file()
    assert "Apache" in (root / "README.md").read_text(encoding="utf-8")
    assert "Apache" in (root / "THIRD_PARTY.md").read_text(encoding="utf-8")
