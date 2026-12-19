"""M3 temporal 3D lifter (ONNX Runtime / OpenVINO runtime only, no PyTorch).

Two H36M-17 motion models are supported (ONNX graphs exported by the dev
scripts in scripts/dev/, never imported at runtime):

* ``motionbert_lite`` - MotionBERT-Lite (DSTformer, H36M 3D, global-lite),
  ONNX input [1, T, 17, 3] (x, y, conf) with T = 243, output [1, T, 17, 3]
  root-relative 3D in image/camera convention (x right, y down, z away).
  The ONNX graph has a fixed 243-frame window; shorter clips are edge-padded
  (replicate the boundary frames) and longer clips run as overlapping
  243-frame windows.
* ``videopose3d`` - VideoPose3D (3-3-3-3-3, 1024 ch, 243-frame receptive field),
  ONNX input [1, T_in, 17, 2] with T_in = window + 2 * pad (pad = 121, from
  the valid convolutions), output [1, T_out, 17, 3] (same camera axes).

2D input: the native Halpe-26 keypoints of RTMPose mapped with
``halpe_to_h36m`` (MotionBERT's training mapping), or the unified 24-joint
keypoints (``res.keypoints2d``) mapped with ``unified_to_h36m`` when the raw
Halpe-26 stream is not available.  H36M-17 has no feet/hands; those six
joints are attached to the model's ankle/wrist using the pinhole lift's
parent->child offsets, scaled to the model's metric scale (so the fitter
sees one consistent skeleton).

Every window is normalised like MotionBERT's ``crop_scale``: the bounding
box of the seen joints of the window maps to the square [-1, 1] (2D coords
stay in image convention: x right, y DOWN; the confidence column is 1.0 for
seen joints).  Windowed inference uses overlapping windows with cosine
blending on the overlap sides.  The H36M model outputs are already in the
image/camera axis convention (y down, z away) - no axis flip is applied.

The provider order and benchmark/caching live in
``mocap/runtime/provider_bench.py``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .lifting import lift_2d

# H36M-17 joint index -> unified skeleton joint name.
H36M_TO_UNIFIED = {
    0: "pelvis", 1: "r_hip", 2: "r_knee", 3: "r_ankle", 4: "l_hip", 5: "l_knee",
    6: "l_ankle", 7: "spine", 8: "thorax", 9: "head_top", 10: "head",
    11: "l_shoulder", 12: "l_elbow", 13: "l_wrist", 14: "r_shoulder", 15: "r_elbow",
    16: "r_wrist",
}
# unified joints the H36M-17 models do not predict: from the pinhole lift
MISSING_FROM_H36M = ("hand_l", "hand_r", "l_heel", "l_toe", "r_heel", "r_toe")


@dataclass
class LifterResult:
    positions: np.ndarray       # (T, J, 3) backend camera space (x right, y down, z away), metres, root at origin
    report: dict = field(default_factory=dict)


def halpe_to_h36m(kp26: np.ndarray) -> np.ndarray:
    """(T, 26, C) Halpe-26 -> (T, 17, C) H36M-17 (MotionBERT ``halpe2h36m``).

    Halpe-26 order: 0 nose, 1 l_eye, 2 r_eye, 3 l_ear, 4 r_ear, 5 l_shoulder,
    6 r_shoulder, 7 l_elbow, 8 r_elbow, 9 l_wrist, 10 r_wrist, 11 l_hip,
    12 r_hip, 13 l_knee, 14 r_knee, 15 l_ankle, 16 r_ankle, 17 head_top,
    18 neck, 19 hip (mid), 20 r_bigtoe ... 25 l_heel.
    """
    T, V, C = kp26.shape
    y = np.zeros((T, 17, C), dtype=kp26.dtype)
    y[:, 0] = kp26[:, 19]                    # pelvis (Halpe mid-hip)
    y[:, 1] = kp26[:, 12]
    y[:, 2] = kp26[:, 14]
    y[:, 3] = kp26[:, 16]
    y[:, 4] = kp26[:, 11]
    y[:, 5] = kp26[:, 13]
    y[:, 6] = kp26[:, 15]
    y[:, 7] = 0.5 * (kp26[:, 18] + kp26[:, 19])   # spine: mid neck-hip
    y[:, 8] = kp26[:, 18]                    # thorax: neck
    y[:, 9] = kp26[:, 17]                    # head top
    y[:, 10] = kp26[:, 0]                    # head: nose
    y[:, 11] = kp26[:, 5]
    y[:, 12] = kp26[:, 7]
    y[:, 13] = kp26[:, 9]
    y[:, 14] = kp26[:, 6]
    y[:, 15] = kp26[:, 8]
    y[:, 16] = kp26[:, 10]
    return y


def unified_to_h36m(kp_unified: np.ndarray, conf: np.ndarray, joints: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Map unified 24-joint 2D (T, J, 2) -> (T, 17, 2) + (T, 17) confidence."""
    T = kp_unified.shape[0]
    kp17 = np.zeros((T, 17, 2), dtype=np.float64)
    cf17 = np.zeros((T, 17), dtype=np.float64)
    idx = {n: i for i, n in enumerate(joints)}
    for h, name in H36M_TO_UNIFIED.items():
        j = idx.get(name)
        if j is None:
            continue
        kp17[:, h] = kp_unified[:, j]
        cf17[:, h] = conf[:, j]
    return kp17, cf17


def normalize_window(kp17: np.ndarray, cf17: np.ndarray, mode: str = "crop_scale") -> np.ndarray:
    """Normalise a window (T, 17, 2) + (T, 17) conf to model input.

    mode 'crop_scale' (MotionBERT): bounding box of seen joints -> square
    [-1, 1] with a trailing confidence column, shape (T, 17, 3).
    mode 'screen' (VideoPose3D): same crop-scale box, shape (T, 17, 2)."""
    valid = cf17 > 0.3
    if valid.sum() < 4:
        valid = np.ones_like(valid)
    v = kp17[valid]
    xmin, ymin = float(v[:, 0].min()), float(v[:, 1].min())
    xmax, ymax = float(v[:, 0].max()), float(v[:, 1].max())
    scale = max(xmax - xmin, ymax - ymin, 1.0)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    xy = (kp17 - np.array([cx, cy], dtype=np.float64)) / scale * 2.0
    xy = np.clip(xy, -1.5, 1.5).astype(np.float32)
    if mode == "screen":
        return xy
    conf = np.where(valid, 1.0, 0.0).astype(np.float32)[..., None]
    return np.concatenate([xy, conf], axis=-1)


def _windows(T: int, window: int, stride: int) -> list[tuple[int, int]]:
    spans = []
    s = 0
    while True:
        e = min(s + window, T)
        spans.append((s, e))
        if e >= T:
            break
        s += stride
    return spans


def _cosine_weights(n: int, first: bool, last: bool, window: int) -> np.ndarray:
    w = np.ones(n, dtype=np.float32)
    r = max(1, window // 4)
    if not first:
        k = min(r, n)
        w[:k] = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, k, dtype=np.float32))
    if not last:
        k = min(r, n)
        w[-k:] = np.minimum(w[-k:], 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, k, dtype=np.float32)))
    return w


class TemporalLifter:
    """Windowed temporal 2D->3D on ONNX Runtime / OpenVINO runtime sessions."""

    def __init__(self, model_path: str, kind: str = "motionbert_lite",
                 threads: int = 4, provider: str = "auto",
                 window: int | None = None, stride: int | None = None):
        self.model_path = str(model_path)
        self.kind = kind
        self.threads = int(threads or 4)
        if kind not in ("motionbert_lite", "videopose3d"):
            raise ValueError(f"unknown lifter kind '{kind}'")
        from ..runtime.provider_bench import get_session

        self._sess, self.backend, self.provider_used = get_session(
            self.model_path, provider=provider, threads=self.threads, kind=kind)
        self._input = self._sess.get_inputs()[0].name
        self.window = int(window or 243)
        self.stride = int(stride if stride is not None else max(1, self.window // 2))
        self.pad = 0 if kind == "motionbert_lite" else 121
        self.timings = 0.0
        self._last_windows = 0
        self._last_in = None

    # ------------------------------------------------------------------ run
    def _run(self, x: np.ndarray) -> np.ndarray:
        y = self._sess.run(None, {self._input: x.astype(np.float32)})[0]
        return np.asarray(y, dtype=np.float32)

    def infer_h36m(self, kp26: np.ndarray, cf26: np.ndarray) -> tuple[np.ndarray, dict]:
        """kp26: (T, 17, 2) H36M 2D (image convention), cf26: (T, 17).

        Returns (T, 17, 3) in H36M camera/image space (x right, y DOWN,
        z away from camera), root-relative (pelvis at the origin), plus a
        report."""
        t0 = time.perf_counter()
        kp26 = np.asarray(kp26, dtype=np.float64)
        cf26 = np.asarray(cf26, dtype=np.float64)
        T = kp26.shape[0]
        W = self.window
        mode = "crop_scale" if self.kind == "motionbert_lite" else "screen"
        spans = _windows(T, W, max(1, min(self.stride, W - 1)))
        acc = np.zeros((T, 17, 3), dtype=np.float32)
        accw = np.zeros(T, dtype=np.float32)
        for i, (a, b) in enumerate(spans):
            n_out = b - a
            if self.kind == "motionbert_lite":
                idx = np.clip(np.arange(a, a + W), 0, T - 1)
                inp = normalize_window(kp26[idx], cf26[idx], mode)[None]   # [1, W, 17, 3]
                y = self._run(inp)[0]                                       # [W, 17, 3]
                out = y[:n_out]
            else:
                # valid convs: a fixed input window of (W + 2*pad) frames; the
                # last window may be shorter -> shift the window left so it
                # always covers n_in frames (edge-clamped at the clip start).
                n_in = W + 2 * self.pad
                lo = max(0, min(a - self.pad, T - n_in))
                idx = np.clip(np.arange(lo, lo + n_in), 0, T - 1)
                start_out = a - lo
                inp = normalize_window(kp26[idx], cf26[idx], mode)[None]  # [1, n_in, 17, 2]
                y = self._run(inp)
                y = np.asarray(y[0] if y.ndim == 4 else y)
                y = y.reshape(-1, 17, 3)
                out = y[start_out:start_out + n_out]
            w = _cosine_weights(n_out, first=(i == 0), last=(i == len(spans) - 1), window=W)
            acc[a:b] += out * w[:, None, None]
            accw[a:b] += w
        self._last_windows = len(spans)
        self.timings += time.perf_counter() - t0
        report = {"lifter": self.kind, "provider": self.provider_used,
                  "backend": self.backend, "windows": len(spans),
                  "window": W, "input_shape": list(inp.shape)}
        return acc / np.maximum(accw, 1e-6)[:, None, None], report

    # --------------------------------------------------------------- public
    def lift(self, kp2d: np.ndarray, conf: np.ndarray, width: int, height: int,
             parents: list[int], joints: list[str], fov_deg: float = 60.0,
             body_height_m: float = 1.6,
             kp26: np.ndarray | None = None, conf26: np.ndarray | None = None) -> LifterResult:
        """kp2d: (T, J, 2) unified 24-joint keypoints (res.keypoints2d layout).

        kp26/conf26: optional native Halpe-26 2D (T, 26, 2)/(T, 26) before the
        unified mapping; when given they are mapped with halpe_to_h36m exactly
        like MotionBERT's training data (preferred)."""
        t0 = time.perf_counter()
        kp2d = np.asarray(kp2d, dtype=np.float64)
        conf = np.asarray(conf, dtype=np.float64)
        T = kp2d.shape[0]
        J = len(joints)
        # Halpe-26 (native) or unified 24 -> H36M-17 input
        if kp26 is not None and conf26 is not None:
            kp17 = halpe_to_h36m(np.asarray(kp26, dtype=np.float64))
            cf17 = halpe_to_h36m(np.asarray(conf26, dtype=np.float64)[..., None])[..., 0]
        else:
            kp17, cf17 = unified_to_h36m(kp2d, conf, joints)
        pos17, rep = self.infer_h36m(kp17, cf17)
        # H36M model output: x right, y DOWN (image convention), z away from
        # camera - the same backend convention as lift_2d, so no axis flip.
        pos_out = pos17[:, :, [0, 1, 2]].copy()
        # root (pelvis) at the origin
        pos_out -= pos_out[:, :1]
        # map to unified joints
        idx = {n: i for i, n in enumerate(joints)}
        out = np.zeros((T, J, 3), dtype=np.float64)
        for h, name in H36M_TO_UNIFIED.items():
            j = idx.get(name)
            if j is not None:
                out[:, j] = pos_out[:, h]
        # missing joints from the pinhole lift (uses the unified 2D).  The
        # cleaned confidence is 0 for filled gaps, so treat every finite
        # entered keypoint as visible (same as the pinhole path in pipeline).
        lift_conf = np.where(np.isfinite(kp2d).all(axis=2), 1.0, 0.0)
        lift = lift_2d(kp2d, lift_conf, parents, width, height,
                       width=width, height=height,
                       fov_deg=fov_deg, body_height_m=body_height_m)
        # metric scale: match the model pelvis->head_top span to the lift's
        # (crop_scale normalisation removes absolute scale per window)
        ih, ip = idx.get("head_top"), idx.get("pelvis")
        s = 1.0
        if ih is not None and ip is not None:
            mh = np.linalg.norm(out[:, ih] - out[:, ip], axis=1)
            lh = np.linalg.norm(lift[:, ih] - lift[:, ip], axis=1)
            cand = float(np.median(lh / np.maximum(mh, 1e-6)))
            if np.isfinite(cand) and 0.05 < cand < 5.0:
                s = cand
        out *= s
        # attach the missing joints to the model's parent joint (ankle/wrist)
        # using the lift's scaled parent->child offset, so the fitting sees a
        # single consistent skeleton (no jump between model and lift).
        for name in MISSING_FROM_H36M:
            j = idx.get(name)
            if j is None:
                continue
            par = parents[j] if j < len(parents) else -1
            if par is not None and par >= 0:
                out[:, j] = out[:, par] + s * (lift[:, j] - lift[:, par])
            else:
                out[:, j] = lift[:, j] * s
        out -= out[:, :1]
        rep = dict(rep)
        rep["time_s"] = round(time.perf_counter() - t0, 3)
        rep["scale"] = round(float(s), 3)
        return LifterResult(out.astype(np.float32), rep)
