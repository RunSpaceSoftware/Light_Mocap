"""Arm depth fusion: 2D foreshortening + model z + hand size.

Single-camera model z (MediaPipe world landmarks, InstantHMR MHR) is
compressed and flip-prone for a limb pointing at the camera: the arm
reaching forward reads as a short arm hanging in the body plane.  The 2D
projection knows better.  For a bone of rest length L whose projected
(2D) length is p metres, the out-of-plane component must be
sqrt(L^2 - p^2) -- only its sign is ambiguous.  This module fuses that
magnitude into the arm chain (shoulder->elbow->wrist, both sides):

- L: calibration profile bone length when present (tape-measured, e.g.
  a 60 cm arm split into upper/forearm), else the clip p95 of the model
  3D segment length.
- p: 2D pixel length times a per-segment metres-per-pixel scale,
  estimated from the frames where the segment is most extended in 2D
  (there p ~= L, so scale ~= L / px).
- sign: voted per frame from the model z direction and the hand's
  apparent size (wrist->palm 2D length vs its clip median; a hand
  coming at the camera grows), then resolved over time with a
  two-state dynamic program whose switch penalty forbids sign flips
  unless the evidence is sustained.
- blend: dz_fused = (1-w) * dz_model + w * sign * sqrt(L^2-p^2), with
  w scaled by foreshortening strength (1 - p/L): when the bone lies in
  the image plane there is nothing to fuse; when it points at the
  camera the model z is least trustworthy and foreshortening wins.

Only the z of elbow/wrist (and the hand joint, carried with the wrist)
moves; x/y (the detected projection) and every other joint are
untouched, so floor contact / slide / root are unaffected by
construction.  Degenerate frames (low confidence, p >= L, tiny scale)
keep the model z.  Input/output: world axes (x right, y up, z towards
the camera), metres, root-centred per frame.  Provisional: no ground
truth; validated on DOOOOM/moonwalk/annabelle/synthetic (DECISIONS).
"""
from __future__ import annotations

import numpy as np

SEGMENTS = (("l_shoulder", "l_elbow", "hand_l"),
            ("l_elbow", "l_wrist", "hand_l"),
            ("r_shoulder", "r_elbow", "hand_r"),
            ("r_elbow", "r_wrist", "hand_r"))


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(x) < 3:
        return x
    win = min(win | 1, len(x) | 1)
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(win) / win, mode="valid")[:len(x)]


def _sign_dp(evidence: np.ndarray, switch_penalty: float) -> np.ndarray:
    """Two-state (+1/-1) Viterbi: maximise sum(sign*evidence) - penalty*switches."""
    T = len(evidence)
    if T == 0:
        return np.ones(0)
    # cost[state], state 0 = +1, 1 = -1; maximise score
    score = np.array([evidence[0], -evidence[0]])
    back = np.zeros((T, 2), dtype=np.int8)
    for t in range(1, T):
        cand = np.array([[score[0], score[1] - switch_penalty],
                         [score[0] - switch_penalty, score[1]]])  # [to][from]
        back[t] = np.argmax(cand, axis=1)
        score = cand[np.arange(2), back[t]] + np.array([evidence[t], -evidence[t]])
    state = int(np.argmax(score))
    signs = np.empty(T)
    for t in range(T - 1, -1, -1):
        signs[t] = 1.0 if state == 0 else -1.0
        state = int(back[t, state])
    return signs


def fuse_arm_depth(pos3d: np.ndarray, kp2d: np.ndarray, conf: np.ndarray,
                   joints: list[str], bone_lengths: dict | None = None,
                   weight: float = 0.5, max_delta_m: float = 0.30,
                   switch_penalty: float = 1.0, min_conf: float = 0.3,
                   smooth_win: int = 7) -> tuple[np.ndarray, dict]:
    """Return (fused pos3d copy, report).  See module docstring."""
    pos = np.array(pos3d, dtype=np.float64, copy=True)
    kp = np.asarray(kp2d, dtype=np.float64)
    cf = np.asarray(conf, dtype=np.float64)
    idx = {n: i for i, n in enumerate(joints)}
    T = pos.shape[0]
    report: dict = {"segments": {}}
    if T == 0 or kp.shape[0] != T:
        return pos.astype(np.float32), report
    bone_lengths = bone_lengths or {}
    # hand apparent-size signal per side: wrist->palm 2D length / median
    hand_growth: dict[str, np.ndarray] = {}
    for side in ("l", "r"):
        w, h = idx.get(f"{side}_wrist"), idx.get(f"hand_{side}")
        if w is None or h is None:
            hand_growth[side] = np.zeros(T)
            continue
        d = np.linalg.norm(kp[:, h] - kp[:, w], axis=1)
        med = float(np.median(d[d > 1.0])) if (d > 1.0).any() else 1.0
        hand_growth[side] = np.clip(d / max(med, 1e-9) - 1.0, -1.0, 1.0)

    for parent, child, hand in SEGMENTS:
        if parent not in idx or child not in idx:
            continue
        pi, ci = idx[parent], idx[child]
        side = parent[0]
        model_len = np.linalg.norm(pos[:, ci] - pos[:, pi], axis=1)
        L = float(bone_lengths.get(child) or 0.0)
        if L <= 0:
            L = float(np.percentile(model_len, 95)) if T else 0.0
        px = np.linalg.norm(kp[:, ci] - kp[:, pi], axis=1)
        ok = (cf[:, ci] >= min_conf) & (cf[:, pi] >= min_conf) & (px > 2.0)
        if L < 0.05 or ok.sum() < max(5, T // 10):
            report["segments"][child] = {"skipped": True}
            continue
        # metres-per-pixel from the most-extended decile (p ~= L there)
        thr = np.percentile(px[ok], 90)
        ext = ok & (px >= thr)
        scale = L / max(float(np.median(px[ext])), 1e-9)
        p = np.clip(px * scale, 0.0, L)
        fore = np.sqrt(np.maximum(L * L - p * p, 0.0))     # |dz| magnitude
        dz_model = pos[:, ci, 2] - pos[:, pi, 2]
        # sign evidence: model z (normalised by L) + hand growth (wrist
        # segments only; for the upper arm the hand is one joint further
        # but still grows when the whole arm reaches forward)
        ev = np.clip(dz_model / L, -1.0, 1.0) + 0.6 * hand_growth[side]
        ev = np.where(ok, ev, 0.0)
        sign = _sign_dp(_smooth(ev, smooth_win), switch_penalty)
        strength = np.clip(1.0 - p / L, 0.0, 1.0)          # 0 in-plane, 1 at camera
        w = weight * strength
        dz_fused = (1.0 - w) * dz_model + w * sign * fore
        delta = np.where(ok, dz_fused - dz_model, 0.0)
        delta = _smooth(np.clip(delta, -max_delta_m, max_delta_m), smooth_win)
        delta = np.clip(delta, -max_delta_m, max_delta_m)
        pos[:, ci, 2] += delta
        if child.endswith("_elbow"):
            wi = idx[f"{side}_wrist"]
            pos[:, wi, 2] += delta          # carry the rest of the chain
        hi = idx.get(hand)
        if hi is not None:
            pos[:, hi, 2] += delta
        report["segments"][child] = {
            "L_m": round(L, 3), "calibrated": bool(bone_lengths.get(child)),
            "mean_abs_delta_m": round(float(np.mean(np.abs(delta))), 4),
            "max_abs_delta_m": round(float(np.max(np.abs(delta))), 4),
            "sign_flips": int(np.sum(sign[1:] != sign[:-1])),
            "strong_frames": int(np.sum(strength > 0.4)),
        }
    return pos.astype(np.float32), report
