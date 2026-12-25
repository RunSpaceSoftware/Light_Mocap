"""Wrist / palm orientation fit for tracked hands.

Replaces the free twist-angle fit (`_twist_angles` in hand_fit) with an
anatomically constrained wrist model.  All angles are radians unless a name
ends in `_deg`; frames are world axes, Y-up, +Z towards the camera (subject
facing the camera), metres.

Per frame, from the measured hand frame F (columns: x lateral, y wrist ->
middle MCP, z palm normal out of the palm, `hand_model.hand_frame`) and the
forearm frame G built from the body-pose forearm direction u and the
ANATOMICAL NEUTRAL palm normal (palm facing the body midline, thumb up when
the forearm points forward): z0 = side_sign * cross(upper_arm_dir, u)
blended with the towards-body and down directions for near-straight arms.
The neutral reference matters: the body-fit wrist roll is a minimal rotation
from the hanging rest forearm, whose "predicted palm" is palm-UP when the
forearm points forward, so palm-down poses measured ~180 deg of twist,
exceeded the anatomical clamp, and flipped to the palm-up branch (the
scary-hands defect of 2026-12-25, together with the inverted palm-normal
sign in hand_model).  Without `upper_dir`/`side` the old predicted-palm
reference is used (unit tests with synthetic frames built on it).

    L = G^T F = Ry(twist) Rx(flex) Rz(dev)   (intrinsic: twist about the
    forearm first, then flexion about the twisted lateral axis, then
    deviation; the old Rz Rx Ry order read pronated wrist extension as
    >100 deg of deviation and clamped it away)

  twist  pronation/supination about the forearm axis, limited to
         +-`max_twist_deg` (90);
  flex   wrist flexion/extension about the lateral axis, +-`max_flex_deg` (80);
  dev    radial (+) / ulnar (-) deviation about the palm-normal axis,
         `-ulnar_deviation_deg` .. `+radial_deviation_deg` (-30 .. +20).

Palm-normal sign ambiguity: `(dev, flex, twist)` and `(dev, flex, twist+180)`
describe the same finger direction with the opposite palm normal (F is flipped
by a 180 deg rotation about its y axis).  For each frame both candidates are
scored by temporal continuity (closest to the previous accepted twist) and the
body prior (back of the hand faces outward from the body -> the palm normal
points towards the body, projected perpendicular to the forearm), with a
penalty for exceeding the anatomical twist range.  The winner is clamped to the
anatomical range; a winner still beyond `max_twist + conflict_margin_deg` is
an orientation OUTLIER (discarded, not clamped), because no candidate is
anatomically plausible.

Low-confidence frames (palm edge-on: |palm normal . camera axis| <
`edge_on_min`; fingers foreshortened: 2D/3D finger chain ratio <
`foreshorten_min`; predicted / faded / blend state: weight < 1; outliers) are
not trusted for orientation: each active run's angles are linearly
interpolated from the confident frames of that run (0 = body-pose wrist when
a run has none), then the twist is median-filtered for outliers
(`median_window`, `median_outlier_deg`), scaled by the state weight, and the
resulting local hand rotation is smoothed in quaternion space (Savitzky-Golay
per active run) and step-capped (`max_step_deg` for the wrist, per-frame cap
`foreshorten_step_deg` on foreshortened frames).

The finger plausibility side (2D curl vs 3D flexion, bend-direction hold on
foreshortened frames) uses `hand_curl_metrics` from the hand tracker; see
`apply_hands` in hand_fit.py.
"""
from __future__ import annotations

import numpy as np

from .hand_model import hand_frame
from .smoothing import align_sign, matrix_from_quat, quat_from_matrix, savgol_quat, slerp

DEFAULTS = {
    "max_twist_deg": 90.0,
    "max_flex_deg": 80.0,
    "radial_deviation_deg": 20.0,
    "ulnar_deviation_deg": 30.0,
    "conflict_margin_deg": 20.0,
    "edge_on_min": 0.25,
    "foreshorten_min": 0.45,
    "median_window": 5,
    "median_outlier_deg": 30.0,
    "max_step_deg": 20.0,
    "prior_weight": 0.35,
    "anatomy_weight": 1.0,
    "smooth_window": 5,
    "smooth_polyorder": 2,
    "foreshorten_step_deg": 12.0,
    "open_chord": 0.85,
    "open_flex_cap_deg": 35.0,
    "hold_alpha": 0.5,
    "jump_outlier_deg": 70.0,
    "flip_penalty_deg": 45.0,
}


def wrist_cfg(hcfg: dict | None) -> dict:
    out = dict(DEFAULTS)
    w = ((hcfg or {}).get("wrist") or {})
    for k in out:
        if k in w:
            out[k] = w[k]
    return out


def decompose_wrist(L: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dev, flex, twist) radians of L = Ry(twist) Rx(flex) Rz(dev),
    vectorised over leading axes of L (..., 3, 3).  Row 1 of L is
    [cos(flex) sin(dev), cos(flex) cos(dev), -sin(flex)]."""
    L = np.asarray(L, dtype=np.float64)
    flex = np.arcsin(np.clip(-L[..., 1, 2], -1.0, 1.0))
    dev = np.arctan2(L[..., 1, 0], L[..., 1, 1])
    # Ry = L @ Rz(-dev) @ Rx(-flex)
    cd, sd = np.cos(-dev), np.sin(-dev)
    cf, sf = np.cos(-flex), np.sin(-flex)
    Rz = np.zeros(L.shape)
    Rz[..., 0, 0], Rz[..., 0, 1] = cd, -sd
    Rz[..., 1, 0], Rz[..., 1, 1] = sd, cd
    Rz[..., 2, 2] = 1.0
    Rx = np.zeros(L.shape)
    Rx[..., 0, 0] = 1.0
    Rx[..., 1, 1], Rx[..., 1, 2] = cf, -sf
    Rx[..., 2, 1], Rx[..., 2, 2] = sf, cf
    Ry = L @ Rz @ Rx
    twist = np.arctan2(Ry[..., 0, 2], Ry[..., 0, 0])
    return dev, flex, twist


def compose_wrist(dev, flex, twist) -> np.ndarray:
    """Ry(twist) Rx(flex) Rz(dev) for scalar or (T,) angles."""
    dev = np.asarray(dev, dtype=np.float64)
    flex = np.asarray(flex, dtype=np.float64)
    twist = np.asarray(twist, dtype=np.float64)
    shp = np.broadcast(dev, flex, twist).shape
    cd, sd = np.cos(dev), np.sin(dev)
    cf, sf = np.cos(flex), np.sin(flex)
    ct, st = np.cos(twist), np.sin(twist)
    Rz = np.zeros(shp + (3, 3))
    Rz[..., 0, 0], Rz[..., 0, 1] = cd, -sd
    Rz[..., 1, 0], Rz[..., 1, 1] = sd, cd
    Rz[..., 2, 2] = 1.0
    Rx = np.zeros(shp + (3, 3))
    Rx[..., 0, 0] = 1.0
    Rx[..., 1, 1], Rx[..., 1, 2] = cf, -sf
    Rx[..., 2, 1], Rx[..., 2, 2] = sf, cf
    Ry = np.zeros(shp + (3, 3))
    Ry[..., 0, 0], Ry[..., 0, 2] = ct, st
    Ry[..., 1, 1] = 1.0
    Ry[..., 2, 0], Ry[..., 2, 2] = -st, ct
    return Ry @ Rx @ Rz


def wrap180(a):
    """Wrap degrees to (-180, 180]."""
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _ang_dist(a, b):
    """Absolute angular distance in degrees (mod 360)."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    idx = np.nonzero(mask)[0]
    if not len(idx):
        return []
    splits = np.nonzero(np.diff(idx) > 1)[0] + 1
    return [r for r in np.split(idx, splits)]


def _interp_runs(vals: np.ndarray, valid: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Interpolate `vals` over each contiguous active run from the valid
    frames inside that run (linear in time; constant at the run ends; 0 when a
    run has no valid frame)."""
    out = np.zeros_like(vals, dtype=np.float64)
    for r in _runs(active):
        v = valid[r]
        if not v.any():
            continue
        idx = r[v]
        out[r] = np.interp(r, idx, vals[idx])
    return out


def _median_outlier(a: np.ndarray, window: int, thresh_deg: float, active: np.ndarray) -> np.ndarray:
    """Replace values differing from the running median by > thresh_deg.

    Exact sliding median over `window` frames restricted to active frames:
    the sorted window is maintained incrementally (bisect in/out), so the cost
    per frame is O(w) instead of a fresh np.median call; the median definition
    (average of the two middle values for even counts) is the same."""
    if window < 3 or len(a) < 3:
        return a
    a = np.asarray(a, dtype=np.float64)
    active = np.asarray(active, dtype=bool)
    w = int(window)
    if w % 2 == 0:
        w += 1
    out = a.copy()
    half = w // 2
    from bisect import bisect_left, insort

    n = len(a)
    act = np.asarray(active, dtype=bool)
    win: list[float] = []

    def _add(i: int) -> None:
        if 0 <= i < n and act[i]:
            insort(win, float(a[i]))

    def _rem(i: int) -> None:
        if 0 <= i < n and act[i]:
            v = float(a[i])
            k = bisect_left(win, v)
            if k < len(win):
                win.pop(k)

    for i in range(0, min(half + 1, n)):
        _add(i)
    for t in range(n):
        if t > 0:
            _rem(t - half - 1)
            _add(t + half)
        if not act[t] or not win:
            continue
        m = len(win)
        if m % 2:
            med = win[m // 2]
        else:
            med = 0.5 * (win[m // 2 - 1] + win[m // 2])
        if abs(a[t] - med) > thresh_deg:
            out[t] = med
    return out


def smooth_angle(a: np.ndarray, window: int, polyorder: int, active: np.ndarray) -> np.ndarray:
    """Savitzky-Golay smoothing of an angle series inside each active run."""
    out = a.copy()
    if window < 3:
        return out
    from scipy.signal import savgol_filter

    for r in _runs(active):
        if len(r) < 3:
            continue
        n = len(r)
        w = min(int(window), n if n % 2 else n - 1)
        if w < 3:
            continue
        p = min(int(polyorder), w - 2)
        out[r] = savgol_filter(a[r], window_length=w, polyorder=max(p, 1), mode="interp")
    return out


def limit_steps(loc: np.ndarray, max_deg) -> np.ndarray:
    """Hard cap on the per-frame local rotation step, vectorised-friendly.
    loc: (T, J, 3, 3); max_deg: scalar, (T,) or (T, J) degrees.  Forward then
    backward SLERP toward the neighbour (same semantics as
    `fit._limit_local_steps`, but the cap may differ per frame and joint)."""
    q = align_sign(quat_from_matrix(loc), 0).copy()
    T = q.shape[0]
    if T < 2:
        return loc
    lim = np.radians(np.asarray(max_deg, dtype=np.float64))
    if lim.ndim == 1:
        lim = lim[:, None]
    for _ in range(2):
        for t in range(1, T):
            dot = np.clip(np.abs(np.sum(q[t] * q[t - 1], axis=-1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot)
            # a pair's step is limited by the tighter of the two frames so a
            # low-cap frame stays low-cap against BOTH neighbours
            l = (np.minimum(lim[t], lim[t - 1]) if lim.ndim > 1 and lim.shape[0] == T else lim)
            over = ang > l + 1e-9
            if not np.any(over):
                continue
            frac = np.where(over, l / np.maximum(ang, 1e-9), 1.0)
            new = slerp(q[t - 1], q[t], frac)
            q[t] = np.where(over[..., None], new, q[t])
        for t in range(T - 2, -1, -1):
            dot = np.clip(np.abs(np.sum(q[t] * q[t + 1], axis=-1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot)
            l = (np.minimum(lim[t], lim[t + 1]) if lim.ndim > 1 and lim.shape[0] == T else lim)
            over = ang > l + 1e-9
            if not np.any(over):
                continue
            frac = np.where(over, l / np.maximum(ang, 1e-9), 1.0)
            new = slerp(q[t + 1], q[t], frac)
            q[t] = np.where(over[..., None], new, q[t])
    return matrix_from_quat(q)


def neutral_palm_normal(u: np.ndarray, side: str, upper_dir: np.ndarray,
                        wrist_pos: np.ndarray, body_center: np.ndarray) -> np.ndarray:
    """Anatomical neutral palm normal for one frame (unit, perpendicular to
    forearm direction u): palm to the midline / thumb up.  Elbow bend-plane
    term (magnitude sin(bend)) dominates when the elbow is bent; towards-body
    (palm to the thigh when hanging) and down (palm down in a T-pose)
    stabilise near-straight arms.  See module docstring for why the neutral
    reference must not be the body-fit wrist roll."""
    ut = np.asarray(u, dtype=np.float64)
    s = 1.0 if side == "l" else -1.0
    a = np.asarray(upper_dir, dtype=np.float64)
    na = float(np.linalg.norm(a))
    a = a / na if na > 1e-9 else ut
    z = 2.0 * s * np.cross(a, ut)
    inward = np.asarray(body_center, dtype=np.float64) - np.asarray(wrist_pos, dtype=np.float64)
    inward = inward - ut * float(np.dot(ut, inward))
    ni = float(np.linalg.norm(inward))
    if ni > 1e-6:
        z = z + 0.5 * inward / ni
    down = np.array([0.0, -1.0, 0.0])
    down = down - ut * float(np.dot(ut, down))
    nd = float(np.linalg.norm(down))
    if nd > 1e-6:
        z = z + 0.25 * down / nd
    z = z - ut * float(np.dot(ut, z))
    nz = float(np.linalg.norm(z))
    if nz < 1e-6:
        z = np.array([0.0, 0.0, 1.0]) - ut * float(ut[2])
        nz = max(float(np.linalg.norm(z)), 1e-9)
    return z / nz


def fit_wrist_series(F_meas: np.ndarray, F_rest: np.ndarray, W_body_wrist: np.ndarray,
                     u: np.ndarray, weight: np.ndarray, detected: np.ndarray,
                     state: np.ndarray, foreshorten: np.ndarray,
                     wrist_pos: np.ndarray, body_center: np.ndarray,
                     hcfg: dict | None = None, side: str | None = None,
                     upper_dir: np.ndarray | None = None) -> dict:
    """Full wrist fit (see module docstring).  Returns:
      psi_deg / phi_deg / delta_deg : final (interpolated, clamped, smoothed)
        anatomical angles in degrees, scaled by the state weight;
      hand_local (T,3,3): local rotation of the hand joint relative to the
        body-fit wrist joint (quaternion-smoothed, step-capped);
      hand_world (T,3,3): W_body_wrist @ hand_local;
      F_used (T,3,3): hand frame of the final orientation
        (hand_world @ F_rest: the hand joint world rotation carries the
        rest hand geometry, which is expressed in the F_rest frame);
      flags: counts + masks (sign_flip_frames, outlier_frames,
        low_conf_frames, edge_on, foreshorten, raw twist etc.)."""
    cfg = wrist_cfg(hcfg)
    scfg = (hcfg or {}).get("smooth", {}) or {}
    T = len(F_meas)
    n_rest = F_rest[:, 2]
    G = np.zeros((T, 3, 3))
    dev = np.zeros(T)
    flex = np.zeros(T)
    twist = np.zeros(T)
    twist_prior = np.zeros(T)
    edge_on = np.zeros(T)
    for t in range(T):
        ut = u[t]
        if upper_dir is not None and side in ("l", "r"):
            z = neutral_palm_normal(ut, side, upper_dir[t], wrist_pos[t],
                                    body_center[t])
        else:
            p0 = W_body_wrist[t] @ n_rest
            z = p0 - ut * float(np.dot(ut, p0))
            nz = float(np.linalg.norm(z))
            if nz < 1e-6:
                z = W_body_wrist[t][:, 0] - ut * float(np.dot(ut, W_body_wrist[t][:, 0]))
                nz = max(float(np.linalg.norm(z)), 1e-9)
            z = z / nz
        x = np.cross(ut, z)
        nx = float(np.linalg.norm(x))
        if nx < 1e-6:
            x = np.cross(ut, np.array([1.0, 0.0, 0.0]))
            nx = max(float(np.linalg.norm(x)), 1e-9)
        x = x / nx
        G[t] = np.column_stack([x, ut, z])
        L = G[t].T @ F_meas[t]
        d_, f_, tw_ = decompose_wrist(L)
        dev[t], flex[t], twist[t] = np.degrees([d_, f_, tw_])
        edge_on[t] = abs(float(F_meas[t][2, 2]))
        # body prior: outward direction from the torso centre to the wrist,
        # projected perpendicular to the forearm, expressed in the G frame
        out = wrist_pos[t] - body_center[t]
        out = out - ut * float(np.dot(ut, out))
        no = float(np.linalg.norm(out))
        if no > 1e-6:
            oG = G[t].T @ (out / no)
            # palm normal should point towards the body -> -out; in G frame
            # the +z axis is (0,0,1), Ry(psi) maps z to (sin psi, 0, cos psi)
            twist_prior[t] = float(np.degrees(np.arctan2(-oG[0], -oG[2])))
        else:
            twist_prior[t] = 0.0
    max_twist = float(cfg["max_twist_deg"])
    conflict = float(cfg["conflict_margin_deg"])
    prior_w = float(cfg["prior_weight"])
    anat_w = float(cfg["anatomy_weight"])

    # ---- palm-normal sign disambiguation --------------------------------
    # Global (Viterbi) choice between twist and twist+180 per active run:
    # greedy previous-frame choice lets one flipped landmark frame trap the
    # wrong branch for tens of frames (measured on DOOOOM f145 -> f146-167
    # palm inverted).  Emission = body prior + anatomy penalty; transition
    # = angular distance between consecutive chosen twists.
    active = np.asarray(weight, dtype=np.float64) > 0.0
    psi_sign = np.full(T, np.nan)
    sign_flip_frames = []
    gap_reset = 10

    flip_penalty = float(cfg.get("flip_penalty_deg", 45.0))

    def _emit(t, c, flipped=False):
        # the measured branch is trusted by default: with the correct
        # palm-normal sign the twist+180 candidate is a mirrored hand, only
        # chosen when continuity/anatomy strongly prefer it (landmark depth
        # flips).  The body prior alone must not flip a measured palm.
        s = prior_w * abs((c - twist_prior[t] + 180.0) % 360.0 - 180.0)
        s += anat_w * max(0.0, abs(c) - max_twist)
        if flipped:
            s += flip_penalty
        return s

    def _dist(a, b):
        return abs((a - b + 180.0) % 360.0 - 180.0)

    runs = []
    cur = []
    for t in range(T):
        if active[t] and (not cur or t - cur[-1] <= gap_reset):
            cur.append(t)
        elif active[t]:
            runs.append(cur)
            cur = [t]
    if cur:
        runs.append(cur)
    for run in runs:
        cands = [(float(wrap180(twist[t])), float(wrap180(twist[t] + 180.0)))
                 for t in run]
        cost = [_emit(run[0], cands[0][0]), _emit(run[0], cands[0][1], True)]
        back = []
        for i in range(1, len(run)):
            new_cost, choice = [], []
            for k in range(2):
                opts = [cost[j] + _dist(cands[i][k], cands[i - 1][j])
                        for j in range(2)]
                j = int(np.argmin(opts))
                new_cost.append(opts[j] + _emit(run[i], cands[i][k], k == 1))
                choice.append(j)
            back.append(choice)
            cost = new_cost
        k = int(np.argmin(cost))
        chosen = [0] * len(run)
        for i in range(len(run) - 1, -1, -1):
            chosen[i] = k
            if i > 0:
                k = back[i - 1][k]
        for i, t in enumerate(run):
            psi_sign[t] = cands[i][chosen[i]]
            if i > 0 and _dist(psi_sign[t], psi_sign[run[i - 1]]) > 90.0:
                sign_flip_frames.append(t)

    # orientation jump outliers: measured frame far from BOTH neighbours
    # while the neighbours agree with each other (single-frame landmark
    # depth flip); excluded from the confident set and interpolated over
    jump_outlier = np.zeros(T, dtype=bool)
    jump_deg = float(cfg.get("jump_outlier_deg", 70.0))
    if T >= 3 and jump_deg > 0:
        def _f_ang(a, b):
            rel = F_meas[a].T @ F_meas[b]
            return float(np.degrees(np.arccos(np.clip(
                (np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))
        for t in range(1, T - 1):
            if active[t] and active[t - 1] and active[t + 1]:
                if (_f_ang(t, t - 1) > jump_deg and _f_ang(t, t + 1) > jump_deg
                        and _f_ang(t - 1, t + 1) < jump_deg):
                    jump_outlier[t] = True

    # ---- validity mask ------------------------------------------------------
    low_edge = edge_on < float(cfg["edge_on_min"])
    low_fore = np.asarray(foreshorten, dtype=np.float64) < float(cfg["foreshorten_min"])
    confident_state = np.asarray(detected, dtype=bool) & (np.asarray(weight) >= 0.99)
    raw_outlier = active & (np.abs(psi_sign) > max_twist + conflict)
    valid = (confident_state & ~low_edge & ~low_fore & ~raw_outlier
             & ~jump_outlier & np.isfinite(psi_sign))

    psi_f = np.where(active, np.nan_to_num(psi_sign), 0.0)
    # deviation sign mirrors per side: in the G frame radial (thumb-side)
    # deviation is +dev for the left hand and -dev for the right (the G
    # x axis points pinky-side left, thumb-side right at neutral)
    if side == "r":
        dev_lo, dev_hi = -float(cfg["radial_deviation_deg"]), float(cfg["ulnar_deviation_deg"])
    else:
        dev_lo, dev_hi = -float(cfg["ulnar_deviation_deg"]), float(cfg["radial_deviation_deg"])
    dev_f = np.where(active, np.clip(dev, dev_lo, dev_hi), 0.0)
    flex_f = np.where(active, np.clip(flex, -float(cfg["max_flex_deg"]),
                                      float(cfg["max_flex_deg"])), 0.0)
    # angles of non-confident frames are interpolated from confident frames
    # within each active run (0 = body-pose wrist orientation)
    psi_i = _interp_runs(psi_f, valid, active)
    dev_i = _interp_runs(dev_f, valid, active)
    flex_i = _interp_runs(flex_f, valid, active)
    # twist median filter for remaining outliers
    psi_i = _median_outlier(psi_i, int(cfg["median_window"]), float(cfg["median_outlier_deg"]), active)
    psi_i = np.clip(psi_i, -max_twist, max_twist)
    # scale by state weight (blend/predict/fade move towards the body pose)
    w = np.clip(np.asarray(weight, dtype=np.float64), 0.0, 1.0)
    psi_s = psi_i * w
    dev_s = dev_i * w
    flex_s = flex_i * w
    # angle smoothing (Savitzky-Golay per active run) and step cap
    win = int(cfg["smooth_window"] or scfg.get("window", 5))
    poly = int(cfg["smooth_polyorder"] or scfg.get("polyorder", 2))
    psi_s = smooth_angle(psi_s, win, poly, active)
    dev_s = smooth_angle(dev_s, win, poly, active)
    flex_s = smooth_angle(flex_s, win, poly, active)
    max_step = float(cfg["max_step_deg"])
    for arr in (psi_s, dev_s, flex_s):
        arr[:] = _cap_angle_steps(arr, max_step, active)
    # hand rotation for every frame: G @ Ry(psi) Rx(flex) Rz(dev) @ F_rest^T
    R_hand = np.zeros((T, 3, 3))
    for t in range(T):
        L = compose_wrist(np.radians(dev_s[t]), np.radians(flex_s[t]), np.radians(psi_s[t]))
        R_hand[t] = G[t] @ L @ F_rest.T
    hand_local = np.matmul(np.swapaxes(W_body_wrist, -1, -2), R_hand)
    # quaternion-space smoothing of the local hand rotation in active runs
    q = quat_from_matrix(hand_local)
    for r in _runs(active):
        if len(r) < 3:
            continue
        n = len(r)
        ww = min(win, n if n % 2 else n - 1)
        if ww < 3:
            continue
        pp = max(1, min(poly, ww - 2))
        q[r] = savgol_quat(q[r], window=ww, polyorder=pp)
    hand_local = matrix_from_quat(q)
    # step cap in quaternion space (per-frame cap, tighter when foreshortened)
    fore_mask = (np.asarray(foreshorten, dtype=np.float64) < float(cfg["foreshorten_min"]))
    cap = np.full(T, max_step)
    cap[fore_mask] = min(max_step, float(cfg["foreshorten_step_deg"]))
    hand_local = limit_steps(hand_local, cap)
    hand_world = np.matmul(W_body_wrist, hand_local)
    F_used = np.matmul(hand_world, F_rest)
    # final twist used by the 24-joint (no fingers) mode: twist about the
    # forearm from the final local hand rotation projected on the forearm axis
    return {
        "psi_deg": psi_s, "phi_deg": flex_s, "delta_deg": dev_s,
        "hand_local": hand_local, "hand_world": hand_world, "F_used": F_used,
        "flags": {
            "active_frames": int(active.sum()),
            "valid_orientation_frames": int(valid.sum()),
            "low_edge_on_frames": int((active & low_edge).sum()),
            "low_foreshorten_frames": int((active & low_fore).sum()),
            "outlier_frames": int(raw_outlier.sum()),
            "sign_flip_frames": len(sign_flip_frames),
            "sign_flip_frame_list": [int(t) for t in sign_flip_frames],
            "raw_twist_out_of_range_frames": int((active & (np.abs(twist) > max_twist)).sum()),
            "twist_clamped_frames": int((active & (np.abs(psi_sign) > max_twist) & (np.abs(psi_sign) <= max_twist + conflict)).sum()),
            "flex_clamped_frames": int((active & (np.abs(flex) > float(cfg["max_flex_deg"]))).sum()),
            "dev_clamped_frames": int((active & ((dev < dev_lo) | (dev > dev_hi))).sum()),
            "raw_twist_max_abs_deg": float(np.max(np.abs(twist[active]))) if active.any() else 0.0,
            "final_twist_max_abs_deg": float(np.max(np.abs(psi_s))) if T else 0.0,
            "edge_on_min": float(cfg["edge_on_min"]),
            "foreshorten_min": float(cfg["foreshorten_min"]),
            "max_step_deg": max_step,
            "foreshorten_step_deg": float(cfg["foreshorten_step_deg"]),
        },
    }


def finger_foreshorten(pts2d: np.ndarray, world_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame 2D/3D finger foreshortening ratio for one hand.

    raw[t] = mean 2D chain length (px) / mean 3D chain length (m) over the four
    fingers (index, middle, ring, pinky).  To make the ratio independent of
    camera distance and image scale, the expected px-per-metre scale k[t] is
    estimated from the hand itself: k = max over palm segments (wrist to each
    MCP, palm width 5-17, MCP row) of (2D length / 3D length).  Foreshortening
    only ever shrinks a segment's image length, so the largest palm segment is
    the best available estimate of an in-image-plane scale; it is in-plane,
    for example, when the palm faces the camera and the fingers point at it.
    ratio[t] = raw[t] / k[t]  (1.0 = fingers in the image plane; fingers along
    the view axis give a small ratio, < 0.45 is flagged low-confidence).
    Degenerate frames return 1.0.  Returns (ratio (T,), raw (T,))."""
    from .hand_model import FINGER_LANDMARKS

    palm_pairs = [(0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17), (5, 17)]
    T = world_rel.shape[0]
    raw = np.ones(T)
    ratio = np.ones(T)
    for t in range(T):
        w = world_rel[t]
        p = pts2d[t]
        if not (np.isfinite(w).all() and np.isfinite(p).all()):
            raw[t] = np.nan
            ratio[t] = 1.0
            continue
        k = 0.0
        for a, b in palm_pairs:
            d3 = float(np.linalg.norm(w[b] - w[a]))
            if d3 > 1e-6:
                k = max(k, float(np.linalg.norm(p[b] - p[a])) / d3)
        num = 0.0
        den = 0.0
        for f in ("index", "middle", "ring", "pinky"):
            lms = FINGER_LANDMARKS[f]
            seg3 = sum(float(np.linalg.norm(w[b] - w[a])) for a, b in zip(lms[:-1], lms[1:]))
            seg2 = sum(float(np.linalg.norm(p[b] - p[a])) for a, b in zip(lms[:-1], lms[1:]))
            num += seg2
            den += seg3
        if den <= 1e-9:
            continue
        r = num / den
        raw[t] = r
        if k > 1e-9:
            ratio[t] = float(np.clip(r / k, 0.0, 1.5))
    return ratio, raw


def _cap_angle_steps(a: np.ndarray, max_step: float, active: np.ndarray) -> np.ndarray:
    """Clamp frame-to-frame steps of a 1D angle series to max_step deg
    (forward then backward pass, only where both frames are active)."""
    out = a.copy()
    T = len(out)
    for t in range(1, T):
        if active[t] and active[t - 1]:
            d = out[t] - out[t - 1]
            if abs(d) > max_step:
                out[t] = out[t - 1] + np.sign(d) * max_step
    for t in range(T - 2, -1, -1):
        if active[t] and active[t + 1]:
            d = out[t] - out[t + 1]
            if abs(d) > max_step:
                out[t] = out[t + 1] + np.sign(d) * max_step
    return out
