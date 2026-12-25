"""M4: foot contact, ground plane, anti-skate and joint limits.

Runs on the 3D joint targets (metres, world axes: x right, y up, z towards
the camera, root at the origin) BEFORE the rotation fit.  Everything it
changes is a target position, so the fitter's FK skeleton follows the
adjusted targets and the exported BVH contains the plant / floor.  All
thresholds come from `config.yaml m4.*`.

Pipeline per clip:

1. Ground plane (`apply_ground`): the floor is the `ground.floor_percentile`
   percentile of the per-frame lowest foot point; everything is shifted up by
   that offset so the floor sits at Y = 0.  While at least one foot point is
   near the floor (clearance <= ground.near_floor_m) the whole body is pushed
   down (Y only) so the lowest foot point stays on the floor, up to
   `ground.max_crouch_m` (a controlled crouch is compensated; a foot in the
   air does not pull the body).  Root X/Z are never changed here.
2. Upright check (`apply_upright`): torso tilt is the angle of pelvis ->
   thorax from +Y.  The tilt is limited to `limits.spine.max_tilt_deg` by
   rotating the chain above the pelvis (spine/torso/arms/head) back around
   the pelvis.
3. Joint limits (`apply_joint_limits`): knee and elbow 3D angles are clamped
   to [min_deg, max_deg] (no hyper-extension beyond max_deg: the child joint
   is moved on its sphere around the middle joint, the bend plane is kept
   and all descendants follow so bone lengths stay); a limb bend plane that
   turns more than `limits.max_bend_plane_step_deg` between frames is damped
   (a limb flip).  A clamped leg moves its foot.
4. Contact detection (`detect_contacts`): per foot point (r_heel, r_toe,
   l_heel, l_toe) contact = clearance above the floor <= `contact.height_m`
   AND 3D speed <= `contact.max_speed_ms` (a foot lifting, landing or
   sliding fast is not in contact); measured on the grounded, limited
   targets.
5. Anti-skate (`apply_antiskate`): a run of at least `antiskate.min_run_frames`
   contact frames on a foot point becomes a plant locked at the median
   position of the run.  The horizontal correction needed to hold the
   planted foot points on their lock is taken by the ROOT path (the
   correction is applied to every joint, i.e. the whole body is translated,
   and the exporter adds it to the root translation), so the counter-move of
   a walk comes from the root; where two plants overlap and ask for
   different corrections the residual is left to the leg IK (`_leg_ik`: the
   ankle is moved to the locked foot point, the knee bends in its existing
   bend plane, reach limited to the leg length) and the reported after-speed
   shows what could not be held.  A plant whose needed correction exceeds
   `antiskate.max_reach_m` is released.  The report gives the horizontal
   foot speed on plant frames before and after (`speed_before_ms`,
   `speed_after_ms`); the target is `antiskate.target_speed_ms` = 0.02 m/s
   (`meets_target`).  Anti-skate never changes the vertical root position
   (the ground step owns Y).
"""
from __future__ import annotations

import numpy as np

FOOT_POINTS = {"r": ("r_heel", "r_toe"), "l": ("l_heel", "l_toe")}
FP = [f"{s}_{p}" for s in ("r", "l") for p in ("heel", "toe")]

DEFAULTS = {
    "enabled": True,
    "contact": {"height_m": 0.06, "max_speed_ms": 0.15},
    "ground": {"floor_percentile": 1, "max_crouch_m": 0.15, "near_floor_m": 0.12,
               "crouch_smooth_s": 0.3},
    "antiskate": {"enabled": True, "min_run_frames": 3,
                  "max_reach_m": 0.35, "target_speed_ms": 0.02,
                  "merge_gap_frames": 10, "plan_smooth_frames": 17},
    # extra M4+fit passes on the fitted world positions (pipeline): the
    # first fit's smoothing reintroduces foot slide / floor penetration
    # that the target-space lock had removed, so re-lock and refit.
    "refit_passes": 2,
    # torso/head depth (z, relative to pelvis) is the noisiest axis of a
    # single-camera estimate: slow drift of 20-35 cm on a standing clip
    # while the subject is visibly upright.  A short moving average on
    # the upper-body z only (arms/legs keep their fast depth motion).
    "depth_denoise": {"enabled": True, "window_s": 0.5, "strength": 0.7},
    # stationary root anchoring (inside apply_antiskate): while BOTH feet
    # stay in contact for at least min_both_contact_s the subject is
    # standing still, so the root path is pulled towards its
    # own slow trend (moving average over window_s) and the leg IK keeps
    # the feet locked.  Walking/travelling clips never show a long
    # both-feet contact run, so their root travel is untouched.
    "root_anchor": {"enabled": True, "window_s": 2.0, "strength": 1.0,
                    "min_both_contact_s": 1.0, "ramp_s": 0.5, "include_y": True},
    "limits": {
        "knee": {"min_deg": 15, "max_deg": 175},
        "elbow": {"min_deg": 10, "max_deg": 175},
        "spine": {"max_tilt_deg": 55, "upright_warn_deg": 45},
        "max_bend_plane_step_deg": 70,
    },
    "self_collision": {
        "enabled": False, "passes": 3, "smooth_frames": 3, "margin_m": 0.0,
        "max_push_m": 0.35, "torso_radius_m": 0.13, "head_radius_m": 0.11,
        "arm_radius_m": 0.045, "hand_radius_m": 0.05, "leg_radius_m": 0.07,
    },
}


def _merge(base: dict, over: dict | None) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def cfg_m4(cfg: dict | None) -> dict:
    out = _merge(DEFAULTS, (cfg or {}).get("m4"))
    # nested self_collision block: merge its own keys (deep copy so the
    # caller's config is never mutated)
    sc = dict(DEFAULTS.get("self_collision") or {})
    sc.update((((cfg or {}).get("m4") or {}).get("self_collision") or {}))
    out["self_collision"] = sc
    return out


# ----------------------------------------------------------------- helpers
def _idx(skel_joints) -> dict[str, int]:
    return {n: i for i, n in enumerate(skel_joints)}


def angle_deg(P: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    """3D angle (deg) at joint b in the chain a-b-c, per frame."""
    u = P[:, a] - P[:, b]
    v = P[:, c] - P[:, b]
    cs = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))


def _foot_ids(idx: dict[str, int]) -> dict[str, list[int]]:
    return {s: [idx[n] for n in ns] for s, ns in FOOT_POINTS.items() if all(n in idx for n in ns)}


def _speeds(P: np.ndarray, ids: list[int], fps: float) -> np.ndarray:
    """Horizontal (x/z) speed (m/s) of the given points, per frame (T, len)."""
    T = len(P)
    v = np.zeros((T, len(ids)))
    if T > 1:
        d = np.diff(P[:, ids][:, :, [0, 2]], axis=0) * fps
        v[:-1] = np.linalg.norm(d, axis=2)
        v[-1] = v[-2]
    return v


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Consecutive True runs as inclusive (start, end) pairs."""
    out = []
    start = None
    for i, b in enumerate(mask):
        if b and start is None:
            start = i
        elif not b and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _children_map(parents) -> dict[int, list[int]]:
    ch: dict[int, list[int]] = {}
    for j, p in enumerate(parents):
        if p >= 0:
            ch.setdefault(p, []).append(j)
    return ch


def _descendants(ch: dict[int, list[int]], j: int) -> list[int]:
    out, stack = [], list(ch.get(j, []))
    while stack:
        k = stack.pop()
        out.append(k)
        stack.extend(ch.get(k, []))
    return out


def _rotate_about(axis: np.ndarray, ang: float) -> np.ndarray:
    k = axis / max(float(np.linalg.norm(axis)), 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


# -------------------------------------------------------------- ground plane
def detect_floor(P: np.ndarray, feet: dict[str, list[int]], percentile: float = 1.0) -> float:
    """Ground Y: low percentile of the per-frame lowest foot point."""
    ids = [j for v in feet.values() for j in v]
    if not ids:
        return 0.0
    return float(np.percentile(P[:, ids, 1].min(axis=1), percentile))


def _speeds_xyz(P: np.ndarray, ids: list[int], fps: float) -> np.ndarray:
    """3D speed (m/s) of the given points, per frame (T, len).  Used for
    contact detection: a foot that is lifting or landing fast is not in
    contact even when its horizontal speed is small."""
    T = len(P)
    v = np.zeros((T, len(ids)))
    if T > 1:
        d = np.diff(P[:, ids], axis=0) * fps
        v[:-1] = np.linalg.norm(d, axis=2)
        v[-1] = v[-2]
    return v


def detect_contacts(P: np.ndarray, feet: dict[str, list[int]], floor: float, fps: float,
                    height_m: float = 0.06, max_speed_ms: float = 0.15) -> np.ndarray:
    """(T, P) contact mask for the foot points (columns in FP order): a point
    is in contact when clearance above the floor <= height_m and 3D speed
    <= max_speed_ms."""
    ids = [j for v in feet.values() for j in v]
    if not ids:
        return np.zeros((len(P), 0), bool)
    h = P[:, ids, 1] - floor
    v = _speeds_xyz(P, ids, fps)
    return (h <= height_m) & (v <= max_speed_ms)


def apply_ground(P: np.ndarray, feet: dict[str, list[int]], fps: float, m4: dict) -> tuple[np.ndarray, dict]:
    """Floor -> Y = 0; keep the lowest near-floor foot point on the floor by
    moving the root vertically only (crouch compensation, clamped)."""
    P = P.copy()
    g = m4["ground"]
    floor = detect_floor(P, feet, float(g.get("floor_percentile", 1.0)))
    P[:, :, 1] -= floor
    ids = [j for v in feet.values() for j in v]
    T = len(P)
    rep = {"floor_shift_m": float(floor)}
    if not ids or T == 0:
        return P, rep
    low = P[:, ids, 1].min(axis=1)               # lowest foot point above Y=0
    near = low <= float(g.get("near_floor_m", 0.12))
    max_crouch = float(g.get("max_crouch_m", 0.15))
    corr = np.where(near, -np.clip(low, 0.0, max_crouch), 0.0)
    k = max(int(round(float(g.get("crouch_smooth_s", 0.1)) * fps)), 1)
    if k > 1:
        ker = np.ones(k) / k
        corr = np.convolve(np.pad(corr, (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid")
    dy = np.clip(corr, -max_crouch, 0.0)
    P[:, :, 1] += dy[:, None]
    rep["crouch_max_m"] = float(np.abs(dy).max())
    rep["crouch_frames"] = int((np.abs(dy) > 1e-4).sum())
    return P, rep


DEPTH_DENOISE_JOINTS = ("spine", "thorax", "neck", "head", "head_top",
                        "l_shoulder", "r_shoulder")


def apply_depth_denoise(P: np.ndarray, idx: dict[str, int], fps: float,
                        m4: dict) -> tuple[np.ndarray, dict]:
    """Smooth the depth (z) of the torso/head/shoulders relative to the
    pelvis.  Single-camera depth for the upper body drifts slowly by
    20-35 cm on a standing clip (measured on DOOOOM: head z range
    35 cm, thorax 31 cm, subject visibly upright throughout), which
    reads as the character leaning in/out.  Arms and legs are excluded:
    their depth motion is fast and real (gestures, steps).  Config:
    m4.depth_denoise {enabled, window_s, strength 0..1}; strength 0 or
    enabled false is the old behaviour."""
    cfg = m4.get("depth_denoise") or {}
    if not cfg.get("enabled", True) or len(P) < 3 or "pelvis" not in idx:
        return P, {"enabled": False}
    strength = float(np.clip(cfg.get("strength", 0.7), 0.0, 1.0))
    k = max(int(round(float(cfg.get("window_s", 0.5)) * fps)), 1)
    if strength <= 0.0 or k <= 1:
        return P, {"enabled": False}
    P = P.copy()
    pel = idx["pelvis"]
    ker = np.ones(k) / k
    moved = 0.0
    joints = []
    for name in DEPTH_DENOISE_JOINTS:
        if name not in idx:
            continue
        j = idx[name]
        rel = P[:, j, 2] - P[:, pel, 2]
        sm = np.convolve(np.pad(rel, (k // 2, k - 1 - k // 2), mode="edge"),
                         ker, mode="valid")
        delta = strength * (sm - rel)
        P[:, j, 2] += delta
        moved = max(moved, float(np.abs(delta).max()))
        joints.append(name)
    return P, {"enabled": True, "window_frames": int(k), "strength": strength,
               "joints": joints, "max_move_m": round(moved, 4)}


# ---------------------------------------------------------------- uprightness
def apply_upright(P: np.ndarray, idx: dict[str, int], parents, m4: dict) -> tuple[np.ndarray, dict]:
    """Limit torso tilt (pelvis -> thorax from +Y) by rotating the chain
    above the pelvis (spine/torso/arms/head) back around the pelvis."""
    max_tilt = float(m4["limits"]["spine"].get("max_tilt_deg", 55.0))
    if not all(n in idx for n in ("pelvis", "thorax")):
        return P, {"clamped_frames": 0, "max_tilt_deg": 0.0}
    P = P.copy()
    pel, tho = idx["pelvis"], idx["thorax"]
    ch = _children_map(parents)
    legs = set()
    for s in ("r", "l"):
        if f"{s}_hip" in idx:
            legs.add(idx[f"{s}_hip"])
            legs.update(_descendants(ch, idx[f"{s}_hip"]))
    upper = [j for j in range(len(idx)) if j != pel and j not in legs]
    tilt = np.zeros(len(P))
    clamped = 0
    for t in range(len(P)):
        v = P[t, tho] - P[t, pel]
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            continue
        ang = float(np.degrees(np.arccos(np.clip(v[1] / n, -1.0, 1.0))))
        tilt[t] = ang
        if ang <= max_tilt:
            continue
        clamped += 1
        horiz = np.array([v[0], 0.0, v[2]])
        hn = float(np.linalg.norm(horiz))
        hdir = horiz / hn if hn > 1e-9 else np.array([0.0, 0.0, 1.0])
        a = np.radians(max_tilt)
        target = n * (np.cos(a) * np.array([0.0, 1.0, 0.0]) + np.sin(a) * hdir)
        axis = np.cross(v, target)
        if float(np.linalg.norm(axis)) < 1e-9:
            continue
        R = _rotate_about(axis, float(np.arctan2(np.linalg.norm(axis), np.dot(v, target))))
        for j in upper:
            P[t, j] = P[t, pel] + R @ (P[t, j] - P[t, pel])
    return P, {"max_tilt_deg": round(float(tilt.max()), 2), "clamped_frames": int(clamped)}


# ----------------------------------------------------- joint limits and flips
def _bend_normal(P: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    n = np.cross(P[:, a] - P[:, b], P[:, c] - P[:, b])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-9, n / np.maximum(ln, 1e-12), 0.0)


def _clamp_angle(P: np.ndarray, a: int, b: int, c: int, lo: float, hi: float,
                 ch: dict[int, list[int]]) -> tuple[np.ndarray, int, int]:
    """Clamp the 3D angle at b (chain a-b-c) into [lo, hi] by moving c on its
    sphere around b (bend plane kept, bone length |c-b| kept); descendants of
    c (e.g. the foot below an ankle) follow rigidly."""
    P = P.copy()
    u = P[:, a] - P[:, b]
    v = P[:, c] - P[:, b]
    la = np.linalg.norm(u, axis=1) + 1e-12
    lv = np.linalg.norm(v, axis=1) + 1e-12
    ang = np.degrees(np.arccos(np.clip((u * v).sum(axis=1) / (la * lv), -1.0, 1.0)))
    lo_m = ang < lo
    hi_m = ang > hi
    out = lo_m | hi_m
    if not out.any():
        return P, 0, 0
    uh = u / la[:, None]
    v_par = (v * uh).sum(axis=1, keepdims=True) * uh
    v_perp = v - v_par
    pn = np.linalg.norm(v_perp, axis=1, keepdims=True)
    ph = np.where(pn > 1e-9, v_perp / np.maximum(pn, 1e-12), 0.0)
    # straight limb (perpendicular part ~0): bend towards a fixed side
    deg = (pn[:, 0] <= 1e-9) & out
    if deg.any():
        alt = np.cross(uh, np.array([0.0, 0.0, 1.0]))
        an = np.linalg.norm(alt, axis=1, keepdims=True)
        alt2 = np.cross(uh, np.array([1.0, 0.0, 0.0]))
        an2 = np.linalg.norm(alt2, axis=1, keepdims=True)
        use = np.where(an > 1e-6, alt / np.maximum(an, 1e-12), alt2 / np.maximum(an2, 1e-12))
        ph = np.where(deg[:, None], use, ph)
    t = np.radians(np.where(lo_m, lo, hi))
    v_new = (np.cos(t)[:, None] * uh + np.sin(t)[:, None] * ph) * lv[:, None]
    delta = np.where(out[:, None], P[:, b] + v_new - P[:, c], 0.0)
    P[:, c] += delta
    for j in _descendants(ch, c):
        P[:, j] += delta
    return P, int(lo_m.sum()), int(hi_m.sum())


def _damp_flips(P: np.ndarray, a: int, b: int, c: int, max_step_deg: float,
                ch: dict[int, list[int]]) -> tuple[np.ndarray, int]:
    """Prevent a limb bend plane from turning more than max_step_deg in one
    frame: the child point (with its descendants) is rotated around the
    parent bone axis a-b (joint angle and bone length kept) so the bend-plane
    normal comes as close as the limit allows to the previous frame's normal."""
    P = P.copy()
    nn = _bend_normal(P, a, b, c)
    prev = None
    flipped = 0
    lim_rad = np.radians(max_step_deg)
    for t in range(len(P)):
        nt = nn[t]
        if np.linalg.norm(nt) < 1e-9:
            continue
        if prev is not None:
            ang = float(np.degrees(np.arccos(np.clip(np.dot(nt, prev), -1.0, 1.0))))
            if ang > max_step_deg:
                flipped += 1
                u = P[t, a] - P[t, b]
                v = P[t, c] - P[t, b]
                lu = float(np.linalg.norm(u)) + 1e-12
                uh = u / lu
                # prev projected onto the plane perpendicular to the parent bone
                pp = prev - uh * float(np.dot(prev, uh))
                pn = float(np.linalg.norm(pp))
                if pn > 1e-9:
                    pp /= pn
                    # angle(rotate(nt, phi around uh), prev) = acos(A cos + B sin)
                    A = float(np.dot(nt, prev))
                    B = float(np.dot(np.cross(uh, nt), prev))
                    R = float(np.sqrt(A * A + B * B))
                    if R > 1e-9:
                        alpha = float(np.arctan2(B, A))
                        c_lim = float(np.cos(lim_rad))
                        if R <= c_lim:
                            phi = alpha                     # closest achievable
                        else:
                            off = float(np.arccos(np.clip(c_lim / R, -1.0, 1.0)))
                            cands = [alpha + off, alpha - off]
                            cands = [((c + np.pi) % (2 * np.pi)) - np.pi for c in cands]
                            phi = min(cands, key=abs)
                        v_new = _rotate_about(uh, phi) @ v
                        delta = v_new - v
                        P[t, c] += delta
                        for j in _descendants(ch, c):
                            P[t, j] += delta
                        n_new = np.cross(P[t, a] - P[t, b], P[t, c] - P[t, b])
                        ln = float(np.linalg.norm(n_new))
                        if ln > 1e-9:
                            nt = n_new / ln
        prev = nt
    return P, flipped


def apply_joint_limits(P: np.ndarray, idx: dict[str, int], parents, m4: dict) -> tuple[np.ndarray, dict]:
    """Bend-plane flip damping, knee/elbow range clamps."""
    lim = m4["limits"]
    ch = _children_map(parents)
    rep: dict = {}
    P = P.copy()
    max_step = float(lim.get("max_bend_plane_step_deg", 70.0))
    flips = 0
    for side in ("r", "l"):
        for names in ((f"{side}_hip", f"{side}_knee", f"{side}_ankle"),
                      (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")):
            if all(n in idx for n in names):
                a, b, c = (idx[n] for n in names)
                P, fl = _damp_flips(P, a, b, c, max_step, ch)
                flips += fl
    rep["bend_plane_flips_damped"] = int(flips)
    for side in ("r", "l"):
        for chain, names in (("knee", (f"{side}_hip", f"{side}_knee", f"{side}_ankle")),
                             ("elbow", (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"))):
            if not all(n in idx for n in names):
                continue
            a, b, c = (idx[n] for n in names)
            lo = float(lim[chain].get("min_deg", 15.0))
            hi = float(lim[chain].get("max_deg", 170.0))
            P, n_lo, n_hi = _clamp_angle(P, a, b, c, lo, hi, ch)
            ang = angle_deg(P, a, b, c)
            rep[f"{chain}_{side}"] = {
                "min_deg": round(float(ang.min()), 2), "max_deg": round(float(ang.max()), 2),
                "clamped_low": int(n_lo), "clamped_high": int(n_hi),
            }
    return P, rep


# ----------------------------------------------------------------- anti-skate
def _leg_ik(frame: np.ndarray, idx: dict[str, int], side: str, ankle_target: np.ndarray) -> tuple[np.ndarray, float]:
    """Two-bone leg IK: move the ankle to ankle_target by swinging the whole
    leg at the hip and bending the knee in the current bend plane (hip
    position fixed).  Reached distance is clamped to the leg length.
    Returns (new frame, reach error in metres)."""
    hip, knee, ankle = idx[f"{side}_hip"], idx[f"{side}_knee"], idx[f"{side}_ankle"]
    out = frame.copy()
    h, k, a = frame[hip], frame[knee], frame[ankle]
    l1 = float(np.linalg.norm(k - h))
    l2 = float(np.linalg.norm(a - k))
    if l1 < 1e-6 or l2 < 1e-6:
        return out, 0.0
    tgt = np.asarray(ankle_target, float)
    d_vec = tgt - h
    d = float(np.linalg.norm(d_vec))
    reach = min(max(d, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
    tgt_eff = h + d_vec / max(d, 1e-9) * reach
    ax = (tgt_eff - h) / (float(np.linalg.norm(tgt_eff - h)) + 1e-12)
    bend = k - h
    bend = bend - ax * float(np.dot(bend, ax))
    bn = float(np.linalg.norm(bend))
    if bn < 1e-6:
        for cand in (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])):
            bend = cand - ax * float(np.dot(cand, ax))
            bn = float(np.linalg.norm(bend))
            if bn > 1e-6:
                break
    bend = bend / max(bn, 1e-12)
    x = (l1 * l1 - l2 * l2 + reach * reach) / (2.0 * reach)
    x = min(max(x, 0.0), l1)
    h_perp = float(np.sqrt(max(l1 * l1 - x * x, 0.0)))
    out[knee] = h + ax * x + bend * h_perp
    out[ankle] = tgt_eff
    delta = tgt_eff - a
    for n in (f"{side}_heel", f"{side}_toe"):
        if n in idx:
            out[idx[n]] = frame[idx[n]] + delta
    return out, float(np.linalg.norm(tgt - tgt_eff))


def apply_antiskate(P: np.ndarray, idx: dict[str, int], parents, fps: float, m4: dict) -> tuple[np.ndarray, dict]:
    """Lock planted foot points (see module docstring).  Report the horizontal
    foot speed on the lock frames before and after (the target applies to
    these), and on all detected contact frames before and after (includes the
    touch-down / lift-off transitions and short runs that are not locked)."""
    a_cfg = m4["antiskate"]
    if not a_cfg.get("enabled", True):
        return P, {"enabled": False}
    P = P.copy()
    T = len(P)
    feets = _foot_ids(idx)
    ids = [j for v in feets.values() for j in v]
    names = FP[: len(ids)]
    contact = detect_contacts(P, feets, 0.0, fps, m4["contact"]["height_m"], m4["contact"]["max_speed_ms"])
    v_before = _speeds(P, ids, fps)
    rep: dict = {"enabled": True, "contact_frames": int(contact.sum()),
                 "contact_by_point": {n: int(contact[:, k].sum()) for k, n in enumerate(names)}}
    if contact.any():
        rep["all_contact_speed_before_ms"] = {"median": round(float(np.median(v_before[contact])), 4),
                                              "p90": round(float(np.percentile(v_before[contact], 90)), 4),
                                              "max": round(float(v_before[contact].max()), 4)}
    min_run = int(a_cfg.get("min_run_frames", 3))
    max_reach = float(a_cfg.get("max_reach_m", 0.35))
    target_speed = float(a_cfg.get("target_speed_ms", 0.02))
    locked = np.zeros((T, len(ids)), bool)
    lock_pos = np.zeros((T, len(ids), 3))
    released = 0
    # plants: (start, end, locked position per point) for runs >= min_run
    plants: list[tuple[int, int, dict[int, np.ndarray]]] = []
    merge_gap = int(a_cfg.get("merge_gap_frames", 0))
    height_m = float(m4["contact"]["height_m"])
    merged = 0
    for k in range(len(ids)):
        runs = [(a, b) for (a, b) in _runs(contact[:, k])
                if b - a + 1 >= min_run]
        # Merge runs separated by a short gap while the foot stays near
        # the floor: the speed gate fragments one long stand into many
        # plants, each locked at its own median, so the foot steps
        # between locks following the root drift (measured on a standing
        # clip: 33 plants for feet that never left the ground).  A real
        # step lifts the foot above the height gate, so it never merges.
        spans: list[list[int]] = []
        for a, b in runs:
            if (spans and merge_gap > 0 and a - spans[-1][1] - 1 <= merge_gap
                    and float(P[spans[-1][1] + 1:a, ids[k], 1].max(initial=0.0))
                    <= height_m * 1.5):
                spans[-1][1] = b
                merged += 1
            else:
                spans.append([a, b])
        for a, b in spans:
            pos = np.median(P[a:b + 1, ids[k]][contact[a:b + 1, k]], axis=0)
            lock_pos[a:b + 1, k] = pos
            locked[a:b + 1, k] = True
            if plants and plants[-1][0] == a and plants[-1][1] == b:
                plants[-1][2][k] = pos
            else:
                plants.append([a, b, {k: pos}])
    # ---- anti-skate: root correction plan (horizontal, x/z only) ----------
    # A plant is a run of contact frames on a foot point (>= min_run).  For
    # every plant the root must take the foot's error relative to its lock
    # (the median position of the run), so the planted foot does not slide:
    #   * inside a plant: plan(t) = mean error of the locked points at t;
    #   * two feet planted at once and drifting differently ask for different
    #     corrections: the plan takes their average and the leg IK below
    #     removes the per-side residual;
    #   * free frames between plants: the plan is filled with a C1 cubic
    #     Hermite between the neighbouring plant values (zero slope at the
    #     clip ends), so the root path stays continuous.
    # The plan is a horizontal translation of the whole body (it is added to
    # every joint and the exporter adds it to the root translation): that is
    # the "adjust root" half of the anti-skate.  Root Y is never touched here
    # (the ground step owns it).
    ok_plants = []
    for (a, b, pos_by_k) in plants:
        ks = sorted(pos_by_k)
        want_f = np.array([pos_by_k[k] for k in ks])
        worst = float(np.max(np.abs(P[a:b + 1, ids][:, ks] - want_f[None])))
        if worst > max_reach:
            locked[a:b + 1, ks] = False
            released += 1
            continue
        ok_plants.append((a, b, ks, want_f))
    # frames that belong to a lock on both sides (t and t+1 are in the same
    # plant): the speed measured there is a real slide inside the lock, not
    # the touch-down / lift-off transition at the plant edges
    in_plant = np.zeros((T, len(ids)), bool)
    for (a, b, ks, want_f) in ok_plants:
        for k in ks:
            if b > a:
                in_plant[a:b, k] = True

    def _hermite(c0: np.ndarray, c1: np.ndarray, s0: np.ndarray, s1: np.ndarray, m: int) -> np.ndarray:
        """Cubic Hermite from c0 to c1 over m steps (m+1 points, inclusive);
        s0 / s1 are the per-step slopes at the start / end."""
        out = np.zeros((m + 1, 2))
        for j in range(m + 1):
            u = j / max(m, 1)
            out[j] = ((2 * u**3 - 3 * u**2 + 1) * c0 + (u**3 - 2 * u**2 + u) * s0
                      + (-2 * u**3 + 3 * u**2) * c1 + (u**3 - u**2) * s1)
        return out

    # absolute horizontal correction per frame: inside a plant it must equal
    # the mean foot error to the lock; overlapping plants are averaged; the
    # free intervals between plants are filled with a C1 cubic Hermite that
    # matches the slope of the plan at the plant edges (zero slope at the
    # clip ends).
    plan = np.zeros((T, 2))
    wplan = np.zeros(T)
    for (a, b, ks, want_f) in ok_plants:
        for t in range(a, b + 1):
            plan[t] += (want_f[:, [0, 2]] - P[t, ids][ks][:, [0, 2]]).mean(axis=0)
            wplan[t] += 1.0
    has = wplan > 0
    plan[has] /= wplan[has, None]
    # fill free intervals
    t = 0
    while t < T:
        if has[t]:
            t += 1
            continue
        lo = t
        while t < T and not has[t]:
            t += 1
        hi = t - 1
        c0 = plan[lo - 1].copy() if lo > 0 else np.zeros(2)
        c1 = plan[hi + 1].copy() if hi + 1 < T else np.zeros(2)
        s0 = np.zeros(2)
        if lo >= 2 and has[lo - 1] and has[lo - 2]:
            s0 = plan[lo - 1] - plan[lo - 2]
        s1 = np.zeros(2)
        if hi + 2 < T and has[hi + 1] and has[hi + 2]:
            s1 = plan[hi + 2] - plan[hi + 1]
        m = hi - lo + 2
        seg = _hermite(c0, c1, s0 * m * 0.5, s1 * m * 0.5, m)
        plan[lo:hi + 1] = seg[1:-1]
    # Smooth the correction plan: the raw plan is the per-frame mean foot
    # error, so detector jitter goes straight into the root path and the
    # lock transitions spike joint acceleration in the exported BVH.
    # A short moving average spreads the correction; the leg IK below
    # still removes the per-side residual against the lock.
    k_smooth = int(a_cfg.get("plan_smooth_frames", 1))
    if k_smooth > 1 and T > 2:
        ker = np.ones(k_smooth) / k_smooth
        pad = np.pad(plan, ((k_smooth // 2, k_smooth - 1 - k_smooth // 2), (0, 0)),
                     mode="edge")
        plan = np.stack([np.convolve(pad[:, c], ker, mode="valid")
                         for c in range(2)], axis=1)
    # Stationary root anchoring: the plan above locks the feet by moving
    # the root, so on a standing clip the root inherits the pelvis-vs-feet
    # detector drift (measured on DOOOOM: 0.50 m root path, z range only
    # 0.11 m, while standing still).  Smoothing the root alone would
    # un-lock the feet; instead, while both feet have been in contact
    # continuously for >= min_both_contact_s (standing evidence a walking
    # or travelling clip does not produce: moonwalk/base/feet_cropped
    # have no both-feet contact run >= 1 s), pull the TOTAL root path
    # (input root + plan) towards its slow trend and let the leg IK below
    # absorb the residual so the feet stay locked.  The weight ramps in
    # over ramp_s so the correction has no step.  With include_y the
    # same trend pull applies to root Y (crouch-compensation wiggle);
    # the leg IK re-locks the feet on the floor either way.
    anchor_rep: dict = {"enabled": False}
    anchor_dy = np.zeros(T)
    ra_cfg = m4.get("root_anchor") or {}
    if ra_cfg.get("enabled", True) and T > 2 and "pelvis" in idx:
        strength = float(np.clip(ra_cfg.get("strength", 1.0), 0.0, 1.0))
        k_anchor = max(int(round(float(ra_cfg.get("window_s", 2.0)) * fps)), 1)
        min_run = max(int(round(float(ra_cfg.get("min_both_contact_s", 1.0)) * fps)), 1)
        ramp = max(int(round(float(ra_cfg.get("ramp_s", 0.5)) * fps)), 1)
        side_cols = {s: [k for k, n in enumerate(names) if n.startswith(s + "_")]
                     for s in ("r", "l")}
        if strength > 0.0 and k_anchor > 1 and all(side_cols.values()):
            both = np.ones(T, bool)
            for cols in side_cols.values():
                both &= contact[:, cols].any(axis=1)
            weight = np.zeros(T)
            for a, b in _runs(both):
                if b - a + 1 >= min_run:
                    weight[a:b + 1] = 1.0
            if weight.any():
                # ramp the weight edges (moving average over ramp frames)
                ker_w = np.ones(ramp) / ramp
                weight = np.convolve(
                    np.pad(weight, (ramp // 2, ramp - 1 - ramp // 2), mode="edge"),
                    ker_w, mode="valid")
                weight = np.clip(weight, 0.0, 1.0)
                include_y = bool(ra_cfg.get("include_y", False))
                axes = [0, 1, 2] if include_y else [0, 2]
                total = P[:, idx["pelvis"]][:, axes].copy()
                total[:, [axes.index(0), axes.index(2)]] += plan
                ker_a = np.ones(k_anchor) / k_anchor
                pad_a = np.pad(total, ((k_anchor // 2, k_anchor - 1 - k_anchor // 2),
                                       (0, 0)), mode="edge")
                trend = np.stack([np.convolve(pad_a[:, c], ker_a, mode="valid")
                                  for c in range(len(axes))], axis=1)
                delta = (weight * strength)[:, None] * (trend - total)
                plan = plan + delta[:, [axes.index(0), axes.index(2)]]
                if include_y:
                    anchor_dy = delta[:, axes.index(1)]
                anchor_rep = {
                    "enabled": True,
                    "window_frames": int(k_anchor),
                    "strength": strength,
                    "anchored_frames": int((weight > 0.5).sum()),
                    "weight_mean": round(float(weight.mean()), 4),
                    "max_correction_m": round(float(np.abs(delta).max()), 4),
                }
    rep["root_anchor"] = anchor_rep
    P[:, :, 0] += plan[:, 0:1]
    P[:, :, 2] += plan[:, 1:2]
    if anchor_dy.any():
        P[:, :, 1] += anchor_dy[:, None]
    # leg IK: the residual of the plan (two feet planted at the same time ask
    # for different root corrections, so the plan can only take the average;
    # a foot may also be above its lock in Y) is removed by the two-bone leg
    # IK per side: the ankle is moved to the lock position, the knee bends in
    # its existing bend plane.  If the lock is beyond leg reach the reach
    # clamp leaves a residual (reported).
    n_ik = 0
    for (a, b, ks, want_f) in ok_plants:
        by_side: dict[str, list[int]] = {}
        for i, k in enumerate(ks):
            by_side.setdefault(names[k].split("_")[0], []).append(i)
        for t in range(a, b + 1):
            for side, idxs in sorted(by_side.items()):
                d = (want_f[idxs] - P[t, ids][[ks[i] for i in idxs]]).mean(axis=0)
                if float(np.abs(d).max()) < 1e-6:
                    continue
                P[t] = _leg_ik(P[t], idx, side, P[t, idx[f"{side}_ankle"]] + d)[0]
                n_ik += 1
    # speed on the lock frames: before (measured on the grounded/limited
    # targets before the lock) and after (final), same mask; the target
    # applies to these.  All detected contact frames after the lock (including
    # short runs and the plant edge transitions) are reported separately.
    v_after = _speeds(P, ids, fps)
    vis = in_plant
    if vis.any():
        rep["speed_before_ms"] = {"median": round(float(np.median(v_before[vis])), 4),
                                  "p90": round(float(np.percentile(v_before[vis], 90)), 4),
                                  "max": round(float(v_before[vis].max()), 4)}
        rep["speed_after_ms"] = {"median": round(float(np.median(v_after[vis])), 4),
                                 "p90": round(float(np.percentile(v_after[vis], 90)), 4),
                                 "max": round(float(v_after[vis].max()), 4)}
    contact2 = detect_contacts(P, feets, 0.0, fps, m4["contact"]["height_m"], m4["contact"]["max_speed_ms"])
    if contact2.any():
        rep["all_contact_speed_after_ms"] = {"median": round(float(np.median(v_after[contact2])), 4),
                                             "p90": round(float(np.percentile(v_after[contact2], 90)), 4),
                                             "max": round(float(v_after[contact2].max()), 4)}
    rep["plants"] = int(len(plants))
    rep["merged_runs"] = int(merged)
    rep["released"] = int(released)
    rep["locked_frames"] = int(locked.any(axis=1).sum())
    rep["plant_frames"] = int(in_plant.sum())
    rep["ik_calls"] = int(n_ik)
    rep["target_speed_ms"] = target_speed
    rep["meets_target"] = bool(vis.any() and float(v_after[vis].max()) <= target_speed)
    return P, rep


# --------------------------------------------------------------- entry point
def apply_m4(positions: np.ndarray, cfg: dict, skel, fps: float,
             detected: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Run the M4 steps on root-relative 3D targets (T, J, 3) in world axes.
    Returns (adjusted positions, report)."""
    m4 = cfg_m4(cfg)
    if not m4.get("enabled", True):
        return positions, {"enabled": False}
    P = np.asarray(positions, dtype=np.float64).copy()
    idx = _idx(list(skel.joints))
    parents = list(skel.parents)
    feets = _foot_ids(idx)
    if len(P) == 0 or not feets:
        return P, {"enabled": False}
    report: dict = {"enabled": True}
    P, rep_g = apply_ground(P, feets, fps, m4)
    report["ground"] = rep_g
    P, rep_d = apply_depth_denoise(P, idx, fps, m4)
    report["depth_denoise"] = rep_d
    P, rep_u = apply_upright(P, idx, parents, m4)
    report["upright"] = rep_u
    P, rep_l = apply_joint_limits(P, idx, parents, m4)
    report["limits"] = rep_l
    P, rep_a = apply_antiskate(P, idx, parents, fps, m4)
    report["antiskate"] = rep_a
    contact = detect_contacts(P, feets, 0.0, fps, m4["contact"]["height_m"], m4["contact"]["max_speed_ms"])
    report["contact_frames"] = [int(v) for v in contact.sum(axis=1)]
    report["contact_points"] = FP[: contact.shape[1]]
    ids = [j for v in feets.values() for j in v]
    v_fin = _speeds(P, ids, fps)
    report["foot_speed_ms"] = {
        "median": round(float(np.median(v_fin[contact])), 4) if contact.any() else 0.0,
        "p90": round(float(np.percentile(v_fin[contact], 90)), 4) if contact.any() else 0.0,
        "max": round(float(v_fin[contact].max()), 4) if contact.any() else 0.0,
    }
    report["floor_y"] = 0.0
    report["self_collision"] = None
    sc_cfg = m4.get("self_collision") or {}
    if sc_cfg.get("enabled", False):
        # final pass on the adjusted targets: floor/limits/anti-skate may have
        # brought a limb back into the torso
        from .self_collision import resolve as _resolve_sc

        P, sc_rep = _resolve_sc(P, skel, {"m4": {"self_collision": sc_cfg}})
        report["self_collision"] = sc_rep
    return P, report
