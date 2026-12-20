"""Optional self-collision resolver for the 24-joint body targets.

Runs on the root-relative 3D body positions (T, 24, 3) in export, after M4
and before the rotation fit, so the fitted BVH follows the resolved targets.
Capsule proxies around limb bones are pushed out of the torso, head and each
other:

  torso   pelvis -> spine -> neck (radius R_TORSO)
  head    neck -> head (sphere at the head, radius R_HEAD)
  arm     shoulder -> elbow -> wrist (radius R_ARM), hand joint R_HAND
  leg     hip -> knee -> ankle (radius R_LEG)

Rules (applied per frame, in order):
  1. an arm or leg capsule closer than the sum of the radii to the torso or
     head capsule is pushed out along the shortest direction by the minimum
     amount; the whole limb chain (hub and distal joints, plus the hand /
     heel / toe joints when present) moves rigidly by that vector, so bone
     lengths inside the limb are unchanged;
  2. legs do not cross: the left shin/thigh and right shin/thigh capsules
     are separated symmetrically, keeping the left side on the +X side;
  3. the corrections are smoothed over time (`smooth_frames` moving average)
     so the push is not a one-frame pop.

Report (before / after): frames with any interpenetration, per-category
penetrating segment-pairs, minimum separations, and the extra joint motion
(per-frame max displacement in cm, number of frames moved).

Config: `m4.self_collision` in mocap/config.yaml; default off until
validated on real clips (fill the report with `mocap self-collision-check`).
"""
from __future__ import annotations

import numpy as np

DEFAULTS = {
    "enabled": False,
    "torso_radius_m": 0.13, "head_radius_m": 0.11, "arm_radius_m": 0.045,
    "hand_radius_m": 0.05, "leg_radius_m": 0.07, "margin_m": 0.0,
    "max_push_m": 0.35, "smooth_frames": 3,
}


def _cfg(cfg: dict) -> dict:
    out = dict(DEFAULTS)
    sc = ((cfg or {}).get("m4") or {}).get("self_collision") or {}
    for k, v in sc.items():
        if k in out:
            out[k] = v
    return out


def _seg_closest(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray):
    """Closest points between segments p1-q1 and p2-q2 (vectorised over T).
    Returns (c1, c2, distance)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.sum(d1 * d1, axis=1)
    e = np.sum(d2 * d2, axis=1)
    f = np.sum(d2 * r, axis=1)
    c = np.sum(d1 * r, axis=1)
    b = np.sum(d1 * d2, axis=1)
    eps = 1e-12
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0.0, 1.0), 0.0)
    t = np.clip((b * s + f) / np.maximum(e, eps), 0.0, 1.0)
    s = np.where(a > eps, np.clip((b * t - c) / np.maximum(a, eps), 0.0, 1.0), 0.0)
    t = np.where(e > eps, np.clip((b * s + f) / np.maximum(e, eps), 0.0, 1.0), 0.0)
    c1 = p1 + d1 * s[:, None]
    c2 = p2 + d2 * t[:, None]
    return c1, c2, np.linalg.norm(c1 - c2, axis=1)


def _separate(cur: np.ndarray, s0: int, s1: int, bodies, rr: float, margin: float,
              max_push: float) -> np.ndarray:
    """Push vector (T, 3) for a limb segment s0-s1 out of the body capsules
    `bodies` = [(b0, b1, radius), ...].  Accumulates all penetrating pairs."""
    push = np.zeros((len(cur), 3))
    for b0, b1, rb in bodies:
        c1, c2, d = _seg_closest(cur[:, s0], cur[:, s1], cur[:, b0], cur[:, b1])
        pen = (rb + rr + margin) - d
        hit = pen > 1e-6
        if not hit.any():
            continue
        diff = c1 - c2
        nd = np.linalg.norm(diff, axis=1)
        dirv = np.where(nd[:, None] > 1e-9, diff / np.maximum(nd, 1e-9)[:, None],
                        np.array([1.0, 0.0, 0.0]))
        push += np.where(hit[:, None], np.minimum(pen, max_push)[:, None] * dirv, 0.0)
    return push


def _cross_push(cur: np.ndarray, a0: int, a1: int, b0: int, b1: int, rr: float,
                margin: float, max_push: float, side_sign: float):
    """Symmetric separation of two chains; returns (push_a, push_b, hit)."""
    c1, c2, d = _seg_closest(cur[:, a0], cur[:, a1], cur[:, b0], cur[:, b1])
    pen = (2.0 * rr + margin) - d
    hit = pen > 1e-6
    if not hit.any():
        z = np.zeros((len(cur), 3))
        return z, z, hit
    diff = c1 - c2
    nd = np.linalg.norm(diff, axis=1)
    dirv = np.where(nd[:, None] > 1e-9, diff / np.maximum(nd, 1e-9)[:, None],
                    np.array([1.0, 0.0, 0.0]))
    # keep chain a on its own side (a = left: +X)
    out = dirv * side_sign
    flip = out[:, 0] < 0.0
    out = np.where(flip[:, None], -out, out)
    step = 0.5 * np.minimum(pen, max_push)[:, None] * out
    step = np.where(hit[:, None], step, 0.0)
    # exact pair-wise symmetry: both chains get the same magnitude
    return step, -step, hit


def _count_pen(P: np.ndarray, i: dict, r_t: float, r_h: float, r_a: float,
               r_l: float) -> dict:
    """Penetration statistics of body positions P.

    Body capsules: the spine is split into its OWN segments, so the torso is
    pelvis->spine (lower belly) and spine->thorax (chest) — the hip joints
    attach to the pelvis, not to the middle of a long pelvis->neck capsule
    (which would flag the hip sockets themselves)."""
    T = len(P)
    cats = {"arm_torso": 0, "arm_head": 0, "leg_torso": 0, "legs_cross": 0}
    min_d = {k: 9.9 for k in cats}
    frames = np.zeros(T, dtype=bool)
    torso = [(i["pelvis"], i["spine"], r_t), (i["spine"], i["neck"], r_t)]
    head = [(i["neck"], i["head"], r_h)] if "neck" in i and "head" in i else []
    for side in ("l", "r"):
        arm = [i[f"{side}_shoulder"], i[f"{side}_elbow"], i[f"{side}_wrist"]]
        leg = [i[f"{side}_hip"], i[f"{side}_knee"], i[f"{side}_ankle"]]
        for seg in ((arm[0], arm[1]), (arm[1], arm[2])):
            for b0, b1, rb in torso + head:
                _, _, d = _seg_closest(P[:, seg[0]], P[:, seg[1]], P[:, b0], P[:, b1])
                key = "arm_head" if rb == r_h else "arm_torso"
                frames |= (rb + r_a) - d > 1e-6
                cats[key] += int(((rb + r_a) - d > 1e-6).sum())
                min_d[key] = min(min_d[key], float(d.min()))
        for seg in ((leg[0], leg[1]), (leg[1], leg[2])):
            for b0, b1, rb in torso:
                _, _, d = _seg_closest(P[:, seg[0]], P[:, seg[1]], P[:, b0], P[:, b1])
                frames |= (rb + r_l) - d > 1e-6
                cats["leg_torso"] += int(((rb + r_l) - d > 1e-6).sum())
                min_d["leg_torso"] = min(min_d["leg_torso"], float(d.min()))
    for a0, a1, b0, b1 in (("l_knee", "l_ankle", "r_knee", "r_ankle"),
                           ("l_hip", "l_knee", "r_hip", "r_knee")):
        _, _, d = _seg_closest(P[:, i[a0]], P[:, i[a1]], P[:, i[b0]], P[:, i[b1]])
        frames |= (2.0 * r_l) - d > 1e-6
        cats["legs_cross"] += int(((2.0 * r_l) - d > 1e-6).sum())
        min_d["legs_cross"] = min(min_d["legs_cross"], float(d.min()))
    return {"frames": int(frames.sum()), "by_category": cats,
            "min_dist_m": {k: (round(v, 4) if v < 9.0 else None) for k, v in min_d.items()}}


def resolve(P: np.ndarray, skel, cfg: dict | None = None, passes: int = 2) -> tuple[np.ndarray, dict]:
    """Resolve self-intersections in body targets P (T, J, 3) where J >= 24.
    Returns (new_P, report).  Does nothing when disabled."""
    sc = _cfg(cfg or {})
    if not sc.get("enabled", False):
        return P, {"enabled": False}
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 3 or P.shape[0] == 0 or P.shape[1] < 24:
        return P, {"enabled": False}
    names = [s.lower() for s in skel.joints]
    i = {nm: k for k, nm in enumerate(names)}
    if "l_wrist" not in i or "r_ankle" not in i:
        return P, {"enabled": False}
    r_t, r_h, r_a, r_l = (float(sc["torso_radius_m"]), float(sc["head_radius_m"]),
                          float(sc["arm_radius_m"]), float(sc["leg_radius_m"]))
    margin = float(sc.get("margin_m", 0.0))
    max_push = float(sc.get("max_push_m", 0.35))
    T = P.shape[0]
    torso = [(i["pelvis"], i["spine"], r_t), (i["spine"], i["neck"], r_t)]
    head = [(i["neck"], i["head"], r_h)] if "neck" in i and "head" in i else []
    before = _count_pen(P, i, r_t, r_h, r_a, r_l)
    out = P.copy()
    # iterations: 1st pass on the original targets; the push vector of every
    # joint is then smoothed over time (a push computed on frame t also
    # nudges the neighbours), and the remaining penetration is resolved by the
    # following passes.  Finally the temporal smoothing is applied again and
    # the residual re-checked: the report shows the targets as they will be.
    n_passes = max(int(passes), 1)
    for it in range(n_passes + 1):
        pushes = {}                      # (side, is_arm) -> (T, 3)
        for side in ("l", "r"):
            arm = [i[f"{side}_shoulder"], i[f"{side}_elbow"], i[f"{side}_wrist"]]
            leg = [i[f"{side}_hip"], i[f"{side}_knee"], i[f"{side}_ankle"]]
            for ch, is_arm in ((arm, True), (leg, False)):
                rr = r_a if is_arm else r_l
                push = _separate(out, ch[0], ch[1], torso + head, rr, margin, max_push)
                push += _separate(out, ch[1], ch[2], torso + head, rr, margin, max_push)
                pushes[(side, is_arm)] = push
        # leg crossings: symmetric — each pair is handled ONCE and both chains
        # get the opposite push (the side must not be pushed against itself)
        for a0, a1, b0, b1 in ((i["l_hip"], i["l_knee"], i["r_hip"], i["r_knee"]),
                               (i["l_knee"], i["l_ankle"], i["r_knee"], i["r_ankle"])):
            pa, pb, _hit = _cross_push(out, a0, a1, b0, b1, r_l, margin, max_push, 1.0)
            pushes[("l", False)] = pushes[("l", False)] + pa
            pushes[("r", False)] = pushes[("r", False)] + pb
        new = out.copy()
        for side in ("l", "r"):
            arm = [i[f"{side}_shoulder"], i[f"{side}_elbow"], i[f"{side}_wrist"]]
            leg = [i[f"{side}_hip"], i[f"{side}_knee"], i[f"{side}_ankle"]]
            for ch, is_arm in ((arm, True), (leg, False)):
                push = pushes[(side, is_arm)]
                if float(np.abs(push).max()) < 1e-9:
                    continue
                members = list(ch)
                extra = (f"hand_{side}",) if is_arm else (f"{side}_heel", f"{side}_toe")
                members += [i[nm] for nm in extra if nm in i]
                for j in members:
                    new[:, j] += push
        delta = new - out
        k = int(sc.get("smooth_frames", 0))
        if k >= 3:
            ker = np.ones(k) / k
            for j in range(out.shape[1]):
                if not np.any(delta[:, j]):
                    continue
                for c in range(3):
                    delta[:, j, c] = np.convolve(delta[:, j, c], ker, mode="same")
        out = out + delta
        if it >= 1 and float(np.abs(delta).max()) < 1e-4:
            break
    after = _count_pen(out, i, r_t, r_h, r_a, r_l)
    per_frame = np.linalg.norm(out - P, axis=2).max(axis=1) * 100.0
    moved = per_frame > 1e-4
    report = {
        "enabled": True, "before": before, "after": after,
        "frames_moved": int(moved.sum()),
        "extra_joint_motion_cm": {
            "max": float(per_frame.max()) if T else 0.0,
            "mean_overall": float(per_frame.mean()) if T else 0.0,
            "mean_moved_frames": float(per_frame[moved].mean()) if moved.any() else 0.0,
        },
        "radii_m": {"torso": r_t, "head": r_h, "arm": r_a, "leg": r_l, "margin": margin},
    }
    return out, report
