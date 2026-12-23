"""2D pose cleanup before 3D (M2): confidence gate, temporal outlier
rejection, cubic gap fill and One Euro filtering.

Applied in the pipeline to the 2D keypoints (and 3D positions for backends
that produce them) after all frames are detected, before fitting:

  1. confidence gate: a joint with confidence < `conf_gate` (0.3) is missing.
  2. temporal outlier rejection: a 2D joint is missing when it jumps more
     than `max_step_px` (or more than 3x its own median step) from the
     previous valid position, or when it leaves the frame by a margin.
  3. gap fill: missing frames are filled by cubic interpolation when the gap
     is at most `gap_frames` (8) long; longer gaps repeat the nearest valid
     value (and a warning is reported).  The first/last frames are filled
     with the nearest valid value.
  4. One Euro filter (Casiez et al. 2012) per joint and axis with
     `min_cutoff` / `beta` from the config (default 1.0 / 0.05), applied to
     2D pixels and to 3D positions (metres) of backends that return them.
  5. low-confidence rescue: temporally consistent sub-gate points inside a
     missing run are accepted instead of freezing/hiding the joint.
  6. whole-limb left/right label-swap repair (`repair_label_swaps`,
     pipeline-level, against a first-pass cleaned reference).

The module is pure numpy (scipy only for the cubic spline in gap fill).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CleanupStats:
    total_frames: int = 0
    low_conf_joint_frames: int = 0
    outlier_joint_frames: int = 0
    filled_joint_frames: int = 0
    long_gaps: int = 0
    rescued_joint_frames: int = 0    # sub-gate points accepted by the rescue pass
    label_swaps_repaired: int = 0    # frames where l/r limb labels were un-swapped
    warnings: list = field(default_factory=list)


def one_euro(x: np.ndarray, fps: float, min_cutoff: float = 1.0, beta: float = 0.05,
             d_cutoff: float = 1.0) -> np.ndarray:
    """One Euro filter on a (T, ...) array (time along axis 0), per element."""
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    if T < 2:
        return x.copy()
    out = np.empty_like(x)
    out[0] = x[0]
    dx = np.zeros(x.shape[1:], dtype=np.float64)
    te = 1.0 / fps

    def alpha(cutoff):
        tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-9))
        return 1.0 / (1.0 + tau / te)

    a_d = float(alpha(d_cutoff))
    for t in range(1, T):
        d = (x[t] - x[t - 1]) / te
        dx = a_d * d + (1.0 - a_d) * dx
        a = alpha(min_cutoff + beta * np.abs(dx))
        out[t] = a * x[t] + (1.0 - a) * out[t - 1]
    return out


def _cubic_fill(series: np.ndarray, good: np.ndarray, max_gap: int) -> tuple[np.ndarray, int]:
    """Fill missing rows of (T, D) series: cubic spline when the gap is
    <= max_gap frames, nearest value otherwise.  Returns (filled, n_long)."""
    from scipy.interpolate import CubicSpline

    out = series.copy()
    T = len(series)
    idx = np.nonzero(good)[0]
    if len(idx) == 0:
        return out, 0
    if len(idx) < 2:
        out[:] = series[idx[0]]
        return out, 0
    bad = ~good
    # runs of missing frames
    t = 0
    n_long = 0
    while t < T:
        if not bad[t]:
            t += 1
            continue
        start = t
        while t < T and bad[t]:
            t += 1
        end = t - 1
        gap = end - start + 1
        # edge gaps: hold the nearest valid value
        if start == 0 or end == T - 1:
            if start == 0:
                out[start:end + 1] = series[idx[0]]
            else:
                out[start:end + 1] = series[idx[-1]]
            continue
        if gap <= max_gap:
            # cubic spline over a local window around the gap
            lo = max(0, start - 4)
            hi = min(T - 1, end + 4)
            sel = idx[(idx >= lo) & (idx <= hi)]
            if len(sel) >= 3:
                cs = CubicSpline(sel.astype(float), series[sel], axis=0, bc_type="natural")
                out[start:end + 1] = cs(np.arange(start, end + 1, dtype=float))
            else:
                out[start:end + 1] = np.linspace(series[sel[0]], series[sel[-1]], gap + 2)[1:-1]
        else:
            n_long += 1
            out[start:end + 1] = series[idx[idx < start][-1]] if start > 0 else series[idx[0]]
    return out, n_long


def cleanup_series(keypoints: np.ndarray, confidence: np.ndarray, fps: float,
                   conf_gate: float = 0.3, gap_frames: int = 8,
                   min_cutoff: float = 1.0, beta: float = 0.05,
                   max_step_px: float | None = None,
                   rescue_low_conf: bool = True) -> tuple[np.ndarray, np.ndarray, CleanupStats]:
    """2D keypoints (T, J, 2) pixels + confidence (T, J) -> cleaned (T, J, 2),
    cleaned confidence, stats.  `max_step_px` is the outlier threshold for
    per-frame 2D jumps; None = 3x the joint's median step (min 20 px)."""
    kp = np.asarray(keypoints, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    T, J = conf.shape
    stats = CleanupStats(total_frames=T)
    good = conf >= conf_gate
    stats.low_conf_joint_frames = int((~good).sum())
    # temporal outliers on the visible joints (2D step between valid frames)
    outlier = np.zeros_like(good)
    for j in range(J):
        g = good[:, j]
        idx = np.nonzero(g)[0]
        if len(idx) < 2:
            continue
        steps = np.linalg.norm(np.diff(kp[idx, j], axis=0), axis=1)
        med = float(np.median(steps))
        thr = max(20.0, 3.0 * med) if max_step_px is None else float(max_step_px)
        for k in range(1, len(idx)):
            if steps[k - 1] > thr:
                outlier[idx[k], j] = True
    # a glitch can also be a single frame that jumps away and straight back
    # (A, B, A): the second step back to A is also > thr, so both B and the
    # return frame A get flagged above; if the return frame is a genuine
    # position the flag only removes one good sample, the fill restores it
    # via the cubic spline.
    # Excursion segments: a short run that jumps away and comes back (the
    # body model's left/right label-swap bursts on shoulders/hips, or a
    # lost wrist wandering and returning).  The step test above only flags
    # the entry and exit samples; the interior samples would survive as
    # "good" and flicker between the two positions (measured on
    # samples/real/DOOOOM.mp4 f211-224: shoulder labels swap for 4-5 frames
    # at full confidence).  Flag the whole segment when it starts and ends
    # with a large step, returns close to its pre-excursion anchor, and
    # deviates from the anchor-to-anchor bridge; the cubic fill then
    # bridges it.  Segments are capped at gap_frames samples so genuine
    # longer movements are untouched.
    for j in range(J):
        g = good[:, j]
        idx = np.nonzero(g)[0]
        if len(idx) < 3:
            continue
        steps_j = np.linalg.norm(np.diff(kp[idx, j], axis=0), axis=1)
        med_j = float(np.median(steps_j))
        thr_j = max(20.0, 3.0 * med_j) if max_step_px is None else float(max_step_px)
        breaks = [k for k in range(1, len(idx)) if steps_j[k - 1] > thr_j]
        for bi in range(len(breaks) - 1):
            k1, k2 = breaks[bi], breaks[bi + 1]
            seg = idx[k1:k2]
            if len(seg) == 0 or len(seg) > gap_frames:
                continue
            pre_t, post_t = int(idx[k1 - 1]), int(idx[k2])
            if post_t - pre_t > gap_frames + 2:
                continue
            pre, post = kp[pre_t, j], kp[post_t, j]
            seg_pos = kp[seg, j]
            amp = float(np.max(np.linalg.norm(seg_pos - pre, axis=1)))
            if amp <= thr_j:
                continue
            if float(np.linalg.norm(post - pre)) > 0.5 * amp:
                continue
            u = (seg - pre_t) / max(post_t - pre_t, 1)
            bridge = pre[None, :] + u[:, None] * (post - pre)[None, :]
            if float(np.max(np.linalg.norm(seg_pos - bridge, axis=1))) <= 0.75 * thr_j:
                continue
            outlier[seg, j] = True
    stats.outlier_joint_frames = int(outlier.sum())
    good = good & ~outlier
    # Low-confidence rescue: a joint whose confidence decays below the gate
    # would otherwise be frozen at the nearest valid value in long runs
    # (measured on samples/real/DOOOOM.mp4 f184-227: knee/ankle visibility
    # decays 0.64 -> <0.3 while the raw positions stay smooth and
    # plausible, freezing the legs in 3D and hiding them in the preview) or
    # cubic-filled in short ones.  Accept sub-gate points inside a missing
    # run when they are temporally consistent with the last accepted
    # position (within the same step threshold used for outlier rejection,
    # walking forward from the run anchor, or backward for a leading run);
    # inconsistent points (outlier/excursion frames) stay missing and are
    # filled as before.  Rescued points get the gate value as cleaned
    # confidence so downstream stages treat them as present.
    if rescue_low_conf:
        rescued = np.zeros_like(good)
        for j in range(J):
            g0 = conf[:, j] >= conf_gate
            idx0 = np.nonzero(g0)[0]
            if len(idx0) < 2:
                continue
            steps0 = np.linalg.norm(np.diff(kp[idx0, j], axis=0), axis=1)
            med0 = float(np.median(steps0))
            thr0 = max(20.0, 3.0 * med0) if max_step_px is None else float(max_step_px)
            t = 0
            while t < T:
                if good[t, j]:
                    t += 1
                    continue
                start = t
                while t < T and not good[t, j]:
                    t += 1
                end = t - 1
                if start == 0:
                    # leading run: walk backward from the first good frame
                    if end + 1 >= T:
                        continue
                    anchor = kp[end + 1, j]
                    for tt in range(end, start - 1, -1):
                        if conf[tt, j] <= 0 or not np.isfinite(kp[tt, j]).all():
                            continue
                        if float(np.linalg.norm(kp[tt, j] - anchor)) <= thr0:
                            rescued[tt, j] = True
                            anchor = kp[tt, j]
                    continue
                anchor = kp[start - 1, j]
                for tt in range(start, end + 1):
                    if conf[tt, j] <= 0 or not np.isfinite(kp[tt, j]).all():
                        continue
                    if float(np.linalg.norm(kp[tt, j] - anchor)) <= thr0:
                        rescued[tt, j] = True
                        anchor = kp[tt, j]
        stats.rescued_joint_frames = int(rescued.sum())
        good = good | rescued
    out = kp.copy()
    n_long = 0
    for j in range(J):
        out[:, j], nl = _cubic_fill(kp[:, j], good[:, j], gap_frames)
        n_long += nl
    stats.long_gaps = n_long
    stats.filled_joint_frames = int((~good).sum())
    out = one_euro(out, fps, min_cutoff=min_cutoff, beta=beta)
    clean_conf = np.where(good, np.maximum(conf, conf_gate), 0.0)
    return out, clean_conf, stats


def limb_swap_groups(joints: list[str]) -> list[list[tuple[int, int]]]:
    """Left/right joint index pairs grouped by limb (arm, leg), for label-
    swap repair.  Pairs are (l_index, r_index) with the same suffix."""
    idx = {n: i for i, n in enumerate(joints)}
    arms = [(idx[f"l_{s}"], idx[f"r_{s}"]) for s in ("shoulder", "elbow", "wrist")
            if f"l_{s}" in idx and f"r_{s}" in idx]
    legs = [(idx[f"l_{s}"], idx[f"r_{s}"]) for s in ("hip", "knee", "ankle", "heel", "toe")
            if f"l_{s}" in idx and f"r_{s}" in idx]
    return [g for g in (arms, legs) if g]


def repair_label_swaps(kp: np.ndarray, conf: np.ndarray, reference: np.ndarray,
                       groups: list[list[tuple[int, int]]], conf_gate: float = 0.3,
                       ratio: float = 0.5, min_improve_px: float = 20.0,
                       ) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], np.ndarray], int]:
    """Un-swap whole-limb left/right label errors in the raw 2D track.

    Pose detectors occasionally exchange the left/right labels of a whole
    limb for a run of frames at full confidence (measured on
    samples/real/DOOOOM.mp4: both arms swapped f91-93, flickering swaps
    f97-104, single-frame leg swaps f188).  The excursion pass in
    `cleanup_series` can only bridge such runs, freezing the limb at its
    pre-swap anchor while the real limb keeps moving (perceived lag).

    `reference` is a first-pass cleaned track (excursion-bridged, so it
    stays on the anatomically correct side during a swap).  Per frame and
    left/right joint pair, the raw positions are exchanged when the swapped
    assignment fits the reference much better than the as-is assignment:
    pair_cost_swap < ratio * pair_cost_keep and the improvement exceeds
    `min_improve_px`.  The decision is per pair, not per limb: a swap often
    covers only the elbow/wrist while the shoulder stays correct, and
    including the correct shoulder would penalise the swap cost.  Genuine
    fast cross-body motion is protected by both margins and by the
    reference itself: a gradual crossing is followed by the first-pass
    cleanup, so the as-is assignment fits it best; at an abrupt crossing
    the hands are close together, so swapping does not win by a large
    amount.

    Returns (repaired keypoints, repaired confidence, per-pair dict mapping
    (l_index, r_index) to a boolean frame mask, number of frames swapped
    for any pair).  The masks let the caller apply the identical exchanges
    to a 3D track whose labels came from the same detection."""
    kp = np.asarray(kp, dtype=np.float64)
    conf = np.asarray(conf, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    T = kp.shape[0]
    out_kp = kp.copy()
    out_conf = conf.copy()
    masks: dict[tuple[int, int], np.ndarray] = {}
    any_swap = np.zeros(T, dtype=bool)
    for group in groups:
        for lj, rj in group:
            mask = np.zeros(T, dtype=bool)
            for t in range(T):
                if conf[t, lj] < conf_gate or conf[t, rj] < conf_gate:
                    continue
                if not (np.isfinite(kp[t, lj]).all() and np.isfinite(kp[t, rj]).all()
                        and np.isfinite(ref[t, lj]).all() and np.isfinite(ref[t, rj]).all()):
                    continue
                cost_keep = float(np.linalg.norm(kp[t, lj] - ref[t, lj])
                                  + np.linalg.norm(kp[t, rj] - ref[t, rj]))
                cost_swap = float(np.linalg.norm(kp[t, rj] - ref[t, lj])
                                  + np.linalg.norm(kp[t, lj] - ref[t, rj]))
                if cost_swap < ratio * cost_keep and (cost_keep - cost_swap) >= min_improve_px:
                    mask[t] = True
                    any_swap[t] = True
            masks[(lj, rj)] = mask
            if mask.any():
                tmp = out_kp[mask, lj].copy()
                out_kp[mask, lj] = out_kp[mask, rj]
                out_kp[mask, rj] = tmp
                tmpc = out_conf[mask, lj].copy()
                out_conf[mask, lj] = out_conf[mask, rj]
                out_conf[mask, rj] = tmpc
    return out_kp, out_conf, masks, int(any_swap.sum())


def cleanup_positions(pos: np.ndarray, valid_joint: np.ndarray, fps: float,
                      gap_frames: int = 8, min_cutoff: float = 1.0,
                      beta: float = 0.05) -> tuple[np.ndarray, CleanupStats]:
    """3D positions (T, J, 3) cleanup: gap fill + One Euro, guided by the
    per-joint validity mask from the 2D cleanup."""
    pos = np.asarray(pos, dtype=np.float64)
    T, J = pos.shape[:2]
    stats = CleanupStats(total_frames=T)
    out = pos.copy()
    for j in range(J):
        g = valid_joint[:, j].copy()
        if not g.any():
            g[:] = True
        out[:, j], nl = _cubic_fill(pos[:, j], g, gap_frames)
        stats.long_gaps += nl
        stats.filled_joint_frames += int((~g).sum())
    out = one_euro(out, fps, min_cutoff=min_cutoff, beta=beta)
    return out, stats
