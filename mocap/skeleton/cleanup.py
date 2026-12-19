"""Pre-fit bone-length outlier rejection (correction 2, part 1).

Per-frame 3D joint positions from a monocular detector occasionally collapse
or spike a bone (depth noise on a lifted limb).  A bone whose measured length
deviates by more than `max_rel_dev` (default 25%) from its clip median marks
its child joint missing for that frame; the joint position is then filled
from the neighbouring frames (linear interpolation between the nearest good
frames, nearest good value at the clip edges).

The joint is only flagged for the bone attached to its parent; its children
keep their own bone checks, so a wrong thigh does not invalidate the shin.
"""
from __future__ import annotations

import numpy as np

# Joints that a 17-joint 3D model (Human3.6M) does not predict: the lifter
# attaches them from the 2D keypoints, so their bone lengths are derived, not
# measured.  Reports ignore them when listing bone-length outliers.
DERIVED_JOINTS = ("l_heel", "l_toe", "r_heel", "r_toe", "hand_l", "hand_r", "head_top")


def smooth_bone_outliers(positions: np.ndarray, parents: list[int],
                         names: list[str] | None = None,
                         max_rel_dev: float = 0.25,
                         return_mask: bool = False):
    """Return (cleaned positions, report) or, with return_mask=True,
    (cleaned positions, report, mask) where mask is (T, J) bool: the child
    joint of a bone whose measured length deviated more than max_rel_dev
    from its clip median on that frame (before filling).

    positions: (T, J, 3).  parents: parent index per joint (-1 for the root).
    report: {"flagged": {joint_name: n_frames}, "filled": {joint_name: n_frames},
             "total_flagged": int, "flagged_frames": sorted list of frame indices}
    """
    p = np.array(positions, dtype=np.float64, copy=True)
    p0 = np.array(positions, dtype=np.float64, copy=True)
    T, J = p.shape[:2]
    flagged: dict[str, int] = {}
    filled: dict[str, int] = {}
    total = 0
    frame_mask = np.zeros(T, dtype=bool)
    mask = np.zeros((T, J), dtype=bool)
    for j in range(1, J):
        par = parents[j]
        if par < 0:
            continue
        d = p[:, j] - p[:, par]
        L = np.linalg.norm(d, axis=1)
        med = float(np.median(L))
        if med < 1e-6:
            continue
        bad = np.abs(L - med) / med > max_rel_dev
        k = int(bad.sum())
        if k == 0:
            continue
        name = names[j] if names else str(j)
        flagged[name] = k
        total += k
        frame_mask |= bad
        mask[:, j] = bad
        p[bad, j] = _fill_linear(p0[:, j], ~bad)[bad]
        filled[name] = k
    report = {"flagged": flagged, "filled": filled, "total_flagged": total,
              "flagged_frames": [int(i) for i in np.nonzero(frame_mask)[0]]}
    if return_mask:
        return p, report, mask
    return p, report


def _fill_linear(series: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Linear interpolation over the bad frames of a (T, D) series; ends are
    held at the nearest good value."""
    out = series.copy()
    T = len(series)
    idx = np.nonzero(good)[0]
    if len(idx) == 0:
        return out
    bad = np.nonzero(~good)[0]
    if len(bad) == 0:
        return out
    for t in bad:
        left = idx[idx < t]
        right = idx[idx > t]
        if len(left) and len(right):
            a, b = int(left[-1]), int(right[0])
            w = (t - a) / (b - a)
            out[t] = series[a] * (1.0 - w) + series[b] * w
        elif len(left):
            out[t] = series[int(left[-1])]
        else:
            out[t] = series[int(right[0])]
    return out
