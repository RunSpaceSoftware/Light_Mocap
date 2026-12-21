"""Person candidates, selection and identity continuity.

Coordinates
-----------
`--person x,y` (CLI) and the GUI selection are given in **display video
pixels**: the frame as a player shows it, i.e. after the rotation metadata is
applied (width x height from `video_reader.probe`).  The trackers work on the
downscaled analysis frame (out_width x out_height); `to_analysis_point()`
converts once, in the pipeline.

Identity
--------
Own helpers (no re-identification model, no new dependency): a candidate box
is matched to the previously tracked box by IoU or centre distance relative to
the previous box height.  When no candidate matches, the tracker reports
`lost` (the backend uses the predicted box / nearest candidate) and, after
`reacquire_after` consecutive misses, accepts the nearest candidate as
`reacquired` (identity NOT verified after a gap).  The pipeline puts the
counts in `result.person_report` and adds a warning when frames were lost.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]   # x1, y1, x2, y2 in analysis pixels


def to_analysis_point(point, info) -> tuple[float, float]:
    """Display video pixels (rotated source frame) -> analysis frame pixels."""
    x, y = float(point[0]), float(point[1])
    sx = float(info.out_width) / max(float(info.width), 1.0)
    sy = float(info.out_height) / max(float(info.height), 1.0)
    return x * sx, y * sy


def to_display_point(point, info) -> tuple[float, float]:
    """Analysis frame pixels -> display video pixels (rotated source frame)."""
    x, y = float(point[0]), float(point[1])
    sx = float(info.width) / max(float(info.out_width), 1)
    sy = float(info.height) / max(float(info.out_height), 1)
    return x * sx, y * sy


def box_area(b: np.ndarray | Box) -> float:
    return float(max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0))


def box_center(b: np.ndarray | Box) -> tuple[float, float]:
    return (float(b[0] + b[2]) * 0.5, float(b[1] + b[3]) * 0.5)


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def keypoints_box(kp: np.ndarray | None, conf: np.ndarray | None = None,
                  min_conf: float = 0.3, pad: float = 0.06) -> Box | None:
    """Bounding box of the confident keypoints (analysis pixels)."""
    if kp is None:
        return None
    kp = np.asarray(kp, dtype=np.float64)
    if kp.ndim != 2 or kp.shape[0] == 0:
        return None
    ok = np.isfinite(kp).all(axis=1)
    if conf is not None:
        ok &= np.asarray(conf, dtype=np.float64) >= min_conf
    if not ok.any():
        return None
    x1, y1 = kp[ok].min(axis=0)
    x2, y2 = kp[ok].max(axis=0)
    w, h = max(float(x2 - x1), 1.0), max(float(y2 - y1), 1.0)
    return (float(x1 - pad * w), float(y1 - pad * h),
            float(x2 + pad * w), float(y2 + pad * h))


def pick_candidate(boxes: list | np.ndarray, point) -> int:
    """Index of the candidate nearest to `point`: a box containing the point
    wins (nearest centre among those), else the nearest centre overall."""
    bx = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    px, py = float(point[0]), float(point[1])
    centers = np.stack([(bx[:, 0] + bx[:, 2]) * 0.5, (bx[:, 1] + bx[:, 3]) * 0.5], axis=1)
    d = np.hypot(centers[:, 0] - px, centers[:, 1] - py)
    inside = (bx[:, 0] <= px) & (px <= bx[:, 2]) & (bx[:, 1] <= py) & (py <= bx[:, 3])
    if inside.any():
        d = np.where(inside, d, np.inf)
    return int(np.argmin(d))


def match_candidate(boxes: list | np.ndarray, prev_box, max_center_shift: float = 0.75,
                    min_iou: float = 0.05) -> tuple[int | None, float]:
    """Best continuation of `prev_box` among `boxes`.

    A candidate is accepted when its IoU with the previous box is >=
    `min_iou` OR its centre is within `max_center_shift` x the previous box
    height.  Returns (index or None, score); score = IoU - normalised centre
    distance (higher is better).
    """
    bx = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(bx) == 0:
        return None, -1e9
    p = np.asarray(prev_box, dtype=np.float64)
    ph = max(float(p[3] - p[1]), 1.0)
    pcx, pcy = (p[0] + p[2]) * 0.5, (p[1] + p[3]) * 0.5
    best_i, best_s = None, -1e9
    for i in range(len(bx)):
        b = bx[i]
        iou = box_iou(p, b)
        bcx, bcy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
        dist = float(np.hypot(bcx - pcx, bcy - pcy) / ph)
        score = iou - dist
        if (iou >= min_iou or dist <= max_center_shift) and score > best_s:
            best_i, best_s = i, score
    return best_i, best_s


def draw_candidates(img, candidates: list[dict], selected_index: int | None = None):
    """BGR frame copy with numbered person boxes (analysis-frame pixels) and a
    thick highlight on the selected candidate."""
    import cv2

    out = img.copy()
    for i, c in enumerate(candidates or []):
        b = c.get("box")
        if not b:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        col = (60, 220, 255) if i == selected_index else (120, 200, 80)
        thick = 3 if i == selected_index else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
        label = f"{i + 1}" + (" selected" if i == selected_index else "")
        y_txt = y1 + 22 if y1 < 24 else y1 - 8
        cv2.putText(out, label, (x1 + 4, max(16, y_txt)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, col, 2, cv2.LINE_AA)
    return out


@dataclass
class PersonTracker:
    """Picks one person among the per-frame candidates and keeps identity.

    States counted per frame: "auto" (no selection, first candidate),
    "selected" (first frame of a point selection), "tracking", "lost" (no
    candidate matched; the backend falls back to the predicted box / nearest
    candidate) and "reacquired" (after `reacquire_after` misses the nearest
    candidate was accepted; identity not verified).
    """
    max_center_shift: float = 0.75
    min_iou: float = 0.05
    reacquire_after: int = 2
    selected: tuple[float, float] | None = None
    box: np.ndarray | None = None
    misses: int = 0                # consecutive observe() calls without a match
    reacquisitions: int = 0
    max_lost_run: int = 0
    frame_counts: dict = field(default_factory=dict)
    first_candidates: int = 0
    selected_index: int | None = None

    def select(self, point) -> None:
        self.selected = (float(point[0]), float(point[1]))
        self.box = None
        self.misses = 0

    def observe(self, boxes) -> tuple[int | None, str, np.ndarray | None]:
        """Choose one candidate box for this detection frame.

        Returns (index | None, state, box | None).  `index is None` means no
        candidate was accepted (state "lost"); boxes is empty if the detector
        returned nothing at all.
        """
        bx = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        bx = bx[np.isfinite(bx).all(axis=1)] if len(bx) else bx.reshape(0, 4)
        if self.first_candidates == 0 and len(bx):
            self.first_candidates = int(len(bx))
        if len(bx) == 0:
            if self.box is not None:
                self.misses += 1
                self.max_lost_run = max(self.max_lost_run, self.misses)
            return None, "lost", None
        if self.box is None:
            if self.selected is not None:
                idx = pick_candidate(bx, self.selected)
                self.selected_index = idx
                self.box = bx[idx].copy()
                return idx, "selected", bx[idx].copy()
            # auto: the largest box (closest / tallest person)
            areas = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
            idx = int(np.argmax(areas))
            self.box = bx[idx].copy()
            return idx, "auto", bx[idx].copy()
        idx, _ = match_candidate(bx, self.box, self.max_center_shift, self.min_iou)
        if idx is not None:
            state = "tracking" if self.misses == 0 else "reacquired"
            if state == "reacquired":
                self.reacquisitions += 1
            self.misses = 0
            self.box = bx[idx].copy()
            return idx, state, bx[idx].copy()
        # no match
        self.misses += 1
        self.max_lost_run = max(self.max_lost_run, self.misses)
        if self.misses >= max(int(self.reacquire_after), 1):
            # re-acquire the nearest candidate after a gap; identity unverified
            idx = pick_candidate(bx, box_center(self.box))
            self.reacquisitions += 1
            self.misses = 0
            self.box = bx[idx].copy()
            return idx, "reacquired", bx[idx].copy()
        return None, "lost", None

    def count_frame(self, state: str) -> None:
        self.frame_counts[state] = self.frame_counts.get(state, 0) + 1

    def summary(self) -> dict:
        counts = dict(self.frame_counts)
        frames = int(sum(counts.values()))
        lost = int(counts.get("lost", 0))
        return {
            "selected": list(self.selected) if self.selected is not None else None,
            "selected_index": self.selected_index,
            "first_candidates": int(self.first_candidates),
            "frames": frames,
            "frames_tracked": int(counts.get("tracking", 0) + counts.get("selected", 0)
                                  + counts.get("auto", 0)),
            "frames_reacquired": int(counts.get("reacquired", 0)),
            "frames_lost": lost,
            "state_counts": counts,
            "reacquisitions": int(self.reacquisitions),
            "max_lost_run_observations": int(self.max_lost_run),
        }
