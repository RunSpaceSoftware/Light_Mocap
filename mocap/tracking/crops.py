"""Square crop placement from 2D body joints (full-resolution pixels).

Body keypoints are in full-resolution source pixels (x right, y down).  Hand
and face crops are square regions cut from the full-resolution BGR frame
(never the 960 px pose frame: a hand is only 60-100 px wide at 1080p).
Outside-image parts of a crop are padded by replicating the border, keeping
the crop square and the landmark-to-image mapping exact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import cv2

# unified skeleton indices (mocap/config.yaml skeleton.joints)
IDX = {
    "pelvis": 0, "thorax": 12, "neck": 13, "head": 14, "head_top": 23,
    "l_shoulder": 15, "l_elbow": 16, "l_wrist": 17,
    "r_shoulder": 18, "r_elbow": 19, "r_wrist": 20,
}


@dataclass(frozen=True)
class SquareCrop:
    """A square crop cut from the full-resolution frame.

    origin: (x0, y0) of the crop's top-left corner in full-resolution pixels
            (may be negative when the crop is padded at the image border).
    side:   crop side length in full-resolution pixels.
    image:  (side, side, 3) BGR crop.
    """
    origin: tuple[float, float]
    side: float
    image: np.ndarray

    def to_full(self, pts_norm: np.ndarray) -> np.ndarray:
        """Normalized crop coords (x, y in 0..1) -> full-resolution pixels."""
        p = np.asarray(pts_norm, dtype=np.float64)
        return p * self.side + np.asarray(self.origin, dtype=np.float64)


def square_crop(frame: np.ndarray, cx: float, cy: float, side: float) -> SquareCrop:
    """Cut a square of side `side` centred at (cx, cy) from `frame` (BGR),
    replicating the border when the square runs outside the image."""
    h, w = frame.shape[:2]
    side_i = max(8, int(round(side)))
    x0 = int(round(cx - side_i / 2.0))
    y0 = int(round(cy - side_i / 2.0))
    x1, y1 = x0 + side_i, y0 + side_i
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, w), min(y1, h)
    if sx1 <= sx0 or sy1 <= sy0:
        crop = np.zeros((side_i, side_i, 3), np.uint8)
    else:
        sub = frame[sy0:sy1, sx0:sx1]
        top, bottom = sy0 - y0, y1 - sy1
        left, right = sx0 - x0, x1 - sx1
        if top or bottom or left or right:
            crop = cv2.copyMakeBorder(sub, top, bottom, left, right, cv2.BORDER_REPLICATE)
        else:
            crop = sub.copy()
        if crop.shape[0] != side_i or crop.shape[1] != side_i:
            crop = cv2.resize(crop, (side_i, side_i), interpolation=cv2.INTER_LINEAR)
    return SquareCrop((float(x0), float(y0)), float(side_i), crop)


def body_height_px(kp2d: np.ndarray, conf: np.ndarray, min_conf: float = 0.3) -> float | None:
    """Approximate subject height in pixels from the confident 2D joints."""
    good = np.asarray(conf) >= min_conf
    if int(good.sum()) < 3:
        return None
    ys = np.asarray(kp2d)[good, 1]
    span = float(np.percentile(ys, 97) - np.percentile(ys, 3))
    return span if span > 8.0 else None


def hand_crop_spec(kp2d: np.ndarray, conf: np.ndarray, side: str, cfg: dict) -> dict | None:
    """Place a hand crop for `side` ('l' or 'r') from the body pose.

    Returns {"cx","cy","hand_size","crop_side","source"} in full-res pixels or
    None when the body wrist/elbow is not confident enough.  hand_size is the
    estimated hand length: `hand_size_forearm_ratio` x forearm length, with a
    body-height fallback when the forearm is unreliable.
    """
    w_i, e_i = IDX[f"{side}_wrist"], IDX[f"{side}_elbow"]
    min_wc = float(cfg.get("min_wrist_confidence", 0.3))
    if not np.isfinite(kp2d[[w_i, e_i]]).all() or float(conf[w_i]) < min_wc:
        return None
    wrist = np.asarray(kp2d[w_i], dtype=float)
    elbow = np.asarray(kp2d[e_i], dtype=float)
    forearm = wrist - elbow
    flen = float(np.linalg.norm(forearm))
    # crop geometry (direction + forearm-based size) trusts the elbow only
    # above min_elbow_confidence; between the cleanup gate and that threshold
    # the elbow still tracks the arm but is too uncertain to aim the crop
    min_ec = float(cfg.get("min_elbow_confidence", min_wc))
    ratio = float(cfg.get("hand_size_forearm_ratio", 0.75))
    hand_size = ratio * flen if (flen > 8.0 and float(conf[e_i]) >= min_ec) else None
    source = "forearm"
    if hand_size is None or not np.isfinite(hand_size) or hand_size < 6.0:
        bh = body_height_px(kp2d, conf)
        if bh is None:
            return None
        hand_size = float(cfg.get("hand_size_body_ratio", 0.11)) * bh
        source = "body_height"
    else:
        # Floor the forearm-based size at the body-height estimate: when the
        # arm points at the camera the projected forearm collapses, so the
        # forearm-based hand size (and crop) shrinks far below the apparent
        # hand, which is closer to the camera and looks larger, not smaller.
        # Measured on samples/real/DOOOOM.mp4 (arm forward, left hand):
        # floor factor 1.0 lifted segment detection 31.7% -> 92.7%; 1.3
        # over-enlarged crops and wrong-hand hits exploded (6 -> 85).
        bh = body_height_px(kp2d, conf)
        if bh is not None:
            hs_body = float(cfg.get("hand_size_body_ratio", 0.11)) * bh
            floor = float(cfg.get("hand_size_body_floor_factor", 1.0)) * hs_body
            if floor > hand_size:
                hand_size = floor
                source = "body_height"
    if float(conf[e_i]) >= min_ec and flen > 1e-6:
        direction = forearm / flen
    else:
        # elbow not confident (its cleaned position may be a frozen gap-fill):
        # place the crop along shoulder->wrist instead of elbow->wrist
        s_i = IDX[f"{side}_shoulder"]
        sw = wrist - np.asarray(kp2d[s_i], dtype=float)
        swl = float(np.linalg.norm(sw))
        if float(conf[s_i]) >= min_wc and swl > 8.0:
            direction = sw / swl
        elif flen > 1e-6:
            direction = forearm / flen
        else:
            direction = np.array([0.0, 1.0])  # downwards in image coords
    center = wrist + 0.35 * hand_size * direction
    crop_side = float(cfg.get("crop_scale", 2.5)) * hand_size
    return {"cx": float(center[0]), "cy": float(center[1]), "hand_size": float(hand_size),
            "crop_side": float(crop_side), "source": source,
            "wrist": [float(wrist[0]), float(wrist[1])],
            "dir": [float(direction[0]), float(direction[1])]}


def head_crop_spec(kp2d: np.ndarray, conf: np.ndarray, cfg: dict, min_conf: float = 0.3) -> dict | None:
    """Place a head crop from the body pose (centre = unified `head` joint,
    size = head height estimated from shoulder width or body height)."""
    h_i = IDX["head"]
    if not np.isfinite(kp2d[h_i]).all() or float(conf[h_i]) < min_conf:
        return None
    head = np.asarray(kp2d[h_i], dtype=float)
    ls_i, rs_i = IDX["l_shoulder"], IDX["r_shoulder"]
    head_h = None
    if float(conf[ls_i]) >= min_conf and float(conf[rs_i]) >= min_conf:
        sw = float(np.linalg.norm(np.asarray(kp2d[ls_i]) - np.asarray(kp2d[rs_i])))
        if sw > 8.0:
            head_h = float(cfg.get("head_size_shoulder_ratio", 0.6)) * sw
    source = "shoulder_width"
    if head_h is None or head_h < 6.0:
        bh = body_height_px(kp2d, conf)
        if bh is None:
            return None
        head_h = float(cfg.get("head_size_body_ratio", 0.13)) * bh
        source = "body_height"
    crop_side = float(cfg.get("crop_scale", 2.0)) * head_h
    return {"cx": float(head[0]), "cy": float(head[1]), "head_size": float(head_h),
            "crop_side": float(crop_side), "source": source}
