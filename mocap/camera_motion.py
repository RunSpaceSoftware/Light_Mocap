"""Camera-motion diagnostic: sparse optical flow on background points.

The approximate root motion assumes a static camera and used to warn when the
subject's apparent body size changes over the clip.  A body-size change can
come from the subject moving towards/away from the camera OR from camera
motion (pan/zoom/roll); this module measures the camera itself:

  - frames are streamed sequentially (the clip is never held in memory);
  - the person box (bounding box of the confident 2D keypoints of the
    previous frame, padded) is masked out, leaving background;
  - corner features on the background are tracked between consecutive frames
    with Lucas-Kanade optical flow (forward-backward checked, 0.5 px);
  - per frame: translation = median point displacement (robust to the
    subject's shadow/occluded points), zoom (scale) and roll (degrees) =
    least-squares similarity around the point centroid, only when the tracked
    points span at least `min_spread` of the frame; wild increments are
    rejected;
  - cumulative pan (px), zoom (factor) and roll (deg) relative to frame 0 are
    recorded per frame;
  - a frame with too little textured background (flat synthetic backdrop)
    makes the check `inconclusive` instead of guessing.

`camera_moved` is True when the maximum cumulative pan, zoom change or roll
exceed `config.yaml camera_motion.max_pan_frac / max_zoom_change /
max_rotation_deg`.  If the camera is static the body-size warning is replaced
by a statement that the body-size change is the subject's own motion; if it
moved the warning is kept with the measured numbers.  The report is stored in
`RunResult.camera_motion`, in the metrics (`camera_motion`) and shown in the
GUI Quality tab.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

DEFAULTS = {
    "enabled": True,
    "work_size": 480,        # tracking resolution (max side, px)
    "max_corners": 150,      # background features tracked
    "quality_level": 0.003,
    "min_distance": 5,
    "box_pad": 0.08,         # person box padding (fraction of max box side)
    "conf_gate": 0.3,        # keypoints below this confidence do not set the box
    "min_points": 12,        # fewer tracked points -> frame invalid
    "min_spread": 0.15,      # tracked points must span this fraction of frame (std*2)
    "redetect_every": 30,    # frames between full feature re-detections
    "max_inc_px_frac": 0.03,  # reject a frame moving > 3% of width in one step
    "texture_grad": 20.0,    # gradient magnitude counted as texture (0-255 scale)
    "min_texture_frac": 0.05,  # less textured background -> inconclusive
    "back_check_px": 0.5,
    "max_pan_frac": 0.05,    # moved if cumulative pan >= 5% of frame width
    "max_zoom_change": 0.04,  # moved if |cumulative zoom - 1| >= 4%
    "max_rotation_deg": 1.5,  # moved if |cumulative roll| >= 1.5 deg
}

_MSG_FLAT = "background has too little texture to measure camera motion"


def _cfg(cfg: dict | None) -> dict:
    base = dict(DEFAULTS)
    if cfg:
        base.update(cfg.get("camera_motion") or {})
    return base


def _person_box(kp: np.ndarray | None, conf: np.ndarray | None, gate: float) -> tuple[float, float, float, float] | None:
    """Bounding box (x0, y0, x1, y1) in output pixels of the confident keypoints."""
    if kp is None or len(kp) == 0:
        return None
    ok = np.isfinite(kp).all(axis=1)
    if conf is not None:
        ok &= conf >= gate
    if not ok.any():
        return None
    pts = kp[ok]
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _background_mask(shape: tuple[int, int], box: tuple[float, float, float, float] | None,
                     pad: float, scale: float) -> np.ndarray:
    """uint8 mask (255 = background) excluding the padded person box; `box` in
    output pixels, `scale` output->work pixels."""
    h, w = shape
    mask = np.full((h, w), 255, np.uint8)
    if box is None:
        return mask
    x0, y0, x1, y1 = (v * scale for v in box)
    p = pad * max(x1 - x0, y1 - y0)
    xa = max(int(x0 - p), 0)
    ya = max(int(y0 - p), 0)
    xb = min(int(x1 + p) + 1, w)
    yb = min(int(y1 + p) + 1, h)
    if xb > xa and yb > ya:
        mask[ya:yb, xa:xb] = 0
    return mask


def _texture_frac(gray: np.ndarray, mask: np.ndarray, grad: float) -> float:
    """Fraction of background (mask > 0) pixels with gradient magnitude > grad."""
    bg = mask > 0
    n = int(bg.sum())
    if n == 0:
        return 0.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return float((mag[bg] > grad).mean())


def estimate_camera_motion(video: str | Path, cfg: dict, kp2d: np.ndarray | None = None,
                           conf: np.ndarray | None = None, out_shape: tuple[int, int] | None = None,
                           max_frames: int | None = None) -> dict:
    """Measure camera pan/zoom/roll from background optical flow.

    kp2d (T, J, 2) keypoints in output-frame pixel coordinates and conf (T, J)
    mask the person; without them the whole frame is background (less
    reliable).  Returns a JSON-serialisable report; on any error it returns
    `{"available": False, "error": ...}` instead of raising.
    """
    t0 = time.perf_counter()
    c = _cfg(cfg)
    if not c.get("enabled", True):
        return {"available": False, "skipped": True}
    from .io import video_reader as vr

    cfg_v = (cfg or {}).get("video") or {}
    try:
        info = vr.probe(video, cfg_v.get("max_side", 960))
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}
    out_w, out_h = out_shape if out_shape else (info.out_width, info.out_height)
    work = int(c.get("work_size", 480))
    scale = min(1.0, float(work) / max(out_w, out_h, 1))
    ww, wh = max(int(round(out_w * scale)), 8), max(int(round(out_h * scale)), 8)
    gate = float(c.get("conf_gate", 0.3))
    pad = float(c.get("box_pad", 0.08))
    max_corners = int(c.get("max_corners", 150))
    qual = float(c.get("quality_level", 0.003))
    min_dist = float(c.get("min_distance", 5))
    min_pts = int(c.get("min_points", 12))
    min_spread = float(c.get("min_spread", 0.15))
    redetect_every = int(c.get("redetect_every", 30))
    max_inc = float(c.get("max_inc_px_frac", 0.03)) * out_w
    back_px = float(c.get("back_check_px", 0.5))
    tex_grad = float(c.get("texture_grad", 20.0))
    min_tex = float(c.get("min_texture_frac", 0.05))
    lk = dict(winSize=(15, 15), maxLevel=2,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def box_at(i: int):
        if kp2d is None or i < 0 or i >= len(kp2d):
            return None
        cf = conf[i] if conf is not None and i < len(conf) else None
        return _person_box(kp2d[i], cf, gate)

    def mask_at(i: int):
        return _background_mask((wh, ww), box_at(i), pad, scale)

    n_frames = 0
    cx = cy = cl = cr = 0.0
    cum = [(0.0, 0.0, 1.0, 0.0)]
    valid = [True]
    inc = []
    n_skip = 0
    tex: list[float] = []
    prev_gray = None
    p0: np.ndarray | None = None
    since = 0
    t_flow = time.perf_counter()
    try:
        for fr in vr.iter_frames(video, target_fps=cfg_v.get("constant_fps"),
                                 max_side=cfg_v.get("max_side", 960)):
            img = fr.image
            if img is None:
                continue
            i = n_frames
            n_frames += 1
            gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if gray.shape[1] != ww or gray.shape[0] != wh:
                gray = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA)
            if prev_gray is None:
                prev_gray = gray
                continue
            if len(tex) < 10:
                tex.append(_texture_frac(prev_gray, mask_at(i - 1), tex_grad))
            if p0 is None or len(p0) < 2 * min_pts or since >= redetect_every:
                pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=max_corners, qualityLevel=qual,
                                              minDistance=min_dist, mask=mask_at(i - 1), blockSize=7)
                p0 = None if pts is None else pts.reshape(-1, 2).astype(np.float32)
                since = 0
            since += 1
            ok = False
            dx = dy = 0.0
            s = 1.0
            r = 0.0
            if p0 is not None and len(p0) >= min_pts:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
                back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk)
                if p1 is not None and st is not None and back is not None and st2 is not None:
                    b1 = p1.reshape(-1, 2)
                    good = ((st.reshape(-1) == 1) & (st2.reshape(-1) == 1) &
                            (np.linalg.norm(back.reshape(-1, 2) - p0, axis=1) < back_px))
                    a = p0[good].astype(np.float64)
                    b = b1[good].astype(np.float64)
                    if len(b) >= min_pts:
                        cm = mask_at(i)
                        xi = np.clip(np.round(b[:, 0]).astype(int), 0, ww - 1)
                        yi = np.clip(np.round(b[:, 1]).astype(int), 0, wh - 1)
                        sel = (cm[yi, xi] > 0)
                        sel &= (b[:, 0] > 1) & (b[:, 0] < ww - 1) & (b[:, 1] > 1) & (b[:, 1] < wh - 1)
                        a, b = a[sel], b[sel]
                    if len(a) >= min_pts:
                        d = b - a
                        med = np.median(d, axis=0)
                        keep = np.linalg.norm(d - med, axis=1) < 1.5
                        if int(keep.sum()) >= min_pts:
                            A, B = a[keep], b[keep]
                            ma, mb = A.mean(0), B.mean(0)
                            Aa, Bb = A - ma, B - mb
                            den = float((Aa ** 2).sum())
                            spread = min(2.0 * float(Aa[:, 0].std()) / ww, 2.0 * float(Aa[:, 1].std()) / wh)
                            p0 = B.astype(np.float32)
                            if den > 1e-6 and spread >= min_spread:
                                cc = complex((Aa[:, 0] * Bb[:, 0] + Aa[:, 1] * Bb[:, 1]).sum() / den,
                                             (Aa[:, 0] * Bb[:, 1] - Aa[:, 1] * Bb[:, 0]).sum() / den)
                                s = abs(cc)
                                r = float(np.degrees(np.angle(cc)))
                                # translation = median displacement (robust)
                                dx, dy = float(med[0]) / scale, float(med[1]) / scale
                                if abs(s - 1.0) < 0.02 and abs(r) < 1.0 and np.hypot(dx, dy) < max_inc:
                                    ok = True
                        else:
                            p0 = None
                    else:
                        p0 = None
            if ok:
                cx += dx
                cy += dy
                cl += float(np.log(s))
                cr += r
                inc.append((dx, dy, float(np.log(s)), r))
            else:
                n_skip += 1
            cum.append((cx, cy, float(np.exp(cl)), cr))
            valid.append(ok)
            prev_gray = gray
            if max_frames is not None and n_frames >= max_frames:
                break
    except Exception as exc:  # noqa: BLE001 - diagnostics must never break the run
        return {"available": False, "error": str(exc)}
    flow_s = time.perf_counter() - t_flow
    if n_frames < 2:
        return {"available": False, "error": "not enough frames"}
    T = len(cum)
    arr = np.asarray(cum, float)
    px, py, zm, rr = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    pan_max = float(np.hypot(px, py).max())
    pan_frac = pan_max / max(out_w, 1)
    zm_min, zm_max = float(zm.min()), float(zm.max())
    zoom_change = float(max(abs(zm_max - 1.0), abs(zm_min - 1.0)))
    rot_max = float(np.max(np.abs(rr)))
    tex_med = float(np.median(tex)) if tex else 0.0
    texture_ok = tex_med >= min_tex
    thr = {"max_pan_frac": float(c.get("max_pan_frac", 0.05)),
           "max_zoom_change": float(c.get("max_zoom_change", 0.04)),
           "max_rotation_deg": float(c.get("max_rotation_deg", 1.5))}
    if not texture_ok:
        moved = False
        static = False
        inconclusive = True
        reason = _MSG_FLAT
    else:
        moved = bool(pan_frac >= thr["max_pan_frac"] or zoom_change >= thr["max_zoom_change"]
                     or rot_max >= thr["max_rotation_deg"])
        static = not moved
        inconclusive = False
        reason = "camera moving" if moved else "camera static"
    return {
        "available": True,
        "method": "sparse optical flow (Lucas-Kanade + least-squares similarity) on background points",
        "frames": T,
        "valid_frames": int(sum(valid)),
        "out_size": [int(out_w), int(out_h)],
        "work_size": [int(ww), int(wh)],
        "pan_x_px": [round(float(v), 2) for v in px],
        "pan_y_px": [round(float(v), 2) for v in py],
        "zoom": [round(float(v), 4) for v in zm],
        "rotation_deg": [round(float(v), 3) for v in rr],
        "pan_max_px": round(pan_max, 2),
        "pan_frac": round(pan_frac, 5),
        "zoom_range": [round(zm_min, 4), round(zm_max, 4)],
        "zoom_change": round(zoom_change, 4),
        "rotation_max_deg": round(rot_max, 3),
        "texture_frac": round(tex_med, 4),
        "texture_ok": bool(texture_ok),
        "camera_moved": bool(moved),
        "static": bool(static),
        "inconclusive": bool(inconclusive),
        "reason": reason,
        "thresholds": thr,
        "flow_s": round(flow_s, 2),
        "total_s": round(time.perf_counter() - t0, 2),
    }


def camera_summary(cm: dict) -> str:
    """One-line human summary of a camera-motion report."""
    if not cm or not cm.get("available", False):
        if cm and cm.get("skipped"):
            return "camera motion check disabled"
        return "camera motion check unavailable" + (f" ({cm.get('error')})" if cm and cm.get("error") else "")
    if cm.get("inconclusive"):
        return f"camera motion inconclusive ({cm.get('reason', 'flat background')})"
    pan = 100.0 * float(cm.get("pan_frac", 0.0))
    zoom = 100.0 * float(cm.get("zoom_change", 0.0))
    rot = float(cm.get("rotation_max_deg", 0.0))
    state = "moving" if cm.get("camera_moved") else "static"
    return (f"camera {state}: background pan {pan:.1f}% of width "
            f"({cm.get('pan_max_px', 0.0):.0f} px), zoom {zoom:.1f}%, roll {rot:.2f} deg "
            f"({cm.get('valid_frames', 0)}/{cm.get('frames', 0)} frames)")


def apply_camera_warnings(result, cm: dict) -> None:
    """Update `result.warnings` from the camera-motion measurement.

    - camera static: replace the body-size 'Camera may be moving' warning with
      an explanation that the body-size change is the subject's own motion;
    - camera moved: keep the warning with the measured pan/zoom numbers;
    - inconclusive: leave the existing warning untouched.
    """
    from .pipeline import QualityWarning

    if not cm or not cm.get("available", False) or cm.get("inconclusive"):
        return
    old = [w for w in result.warnings if "Camera may be moving" in str(w)]
    drift = float((result.root_motion or {}).get("drift", 0.0))
    for w in old:
        try:
            result.warnings.remove(w)
        except ValueError:
            pass
    if cm.get("camera_moved"):
        msg = (f"Camera moving: background pan {100.0 * cm.get('pan_frac', 0.0):.1f}% of width, "
               f"zoom {100.0 * cm.get('zoom_change', 0.0):.1f}%, roll {cm.get('rotation_max_deg', 0.0):.2f} deg "
               f"over the clip - root motion is approximate and may be wrong.")
        result.warnings.append(QualityWarning(msg, category="camera"))
    elif old:
        msg = (f"Camera static (background pan {100.0 * cm.get('pan_frac', 0.0):.1f}% of width, "
               f"zoom {100.0 * cm.get('zoom_change', 0.0):.1f}%): the "
               f"{100.0 * drift:.0f}% body-size change over the clip is the subject's own motion, "
               f"not camera zoom.")
        result.warnings.append(QualityWarning(msg, category="camera_static"))
    elif drift > 0:
        msg = (f"Camera static (background pan {100.0 * cm.get('pan_frac', 0.0):.1f}% of width, "
               f"zoom {100.0 * cm.get('zoom_change', 0.0):.1f}%): the "
               f"{100.0 * drift:.0f}% body-size change over the clip is the subject's own motion.")
        result.warnings.append(QualityWarning(msg, category="camera_static"))
