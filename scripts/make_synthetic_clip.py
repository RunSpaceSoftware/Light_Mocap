"""Generate a synthetic moving-person test clip (shaded 3D-ish figure).

MediaPipe Pose will not detect flat stick figures; it needs a human-like
silhouette with volume and skin tones.  This renders a shaded figure (ellipse
head with face tone, torso, arms with elbows, legs with knees, hands/feet)
that walks in place: arm swings, leg lifts, torso sway.  640x720, 30 fps.
Synthetic clip -> tests the motion machinery, not real-world accuracy.
"""
from __future__ import annotations

import math
import sys

import cv2
import numpy as np

W, H = 640, 720
FPS = 30


def _pt(x, y):
    return (int(round(x)), int(round(y)))


def draw_person(img: np.ndarray, t: float) -> None:
    cx = W / 2 + 10 * math.sin(2 * math.pi * 0.5 * t)
    hip_y = 300 + 5 * math.sin(2 * math.pi * 1.0 * t)
    lean = 0.08 * math.sin(2 * math.pi * 0.5 * t)  # torso side sway
    sh_y = hip_y - 190
    sh_c = (cx + 200 * lean, sh_y)
    sh_pt = _pt(sh_c[0], sh_c[1])

    SKIN = (150, 175, 215)     # BGR-ish light skin
    SHIRT = (60, 80, 130)
    PANTS = (50, 55, 70)
    HAIR = (30, 30, 35)

    # legs: walk-in-place, hip -> knee -> ankle -> foot
    for side, ph in ((-1, 0.0), (1, math.pi)):
        a = 0.55 * math.sin(2 * math.pi * 1.0 * t + ph)
        hip = _pt(cx + side * 38, hip_y)
        knee = _pt(cx + side * 38 + 55 * math.sin(a), hip_y + 95 * math.cos(a * 0.6))
        ankle = _pt(knee[0] + 20 * math.sin(a - 0.6), knee[1] + 95)
        cv2.line(img, hip, knee, PANTS, 34, cv2.LINE_AA)
        cv2.line(img, knee, ankle, PANTS, 28, cv2.LINE_AA)
        foot = _pt(ankle[0] + side * 18, ankle[1] + 10)
        cv2.line(img, ankle, foot, (35, 35, 40), 20, cv2.LINE_AA)   # shoe

    # torso
    cv2.line(img, _pt(cx, hip_y + 10), sh_pt, SHIRT, 70, cv2.LINE_AA)
    cv2.ellipse(img, _pt(cx + 100 * lean, (hip_y + sh_y) / 2 + 30), (68, 95), 0, 0, 360, SHIRT, -1, cv2.LINE_AA)
    # shoulders
    cv2.line(img, _pt(sh_c[0] - 78, sh_y + 5), _pt(sh_c[0] + 78, sh_y + 5), SHIRT, 32, cv2.LINE_AA)
    cv2.line(img, _pt(sh_c[0] - 78, sh_y + 5), _pt(sh_c[0] + 78, sh_y + 5), SHIRT, 32, cv2.LINE_AA)

    # arms: swing opposite legs
    for side, ph in ((-1, 0.0), (1, math.pi)):
        a = 0.7 * math.sin(2 * math.pi * 1.0 * t + ph + math.pi)
        sx, sy = sh_c[0] + side * 82, sh_y + 8
        ex, ey = sx + 18 * math.sin(a), sy + 85
        wx, wy = ex + 30 * math.sin(a + 0.4), ey + 80
        cv2.line(img, _pt(sx, sy), _pt(ex, ey), SHIRT, 26, cv2.LINE_AA)
        cv2.line(img, _pt(ex, ey), _pt(wx, wy), SKIN, 22, cv2.LINE_AA)  # bare forearm
        cv2.circle(img, _pt(wx, wy + 8), 14, SKIN, -1, cv2.LINE_AA)      # hand

    # neck + head
    cv2.line(img, _pt(sh_c[0], sh_y - 5), _pt(sh_c[0], sh_y - 30), SKIN, 22, cv2.LINE_AA)
    hc = _pt(sh_c[0], sh_y - 68)
    cv2.ellipse(img, hc, (34, 42), 0, 0, 360, SKIN, -1, cv2.LINE_AA)
    cv2.ellipse(img, _pt(hc[0], hc[1] - 16), (35, 26), 0, 180, 360, HAIR, -1, cv2.LINE_AA)  # hair
    # face hints (eyes)
    cv2.circle(img, _pt(hc[0] - 12, hc[1] - 2), 3, (40, 40, 45), -1)
    cv2.circle(img, _pt(hc[0] + 12, hc[1] - 2), 3, (40, 40, 45), -1)


def make_clip(out_path: str, n: int = 180) -> None:
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit(f"could not open writer for {out_path}")
    for i in range(n):
        img = np.full((H, W, 3), 235, np.uint8)
        draw_person(img, i / FPS)
        vw.write(img)
    vw.release()
    print(f"wrote {out_path} ({n} frames @ {FPS} fps, {W}x{H})")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "samples/synthetic_walk.mp4"
    make_clip(out)
