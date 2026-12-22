"""Face overlay drawing + live blendshape panel (QPainter, no OpenGL).

The overlay draws a simplified face outline (jaw, brows, eyes, lips, nose)
from the 478 MediaPipe FaceLandmarker landmarks stored in the run's
`.face.npz` sidecar.  The panel shows the main blendshape bars (jawOpen,
mouthSmile L/R, eyeBlink L/R, browInnerUp, eyeWide, mouthFrown, mouthPucker,
browDown) for the current frame and follows the timeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from . import theme

# MediaPipe face-mesh index chains (simplified outline)
FACE_CHAINS = {
    # face-oval contour (image-left 127 ... chin 152 ... image-right 356)
    "oval": [127, 162, 21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251, 389, 356,
             454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127],
    "brow_l": [70, 63, 105, 66, 107],
    "brow_r": [336, 296, 334, 293, 300],
    "eye_l": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33],
    "eye_r": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263],
    "lips_out": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61],
    "lips_in": [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78],
    "nose": [168, 6, 197, 195, 5, 4, 1, 2, 98, 97, 326, 327, 168],
}
FACE_COLOR = (80, 210, 240)      # BGR yellow-ish
# blendshapes shown in the live panel (name, label)
PANEL_SHAPES = [
    ("jawOpen", "jaw open"), ("mouthSmileLeft", "smile L"), ("mouthSmileRight", "smile R"),
    ("eyeBlinkLeft", "blink L"), ("eyeBlinkRight", "blink R"),
    ("browInnerUp", "brow inner up"), ("browDownLeft", "brow down L"), ("browDownRight", "brow down R"),
    ("eyeWideLeft", "eye wide L"), ("eyeWideRight", "eye wide R"),
    ("mouthFrownLeft", "frown L"), ("mouthFrownRight", "frown R"),
    ("mouthPucker", "pucker"), ("mouthFunnel", "funnel"), ("jawLeft", "jaw left"), ("jawRight", "jaw right"),
]


def draw_face_outline(img: np.ndarray, pts2d: np.ndarray | None,
                      color: tuple[int, int, int] = FACE_COLOR) -> np.ndarray:
    """Draw the simplified face outline on a copy of `img` (output-frame
    pixels, (478, 2))."""
    if pts2d is None:
        return img
    import cv2

    p = np.asarray(pts2d, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 468 or p.shape[1] < 2 or not np.isfinite(p).all():
        return img
    out = img.copy()
    h, w = out.shape[:2]
    for name, chain in FACE_CHAINS.items():
        pts = [(int(np.clip(p[i, 0], -10000, 10000)), int(np.clip(p[i, 1], -10000, 10000)))
               for i in chain if i < len(p)]
        if len(pts) >= 2:
            cv2.polylines(out, [np.array(pts, dtype=np.int32).reshape(-1, 1, 2)], False,
                          color, 1, cv2.LINE_AA)
    # eyes/lips lightly filled? keep it an outline: small dots on key points
    for i in (33, 133, 362, 263, 61, 291, 13, 14, 1, 168):
        if i < len(p):
            cv2.circle(out, (int(round(p[i, 0])), int(round(p[i, 1]))), 1, color, -1, cv2.LINE_AA)
    return out


class FacePanel(QWidget):
    """Live blendshape bar panel for the current frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(110)
        self._names: list[str] = []
        self._bs: np.ndarray | None = None
        self._states: np.ndarray | None = None
        self._frame = 0
        self._title = "no face run - enable 'Head and face' and run"

    def set_data(self, names: list[str] | None, bs: np.ndarray | None,
                 states: np.ndarray | None = None, title: str = "") -> None:
        self._names = list(names or [])
        self._bs = None if bs is None else np.asarray(bs, dtype=float)
        self._states = None if states is None else np.asarray(states)
        if title:
            self._title = title
        self.update()

    def set_frame(self, t: int) -> None:
        self._frame = int(t)
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        try:
            self._paint(p)
        finally:
            p.end()

    def _paint(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(theme.BG_DEEP))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QColor(theme.TEXT_MUTED))
        p.drawText(8, 16, "Face blendshapes (current frame)" if self._bs is not None else "Face")
        if self._bs is None or not len(self._names):
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(8, 36, self._title)
            return
        t = min(max(self._frame, 0), len(self._bs) - 1)
        row = self._bs[t]
        idx = {n: i for i, n in enumerate(self._names)}
        state_txt = ""
        if self._states is not None and t < len(self._states):
            names = ("relaxed", "tracked", "held", "turned_away", "faded")
            s = int(self._states[t])
            state_txt = names[s] if 0 <= s < len(names) else str(s)
        p.setPen(QColor(theme.TEXT))
        p.drawText(8, 32, f"frame {t}" + (f"  state: {state_txt}" if state_txt else ""))
        y = 44
        label_w = 92
        bar_x = 8 + label_w
        bar_w = max(w - bar_x - 44, 20)
        row_h = max(10, min(18, (h - y - 6) // max(len(PANEL_SHAPES), 1)))
        for name, label in PANEL_SHAPES:
            if name not in idx:
                continue
            v = float(np.clip(row[idx[name]], 0.0, 1.0))
            p.setPen(QColor(theme.TEXT_MUTED))
            p.drawText(8, y + row_h - 4, label)
            p.fillRect(bar_x, y + 2, bar_w, max(row_h - 5, 3), QColor(theme.SURFACE_RAISED))
            col = QColor(theme.WARNING) if v > 0.05 else QColor(theme.BORDER_STRONG)
            p.fillRect(bar_x, y + 2, int(v * bar_w), max(row_h - 5, 3), col)
            p.setPen(QColor(theme.TEXT))
            p.drawText(bar_x + bar_w + 4, y + row_h - 4, f"{v:.2f}")
            y += row_h
            if y > h - 8:
                break


def face_from_npz(z) -> dict | None:
    """Extract the face overlay/blendshape arrays stored in a `.face.npz`."""
    if "face_pts" not in z.files:
        return None
    out = {"pts": np.asarray(z["face_pts"], dtype=float)}
    if "face_blendshapes" in z.files:
        out["blendshapes"] = np.asarray(z["face_blendshapes"], dtype=float)
    if "face_names" in z.files:
        out["names"] = [str(n) for n in z["face_names"].tolist()]
    if "face_state" in z.files:
        out["state"] = np.asarray(z["face_state"])
    if "face_valid" in z.files:
        out["valid"] = np.asarray(z["face_valid"], dtype=bool)
    return out


# hand state strip colours (match preview.HAND_COLORS / state styles)
STRIP_COLORS = {
    1: (64, 200, 110),    # tracked: green
    3: (170, 140, 230),   # blend_in: violet
    2: (240, 170, 60),    # predicted: orange
    4: (200, 90, 90),     # faded: red
    0: (90, 90, 90),      # relaxed: grey
}
STRIP_NAMES = {0: "relaxed", 1: "tracked", 2: "predicted", 3: "blend_in", 4: "faded"}


class HandStateStrip(QWidget):
    """Per-hand state strip under the timeline: one thin row per hand with a
    coloured block per frame (tracked, blend-in, predicted, faded, relaxed)
    and a marker at the current frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(44)
        self.setMaximumHeight(56)
        self._state: dict[str, np.ndarray | None] = {"l": None, "r": None}
        self._frame = 0
        self._n = 0

    def set_data(self, hands: dict | None, n_frames: int) -> None:
        self._state = {"l": None, "r": None}
        if hands:
            for side in ("l", "r"):
                d = hands.get(side)
                if d and d.get("state") is not None:
                    self._state[side] = np.asarray(d["state"])
        self._n = int(n_frames)
        self.update()

    def set_frame(self, t: int) -> None:
        self._frame = int(t)
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        try:
            w, h = self.width(), self.height()
            p.fillRect(0, 0, w, h, QColor(theme.BG_DEEP))
            p.setPen(QColor(theme.TEXT_MUTED))
            p.drawText(6, 12, "Hand states: tracked solid, blend-in violet, predicted orange, faded red, relaxed grey")
            left = 6
            top = 18
            row_h = max(8, (h - top - 4) // 2)
            bar_w = max(w - left - 6, 10)
            n = max(self._n, 1)
            for k, side in enumerate(("l", "r")):
                y = top + k * row_h
                p.setPen(QColor(theme.TEXT_MUTED))
                p.drawText(left, y + row_h - 2, side.upper())
                x0 = left + 14
                bw = max(bar_w - 14, 10)
                p.fillRect(x0, y + 1, bw, max(row_h - 4, 3), QColor(theme.SURFACE_RAISED))
                st = self._state.get(side)
                if st is not None and len(st):
                    sx = bw / float(n)
                    blocks = []
                    cur = int(st[0])
                    start = 0
                    for i in range(1, len(st) + 1):
                        v = int(st[i]) if i < len(st) else -1
                        if v != cur:
                            blocks.append((start, i, cur))
                            cur, start = v, i
                    for a, b, code in blocks:
                        col = QColor(*STRIP_COLORS.get(code, (90, 90, 90)))
                        p.fillRect(int(x0 + a * sx), y + 1, max(int((b - a) * sx), 1),
                                   max(row_h - 4, 3), col)
                    p.setPen(QPen(QColor("#ffffff"), 1))
                    fx = int(x0 + min(max(self._frame, 0), n - 1) * sx)
                    p.drawLine(fx, y, fx, y + row_h - 3)
        finally:
            p.end()
