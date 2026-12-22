"""Software 3D skeleton view (QPainter, no OpenGL/GPU).

Draws the FK skeleton from a parsed BVH (or joint positions), a floor grid, a
root path trail and a world-axes triad, with orbit (drag), zoom (wheel) and a
reset.  Left-drag orbits, right-drag pans, wheel zooms.

Positions are the project's y-up world axes (x right, y up, z depth).  The
default view looks from the front (+z towards the viewer, i.e. the same side
as the video when the person faces the camera).
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from . import theme

BONES = [
    ("pelvis", "spine"), ("spine", "thorax"), ("thorax", "neck"), ("neck", "head"),
    ("head", "head_top"),
    ("pelvis", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_heel"),
    ("l_ankle", "l_toe"),
    ("pelvis", "r_hip"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_heel"),
    ("r_ankle", "r_toe"),
    ("thorax", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("l_wrist", "hand_l"),
    ("thorax", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("r_wrist", "hand_r"),
]
BASE_NAMES = {n for pair in BONES for n in pair}
# thin finger lines: left cyan / right orange (same colours as the 2D overlay)
HAND_COLORS = {"l": "#38d0c8", "r": "#f0a040"}


def _finger_parent_map() -> dict[str, str]:
    from ..skeleton.hand_model import all_finger_joints

    return {name: parent for name, parent, _lm, _f, _s in all_finger_joints()}


class SkeletonView(QWidget):
    frameClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(280, 240)
        self.setMouseTracking(False)
        self._names: list[str] = []
        self._idx: dict[str, int] = {}
        self._pos: np.ndarray | None = None      # (T, J, 3) metres (display units)
        self._root_trail: np.ndarray | None = None   # (T, 3)
        self._frame = 0
        self._yaw = 0.0        # degrees, 0 = front view (looking along -z)
        self._pitch = 0.0      # degrees, positive looks from above
        self._zoom = 1.0
        self._pan = (0.0, 0.0)
        self._center = np.zeros(3)
        self._radius = 1.0
        self._last_mouse = None
        self._drag_mode = None
        self._compact = False
        self._highlight = False
        self._title = ""
        self._height = 1.8
        self._extra_bones: list[tuple[int, int, str]] = []
        self._head_rot: np.ndarray | None = None   # (T, 3, 3) world rotation of head

    # ---- data -------------------------------------------------------------
    def set_head_rotations(self, head_rot: np.ndarray | None) -> None:
        """Head world rotations (T, 3, 3) to draw the 3D head preview."""
        self._head_rot = None if head_rot is None else np.asarray(head_rot, dtype=float)
        self.update()

    def set_skeleton(self, names: list[str], positions: np.ndarray | None,
                     root_trail: np.ndarray | None = None,
                     parents: list[int] | None = None,
                     head_rot: np.ndarray | None = None) -> None:
        self._names = list(names)
        self._idx = {n: i for i, n in enumerate(self._names)}
        self._pos = None if positions is None else np.asarray(positions, dtype=float)
        self._root_trail = None if root_trail is None else np.asarray(root_trail, dtype=float)
        self._head_rot = None if head_rot is None else np.asarray(head_rot, dtype=float)
        # extra (finger) joints: parent name -> joint name; parents array from
        # the BVH when given, otherwise the hand naming convention
        self._extra_bones = []
        pmap: dict[str, str] = {}
        if parents is not None and len(parents) == len(self._names):
            for i, n in enumerate(self._names):
                p = int(parents[i])
                if 0 <= p < len(self._names):
                    pmap[n] = self._names[p]
        else:
            pmap = _finger_parent_map()
        for i, n in enumerate(self._names):
            if n in BASE_NAMES:
                continue
            par = pmap.get(n)
            if par in self._idx:
                side = "l" if n.startswith("l_") else ("r" if n.startswith("r_") else "")
                self._extra_bones.append((self._idx[par], i, side))
        if self._pos is not None and len(self._pos):
            allp = self._pos.reshape(-1, 3)
            allp = allp[np.isfinite(allp).all(axis=1)]
            if len(allp):
                self._center = 0.5 * (allp.min(axis=0) + allp.max(axis=0))
                # keep the floor at y = min y so the grid sits under the feet
                self._center[1] = float(np.percentile(allp[:, 1], 2))
                ext = allp.max(axis=0) - allp.min(axis=0)
                self._radius = max(float(np.linalg.norm(ext)) * 0.5, 0.4)
                # vertical extent above the floor (for the fit in _project)
                self._height = max(float(allp[:, 1].max() - self._center[1]), 0.3)
        self._frame = min(self._frame, max(len(self._pos) - 1, 0)) if self._pos is not None else 0
        self.update()

    def set_frame(self, t: int) -> None:
        self._frame = int(t)
        self.update()

    def reset_view(self) -> None:
        self._yaw = 0.0
        self._pitch = 0.0
        self._zoom = 1.0
        self._pan = (0.0, 0.0)
        self.update()

    @property
    def yaw(self) -> float:
        return self._yaw

    @property
    def pitch(self) -> float:
        return self._pitch

    # ---- projection -------------------------------------------------------
    def _rot(self, p: np.ndarray) -> np.ndarray:
        yaw = math.radians(self._yaw)
        pitch = math.radians(self._pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        # yaw about Y
        x = p[..., 0] * cy + p[..., 2] * sy
        z = -p[..., 0] * sy + p[..., 2] * cy
        y = p[..., 1]
        # pitch about X
        y2 = y * cp - z * sp
        z2 = y * sp + z * cp
        return np.stack([x, y2, z2], axis=-1)

    def _project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (screen x, screen y) in pixels and depth z (for sorting).

        The floor (y = _center[1]) is placed near the bottom and the figure
        is scaled to fit both horizontally (half-diagonal radius) and
        vertically (floor to the highest point over the clip), with a top
        strip reserved for the compact-mode title."""
        w, h = (self._render_w, self._render_h) if self._render_w else (max(self.width(), 1), max(self.height(), 1))
        q = self._rot(p - self._center)
        # camera: view from +z looking towards -z; screen y = -y (y up)
        compact = getattr(self, "_compact", False)
        top_m = 28.0 if compact else 10.0
        bot_m = 8.0
        avail = max(h - top_m - bot_m, 10.0)
        height = max(getattr(self, "_height", 1.0), 0.3)
        scale = (0.48 * min(w, h)) / max(self._radius, 1e-6)
        scale = min(scale, avail / height) * self._zoom
        floor_screen = h - bot_m - 0.5 * (avail - height * scale)
        sx = w * 0.5 + q[..., 0] * scale + self._pan[0]
        sy = floor_screen - q[..., 1] * scale + self._pan[1]
        return np.stack([sx, sy], axis=-1), q[..., 2]

    # ---- painting ---------------------------------------------------------
    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        try:
            self._paint(p)
        finally:
            p.end()

    def render_to_image(self, w: int, h: int):
        """ISO render of the current frame to a QImage (no extra widget, no
        event loop): the frame is painted into an offscreen buffer sized
        w x h and returned as Format_RGB888 QImage.  Used by the compare view
        and the diagnostics sheet so per-frame rendering is one paint pass."""
        from PySide6.QtGui import QImage

        w, h = max(int(w), 1), max(int(h), 1)
        img = QImage(w, h, QImage.Format.Format_RGB888)
        img.fill(QColor(theme.BG_DEEP))
        old_w, old_h = self._render_w, self._render_h
        # the projection uses self.width()/self.height(); paint into the image
        # with the requested size by faking the geometry via _render_size
        self._render_w, self._render_h = w, h
        qp = QPainter(img)
        try:
            self._paint(qp)
        finally:
            qp.end()
            self._render_w, self._render_h = old_w, old_h
        return img

    _render_w: int = 0
    _render_h: int = 0

    def _paint(self, p: QPainter) -> None:
        w, h = (self._render_w, self._render_h) if self._render_w else (self.width(), self.height())
        p.fillRect(0, 0, w, h, QColor(theme.BG_DEEP))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # floor grid at the floor level (y = center y), 3 m x 3 m, 0.5 m cells;
        # in compact mode (compare tiles) it is skipped so the figure fills
        # the tile instead of the 3 m floor
        floor_y = self._center[1]
        half = 1.5
        n = 6
        if getattr(self, "_compact", False):
            n = -1
        grid_col = QColor(theme.BORDER)
        pen = QPen(grid_col, 1)
        p.setPen(pen)
        for i in range(-n, n + 1):
            t = i * half / n
            for a, b in (((t, floor_y, -half), (t, floor_y, half)),
                         ((-half, floor_y, t), (half, floor_y, t))):
                seg, _ = self._project(np.array([a, b], dtype=float))
                p.drawLine(QPointF(*seg[0]), QPointF(*seg[1]))
        # world axes triad at the origin of the floor
        if not getattr(self, "_compact", False):
            tri = np.array([[0, 0, 0], [0.35, 0, 0], [0, 0.35, 0], [0, 0, 0.35]], dtype=float)
            tri[:, 1] += floor_y
            sp, _ = self._project(tri)
            for k, col in ((1, theme.DANGER), (2, theme.SUCCESS), (3, theme.ACCENT)):
                p.setPen(QPen(QColor(col), 2))
                p.drawLine(QPointF(*sp[0]), QPointF(*sp[k]))
        # root trail (only drawn when the root actually travels)
        if self._root_trail is not None and len(self._root_trail) > 1:
            trail = self._root_trail
            if float(np.ptp(trail[:, 0])) + float(np.ptp(trail[:, 2])) > 0.01:
                sp, _ = self._project(trail)
                p.setPen(QPen(QColor(theme.ACCENT), 2))
                poly = QPolygonF([QPointF(float(x), float(y)) for x, y in sp])
                p.drawPolyline(poly)
                p.setBrush(QColor(theme.ACCENT_HOVER))
                p.setPen(Qt.PenStyle.NoPen)
                r = 4
                p.drawEllipse(QPointF(float(sp[-1, 0]), float(sp[-1, 1])), r, r)
        if self._pos is None or not len(self._names) or self._frame >= len(self._pos):
            p.setPen(QColor(theme.TEXT_MUTED))
            p.drawText(12, 22, "no skeleton yet - run a clip")
            return
        q = self._pos[self._frame]
        screen, depth = self._project(q)
        segs = []
        for a, b in BONES:
            if a in self._idx and b in self._idx:
                ia, ib = self._idx[a], self._idx[b]
                segs.append((0.5 * (depth[ia] + depth[ib]), ia, ib))
        segs.sort()  # far first (z smaller = farther after rotation? draw far first)
        for _, ia, ib in segs:
            p.setPen(QPen(QColor(theme.ACCENT_HOVER), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(*screen[ia]), QPointF(*screen[ib]))
        # finger chains: thin lines, left cyan / right orange, small joints
        for ia, ib, side in self._extra_bones:
            col = HAND_COLORS.get(side, "#9aa4b2")
            p.setPen(QPen(QColor(col), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(*screen[ia]), QPointF(*screen[ib]))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.DANGER))
        base_idx = {self._idx[n] for n in BASE_NAMES if n in self._idx}
        for j in range(len(screen)):
            if j in base_idx:
                p.drawEllipse(QPointF(*screen[j]), 3.5, 3.5)
        finger_idx = [ib for _ia, ib, _s in self._extra_bones]
        for j in finger_idx:
            col = HAND_COLORS.get(next((s for ia, ib, s in self._extra_bones if ib == j), ""), "#9aa4b2")
            p.setBrush(QColor(col))
            p.drawEllipse(QPointF(*screen[j]), 1.6, 1.6)
        self._paint_head(p, q, screen)
        if getattr(self, "_compact", False):
            # compare pane: label + highlight frame border, like the old
            # compare tiles, drawn by the same painter (no image round-trip)
            title = getattr(self, "_title", "")
            if title:
                p.setPen(QColor(theme.WARNING) if getattr(self, "_highlight", False) else QColor(theme.TEXT))
                p.drawText(10, 22, title)
        else:
            p.setPen(QColor(theme.TEXT_MUTED))
            p.drawText(12, 22, f"frame {self._frame}  yaw {self._yaw:.0f}  pitch {self._pitch:.0f}  "
                               f"zoom {self._zoom:.1f}")
        if getattr(self, "_highlight", False):
            pen = QPen(QColor(theme.WARNING), 4)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(2, 2, max(w - 4, 1), max(h - 4, 1))

    def _paint_head(self, p: QPainter, q: np.ndarray, screen: np.ndarray) -> None:
        """Stylized 3D head preview at the head joint, driven by the BVH head
        rotation (the world rotation of the `head` joint, which includes the
        face-derived head/neck twist): three great circles + face direction
        (nose) + eyes, so head yaw/pitch/roll visibly follow the video."""
        if self._head_rot is None or "head" not in self._idx:
            return
        t = self._frame
        if t < 0 or t >= len(self._head_rot):
            return
        R = self._head_rot[t]
        c = q[self._idx["head"]]
        r = 0.085 * max(self._height / 1.7, 0.5)
        ang = np.linspace(0.0, 2.0 * np.pi, 25)
        ca, sa = np.cos(ang), np.sin(ang)
        circles = [
            np.stack([ca * r, sa * r, np.zeros_like(ca)], axis=1),   # xy (frontal)
            np.stack([ca * r, np.zeros_like(ca), sa * r], axis=1),   # xz (axial)
            np.stack([np.zeros_like(ca), ca * r, sa * r], axis=1),   # yz (sagittal)
        ]
        pen = QPen(QColor("#e8d26a"), 1.6)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for pts in circles:
            world = c + (R @ pts.T).T
            sp, _ = self._project(world)
            poly = QPolygonF([QPointF(float(x), float(y)) for x, y in sp])
            p.drawPolyline(poly)
        # nose / face forward (+Z local) and eyes
        nose = c + R @ np.array([0.0, -0.05 * r, 1.25 * r])
        sp_n, _ = self._project(np.stack([c, nose]))
        p.setPen(QPen(QColor("#f0a040"), 2.4))
        p.drawLine(QPointF(*sp_n[0]), QPointF(*sp_n[1]))
        eyes = c + (R @ np.array([[-0.38 * r, 0.12 * r, 0.85 * r],
                                  [0.38 * r, 0.12 * r, 0.85 * r]]).T).T
        sp_e, _ = self._project(eyes)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#f0e6b0"))
        for q2 in sp_e:
            p.drawEllipse(QPointF(float(q2[0]), float(q2[1])), 2.0, 2.0)

    # ---- interaction ------------------------------------------------------
    def mousePressEvent(self, event):  # noqa: N802
        self._last_mouse = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
        elif event.button() == Qt.MouseButton.RightButton:
            self._drag_mode = "pan"

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._last_mouse is None:
            return
        d = event.position() - self._last_mouse
        self._last_mouse = event.position()
        if self._drag_mode == "orbit":
            self._yaw = (self._yaw + d.x() * 0.5) % 360.0
            self._pitch = max(-89.0, min(89.0, self._pitch + d.y() * 0.5))
            self.update()
        elif self._drag_mode == "pan":
            self._pan = (self._pan[0] + d.x(), self._pan[1] + d.y())
            self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802
        self._drag_mode = None
        self._last_mouse = None

    def wheelEvent(self, event):  # noqa: N802
        steps = event.angleDelta().y() / 120.0
        self._zoom = max(0.15, min(12.0, self._zoom * (1.15 ** steps)))
        self.update()
