"""Main window of the Light Mocap desktop GUI (PySide6, software rendered).

All heavy work runs in a separate WORKER PROCESS (`mocap.gui.worker`), the
window only reads messages from it.  The GUI calls the same pipeline
functions as the CLI; there is no duplicated processing logic.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QProcess, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from .. import __version__
from ..compare import BACKENDS
from ..config import load_config, project_root, resolve
from ..io import video_reader
from ..real_clips import real_dir, startup_check, tracking_model_message, tracking_model_status
from . import settings as gs
from . import theme
from .preview import CompareData, PreviewData, draw_keypoints
from .skeleton3d import SkeletonView

STAGES = ["decode", "detect", "pose", "cleanup", "fit", "export"]
STAGE_WEIGHTS = {"decode": (0.0, 0.05), "detect": (0.05, 0.10), "pose": (0.10, 0.80),
                 "cleanup": (0.80, 0.86), "fit": (0.86, 0.95), "export": (0.95, 1.0)}


def _worker_cmd(job_path: Path) -> tuple[str, list[str]]:
    """Command that starts the worker process (frozen-aware for PyInstaller)."""
    if getattr(sys, "frozen", False):
        return sys.executable, ["--worker", "--job", str(job_path)]
    return sys.executable, ["-m", "mocap.gui.worker", "--job", str(job_path)]


@dataclass
class BatchItem:
    video: str
    out_bvh: str
    status: str = "pending"   # pending | running | done | error | cancelled
    message: str = ""
    metrics: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    person: tuple[float, float] | None = None   # display video pixels (clicked person)


class _VideoLabel(QLabel):
    """Video preview label that reports clicks in image pixel coordinates.

    The pixmap is scaled KeepAspectRatio and centred in the label; the owner
    records the image and pixmap sizes so a click maps back to the frame.
    """
    clicked = Signal(float, float)

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._img_size: tuple[int, int] | None = None
        self._pix_size: tuple[int, int] | None = None
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("Click a person to track that person (first-frame preview)")

    def set_image_mapping(self, img_w: int, img_h: int, pm_w: int, pm_h: int) -> None:
        self._img_size = (int(img_w), int(img_h))
        self._pix_size = (int(pm_w), int(pm_h))

    def mousePressEvent(self, ev):  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton and self._img_size and self._pix_size:
            lw, lh = self.width(), self.height()
            pw, ph = self._pix_size
            ox, oy = (lw - pw) / 2.0, (lh - ph) / 2.0
            px, py = ev.position().x() - ox, ev.position().y() - oy
            if 0 <= px <= pw and 0 <= py <= ph and pw > 0 and ph > 0:
                iw, ih = self._img_size
                self.clicked.emit(px * iw / pw, py * ih / ph)
        super().mousePressEvent(ev)


class TimelineBar(QWidget):
    """Scrubber with playhead, red ticks for problem frames and green ticks
    for M4 foot-contact frames (a foot point on the floor)."""
    seekRequested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(38)
        self.setMaximumHeight(42)
        self._n = 0
        self._frame = 0
        self._marks: set[int] = set()
        self._contact: set[int] = set()
        self._drag = False

    def set_range(self, n: int, marks: set[int] | None = None) -> None:
        self._n = max(0, int(n))
        if marks is not None:
            self._marks = set(marks)
        self._frame = min(self._frame, max(self._n - 1, 0))
        self.update()

    def set_frame(self, t: int) -> None:
        self._frame = max(0, min(int(t), max(self._n - 1, 0)))
        self.update()

    def set_marks(self, marks: set[int]) -> None:
        self._marks = set(marks or ())
        self.update()

    def set_contact_frames(self, frames: set[int] | None) -> None:
        self._contact = set(frames or ())
        self.update()

    def _x_to_frame(self, x: float) -> int:
        w = max(self.width() - 16, 1)
        f = int(round((x - 8) / w * max(self._n - 1, 0)))
        return max(0, min(f, max(self._n - 1, 0)))

    def paintEvent(self, ev):  # noqa: N802
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w, h = self.width(), self.height()
            g = 12
            mid = h * 0.52
            if self._n > 1:
                span = w - 2 * g
                track_pen = QPen(QColor(theme.BORDER_STRONG), 4)
                track_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(track_pen)
                p.drawLine(g, int(mid), g + span, int(mid))
                # played portion of the track
                x_play = g + span * self._frame / (self._n - 1)
                played_pen = QPen(QColor(theme.ACCENT), 4)
                played_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(played_pen)
                p.drawLine(g, int(mid), int(x_play), int(mid))
                # green ticks above the track for foot-contact frames (merge
                # dense frames into bands so a long contact is a solid bar)
                p.setPen(QPen(QColor(theme.SUCCESS), 2))
                last_x = None
                for m in sorted(m for m in self._contact if 0 <= m < self._n):
                    x = g + span * m / (self._n - 1)
                    if last_x is not None and abs(x - last_x) < 1.2:
                        continue
                    last_x = x
                    p.drawLine(int(x), 4, int(x), int(mid - 5))
                # red ticks below the track for problem frames
                p.setPen(QPen(QColor(theme.DANGER), 2))
                marks = sorted(m for m in self._marks if 0 <= m < self._n)
                last_x = None
                for m in marks:
                    x = g + span * m / (self._n - 1)
                    if last_x is not None and abs(x - last_x) < 1.2:
                        continue
                    last_x = x
                    p.drawLine(int(x), int(mid + 5), int(x), h - 13)
                # playhead: accent line + round handle
                p.setPen(QPen(QColor(theme.ACCENT_HOVER), 2))
                p.drawLine(int(x_play), 2, int(x_play), h - 11)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(theme.TEXT_BRIGHT))
                p.drawEllipse(QPointF(x_play, mid), 4.5, 4.5)
            p.setPen(QColor(theme.TEXT_MUTED))
            f = p.font()
            f.setPointSize(8)
            p.setFont(f)
            p.drawText(g, h - 2, f"{self._frame}/{max(self._n, 1)}")
        finally:
            p.end()

    def mousePressEvent(self, ev):  # noqa: N802
        if self._n:
            self._drag = True
            self.seekRequested.emit(self._x_to_frame(ev.position().x()))

    def mouseMoveEvent(self, ev):  # noqa: N802
        if self._drag:
            self.seekRequested.emit(self._x_to_frame(ev.position().x()))

    def mouseReleaseEvent(self, ev):  # noqa: N802
        self._drag = False


class DropArea(QLabel):
    """Drag-and-drop target for video files."""
    fileDropped = Signal(str)
    clicked = Signal()
    _EXT = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mpg", ".mpeg")

    def __init__(self, text: str, parent=None):
        super().__init__(text)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(44)
        self.setMaximumHeight(50)
        self.setStyleSheet(
            f"QLabel{{border:1px dashed {theme.BORDER_STRONG};border-radius:9px;"
            f"color:{theme.TEXT_MUTED};background:{theme.BG_DEEP};padding:8px;font-size:12px;}}"
            f"QLabel:hover{{border-color:{theme.ACCENT};color:{theme.TEXT};"
            f"background:{theme.SURFACE_ALT};}}")
        self.setWordWrap(True)

    def dragEnterEvent(self, ev):  # noqa: N802
        md = ev.mimeData()
        if md.hasUrls() and any(u.toLocalFile().lower().endswith(self._EXT) for u in md.urls()):
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dragMoveEvent(self, ev):  # noqa: N802
        ev.acceptProposedAction()

    def dropEvent(self, ev):  # noqa: N802
        for u in ev.mimeData().urls():
            f = u.toLocalFile()
            if f.lower().endswith(self._EXT):
                self.fileDropped.emit(f)
                break
        ev.accept()

    def mousePressEvent(self, ev):  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


LEFT_PANEL_W = 300
RIGHT_PANEL_W = 404


class _ElidedLabel(QLabel):
    """QLabel that elides its text to the available width (never forces the
    parent wider; the full text is available as a tooltip).  `min_w` sets a
    fixed preferred width for form labels so the label column stays visible."""

    def __init__(self, text: str = "", parent=None, min_w: int = 0):
        super().__init__(parent)
        self._full = text
        self._min_w = int(min_w)
        self.setWordWrap(False)
        # NOTE: QFormLayout misplaces rows whose label has an Ignored
        # horizontal policy (the field overlaps the label), so keep Preferred
        # here and rely on the fixed label column / eliding.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(self._min_w if self._min_w else 0)
        if self._min_w:
            self.setFixedWidth(self._min_w)
        super().setText(text)

    def setText(self, text: str) -> None:  # noqa: N802
        self._full = text
        self._elide()

    def text(self) -> str:  # noqa: N802
        return self._full

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        self._elide()

    def _elide(self) -> None:
        fm = self.fontMetrics()
        w = max(self.width() - 4, 20)
        super().setText(fm.elidedText(self._full, Qt.TextElideMode.ElideRight, w))
        self.setToolTip(self._full)


class _ElidedComboBox(QComboBox):
    """QComboBox whose current text is elided to the available width (the
    item list still shows the full names)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(6)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(40)

    def paintEvent(self, ev):  # noqa: N802
        # default painting, but elide the current text (Qt draws it with the
        # full width and gets clipped otherwise)
        from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        text = self.currentText()
        fm = self.fontMetrics()
        # width available: total width minus the arrow, frame and padding
        avail = max(self.width() - 36, 20)
        opt.currentText = fm.elidedText(text, Qt.TextElideMode.ElideRight, avail)
        p = QPainter(self)
        try:
            self.style().drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt, p, self)
            self.style().drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt, p, self)
        finally:
            p.end()


def _add_row(form: QFormLayout, label: str, field) -> None:
    """Add a form row that never forces the column wider: the label elides
    (short fixed label column) and the field gets a small minimum width."""
    lab = _ElidedLabel(label, min_w=100 if label else 0)
    lab.setProperty("formLabel", True)
    if isinstance(field, QHBoxLayout):
        holder = QWidget()
        holder.setLayout(field)
        holder.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        field.setContentsMargins(0, 0, 0, 0)
        form.addRow(lab, holder)
    else:
        form.addRow(lab, field)


class ComparePaneView(QWidget):
    """Two large panes (one per backend) for the compare view: video with 2D
    overlay on top, the 3D skeleton below, both scaled to the pane.  The
    timeline and highlights are driven by MainWindow; this widget only holds
    and paints the four panes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{theme.SURFACE};")
        lay = QGridLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setHorizontalSpacing(3)
        lay.setVerticalSpacing(3)
        self.vid: list[QLabel] = []
        self.skel: list[SkeletonView] = []
        for i in range(2):
            v = QLabel(f"backend {i + 1}")
            v.setAlignment(Qt.AlignmentFlag.AlignCenter)
            v.setStyleSheet(f"background:{theme.BG_DEEP};color:{theme.TEXT_FAINT};")
            v.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            v.setMinimumSize(120, 100)
            s = SkeletonView()
            s.setMinimumSize(120, 100)
            s.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            lay.addWidget(v, 0, i)
            lay.addWidget(s, 1, i)
            self.vid.append(v)
            self.skel.append(s)
        lay.setRowStretch(0, 6)
        lay.setRowStretch(1, 5)
        lay.setColumnStretch(0, 1)
        lay.setColumnStretch(1, 1)
        self.reset_view_all = self._reset_views

    def _reset_views(self) -> None:
        for s in self.skel:
            s.reset_view()

    def set_backend_names(self, names: list[str]) -> None:
        for i, lab in enumerate(self.vid):
            if i < len(names):
                lab.setAccessibleName(names[i])
            else:
                lab.setVisible(False)

    def reset_views(self) -> None:
        for s in self.skel:
            s.reset_view()


class MainWindow(QMainWindow):
    logLine = Signal(str)
    workerMessage = Signal(dict)
    modelDownloadDone = Signal(object)

    def __init__(self, parent=None, settings_path: str | Path | None = None,
                 config_path: str | None = None, auto_check: bool = True):
        super().__init__(parent)
        self.setWindowTitle(f"Light Mocap {__version__}")
        self.resize(1320, 860)
        self._settings_path = Path(settings_path) if settings_path else gs.settings_path()
        self._config_path = config_path
        self.settings = gs.load_settings(self._settings_path)
        self.cfg = load_config(config_path)
        self._worker: QProcess | None = None
        self._worker_buf = ""
        self._job_current: BatchItem | None = None
        self._job_log: list[str] = []
        self._run_started = 0.0
        self._job_t0 = 0.0
        self._last_done = 0
        self._last_total = 0
        self._last_stage = "decode"
        self._last_frac = 0.0
        self._last_stage_t = time.monotonic()
        self._eta = ""
        self._cancelled = False
        self._current_video: str | None = None
        self._current_item: BatchItem | None = None
        self._compare_mode = False     # True while a compare job is running
        self._compare_view = False     # True while the centre pane shows the compare view
        self._compare_players: list = []        # CompareData, one per backend
        self._compare_runs: list = []  # runs of the last finished compare
        self.preview: PreviewData | None = None
        # playback: a 10 ms UI timer (time-based advance + frame-ready poll)
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(10)
        self._play_timer.timeout.connect(self._tick_playback)
        self._playing = False
        self._play_t0 = 0.0
        self._play_f0 = 0
        self._play_fps = 30.0
        self._pending_frame = -1          # frame requested from the stream, not ready yet
        self._frame_index = 0
        self._video_qimage: QImage | None = None
        self._video_pixmap: QPixmap | None = None
        self._video_info = None            # VideoInfo of the open clip (person coords)
        self._people_candidates: list = [] # people on frame 0 (analysis px), from the worker
        self._person_cand: int | None = None   # highlighted candidate index
        self._person_sel: tuple[float, float] | None = None  # display video pixels
        self._people_worker = None         # QProcess for the people-on-frame-0 job
        self._people_buf = ""
        self._people_job_path: Path | None = None
        self._last_frame_render = -1
        self._last_scale_key: tuple | None = None
        self._smooth_mode = True          # False while playing (fast scale)
        self._cmp_stream = None           # shared video FrameStream in compare view
        self._cmp_last_img: list[np.ndarray | None] = []
        self.logLine.connect(self._append_log)
        self.workerMessage.connect(self._on_worker_message)
        self.modelDownloadDone.connect(self._model_download_done)
        self._auto_check = bool(auto_check)
        self._model_dl_thread = None
        self._build_ui()
        self._apply_settings_to_widgets()
        self._apply_theme()
        if auto_check:
            QTimer.singleShot(0, self._startup_check)

    # ------------------------------------------------------------------ UI
    def _apply_theme(self) -> None:
        self.setStyleSheet(theme.stylesheet())

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("rootCentral")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- application bar: brand, clip actions, run controls -------------
        bar = QFrame()
        bar.setObjectName("appBar")
        bar.setFixedHeight(56)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(16, 7, 16, 7)
        bl.setSpacing(12)
        bl.addWidget(theme.LogoMark(34))
        titles = QVBoxLayout()
        titles.setContentsMargins(0, 0, 0, 0)
        titles.setSpacing(1)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)
        app_title = QLabel("Light Mocap")
        app_title.setObjectName("appTitle")
        title_row.addWidget(app_title)
        ver = QLabel(f"v{__version__}")
        ver.setObjectName("versionBadge")
        title_row.addWidget(ver, 0, Qt.AlignmentFlag.AlignVCenter)
        title_row.addStretch(1)
        titles.addLayout(title_row)
        subtitle = QLabel("Single-camera video  →  full-body 3D animation")
        subtitle.setObjectName("appSubtitle")
        titles.addWidget(subtitle)
        bl.addLayout(titles)
        bl.addStretch(1)
        self.btn_help = QPushButton("Help")
        self.btn_help.setObjectName("ghost")
        help_menu = QMenu(self)
        act_about = QAction("About / licenses", self)
        act_about.triggered.connect(self.show_about)
        help_menu.addAction(act_about)
        act_real = QAction("Real clips folder...", self)
        act_real.triggered.connect(self._show_real_folder)
        help_menu.addAction(act_real)
        self.btn_help.setMenu(help_menu)
        bl.addWidget(self.btn_help)
        self.btn_open = QPushButton("Open video")
        self.btn_open.setMinimumHeight(30)
        self.btn_open.clicked.connect(self._on_open_video)
        bl.addWidget(self.btn_open)
        self.btn_run = QPushButton("Run")
        self.btn_run.setObjectName("primary")
        self.btn_run.setMinimumHeight(30)
        self.btn_run.clicked.connect(self.run_current)
        bl.addWidget(self.btn_run)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("danger")
        self.btn_cancel.setMinimumHeight(30)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_run)
        bl.addWidget(self.btn_cancel)
        root.addWidget(bar)

        # ---- page body -------------------------------------------------------
        body = QWidget()
        body_l = QVBoxLayout(body)
        body_l.setContentsMargins(14, 10, 14, 8)
        body_l.setSpacing(8)
        root.addWidget(body, 1)

        # clip card: drop target + file / tracking-stage summary
        clip_card = theme.make_card()
        cl = QHBoxLayout(clip_card)
        cl.setContentsMargins(12, 8, 12, 8)
        cl.setSpacing(12)
        self.drop = DropArea("Drop a video here\nor click to browse")
        self.drop.setFixedWidth(240)
        self.drop.fileDropped.connect(self.open_video)
        self.drop.clicked.connect(self._on_open_video)
        cl.addWidget(self.drop)
        info_col = QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(3)
        self.info_label = QLabel("No video loaded")
        self.info_label.setObjectName("clipTitle")
        self.info_label.setWordWrap(True)
        # Hands/Face stage status in the header: on/off and model found (never
        # "experimental/off" ambiguity when a stage is switched on)
        self.track_status = QLabel("")
        self.track_status.setWordWrap(True)
        info_col.addStretch(1)
        info_col.addWidget(self.info_label)
        info_col.addWidget(self.track_status)
        info_col.addStretch(1)
        cl.addLayout(info_col, 1)
        body_l.addWidget(clip_card)

        # ---- main row: fixed left column | centre preview | fixed right column
        # (no splitter handles on the sides; only the video | 3D splitter in
        # the centre keeps a handle)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        body_l.addLayout(row, 1)
        left_col = QWidget()
        left_col.setFixedWidth(LEFT_PANEL_W)
        left_l = QVBoxLayout(left_col)
        left_l.setContentsMargins(0, 0, 0, 0)
        left_l.setSpacing(8)
        row.addWidget(left_col, 0)
        centre_holder = QWidget()
        row.addWidget(centre_holder, 1)
        self.tabs = QTabWidget()
        self.tabs.setFixedWidth(RIGHT_PANEL_W)
        row.addWidget(self.tabs, 0)

        # Settings panel: checkable header, vertical scroll only when the
        # window is too short, no horizontal scroll, Basic + collapsible
        # Advanced sections.
        self.settings_box = QGroupBox("Settings")
        self.settings_box.setCheckable(True)
        self.settings_box.setChecked(bool(self.settings.get("show_settings", True)))
        self.settings_box.toggled.connect(self._on_settings_toggled)
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.settings_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.settings_body = QWidget()
        self.settings_body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        form = QVBoxLayout(self.settings_body)
        form.setContentsMargins(2, 6, 2, 2)
        form.setSpacing(8)
        self.settings_scroll.setWidget(self.settings_body)
        box_l = QVBoxLayout(self.settings_box)
        box_l.setContentsMargins(8, 8, 8, 8)
        box_l.addWidget(self.settings_scroll)
        left_l.addWidget(self.settings_box, 1)
        # Person selection: the people on the first frame are shown on the
        # video preview; clicking one tracks that person (display video pixels).
        pl = QHBoxLayout()
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        self.person_label = _ElidedLabel("Person: auto (largest on frame 0)")
        self.person_label.setObjectName("subtleText")
        self.person_label.setToolTip(
            "Person to track. Default (auto): the largest person on the first frame. "
            "Click a person in the first-frame preview to track that person instead.\n"
            "Identity is kept by box continuity (no face/appearance model): lost frames "
            "and re-acquisitions are flagged in the Quality tab and in the warnings.")
        self.person_label.setMinimumWidth(0)
        self.btn_person_clear = QPushButton("Clear")
        self.btn_person_clear.setObjectName("tool")
        self.btn_person_clear.setFixedWidth(52)
        self.btn_person_clear.setToolTip("Back to automatic person choice (largest on the first frame)")
        self.btn_person_clear.clicked.connect(self.clear_person)
        pl.addWidget(self.person_label, 1)
        pl.addWidget(self.btn_person_clear)
        left_l.addLayout(pl)

        # -- settings widgets (Basic)
        form.addWidget(theme.overline("Tracking"))
        f = QFormLayout()
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.w_backend = _ElidedComboBox()
        self.w_backend.addItems([
            "MediaPipe (provisional default)",
            "RTMPose + pinhole lift (M2)",
            "RTMPose + 3D lifter (M3)",
            "RTMW whole-body + pinhole lift",
            "RTMW whole-body + 3D lifter",
        ])
        self.w_backend.setToolTip("MediaPipe - provisional default (real-clip compare: 1 clip).\n"
                                  "RTMPose + 3D lifter = RTMPose-m + YOLOX-tiny + MotionBERT-Lite.\n"
                                  "RTMW = whole-body 133-keypoint ONNX (tested on DOOOOM, provisional).")
        _add_row(f, "Pose backend", self.w_backend)
        self.w_provider = _ElidedComboBox()
        self.w_provider.addItems(["Auto (benchmark once)", "CPU", "OpenVINO CPU", "OpenVINO GPU"])
        self.w_provider.setToolTip("Lifter inference provider; Auto benchmarks once and picks the fastest.")
        _add_row(f, "Lifter provider", self.w_provider)
        self.w_smooth = QSlider(Qt.Orientation.Horizontal)
        self.w_smooth.setRange(1, 5)
        self.w_smooth.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.w_smooth.setTickInterval(1)
        self.w_smooth_lbl = QLabel("3")
        self.w_smooth_lbl.setFixedWidth(14)
        self.w_smooth.valueChanged.connect(lambda v: self.w_smooth_lbl.setText(str(v)))
        srow = QHBoxLayout()
        srow.setContentsMargins(0, 0, 0, 0)
        srow.addWidget(self.w_smooth, 1)
        srow.addWidget(self.w_smooth_lbl)
        self.w_smooth.setToolTip("Smoothness 1 (raw) .. 5 (heavy) maps to cleanup + rotation smoothing.")
        _add_row(f, "Smoothness", srow)
        self.w_root = QCheckBox("Root motion (approx.)")
        self.w_root.setToolTip("Write approximate root X/Z from the 2D hips and body scale "
                               "(assumes a static camera and a known body height).")
        _add_row(f, "", self.w_root)
        self.w_m4 = QCheckBox("Ground and feet")
        self.w_m4.setToolTip("M4 (on by default): floor at Y=0 from the lowest foot points, "
                             "foot-contact detection, anti-skate lock of planted feet "
                             "(root + leg IK) and joint limits (knees, elbows, spine). "
                             "Off = export the raw fitted targets.")
        _add_row(f, "", self.w_m4)
        self.w_self_collision = QCheckBox("Avoid self-intersection")
        self.w_self_collision.setToolTip(
            "Optional capsule self-collision resolver (m4.self_collision): pushes arms/legs "
            "out of the torso and head and stops the legs crossing, on the body targets before "
            "the rotation fit. Off by default: on the two real clips it reduced penetrating "
            "frames (street 457 -> 135, urban 337 -> 97) at the cost of ~11-12 cm mean target "
            "displacement per frame; validate visually before enabling.")
        _add_row(f, "", self.w_self_collision)
        self.w_hands = QCheckBox("Hands (palm orientation)")
        self.w_hands.setToolTip("Track both hands (MediaPipe HandLandmarker on full-resolution crops) "
                                "for palm orientation; exported fingers are a relaxed natural pose "
                                "that follows the palm (64 joints total). Adds run time.")
        self.w_hands.toggled.connect(self._update_tracking_status)
        _add_row(f, "", self.w_hands)
        self.w_fingers = QCheckBox("Track fingers (experimental)")
        self.w_fingers.setToolTip("Fit tracked 3-segment fingers instead of the relaxed pose. "
                                  "Only reliable when hands are large in frame (film closer / "
                                  "upper-body framing); at full-body distance fingers are ~10 px "
                                  "and the result looks wrong. Off by default.")
        _add_row(f, "", self.w_fingers)
        self.w_face = QCheckBox("Head and face")
        self.w_face.setToolTip("MediaPipe FaceLandmarker on a full-resolution head crop: head/neck "
                               "rotation, face overlay + blendshape panel, ARKit blendshapes exported next to the BVH; "
                               "rotation from the facial transformation matrix plus 52 blendshape "
                               "weights exported as .face.json/.face.csv next to the BVH. Off until "
                               "validated on more real clips; adds processing time per frame.")
        self.w_face.toggled.connect(self._update_tracking_status)
        _add_row(f, "", self.w_face)
        form.addWidget(theme.overline("Output"))
        out_row = QHBoxLayout()
        out_row.setContentsMargins(0, 0, 0, 0)
        self.w_out = _ElidedLabel("(next to the video)")
        self.w_out.setToolTip("Output folder for the BVH and keypoints (empty = next to the video).")
        self.w_out.setObjectName("pathLabel")
        btn_out = QPushButton("...")
        btn_out.setObjectName("tool")
        btn_out.setFixedWidth(28)
        btn_out.clicked.connect(self._on_pick_output)
        out_row.addWidget(self.w_out, 1)
        out_row.addWidget(btn_out)
        _add_row(f, "Output folder", out_row)
        form.addLayout(f)

        # -- Advanced (collapsed by default)
        self.adv_box = QGroupBox("Advanced")
        self.adv_box.setObjectName("advancedBox")
        self.adv_box.setCheckable(True)
        self.adv_box.setChecked(False)
        self.adv_body = QWidget()
        fa = QFormLayout(self.adv_body)
        fa.setContentsMargins(4, 4, 4, 4)
        fa.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        fa.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.w_fov = QDoubleSpinBox()
        self.w_fov.setRange(10, 150)
        self.w_fov.setSuffix(" deg")
        self.w_fov.setToolTip("Horizontal camera field of view used by the pinhole lift and root motion.")
        _add_row(fa, "Camera FOV", self.w_fov)
        self.w_height = QDoubleSpinBox()
        self.w_height.setRange(1.0, 2.5)
        self.w_height.setSingleStep(0.05)
        self.w_height.setSuffix(" m")
        self.w_height.setToolTip("Assumed subject height: fixes the absolute scale.")
        _add_row(fa, "Subject height", self.w_height)
        self.w_fps = QSpinBox()
        self.w_fps.setRange(0, 240)
        self.w_fps.setSpecialValueText("clip fps")
        self.w_fps.setToolTip("Output BVH frame rate; 0 = keep the clip's fps.")
        _add_row(fa, "Output frame rate", self.w_fps)
        self.w_scale = _ElidedComboBox()
        self.w_scale.setEditable(True)
        self.w_scale.addItems(["metres (m)", "centimetres (cm)"])
        self.w_scale.setToolTip("Length unit of the exported files (metres x1, centimetres x0.01).")
        _add_row(fa, "Output units", self.w_scale)
        self.w_axis = _ElidedComboBox()
        self.w_axis.setEditable(True)
        self.w_axis.addItems(["Y-up", "Z-up"])
        self.w_axis.setToolTip("World up axis of the exported files. Y-up is the BVH/glTF standard that Blender's "
                               "importers convert to Blender's Z-up; Z-up writes raw Z-up coordinates (rotated +90 deg "
                               "about X) for tools that expect them.")
        _add_row(fa, "Axis convention", self.w_axis)
        self.w_out_base = QLineEdit()
        self.w_out_base.setPlaceholderText("video file name")
        self.w_out_base.setToolTip("Base name of the exported files (empty = the video file name).")
        _add_row(fa, "Output base name", self.w_out_base)
        self.w_threads = _ElidedComboBox()
        self.w_threads.addItems(["Balanced (4)", "All cores", "Custom"])
        self.w_threads.setToolTip("Worker intra-op threads (Balanced = 4).")
        _add_row(fa, "Threads", self.w_threads)
        self.w_threads_n = QSpinBox()
        self.w_threads_n.setRange(1, 128)
        self.w_threads_n.setToolTip("Custom thread count (used when Threads = Custom).")
        _add_row(fa, "  custom threads", self.w_threads_n)
        self.w_mem = QSpinBox()
        self.w_mem.setRange(256, 65536)
        self.w_mem.setSingleStep(250)
        self.w_mem.setSuffix(" MB")
        self.w_mem.setToolTip("Memory guard: the worker stops cleanly above this RSS.")
        _add_row(fa, "Memory limit", self.w_mem)
        adv_l = QVBoxLayout(self.adv_box)
        adv_l.setContentsMargins(4, 4, 4, 4)
        adv_l.addWidget(self.adv_body)
        self.adv_box.toggled.connect(lambda on: self.adv_body.setVisible(on))
        self.adv_body.setVisible(False)
        form.addWidget(self.adv_box)

        # -- Calibration (one-time per person; docs/CALIBRATION.md)
        cal_box = QGroupBox("Calibration (one-time per person)")
        fc = QFormLayout(cal_box)
        fc.setContentsMargins(4, 4, 4, 4)
        fc.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.w_cal_profile = QLineEdit()
        self.w_cal_profile.setPlaceholderText("no profile (assumed proportions)")
        self.w_cal_profile.setToolTip("Calibration profile JSON from A-pose photo(s)/video + measurements. "
                                      "Empty = previous behaviour with assumed proportions.")
        btn_cal_pick = QPushButton("Load...")
        btn_cal_pick.clicked.connect(self._on_pick_calibration_profile)
        cal_row = QHBoxLayout()
        cal_row.addWidget(self.w_cal_profile, 1)
        cal_row.addWidget(btn_cal_pick)
        _add_row(fc, "Profile", cal_row)
        self.w_cal_meas = {}
        for key, label, tip, hi in (
                ("calib_height_cm", "Height", "Standing height, floor to top of head, cm", 230),
                ("calib_arm_cm", "Arm", "Shoulder joint to wrist, arm straight, cm", 110),
                ("calib_leg_cm", "Leg", "Hip joint to ankle, leg straight, cm", 130),
                ("calib_finger_cm", "Finger", "Middle finger, base knuckle to fingertip, cm", 16)):
            w = QDoubleSpinBox()
            w.setRange(0, hi)
            w.setDecimals(1)
            w.setSuffix(" cm")
            w.setToolTip(tip + " (needed only to create a profile)")
            self.w_cal_meas[key] = w
            _add_row(fc, label, w)
        self.btn_cal_create = QPushButton("Create profile from A-pose photo/video...")
        self.btn_cal_create.setToolTip("Pick one-time A-pose photo(s) (1-3, easy default) or one "
                                       "A-pose video; measurements above are required. "
                                       "See docs/CALIBRATION.md for the pose spec.")
        self.btn_cal_create.clicked.connect(self._on_create_calibration)
        fc.addRow(self.btn_cal_create)
        form.addWidget(cal_box)

        self.btn_save_settings = QPushButton("Save settings")
        self.btn_save_settings.setObjectName("tool")
        self.btn_save_settings.clicked.connect(self._save_settings)
        form.addWidget(self.btn_save_settings)
        self.btn_reset_settings = QPushButton("Reset to defaults")
        self.btn_reset_settings.setObjectName("ghost")
        self.btn_reset_settings.clicked.connect(self._reset_settings)
        form.addWidget(self.btn_reset_settings)
        form.addStretch(1)

        # -- center: stacked single view (video | 3D) and compare view
        self.preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.video_label = _VideoLabel("Video + 2D keypoints")
        self.video_label.clicked.connect(self._on_video_click)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(200, 180)
        self.video_label.setStyleSheet(
            f"background:{theme.BG_DEEP};color:{theme.TEXT_FAINT};")
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.skel_view = SkeletonView()
        self.preview_splitter.addWidget(self.video_label)
        self.preview_splitter.addWidget(self.skel_view)
        self.preview_splitter.setStretchFactor(0, 1)
        self.preview_splitter.setStretchFactor(1, 1)
        self.preview_splitter.setSizes([400, 400])
        self._preview_user_sized = False
        self.compare_pane = ComparePaneView()

        self.centre_stack = QStackedWidget()
        self.centre_stack.addWidget(self.preview_splitter)
        self.centre_stack.addWidget(self.compare_pane)
        cvs = QVBoxLayout(centre_holder)
        cvs.setContentsMargins(0, 0, 0, 0)
        cvs.setSpacing(8)

        # preview card: video | 3D, hand-state strip and face blendshapes
        preview_card = theme.make_card()
        pv = QVBoxLayout(preview_card)
        pv.setContentsMargins(8, 6, 8, 6)
        pv.setSpacing(5)
        ph = QHBoxLayout()
        ph.setContentsMargins(2, 0, 2, 0)
        ph.addWidget(theme.section_title(
            "Preview", "Video + 2D keypoints  |  3D skeleton"))
        ph.addStretch(1)
        hint = QLabel("Drag to orbit · scroll to zoom")
        hint.setObjectName("subtleText")
        ph.addWidget(hint, 0, Qt.AlignmentFlag.AlignVCenter)
        pv.addLayout(ph)
        pv.addWidget(self.centre_stack, 1)
        from .face_panel import FacePanel, HandStateStrip

        self.hand_states = HandStateStrip()
        pv.addWidget(self.hand_states)
        self.face_panel = FacePanel()
        self.face_panel.setMaximumHeight(132)
        pv.addWidget(self.face_panel)
        cvs.addWidget(preview_card, 1)

        # transport card: scrubber + playback / problem-frame controls
        transport_card = theme.make_card()
        tl = QVBoxLayout(transport_card)
        tl.setContentsMargins(10, 6, 10, 8)
        tl.setSpacing(4)
        self.timeline = TimelineBar()
        tl.addWidget(self.timeline)
        pl = QHBoxLayout()
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        self.btn_play = QPushButton("Play")
        self.btn_play.setObjectName("primary")
        self.btn_play.clicked.connect(self.toggle_play)
        pl.addWidget(self.btn_play)
        self.btn_prev = QPushButton("<<")
        self.btn_prev.setObjectName("tool")
        self.btn_prev.clicked.connect(lambda: self.seek(self._frame_index - 1))
        pl.addWidget(self.btn_prev)
        self.btn_next = QPushButton(">>")
        self.btn_next.setObjectName("tool")
        self.btn_next.clicked.connect(lambda: self.seek(self._frame_index + 1))
        pl.addWidget(self.btn_next)
        self.btn_prev_bad = QPushButton("Prev problem")
        self.btn_prev_bad.setObjectName("tool")
        self.btn_prev_bad.clicked.connect(lambda: self.jump_problem(-1))
        pl.addWidget(self.btn_prev_bad)
        self.btn_next_bad = QPushButton("Next problem")
        self.btn_next_bad.setObjectName("tool")
        self.btn_next_bad.clicked.connect(lambda: self.jump_problem(+1))
        pl.addWidget(self.btn_next_bad)
        self.btn_reset_view = QPushButton("Reset 3D view")
        self.btn_reset_view.setObjectName("tool")
        self.btn_reset_view.clicked.connect(self.skel_view.reset_view)
        pl.addWidget(self.btn_reset_view)
        self.btn_compare_view = QPushButton("Back to single view")
        self.btn_compare_view.setObjectName("ghost")
        self.btn_compare_view.setEnabled(False)
        self.btn_compare_view.clicked.connect(self._back_to_single_view)
        pl.addWidget(self.btn_compare_view)
        pl.addStretch(1)
        tl.addLayout(pl)
        cvs.addWidget(transport_card)

        # -- right: tabs (Quality, Export, Batch, Compare, Log)

        # Quality tab
        qw = QWidget()
        ql = QVBoxLayout(qw)
        ql.setContentsMargins(12, 10, 12, 10)
        ql.setSpacing(8)
        ql.addWidget(theme.section_title(
            "Run quality", "Detection, fit and cleanup metrics for the current clip"))
        self.quality_labels: dict[str, QLabel] = {}
        qform = QFormLayout()
        qform.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        qform.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        qform.setVerticalSpacing(6)
        qform.setHorizontalSpacing(8)
        for key, name, tip in (
            ("detection", "Detection", "Detection rate: frames with a detected person / all frames"),
            ("person", "Person", "Person selection and identity continuity (mocap/person.py): selected point (or auto = largest on frame 0), candidates on frame 0, frames tracked / identity lost / re-acquired (re-acquisition after a gap is NOT verified)"),
            ("gaps", "Gaps", "Frames with no detection (filled in cleanup)"),
            ("bone", "Bone outliers", "Joint-frames with a bone-length outlier (>15% of the rest length)"),
            ("step", "Max rot. step", "Largest frame-to-frame BVH joint rotation (degrees)"),
            ("fit", "Fit error", "FK round-trip error: fidelity to the fitted skeleton, NOT accuracy"),
            ("cleanup", "2D cleanup", "2D cleanup: outliers replaced, gaps filled"),
            ("root", "Root motion", "Approximate root X/Z from 2D hips + body scale (static camera assumed)"),
            ("camera", "Camera", "Camera-motion diagnostic: sparse optical flow on background points outside the person box (camera pan, zoom and roll over the clip)"),
            ("feet", "Feet / ground", "M4: floor at Y=0 (low percentile of the lowest foot point), foot-contact frames (clearance <= contact.height_m and 3D speed <= contact.max_speed_ms), planted feet"),
            ("skate", "Anti-skate", "M4: horizontal foot speed on plant frames before -> after the anti-skate lock; target < 2 cm/s"),
            ("limits", "Joint limits", "M4: knee/elbow ranges after the clamps, damped limb flips, torso lean"),
            ("self_collision", "Self-intersection", "Optional capsule self-collision resolver (m4.self_collision): frames with interpenetration before -> after, extra joint motion"),
            ("hands", "Hands", "Hand tracking (tracking.hands): detection rate per hand from body-pose wrist assignment, mean MediaPipe confidence, and fit fidelity of the finger fit to the hand landmarks (NOT accuracy)"),
            ("face", "Head / face", "Head/face tracking (tracking.face): detection rate, frames without a face or turned beyond the yaw/pitch limits, and head rotation twist; blendshapes are exported next to the BVH"),
        ):
            lab = QLabel("-")
            lab.setProperty("metric", True)
            lab.setWordWrap(True)
            lab.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            lab.setMinimumWidth(0)
            self.quality_labels[key] = lab
            _add_row(qform, name, lab)
            qform.labelForField(lab).setToolTip(tip)
        ql.addLayout(qform)
        self.warn_list = QListWidget()
        self.warn_list.setObjectName("warnList")
        self.warn_list.setMaximumHeight(110)
        self.warn_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.warn_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.warn_list.setWordWrap(True)
        ql.addWidget(theme.overline("Warnings and problems"))
        ql.addWidget(self.warn_list)
        self.problem_list = QListWidget()
        self.problem_list.setObjectName("problemList")
        self.problem_list.setMaximumHeight(110)
        self.problem_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.problem_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.problem_list.itemClicked.connect(self._on_problem_clicked)
        ql.addWidget(theme.overline("Problem frames (red ticks) - click to jump"))
        ql.addWidget(self.problem_list)
        ql.addStretch(1)
        # the Quality tab has many metric rows; scroll vertically instead of
        # squeezing / clipping them at 1366x768
        quality_scroll = QScrollArea()
        quality_scroll.setWidgetResizable(True)
        quality_scroll.setFrameShape(QFrame.Shape.NoFrame)
        quality_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        quality_scroll.setWidget(qw)
        self.tabs.addTab(quality_scroll, "Quality")

        # Export tab: Export section (options + buttons + files written +
        # read-back ->) above the Compare section
        ew = QWidget()
        el = QVBoxLayout(ew)
        el.setContentsMargins(10, 8, 10, 8)
        el.setSpacing(5)
        exp_box = QGroupBox("Export")
        exp_form = QFormLayout(exp_box)
        exp_form.setContentsMargins(10, 10, 10, 8)
        exp_form.setSpacing(3)
        exp_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        exp_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        chk = QVBoxLayout()
        chk.setContentsMargins(0, 0, 0, 0)
        chk.setSpacing(2)
        chk_row = QHBoxLayout()
        chk_row.setContentsMargins(0, 0, 0, 0)
        chk_row.setSpacing(8)
        self.w_exp_bvh = QCheckBox("BVH")
        self.w_exp_glb = QCheckBox("glTF (.glb)")
        self.w_exp_rt = QCheckBox("Retarget map")
        self.w_exp_bvh.setToolTip("Write <base>.bvh (ZXY Euler channels, T-pose rest by default, root path)")
        self.w_exp_glb.setToolTip("Write <base>.glb (glTF 2.0 binary: 64-joint skeleton animation + placeholder head morph targets "
                                  "when a face run exists; read back with verify_glb and shown below)")
        self.w_exp_rt.setToolTip("Write <base>.retarget.json (Mixamo / Rigify / Unity Humanoid / Unreal bone-name maps)")
        for w in (self.w_exp_bvh, self.w_exp_glb, self.w_exp_rt):
            w.setMinimumWidth(0)
            w.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        chk_row.addWidget(self.w_exp_bvh)
        chk_row.addWidget(self.w_exp_glb)
        chk_row.addStretch(1)
        chk.addLayout(chk_row)
        rt_row = QHBoxLayout()
        rt_row.setContentsMargins(0, 0, 0, 0)
        rt_row.addWidget(self.w_exp_rt)
        rt_row.addStretch(1)
        chk.addLayout(rt_row)
        _add_row(exp_form, "Formats", chk)
        self.w_exp_rest = _ElidedComboBox()
        self.w_exp_rest.addItems(["T-pose rest (default)", "frame 0 rest (legacy)"])
        self.w_exp_rest.setToolTip("Rest pose of the BVH/glTF skeleton: canonical T-pose scaled to the subject's "
                                   "median bone lengths (posed positions unchanged) or the legacy frame-0 directions.")
        _add_row(exp_form, "Rest pose", self.w_exp_rest)
        chk2 = QHBoxLayout()
        chk2.setContentsMargins(0, 0, 0, 0)
        chk2.setSpacing(6)
        self.w_exp_fingers = QCheckBox("Include fingers")
        self.w_exp_fingers.setToolTip("Off = 24-joint skeleton without the 40 finger joints.")
        self.w_exp_rootmotion = QCheckBox("Root motion")
        self.w_exp_rootmotion.setToolTip("Write the approximate root path (translation channels). Off = root at the origin.")
        for w in (self.w_exp_fingers, self.w_exp_rootmotion):
            w.setMinimumWidth(0)
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            chk2.addWidget(w, 1)
        _add_row(exp_form, "Include", chk2)
        units_row = QHBoxLayout()
        units_row.setContentsMargins(0, 0, 0, 0)
        units_row.setSpacing(4)
        self.w_exp_units = _ElidedComboBox()
        self.w_exp_units.addItems(["metres (m)", "centimetres (cm)"])
        self.w_exp_units.setToolTip("Length unit of the exported files (metres x1, centimetres x0.01).")
        self.w_exp_axis = _ElidedComboBox()
        self.w_exp_axis.addItems(["Y-up", "Z-up"])
        self.w_exp_axis.setToolTip("World up axis of the exported files. Y-up is the BVH/glTF standard that Blender's "
                                   "importers convert to Blender's Z-up; Z-up writes raw Z-up coordinates (rotated +90 "
                                   "deg about X) for tools that expect them.")
        units_row.addWidget(self.w_exp_units, 1)
        units_row.addWidget(self.w_exp_axis, 1)
        _add_row(exp_form, "Units / axis", units_row)
        folder_row = QHBoxLayout()
        folder_row.setContentsMargins(0, 0, 0, 0)
        self.w_exp_folder = _ElidedLabel("(next to the video)")
        self.w_exp_folder.setObjectName("pathLabel")
        self.w_exp_folder.setToolTip("Output folder for the export (empty = next to the video). Also the Settings > Output folder.")
        btn_exp_folder = QPushButton("...")
        btn_exp_folder.setObjectName("tool")
        btn_exp_folder.setFixedWidth(28)
        btn_exp_folder.setToolTip("Pick the output folder")
        btn_exp_folder.clicked.connect(self._on_pick_export_folder)
        folder_row.addWidget(self.w_exp_folder, 1)
        folder_row.addWidget(btn_exp_folder)
        _add_row(exp_form, "Folder", folder_row)
        self.w_exp_base = QLineEdit()
        self.w_exp_base.setPlaceholderText("video file name")
        self.w_exp_base.setToolTip("Base name of the exported files (empty = the video file name).")
        _add_row(exp_form, "Base name", self.w_exp_base)
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.btn_export = QPushButton("Export selected")
        self.btn_export.setObjectName("primary")
        self.btn_export.setToolTip("Run the current video (if needed) and write the selected files with these options.")
        self.btn_export.clicked.connect(self.export_current_bvh)
        self.btn_exp_open = QPushButton("Open output folder")
        self.btn_exp_open.setObjectName("tool")
        self.btn_exp_open.clicked.connect(self.open_output_folder)
        btn_row.addWidget(self.btn_export, 1)
        btn_row.addWidget(self.btn_exp_open, 1)
        exp_form.addRow(btn_row)
        el.addWidget(exp_box)
        self.export_summary = QLabel("")
        self.export_summary.setWordWrap(True)
        self.export_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.export_summary.setObjectName("subtleText")
        el.addWidget(self.export_summary)
        self.export_files_label = QLabel("No export yet.")
        self.export_files_label.setWordWrap(True)
        self.export_files_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.export_files_label.setObjectName("subtleText")
        exp_scroll = QScrollArea()
        exp_scroll.setWidgetResizable(True)
        exp_scroll.setFrameShape(QFrame.Shape.NoFrame)
        exp_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.export_files_view = exp_scroll
        exp_scroll.setWidget(self.export_files_label)
        exp_scroll.setMinimumHeight(68)
        exp_scroll.setMaximumHeight(140)
        exp_scroll.setToolTip("Files written by the last export and the read-back check (BVH via the independent FK, "
                              ".glb read back with verify_glb against the BVH)")
        el.addWidget(theme.overline("Files written and read-back check"))
        el.addWidget(exp_scroll, 0)
        el.addWidget(theme.overline("Compare backends"))
        cmp_row = QHBoxLayout()
        cmp_row.setContentsMargins(0, 0, 0, 0)
        cmp_row.setSpacing(6)
        b = QPushButton("Compare backends")
        b.setObjectName("tool")
        b.setToolTip("MediaPipe vs RTMPose + lifter on the current video (fit error is fidelity, NOT accuracy)")
        b.clicked.connect(self.run_compare)
        cmp_row.addWidget(b, 1)
        b = QPushButton("Compare view")
        b.setObjectName("tool")
        b.setToolTip("Side-by-side synced compare players")
        b.clicked.connect(self.show_compare_view)
        cmp_row.addWidget(b, 1)
        b = QPushButton("Save diagnostics")
        b.setObjectName("tool")
        b.setToolTip("Zip of metrics, BVH and settings for one clip")
        b.clicked.connect(self.save_diagnostics)
        cmp_row.addWidget(b, 1)
        el.addLayout(cmp_row)
        lab_cmp = QLabel("Compare metrics: fit error is fidelity to the detector, NOT accuracy")
        lab_cmp.setObjectName("subtleText")
        lab_cmp.setWordWrap(True)
        lab_cmp.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        el.addWidget(lab_cmp)
        self.compare_table = QTableWidget(0, 3)
        self.compare_table.setMinimumHeight(56)
        self.compare_table.setHorizontalHeaderLabels(["metric", "mediapipe", "rtmpose"])
        self.compare_table.horizontalHeader().setStretchLastSection(True)
        el.addWidget(self.compare_table, 1)
        self.tabs.addTab(ew, "Export & Compare")
        # the Settings panel and the Export section share root motion, units,
        # axis and folder: keep them in sync and refresh the summary line
        self.w_root.toggled.connect(self.w_exp_rootmotion.setChecked)
        self.w_exp_rootmotion.toggled.connect(self.w_root.setChecked)
        for combo_s, combo_e in ((self.w_scale, self.w_exp_units), (self.w_axis, self.w_exp_axis)):
            combo_s.currentIndexChanged.connect(combo_e.setCurrentIndex)
            combo_e.currentIndexChanged.connect(combo_s.setCurrentIndex)
        for w in (self.w_exp_bvh, self.w_exp_glb, self.w_exp_rt,
                  self.w_exp_fingers, self.w_exp_rootmotion):
            w.toggled.connect(self._update_export_summary)
        for combo in (self.w_exp_rest, self.w_exp_units, self.w_exp_axis):
            combo.currentIndexChanged.connect(self._update_export_summary)
        self.w_exp_base.textChanged.connect(self._update_export_summary)
        # keep the Settings-panel base name field and the Export-section one
        # in sync (either can be edited)
        def _sync_base(src, dst):
            def _slot(text):
                if dst.text() != text:
                    dst.setText(text)
            src.textChanged.connect(_slot)
        _sync_base(self.w_exp_base, self.w_out_base)
        _sync_base(self.w_out_base, self.w_exp_base)
        # compare table fills the tab: stretch columns, no nested scrollbars
        hdr = self.compare_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hdr.setStretchLastSection(True)
        self.compare_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.compare_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.compare_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.compare_table.setWordWrap(True)
        self.compare_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.compare_table.verticalHeader().setVisible(False)

        # Batch tab
        bw = QWidget()
        bl = QVBoxLayout(bw)
        bl.setContentsMargins(12, 10, 12, 10)
        bl.setSpacing(8)
        bl.addWidget(theme.section_title(
            "Batch queue", "Run several clips with the current settings"))
        row = QHBoxLayout()
        row.setSpacing(6)
        b = QPushButton("Add videos...")
        b.setObjectName("tool")
        b.clicked.connect(self._on_add_batch)
        row.addWidget(b)
        b = QPushButton("Add samples/real/")
        b.setObjectName("tool")
        b.clicked.connect(self._on_add_real)
        row.addWidget(b)
        b = QPushButton("Remove selected")
        b.setObjectName("tool")
        b.clicked.connect(self._on_remove_batch)
        row.addWidget(b)
        bl.addLayout(row)
        self.batch_list = QListWidget()
        self.batch_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        bl.addWidget(self.batch_list, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_batch_run = QPushButton("Run queue")
        self.btn_batch_run.setObjectName("primary")
        self.btn_batch_run.clicked.connect(self.run_queue)
        row.addWidget(self.btn_batch_run)
        b = QPushButton("Clear finished")
        b.setObjectName("tool")
        b.clicked.connect(self._on_clear_finished)
        row.addWidget(b)
        bl.addLayout(row)
        brow = QHBoxLayout()
        brow.setContentsMargins(0, 0, 0, 0)
        brow.setSpacing(6)
        self.w_batch_glb = QCheckBox("Also export glTF (.glb)")
        self.w_batch_glb.setToolTip("Batch queue entries export .glb + retarget map next to the BVH, same options as the "
                                    "Export section (rest pose, fingers, root motion, units, axis, base name).")
        self.w_batch_glb.setChecked(False)   # default off: batch writes BVH only (opt-in .glb)
        brow.addWidget(self.w_batch_glb, 1)
        self.batch_export_label = QLabel("")
        self.batch_export_label.setWordWrap(True)
        self.batch_export_label.setObjectName("subtleText")
        self.batch_export_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        brow.addWidget(self.batch_export_label, 1)
        bl.addLayout(brow)
        self.tabs.addTab(bw, "Batch")

        # Log tab
        lw = QWidget()
        ll = QVBoxLayout(lw)
        ll.setContentsMargins(12, 10, 12, 10)
        ll.setSpacing(8)
        ll.addWidget(theme.section_title("Worker log", "Messages from the GUI and the worker process"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setStyleSheet(
            f"font-family: {theme.MONO_FAMILY}, monospace; font-size: 11px;")
        ll.addWidget(self.log_view)
        self.tabs.addTab(lw, "Log")

        # status bar + progress
        self.status = self.statusBar()
        self.status.setSizeGripEnabled(False)
        self.stage_label = QLabel("")
        self.stage_label.setObjectName("subtleText")
        self.eta_label = QLabel("")
        self.eta_label.setObjectName("subtleText")
        self.status.addPermanentWidget(self.stage_label)
        self.status.addPermanentWidget(self.eta_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedHeight(10)
        self.progress.setTextVisible(False)
        body_l.addWidget(self.progress)

        self.timeline.seekRequested.connect(self.seek)

        # the app-bar Help button carries the menu; hide the native menu bar
        self.menuBar().setVisible(False)

    # ------------------------------------------------------- settings glue
    def _apply_settings_to_widgets(self) -> None:
        s = self.settings
        idx = {"mediapipe": 0, "rtmpose": 1, "rtmpose_lifter": 2, "rtmw": 3, "rtmw_lifter": 4}.get(s["backend"], 0)
        self.w_backend.setCurrentIndex(idx)
        self.w_provider.setCurrentIndex({"auto": 0, "cpu": 1, "openvino_cpu": 2,
                                         "openvino_gpu": 3}.get(s["lifter_provider"], 0))
        self.w_smooth.setValue(int(s["smoothness"]))
        self.w_root.setChecked(bool(s["root_motion"]))
        self.w_m4.setChecked(bool(s.get("ground_and_feet", True)))
        self.w_self_collision.setChecked(bool(s.get("avoid_self_intersection", False)))
        self.w_hands.setChecked(bool(s.get("hands_enabled", True)))
        self.w_fingers.setChecked(bool(s.get("fingers_enabled", False)))
        self.w_face.setChecked(bool(s.get("face_enabled", False)))
        self._update_tracking_status()
        self.w_fov.setValue(float(s["fov_deg"]))
        self.w_height.setValue(float(s["body_height_m"]))
        self.w_fps.setValue(int(s["output_fps"]))
        self.w_scale.setCurrentIndex(0 if float(s["scale"]) >= 0.5 else 1)
        self.w_axis.setCurrentText(s["axis_convention"])
        self.w_out.setText(s.get("output_folder") or "(next to the video)")
        self.w_out_base.setText(s.get("export_base_name") or "")
        self.w_exp_bvh.setChecked(bool(s.get("export_bvh", True)))
        self.w_exp_glb.setChecked(bool(s.get("export_glb", True)))
        self.w_exp_rt.setChecked(bool(s.get("export_retarget_map", True)))
        self.w_exp_rest.setCurrentIndex(1 if s.get("export_rest_pose") == "frame0" else 0)
        self.w_exp_fingers.setChecked(bool(s.get("export_include_fingers", True)))
        self.w_exp_rootmotion.setChecked(bool(s.get("root_motion", True)))
        self.w_exp_units.setCurrentIndex(0 if float(s.get("scale", 1.0)) >= 0.5 else 1)
        self.w_exp_axis.setCurrentText(s.get("axis_convention", "Y-up"))
        self.w_exp_folder.setText(s.get("output_folder") or "(next to the video)")
        self.w_exp_base.setText(s.get("export_base_name") or "")
        self.w_threads.setCurrentIndex({"balanced": 0, "all": 1, "custom": 2}.get(s["threads_mode"], 0))
        self.w_threads_n.setValue(int(s["threads_custom"]))
        self.w_mem.setValue(int(s["memory_limit_mb"]))
        self.w_cal_profile.setText(s.get("calibration_profile") or "")
        for _k, _w in self.w_cal_meas.items():
            _w.setValue(float(s.get(_k, 0.0)))
        self.settings_box.setChecked(bool(s.get("show_settings", True)))
        self.settings_scroll.setVisible(bool(s.get("show_settings", True)))
        self._update_export_summary()

    def collect_settings(self) -> dict:
        s = dict(self.settings)
        s["backend"] = ["mediapipe", "rtmpose", "rtmpose_lifter", "rtmw", "rtmw_lifter"][self.w_backend.currentIndex()]
        s["lifter_provider"] = ["auto", "cpu", "openvino_cpu", "openvino_gpu"][self.w_provider.currentIndex()]
        s["smoothness"] = int(self.w_smooth.value())
        s["root_motion"] = bool(self.w_root.isChecked())
        s["ground_and_feet"] = bool(self.w_m4.isChecked())
        s["avoid_self_intersection"] = bool(self.w_self_collision.isChecked())
        s["hands_enabled"] = bool(self.w_hands.isChecked())
        s["fingers_enabled"] = bool(self.w_fingers.isChecked())
        s["face_enabled"] = bool(self.w_face.isChecked())
        s["fov_deg"] = float(self.w_fov.value())
        s["body_height_m"] = float(self.w_height.value())
        s["output_fps"] = int(self.w_fps.value())
        s["export_bvh"] = bool(self.w_exp_bvh.isChecked())
        s["export_glb"] = bool(self.w_exp_glb.isChecked())
        s["export_retarget_map"] = bool(self.w_exp_rt.isChecked())
        s["export_rest_pose"] = "frame0" if self.w_exp_rest.currentIndex() == 1 else "tpose"
        s["export_include_fingers"] = bool(self.w_exp_fingers.isChecked())
        # the base name is edited in the Export section and in the Settings
        # panel (w_out_base); the Export section is the primary field
        s["export_base_name"] = (self.w_exp_base.text().strip()
                                 if hasattr(self, "w_exp_base") else self.w_out_base.text().strip())
        # root motion / units / axis / folder are shown in both the Settings
        # panel and the Export section (the widgets are kept in sync)
        s["root_motion"] = bool(self.w_root.isChecked())
        s["scale"] = 1.0 if self.w_exp_units.currentIndex() == 0 else 0.01
        s["axis_convention"] = self.w_exp_axis.currentText()
        # both folder fields are read-only labels updated by their pickers
        # (and set_export_folder); prefer whichever one was set, in the order
        # Export section -> Settings panel (w_out) -> stored setting
        folder_txt = self._exp_folder_text()
        if not folder_txt:
            w_out_txt = self.w_out.text()
            folder_txt = "" if w_out_txt in ("", "(next to the video)") else w_out_txt
        s["output_folder"] = folder_txt
        s["threads_mode"] = ["balanced", "all", "custom"][self.w_threads.currentIndex()]
        s["threads_custom"] = int(self.w_threads_n.value())
        s["memory_limit_mb"] = int(self.w_mem.value())
        s["show_settings"] = bool(self.settings_box.isChecked())
        s["calibration_profile"] = self.w_cal_profile.text().strip()
        for _k, _w in self.w_cal_meas.items():
            s[_k] = float(_w.value())
        out = gs.sanitize(s)
        return out

    def _on_settings_toggled(self, on: bool) -> None:
        self.settings_scroll.setVisible(on)
        self.settings_box.setMaximumHeight(16777215 if on else 34)

    def _save_settings(self) -> None:
        self.settings = self.collect_settings()
        try:
            gs.save_settings(self.settings, self._settings_path)
            self._append_log(f"[gui] settings saved to {self._settings_path}")
        except OSError as exc:
            self._append_log(f"[gui] could not save settings: {exc}")

    def _reset_settings(self) -> None:
        self.settings = dict(gs.DEFAULTS)
        self._apply_settings_to_widgets()
        self._append_log("[gui] settings reset to defaults (not saved yet)")

    def _on_pick_calibration_profile(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Calibration profile", "",
                                           "Calibration profile (*.json)")
        if f:
            self.w_cal_profile.setText(f)

    def _on_create_calibration(self) -> None:
        """Create a profile from A-pose photo(s)/video + measurement fields.

        Errors from the pose checks are shown verbatim so the user knows
        how to re-take/re-record (docs/CALIBRATION.md)."""
        meas = {k.replace("calib_", ""): float(w.value())
                for k, w in self.w_cal_meas.items()}
        if any(v <= 0 for v in meas.values()):
            QMessageBox.warning(self, "Calibration",
                                "Fill in height, arm, leg and finger measurements (cm) first.")
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, "A-pose calibration photo(s) or video", "",
            "A-pose photos or video (*.jpg *.jpeg *.png *.webp "
            "*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;"
            "Photos (*.jpg *.jpeg *.png *.webp);;"
            "Videos (*.mp4 *.mov *.mkv *.avi *.webm *.m4v)")
        if not files:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save calibration profile",
                                             "calibration_profile.json",
                                             "Calibration profile (*.json)")
        if not out:
            return
        try:
            from ..calibration import (build_profile, classify_inputs,
                                       detect_apose_photos, save_profile)
            from ..pipeline import run_pipeline
            cfg = gs.apply_settings(self.cfg, self.collect_settings())
            cfg.setdefault("tracking", {}).setdefault("hands", {})["enabled"] = False
            cfg["tracking"].setdefault("face", {})["enabled"] = False
            joints = list(cfg["skeleton"]["joints"])
            parents = [joints.index(cfg["skeleton"]["parents"][j])
                       if cfg["skeleton"]["parents"][j] != -1 else -1 for j in joints]
            kind = classify_inputs(files)
            if kind in ("photo", "photos"):
                P, conf, kp2d, size = detect_apose_photos(files, cfg)
                profile = build_profile(P, joints, parents, meas,
                                        confidence=conf, keypoints2d=kp2d,
                                        image_size=size, source_type=kind,
                                        source_files=[Path(f).name for f in files],
                                        cfg=cfg.get("calibration") or {})
            else:
                result = run_pipeline(files[0], cfg)
                profile = build_profile(result.positions3d, joints, parents, meas,
                                        confidence=result.confidence,
                                        keypoints2d=result.keypoints2d,
                                        image_size=(result.width, result.height),
                                        source_video=Path(files[0]).name,
                                        source_type="video",
                                        source_files=[Path(files[0]).name],
                                        cfg=cfg.get("calibration") or {})
            save_profile(profile, out)
        except Exception as exc:  # noqa: BLE001 - show re-take guidance
            QMessageBox.warning(self, "Calibration failed", str(exc))
            self._append_log(f"[gui] calibration failed: {exc}")
            return
        self.w_cal_profile.setText(out)
        self._append_log(f"[gui] calibration profile written to {out}")
        QMessageBox.information(self, "Calibration",
                                f"Profile saved to {out}.\nRuns will use it until cleared.")

    def _on_pick_output(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output folder")
        if d:
            self.w_out.setText(d)

    def _update_tracking_status(self) -> None:
        """Header line: Hands/Face on/off + model found.  Reflects the
        checkbox state (what an upcoming run will use), not only the config."""
        st = tracking_model_status(self.cfg)
        if hasattr(self, "w_hands"):
            st["hands"]["enabled"] = bool(self.w_hands.isChecked())
            st["face"]["enabled"] = bool(self.w_face.isChecked())
        txt = tracking_model_message(st)
        if hasattr(self, "track_status"):
            self.track_status.setText(txt + ("   [model missing]" if not (st["hands"]["found"] and st["face"]["found"]) else ""))
            missing = [k for k in ("hands", "face") if not st[k]["found"]]
            self.track_status.setStyleSheet(
                f"color:{theme.WARNING};" if missing else f"color:{theme.TEXT_MUTED};")
        return st

    def _tracking_missing_models(self) -> list[tuple[str, str]]:
        """[(stage, download command)] for enabled stages whose model is missing."""
        st = tracking_model_status(self.cfg)
        out = []
        for key in ("hands", "face"):
            on = bool(self.w_hands.isChecked()) if key == "hands" else bool(self.w_face.isChecked())
            if on and not st[key]["found"]:
                out.append((key, st[key]["download"], st[key]["model"]))
        return out

    # ------------------------------------------------------------ startup
    def _startup_check(self) -> None:
        d, clips, msg = startup_check(self.cfg)
        if clips:
            self._append_log(f"[gui] {msg}")
        else:
            self._append_log(f"[gui] warning: {msg}")
            self.warn_list.addItem(msg)
            self.status.showMessage(f"No real clip in {d} - drop a moving-person video there", 8000)
        # start-up model check: say clearly when a hand/face model is missing
        self._check_models_and_warn()
        if getattr(self, "_auto_check", False):
            self._first_run_models()

    def _check_models_and_warn(self) -> dict:
        """Startup model check: log + Quality rows for missing hand/face models."""
        st = self._update_tracking_status()
        for key, label in (("hands", "Hands (palm orientation)"), ("face", "Head and face")):
            if not st[key]["found"]:
                line = (f"{label}: model file missing ({st[key]['model']}). "
                        f"Download it: {st[key]['download']}")
                self._append_log(f"[gui] warning: {line}")
                self.warn_list.addItem(line)
                self.quality_labels[key].setText(
                    f"model missing - run: {st[key]['download']}")
            elif st[key]["enabled"]:
                self._append_log(f"[gui] {label}: ON, model found")
        return st

    # ----------------------------------------------------- first-run models
    def _missing_first_run_models(self) -> list[dict]:
        """Models the configured stages need whose file is not on disk."""
        from ..model_download import first_run_models
        return [e for e in first_run_models(self.cfg) if not Path(e["path"]).is_file()]

    def _first_run_models(self) -> None:
        """First-run dialog: offer the one-time model download when models
        are missing (for example a fresh portable folder).  The app stays
        offline afterwards; the download only starts if the user clicks
        Download now."""
        missing = self._missing_first_run_models()
        if not missing or self._model_dl_thread is not None:
            return
        root = project_root(self.cfg)
        lines = "\n".join(f"  - {e['name']}: {e['path']}" for e in missing)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Download models (one time)")
        box.setText("Light Mocap needs model files before it can analyse a video.")
        box.setInformativeText(
            f"Missing in {root / 'models'}:\n{lines}\n\n"
            "Download them now? This is the only network step (once); afterwards "
            "the app runs offline. You can also run: python scripts/download_models.py")
        b_yes = box.addButton("Download now", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is b_yes:
            self._start_model_download(missing)

    def _start_model_download(self, missing: list[dict]) -> None:
        """Download the given model entries in a background thread."""
        import threading

        from ..model_download import download_models

        names = [e["name"] for e in missing]
        self._append_log(f"[models] downloading {', '.join(names)} (one-time, needs internet)...")
        self.status.showMessage("Downloading models...", 8000)
        cfg = self.cfg

        def work() -> None:
            try:
                res = download_models(cfg, entries=missing,
                                      log=lambda ln: self.logLine.emit(f"[models] {ln}"))
            except Exception as exc:  # noqa: BLE001 - report, never crash the GUI
                self.logLine.emit(f"[models] download failed: {exc}")
                res = {"ok": False, "results": [{"status": "failed", "message": str(exc)}]}
            self.modelDownloadDone.emit(res)

        self._model_dl_thread = threading.Thread(target=work, name="model-download", daemon=True)
        self._model_dl_thread.start()

    def _model_download_done(self, res: dict) -> None:
        """UI side of the model download: log the result and refresh status."""
        self._model_dl_thread = None
        bad = [r for r in res.get("results", []) if r.get("status") == "failed"]
        if res.get("ok"):
            self._append_log("[models] download finished - models found")
            self.status.showMessage("Models downloaded", 8000)
        else:
            msg = "; ".join(r.get("message", "") for r in bad) or "see the log"
            self._append_log(f"[models] download incomplete: {msg}")
            self.status.showMessage("Model download incomplete - see log", 8000)
        self._check_models_and_warn()

    def _show_real_folder(self) -> None:
        d = real_dir(self.cfg)
        d.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(d))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(d)])
            else:
                subprocess.Popen(["xdg-open", str(d)])
        except Exception as exc:  # noqa: BLE001
            self._append_log(f"[gui] cannot open folder: {exc}")

    # ------------------------------------------------------------- logging
    def _append_log(self, line: str) -> None:
        self.log_view.appendPlainText(line)
        self._job_log.append(line)
        if len(self._job_log) > 4000:
            del self._job_log[:1000]

    # ------------------------------------------------------------ video open
    def _on_open_video(self) -> None:
        start = str(real_dir(self.cfg)) if real_dir(self.cfg).is_dir() else ""
        f, _ = QFileDialog.getOpenFileName(
            self, "Open video", start,
            "Videos (*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.mpg *.mpeg);;All files (*)")
        if f:
            self.open_video(f)

    def open_video(self, path: str) -> bool:
        """Probe the clip (metadata only) and show it; returns False on error."""
        p = Path(path)
        try:
            info = video_reader.probe(p, self.cfg["video"].get("max_side", 960))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Cannot open video", f"{p.name}: {exc}")
            self._append_log(f"[gui] cannot open {p}: {exc}")
            return False
        self._current_video = str(p)
        self._video_info = info
        self._people_candidates = []
        self._person_cand = None
        self._person_sel = None
        self._update_person_label()
        self.info_label.setText(
            f"{p.name}   {info.out_width}x{info.out_height} (source {info.width}x{info.height})   "
            f"{info.fps:.2f} fps   {info.duration:.2f} s ({info.frame_count} frames)   "
            f"rotation {info.rotation} deg")
        self._append_log(f"[gui] opened {p.name}: {info.out_width}x{info.out_height} @ {info.fps:.2f} fps, "
                         f"{info.frame_count} frames, rotation {info.rotation}")
        # refresh the first frame preview (no keypoints yet)
        self._preview_video_frame(self.cfg, keypoints=None)
        self.skel_view.set_skeleton([], None, None)
        self.timeline.set_range(0)
        # people on the first frame (worker process; models stay out of the GUI)
        self._detect_people_async()
        return True

    # ------------------------------------------------------ person selection
    def _update_person_label(self) -> None:
        if not hasattr(self, "person_label"):
            return
        if self._person_sel is None:
            self.person_label.setText("Person: auto (largest on frame 0)")
        elif self._person_cand is not None:
            x, y = self._person_sel
            self.person_label.setText(f"Person: #{self._person_cand + 1} at {x:.0f},{y:.0f}")
        else:
            x, y = self._person_sel
            self.person_label.setText(f"Person: at {x:.0f},{y:.0f}")

    def clear_person(self) -> None:
        """Back to automatic person choice (largest on the first frame)."""
        self._person_sel = None
        self._person_cand = None
        self._update_person_label()
        self._append_log("[gui] person selection cleared (auto: largest person on frame 0)")
        if self._current_video and self.preview is None and self._frame_index == 0:
            self._preview_video_frame(self.cfg, keypoints=None)

    def set_person(self, x: float, y: float) -> None:
        """Select the person at image pixel (x, y) of the first-frame preview
        (analysis-frame pixels -> display video pixels for the job)."""
        if self._video_info is None:
            return
        from ..person import pick_candidate, to_display_point

        ix, iy = float(x), float(y)
        cands = self._people_candidates or []
        if cands:
            i = pick_candidate([c["box"] for c in cands], (ix, iy))
            self._person_cand = i
            self._person_sel = tuple(cands[i]["center_display"])
            self._append_log(f"[gui] person #{i + 1} selected at display "
                             f"({self._person_sel[0]:.0f},{self._person_sel[1]:.0f})")
        else:
            disp = to_display_point((ix, iy), self._video_info)
            self._person_cand = None
            self._person_sel = (float(disp[0]), float(disp[1]))
            self._append_log(f"[gui] person selected at display ({disp[0]:.0f},{disp[1]:.0f}) "
                             "(no candidate list yet)")
        self._update_person_label()
        if self.preview is None and self._frame_index == 0:
            self._preview_video_frame(self.cfg, keypoints=None)

    def _on_video_click(self, x: float, y: float) -> None:
        if not self._current_video or self._worker is not None:
            return
        self.set_person(x, y)

    def _detect_people_async(self) -> None:
        """Detect the people on frame 0 in a worker process (no model load in
        the GUI process).  Result: self._people_candidates (analysis px)."""
        self._people_candidates = []
        self._person_cand = None
        self._update_person_label()
        if not self._current_video:
            return
        if self._people_worker is not None:
            try:
                self._people_worker.kill()
            except Exception:  # noqa: BLE001
                pass
            self._people_worker = None
        from .. import config as cfgmod

        job = {"task": "people", "video": self._current_video, "frame": 0,
               "config_path": str(self._config_path or cfgmod.DEFAULT_CONFIG),
               "project_root": str(project_root(self.cfg)),
               "settings": self.collect_settings()}
        try:
            td = Path(tempfile.gettempdir()) / "LightMocap" / "jobs"
            td.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix="people_", suffix=".json", dir=str(td))
            os.close(fd)
            job_path = Path(name)
            job_path.write_text(json.dumps(job), encoding="utf-8")
        except OSError as exc:
            self._append_log(f"[gui] people detection skipped: {exc}")
            return
        w = QProcess(self)
        w.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        w.setWorkingDirectory(str(project_root(self.cfg)))
        self._people_buf = ""
        self._people_job_path = job_path
        w.readyReadStandardOutput.connect(self._read_people_worker)
        w.finished.connect(self._people_worker_finished)
        w.errorOccurred.connect(lambda *_: None)
        exe, args = _worker_cmd(job_path)
        self._people_worker = w
        w.start(exe, args)

    def _read_people_worker(self) -> None:
        w = self._people_worker
        if w is None:
            return
        self._people_buf += bytes(w.readAllStandardOutput()).decode("utf-8", "replace")
        while "\n" in self._people_buf:
            line, self._people_buf = self._people_buf.split("\n", 1)
            if not line.startswith("@@MSG "):
                continue
            try:
                msg = json.loads(line[len("@@MSG "):])
            except Exception:  # noqa: BLE001
                continue
            if msg.get("type") == "done":
                self._people_done(msg.get("metrics") or {})
            elif msg.get("type") == "error":
                self._append_log(f"[gui] people detection failed: {msg.get('message', '')}")

    def _people_worker_finished(self, *_a) -> None:
        jp = self._people_job_path
        self._people_job_path = None
        if jp is not None:
            try:
                Path(jp).unlink(missing_ok=True)
            except OSError:
                pass
        if self.sender() is self._people_worker:
            self._people_worker = None

    def _people_done(self, rep: dict) -> None:
        """Candidates on frame 0 arrived: draw them, snap a pending click."""
        from ..person import pick_candidate, to_analysis_point

        cands = list(rep.get("candidates") or [])
        self._people_candidates = cands
        if self._person_sel is not None and cands and self._video_info is not None:
            pt = to_analysis_point(self._person_sel, self._video_info)
            i = pick_candidate([c["box"] for c in cands], pt)
            self._person_cand = i
            self._person_sel = tuple(cands[i]["center_display"])
        self._update_person_label()
        n = len(cands)
        if n:
            self._append_log(f"[gui] people on frame 0: {n} detected - click a person in the "
                             "video preview to track it (or leave auto = largest)")
        if self._current_video and self.preview is None and self._frame_index == 0:
            self._preview_video_frame(self.cfg, keypoints=None)

    def _preview_video_frame(self, cfg: dict, keypoints: np.ndarray | None = None,
                             confidence: np.ndarray | None = None, t: int = 0) -> None:
        """One-off first-frame preview right after opening a clip.  Reads the
        source directly (frame 0 of the output timeline is source frame 0) so
        opening never waits for the proxy build; playback/seek use the
        background stream (which builds the proxy off the UI thread)."""
        if not self._current_video:
            return
        try:
            rd = video_reader.FrameReader(self._current_video,
                                          max_side=cfg["video"].get("max_side", 960),
                                          target_fps=cfg["video"].get("constant_fps"))
            try:
                img = rd.get(t)
            finally:
                rd.close()
        except Exception as exc:  # noqa: BLE001
            self._append_log(f"[gui] preview: {exc}")
            return
        if img is None:
            return
        if keypoints is not None:
            img = draw_keypoints(img, keypoints[t] if t < len(keypoints) else None,
                                 confidence[t] if confidence is not None and t < len(confidence) else None)
        elif t == 0 and self._people_candidates:
            from ..person import draw_candidates

            img = draw_candidates(img, self._people_candidates, self._person_cand)
        self._show_image(img)

    def _show_image(self, img_bgr: np.ndarray) -> None:
        """BGR frame -> QImage (one copy) and scale into the video label.
        Fast scaling while playing, smooth when paused."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self._video_qimage = qimg
        self._render_video_label(force=True)

    def _render_video_label(self, force: bool = False) -> None:
        if self._video_qimage is None:
            return
        lw, lh = max(self.video_label.width(), 10), max(self.video_label.height(), 10)
        smooth = self._smooth_mode and not self._playing
        key = (id(self._video_qimage), lw, lh, smooth)
        if not force and key == self._last_scale_key:
            return
        self._last_scale_key = key
        mode = (Qt.TransformationMode.SmoothTransformation if smooth
                else Qt.TransformationMode.FastTransformation)
        pm = QPixmap.fromImage(self._video_qimage).scaled(
            QSize(lw, lh), Qt.AspectRatioMode.KeepAspectRatio, mode)
        self.video_label.setPixmap(pm)
        self._video_pixmap = pm
        self.video_label.set_image_mapping(self._video_qimage.width(), self._video_qimage.height(),
                                           pm.width(), pm.height())

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        if self._compare_view:
            self._render_compare_now()
        else:
            self._render_video_label()

    # ------------------------------------------------------------- workers
    def _job_file_path(self, out_bvh: str | Path) -> Path:
        """Job request file for a run: next to the BVH output, or the temp
        folder when that folder is the samples/real inbox (job and temp files
        must stay out of samples/real)."""
        from ..real_clips import real_dir

        out = Path(out_bvh)
        if out.suffix == ".bvh":
            out = out.with_suffix(".job.json")
        else:
            out = out.parent / (out.stem + ".job.json")
        try:
            if out.parent.resolve() == real_dir(self.cfg).resolve():
                td = Path(tempfile.gettempdir()) / "LightMocap" / "jobs"
                td.mkdir(parents=True, exist_ok=True)
                return td / out.name
        except OSError:
            pass
        return out

    def _make_job(self, item: BatchItem) -> Path:
        from .. import config as cfgmod

        cfg_path = self._config_path or cfgmod.DEFAULT_CONFIG
        root = str(project_root(self.cfg))
        job = {"task": "pipeline", "video": item.video, "out_bvh": item.out_bvh,
               "config_path": str(cfg_path), "project_root": root, "settings": item.settings,
               "person": list(item.person) if item.person else None}
        job_path = self._job_file_path(item.out_bvh)
        job_path.parent.mkdir(parents=True, exist_ok=True)
        job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
        return job_path

    def _start_worker(self, job_path: Path) -> None:
        self._worker = QProcess(self)
        self._worker.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self._worker.setWorkingDirectory(str(project_root(self.cfg)))
        exe, args = _worker_cmd(job_path)
        self._worker_buf = ""
        self._worker.readyReadStandardOutput.connect(self._read_worker)
        self._worker.readyReadStandardError.connect(self._read_worker_err)
        self._worker.finished.connect(self._worker_finished)
        self._worker.errorOccurred.connect(self._worker_error)
        self._worker.start(exe, args)

    def _read_worker(self) -> None:
        if self._worker is None:
            return
        data = bytes(self._worker.readAllStandardOutput()).decode("utf-8", "replace")
        self._worker_buf += data
        while "\n" in self._worker_buf:
            line, self._worker_buf = self._worker_buf.split("\n", 1)
            self._handle_worker_line(line)

    def _read_worker_err(self) -> None:
        if self._worker is None:
            return
        data = bytes(self._worker.readAllStandardError()).decode("utf-8", "replace")
        for line in data.splitlines():
            if line.strip():
                self.logLine.emit("[worker stderr] " + line.rstrip())

    def _handle_worker_line(self, line: str) -> None:
        from .worker import PREFIX

        line = line.rstrip("\r")
        if line.startswith(PREFIX):
            try:
                msg = json.loads(line[len(PREFIX):])
            except ValueError:
                return
            self.workerMessage.emit(msg)
        elif line.strip():
            self.logLine.emit(line)

    def _on_worker_message(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "log":
            self.logLine.emit(msg.get("text", ""))
        elif t == "log_progress":
            self._last_done = int(msg.get("done", 0))
            self._last_total = int(msg.get("total", 0))
            self.logLine.emit(f"\r  pose {self._last_done}/{self._last_total} frames")
            self._update_progress()
        elif t == "stage":
            name = msg.get("name")
            frac = msg.get("fraction")
            if name:
                self._last_stage = name
                self._last_stage_t = time.monotonic()
                self.stage_label.setText(f"stage: {name}")
                if frac is not None:
                    self._last_frac = float(frac)
                    self._update_progress()
        elif t == "error":
            # _compare_mode here means "the running job is a compare job" and
            # is reset by the done/error handlers
            if getattr(self, "_compare_mode", False):
                self._compare_mode = False
                self._job_error(msg.get("message", "unknown error"), msg.get("traceback", ""))
            else:
                self._job_error(msg.get("message", "unknown error"), msg.get("traceback", ""))
        elif t == "done":
            if getattr(self, "_compare_mode", False):
                self._compare_mode = False
                self._compare_done(msg.get("metrics", {}))
            else:
                self._job_done(msg.get("metrics", {}))

    def _update_progress(self) -> None:
        f = self._last_frac / 100.0
        if self._last_stage in STAGE_WEIGHTS and self._last_total:
            lo, hi = STAGE_WEIGHTS[self._last_stage]
            if self._last_stage == "pose":
                f = lo + (hi - lo) * min(1.0, self._last_done / max(self._last_total, 1))
        self.progress.setValue(int(max(0, min(100, round(f * 100)))))
        elapsed = time.monotonic() - self._run_started
        if f > 0.03:
            eta = elapsed * (1.0 - f) / f
            self.eta_label.setText(f"ETA {eta:.0f}s  (elapsed {elapsed:.0f}s)")
        else:
            self.eta_label.setText(f"elapsed {elapsed:.0f}s")

    def _set_running(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_batch_run.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_open.setEnabled(not running)
        if running:
            self._cancelled = False
            self._run_started = time.monotonic()
            self._last_frac = 0.0
            self._last_stage = "decode"
            self._last_done = self._last_total = 0
            self.progress.setValue(0)
            self.stage_label.setText("stage: starting worker...")
            self.eta_label.setText("")

    def run_current(self) -> None:
        if not self._current_video:
            QMessageBox.information(self, "Run", "Open a video first (drop it or click 'Open video').")
            return
        # refuse to run a hand/face stage whose model file is missing, with
        # the exact download command instead of crashing in the worker
        missing = self._tracking_missing_models()
        if missing:
            lines = [f"{stage}: model file missing\n  {path}\n  Download: {cmd}"
                     for stage, cmd, path in missing]
            msg = ("Cannot run the selected hand/face stage:\n\n" + "\n\n".join(lines)
                   + "\n\nThen run again (models are downloaded once, offline afterwards).")
            self._append_log("[gui] run refused: " + "; ".join(
                f"{stage} model missing ({cmd})" for stage, cmd, _p in missing))
            QMessageBox.warning(self, "Missing model", msg)
            return
        self._save_settings()
        item = BatchItem(video=self._current_video,
                         out_bvh=self._output_bvh_path(self._current_video, self.settings),
                         settings=self.collect_settings(), person=self._person_sel)
        self._job_log = []
        self._run_item(item)

    def _output_bvh_path(self, video: str, settings: dict) -> str:
        base = gs.output_base(settings, video)
        return str(base.parent / (base.name + ".bvh"))

    def _run_item(self, item: BatchItem) -> None:
        self._job_current = item
        self._set_running(True)
        self._play_timer.stop()
        self.btn_play.setText("Play")
        self._append_log(f"[gui] run {Path(item.video).name}  backend={item.settings.get('backend')} "
                         f"out={item.out_bvh}")
        item.status = "running"
        self._batch_refresh()
        try:
            job = self._make_job(item)
        except OSError as exc:
            self._job_error(f"cannot write job file: {exc}")
            return
        self._start_worker(job)

    def cancel_run(self) -> None:
        if self._worker is None:
            return
        self._cancelled = True
        self._append_log("[gui] cancel requested - stopping worker")
        self._worker.kill()
        # do NOT waitForFinished here: _worker_finished does the cleanup and
        # the UI stays responsive while the process dies
        self.stage_label.setText("cancelling...")

    def _worker_error(self, err) -> None:
        if err == QProcess.ProcessError.FailedToStart:
            self._job_error(f"could not start worker process: {self._worker.errorString() if self._worker else ''}")

    def _worker_finished(self, exit_code: int, exit_status) -> None:
        crashed = exit_status == QProcess.ExitStatus.CrashExit
        # the run is over either way: buttons/progress must return even when
        # the worker crashed or was killed before sending 'done'
        self._set_running(False)
        if self._cancelled:
            self._job_cancelled()
        elif self._worker is not None and self._worker_buf.strip():
            self._handle_worker_line(self._worker_buf)
            self._worker_buf = ""
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._job_current is not None and self._job_current.status == "running":
            # the worker exited without a done/error message (crash / kill)
            self._job_error(f"worker process exited unexpectedly (exit code {exit_code}"
                            f"{', crashed' if crashed else ''}). The GUI is still running.")
        # (compare mode and normal runs already cleared the running state)

    def _job_cancelled(self) -> None:
        item = self._job_current
        self._append_log("[gui] run cancelled")
        if item is not None:
            item.status = "cancelled"
            item.message = "cancelled by user"
            if item is self._current_item or self._current_item is None:
                self._current_item = item
            self._batch_refresh()
        self.stage_label.setText("cancelled")
        self.eta_label.setText("")
        self._worker_buf = ""
        self._advance_queue()

    def _job_error(self, message: str, tb: str = "") -> None:
        item = self._job_current
        self._append_log(f"[gui] error: {message}")
        if tb:
            self._append_log(tb)
        if item is not None:
            item.status = "error"
            item.message = message
            if item is self._current_item or self._current_item is None:
                self._current_item = item
            self._batch_refresh()
        self.stage_label.setText("error")
        self.eta_label.setText("")
        if self._worker is not None:
            try:
                self._worker.kill()
            except Exception:  # noqa: BLE001
                pass
        self._advance_queue()
        # readable error dialog (never inside the QProcess signal handler:
        # a modal event loop there would re-enter the signal delivery)
        QTimer.singleShot(0, lambda m=message: self._error_dialog(m))

    def _error_dialog(self, message: str) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("Run failed")
        box.setIcon(QMessageBox.Icon.Critical)
        box.setText(message)
        box.exec()

    def _job_done(self, metrics: dict) -> None:
        item = self._job_current
        if item is not None:
            item.status = "done"
            item.metrics = metrics
            item.message = "ok"
            self._batch_refresh()
        self._last_job_metrics = metrics
        self.progress.setValue(100)
        self.stage_label.setText("done")
        self.eta_label.setText("")
        lf = metrics.get("lifter") or {}
        lf_txt = (f", lifter {lf.get('lifter')} ({lf.get('provider')}, {lf.get('time_s', 0):.2f} s)"
                  if lf else "")
        self._append_log(f"[gui] done: {metrics.get('n_frames')} frames, {metrics.get('backend')}{lf_txt}, "
                         f"peak {metrics.get('peak_mb', 0):.0f} MB, "
                         f"fit {'nan' if not metrics.get('fit') else round(metrics['fit']['fit_error_cm'], 2)} cm")
        self._show_result(metrics)
        self._fill_export_files(metrics)
        self.status.showMessage("Run finished - playing back the exported BVH", 5000)
        self._advance_queue()

    def _fill_export_files(self, metrics: dict) -> None:
        """Files written (path, size) + read-back check in the Export section."""
        lab = getattr(self, "export_files_label", None)
        if lab is None:
            return
        exp = metrics.get("export") or {}
        files = list(exp.get("files") or [])
        rb = exp.get("readback") or {}
        if not files:
            bvh = metrics.get("bvh")
            imp = getattr(self, "import_export_report", None) or {}
            if bvh and Path(bvh).is_file():
                from ..pipeline import export_readback

                exp = imp if imp.get("files") else {
                    "files": [{"path": bvh, "kind": "bvh", "bytes": Path(bvh).stat().st_size,
                                "frames": metrics.get("n_frames", 0)}],
                }
                files = exp["files"]
                rb = imp.get("readback") or {}
                for g in exp.get("files", []):
                    if g.get("kind") == "gltf" and Path(g["path"]).is_file():
                        from ..export.gltf import verify_glb

                        try:
                            vr = verify_glb(g["path"], bvh)
                            pe = vr.get("position_error_mm") or {}
                            rb["glb"] = {"ok": bool(pe) and float(pe.get("max", 0.0)) < 0.05,
                                         "position_error_mm": pe,
                                         "rotation_error_deg": vr.get("rotation_error_deg"),
                                         "n_nodes": vr.get("n_nodes"), "n_frames": vr.get("n_frames"),
                                         "n_animation_channels": vr.get("n_animation_channels"),
                                         "n_morph_targets": vr.get("n_morph_targets")}
                        except Exception as exc:  # noqa: BLE001
                            rb["glb"] = {"ok": False, "error": str(exc)}
        if not files:
            lab.setText("No export yet.")
            return
        lines = []
        for f in files:
            p = Path(f["path"])
            size = p.stat().st_size if p.is_file() else int(f.get("bytes", 0))
            kb = size / 1024.0
            size_txt = f"{kb / 1024.0:.2f} MB" if kb >= 1024 else f"{kb:.1f} kB"
            lines.append(f"{f.get('kind', '')}: {p}  ({size_txt}, {f.get('frames', 0)} frames)")
        b = rb.get("bvh")
        if b:
            if b.get("ok"):
                rs = b.get("rest_state") or {}
                lines.append(f"BVH read-back OK: {b.get('joints')} joints, {b.get('frames')} frames, "
                             f"independent FK diff {float(b.get('independent_vs_own_fk_max_m', 0.0)):.1e} m, "
                             f"rest arms horiz {rs.get('arms_horizontal')}, mirror {rs.get('mirror_ok')}")
            else:
                lines.append(f"BVH read-back FAILED: {b.get('error') or b}")
        g = rb.get("glb")
        if g:
            if g.get("ok"):
                pe = g.get("position_error_mm") or {}
                re_ = g.get("rotation_error_deg") or {}
                lines.append(f"glTF read-back OK: {g.get('n_nodes')} nodes, {g.get('n_animation_channels')} ch, "
                             f"{g.get('n_frames')} frames, {g.get('n_morph_targets')} morphs; vs BVH pos max "
                             f"{pe.get('max', 0):.4f} mm, rot max {re_.get('max', 0):.4f} deg")
            else:
                lines.append(f"glTF read-back FAILED: {g.get('error') or g}")
        lab.setText("\n".join(lines))
        for line in lines:
            self._append_log("[gui] " + line)

    # ---------------------------------------------------------- result view
    def _show_result(self, metrics: dict) -> None:
        item = self._job_current or self._current_item
        video = metrics.get("video") or (item.video if item else self._current_video)
        bvh = metrics.get("bvh") or (item.out_bvh if item else "")
        if not video or not bvh:
            return
        # a single run replaces the compare view
        self._close_compare_players()
        self._current_item = item
        cfg = gs.apply_settings(self.cfg, item.settings if item else self.settings)
        if self.preview is not None:
            self.preview.close()
        self.preview = PreviewData(video, bvh, cfg, None, None, fit_metrics=metrics)
        if self.preview.load_error:
            self._append_log(f"[gui] cannot read exported BVH: {self.preview.load_error}")
            return
        # 2D keypoints for the overlay: the worker saves the cleaned 2D
        # keypoints next to the BVH (<name>.kp2d.npz) so the preview does not
        # re-run the detector.
        kp, cf, hand_ov, face_ov = self._load_keypoints_2d(video, cfg, metrics.get("backend", ""))
        self.preview.set_keypoints(kp, cf, hand_ov, face_ov)
        marks = self.preview.problem_frames()
        self.timeline.set_range(self.preview.n_frames, marks)
        self.hand_states.set_data(hand_ov, self.preview.n_frames)
        if face_ov and face_ov.get("blendshapes") is not None:
            self.face_panel.set_data(face_ov.get("names"), face_ov["blendshapes"],
                                     face_ov.get("state"),
                                     title="no face in this run - enable 'Head and face' and run")
        else:
            self.face_panel.set_data(None, None, None,
                                     title="no face data in this run - enable 'Head and face' and run")
        cf = (metrics.get("m4") or {}).get("contact_frames") or []
        self.timeline.set_contact_frames({i for i, v in enumerate(cf) if v})
        self.skel_view.set_skeleton(self.preview.names, self.preview.frames, self.preview.root,
                                    parents=self.preview.parents,
                                    head_rot=getattr(self.preview, "head_rot", None))
        self._frame_index = 0
        self._last_frame_render = -1
        self.seek(0)
        self._fill_quality(metrics, marks)
        self.tabs.setCurrentIndex(0)

    def _save_keypoints_2d(self, video: str, kp: np.ndarray, conf: np.ndarray) -> None:
        """Save the cleaned 2D keypoints next to the outputs so the preview
        overlay works without re-running the detector."""
        item = self._job_current or self._current_item
        if item is None:
            return
        try:
            np.savez_compressed(Path(item.out_bvh).with_suffix(".kp2d.npz"), kp=kp, conf=conf)
        except OSError:
            pass

    def _load_keypoints_2d(self, video: str, cfg: dict, backend: str):
        """2D keypoints (+ hand/face overlay when present) for the preview:
        the worker stores them beside the run in <name>.kp2d.npz."""
        from .preview import face_from_npz, hands_from_npz

        side = Path(self._output_bvh_path(video, {"output_folder": self.settings.get("output_folder", "")}))
        kp_path = side.with_suffix(".kp2d.npz")
        if kp_path.is_file():
            try:
                z = np.load(kp_path)
                return z["kp"], z["conf"], hands_from_npz(z), face_from_npz(z)
            except Exception:  # noqa: BLE001
                pass
        return None, None, None, None

    def _player_count(self) -> tuple[int, float]:
        """(n_frames, fps) of the active view: compare view or single view."""
        if self._compare_view:
            players = self._compare_players
            if not players:
                return 0, 30.0
            n = max((p.n_frames for p in players), default=0)
            return n, float(getattr(players[0], "fps", 30.0) or 30.0)
        if self.preview is None or not self.preview.n_frames:
            return 0, 30.0
        return int(self.preview.n_frames), float(getattr(self.preview, "fps", 30.0) or 30.0)

    def seek(self, t: int, wait: bool = False) -> None:
        """Show frame t (clamped).  Never blocks the UI thread: the frame is
        fetched from the background stream if ready; otherwise the requested
        index is drawn as soon as the stream delivers it (`_try_show_frame`).
        With wait=True (one-off screenshots/tests) waits up to 2 s."""
        if self._compare_view and self._compare_players:
            self._seek_compare(t)
            return
        if self.preview is None or not self.preview.n_frames:
            return
        n = self.preview.n_frames
        t = max(0, min(int(t), n - 1))
        self._frame_index = t
        self.timeline.set_frame(t)
        self.hand_states.set_frame(t)
        self.face_panel.set_frame(t)
        self.skel_view.set_frame(t)
        if t == self._last_frame_render:
            return
        if self._try_show_frame(t):
            return
        # not ready yet: the poll timer draws it as soon as the stream has it
        if not self._playing:
            self._play_timer.start()
        if wait:
            self._wait_frame(t)

    def _try_show_frame(self, t: int) -> bool:
        """Frame t from the background stream: draw it if it is ready."""
        if self.preview is None:
            return False
        st = self.preview.stream()
        img = self.preview.far_frame(t, st, with_keypoints=True)
        if img is None:
            self._pending_frame = t
            st.request(t)
            return False
        self._pending_frame = -1
        self._last_frame_render = t
        self._show_image(img)
        return True

    def _wait_frame(self, t: int, timeout: float = 2.0) -> bool:
        """Block (tests/screenshots only) until frame t is decoded."""
        if self.preview is None:
            return False
        st = self.preview.stream()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            img = self.preview.far_frame(t, st, with_keypoints=True)
            if img is not None:
                self._pending_frame = -1
                self._last_frame_render = t
                self._show_image(img)
                return True
            st.request(t)
            time.sleep(0.002)
        self._append_log(f"[gui] timeout waiting for frame {t}")
        return False

    def _pump_frame(self) -> None:
        """Called from the timer while at rest: draw a pending seek frame as
        soon as the stream has it ready."""
        if self._pending_frame >= 0:
            t = self._pending_frame
            if self._compare_view:
                self._try_show_compare(t)
            else:
                self._try_show_frame(t)

    def toggle_play(self) -> None:
        if self._playing:
            self._stop_play()
            return
        n, fps = self._player_count()
        if n <= 0:
            return
        if self._frame_index >= n - 1:
            self.seek(0)
        self._playing = True
        self._play_fps = max(fps, 1.0)
        self._play_t0 = time.monotonic()
        self._play_f0 = self._frame_index
        self.btn_play.setText("Pause")
        self._last_scale_key = None
        # re-render the paused image with fast scaling once playback starts
        if self._compare_view:
            self._render_compare_now()
        else:
            self._render_video_label(force=True)
        self._play_timer.start()

    def _stop_play(self) -> None:
        self._playing = False
        self.btn_play.setText("Play")
        if self._compare_view:
            self._render_compare_now()
        else:
            self._render_video_label(force=True)
        if self._pending_frame < 0:
            self._play_timer.stop()

    def _tick_playback(self) -> None:
        """Timer tick: advance by wall-clock time (skip frames when behind),
        draw the next ready frame; poll pending seeks while at rest."""
        if not self._playing:
            self._pump_frame()
            if self._pending_frame < 0 and not self._playing:
                self._play_timer.stop()
            return
        n, _ = self._player_count()
        if n <= 0:
            self._stop_play()
            return
        elapsed = time.monotonic() - self._play_t0
        t = self._play_f0 + int(elapsed * self._play_fps)
        if t >= n:
            # loop: restart the clock so the next loop stays in real time
            t %= n
            self._play_t0 = time.monotonic()
            self._play_f0 = t
        if t != self._frame_index:
            self._frame_index = t
            self.timeline.set_frame(t)
            if self._compare_view:
                for sv in self.compare_pane.skel:
                    sv.set_frame(t)
            else:
                self.skel_view.set_frame(t)
        if t != self._last_frame_render:
            # retry every tick until the frame is decoded (a late frame is
            # shown, then the next tick jumps to the current time)
            self._pending_frame = t
            if self._compare_view:
                self._try_show_compare(t)
            else:
                self._try_show_frame(t)
        # if a frame stayed pending too long (decoder behind), do not stall
        self._play_timer.start()

    def _advance_playback(self) -> None:
        """Backward-compatible name for tests: one time-based step."""
        self._tick_playback()

    # ------------------------------------------------------ compare view
    def _close_compare_players(self) -> None:
        self._compare_view = False
        self._stop_compare_stream()
        for p in getattr(self, "_compare_players", []) or []:
            try:
                p.close()
            except Exception:  # noqa: BLE001
                pass
        self._compare_players = []
        if hasattr(self, "btn_compare_view"):
            self.btn_compare_view.setEnabled(False)
        if hasattr(self, "centre_stack"):
            self.centre_stack.setCurrentWidget(self.preview_splitter)

    def _stop_compare_stream(self) -> None:
        if self._cmp_stream is not None:
            try:
                self._cmp_stream.stop()
            except Exception:  # noqa: BLE001
                pass
            self._cmp_stream = None

    def _back_to_single_view(self) -> None:
        self._playing = False
        self.btn_play.setText("Play")
        self._play_timer.stop()
        self._close_compare_players()
        if hasattr(self, "skel_view"):
            self.skel_view.setVisible(True)
        if self.preview is not None and self.preview.n_frames:
            self.video_label.setPixmap(QPixmap())
            self._last_frame_render = -1
            self.skel_view.set_skeleton(self.preview.names, self.preview.frames, self.preview.root,
                                        parents=self.preview.parents,
                                        head_rot=getattr(self.preview, "head_rot", None))
            self.timeline.set_range(self.preview.n_frames, self.preview.problem_frames())
            self.hand_states.set_data(self.preview.hands, self.preview.n_frames)
            self.seek(min(self._frame_index, self.preview.n_frames - 1))

    def show_compare_view(self, t: int | None = None) -> bool:
        """Switch the centre pane to the side-by-side compare view of the last
        compare run: one large pane per backend, video with that backend's 2D
        keypoints on top, 3D skeleton below, one shared timeline and synced
        playback.  Returns False when there is no compare result."""
        runs = getattr(self, "_compare_runs", None) or []
        if not runs:
            self.status.showMessage("No compare result yet - run 'Compare backends' first", 4000)
            return False
        self._compare_view = True
        if self._playing:
            self._playing = False
            self.btn_play.setText("Play")
        if self._play_timer.isActive():
            self._play_timer.stop()
        self._frame_index = 0 if t is None else int(t)
        self._last_frame_render = -1
        n_frames = max((p.n_frames for p in (self._compare_players or [])), default=0)
        if n_frames <= 0:
            n_frames = max((int(r.get("n_frames", 0)) for r in runs), default=0)
        self.timeline.set_range(n_frames, set())
        self.btn_compare_view.setEnabled(True)
        self.tabs.setCurrentWidget(self.compare_table.parentWidget())
        # switch the centre pane to the compare panes and wire the players
        self.centre_stack.setCurrentWidget(self.compare_pane)
        self._setup_compare_panes()
        self._seek_compare(self._frame_index)
        if self._last_frame_render != self._frame_index:
            # first frame of the compare view: one synchronous read so the
            # panes are never empty (later frames come from the stream)
            self._seed_compare_frame(self._frame_index)
        return True

    def _seed_compare_frame(self, t: int) -> None:
        players = self._compare_players
        if not players:
            return
        p0 = players[0]
        try:
            img = p0.preview.video_frame(t, with_keypoints=False)
        except Exception:  # noqa: BLE001
            img = None
        if img is None:
            return
        pane = self.compare_pane
        for i, p in enumerate(players[:2]):
            frame = p.preview.overlay.frame(t, img, draw=True)
            if frame is None:
                frame = img
            frame = frame.copy()
            hl = t in getattr(p, "highlights", set())
            if hl:
                cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 165, 255), 5)
            self._label_top(frame, f"{p.name}" + ("  [highlight]" if hl else ""),
                            (0, 165, 255) if hl else (240, 240, 240))
            label = pane.vid[i]
            if label.width() <= 40 or label.height() <= 40:
                label.resize(max(self.compare_pane.width() // 2, 60), max(self.compare_pane.height() // 2, 60))
            if not hasattr(self, "_cmp_pane_img") or self._cmp_pane_img is None:
                self._cmp_pane_img = [None] * len(players)
            if i < len(self._cmp_pane_img):
                self._cmp_pane_img[i] = frame
            self._set_pane_image(label, frame)
            sv = pane.skel[i]
            sv.set_frame(t)
            sv._highlight = bool(hl)
            sv._title = f"{p.name}  3D (BVH)  step {self._fmt_step(p.step_deg(t))}"
            sv.update()
        self._show_image_compare_frame(img)
        self._last_frame_render = t

    def _compare_marks(self) -> set[int]:
        marks: set[int] = set()
        for p in self._compare_players:
            marks |= set(getattr(p, "highlights", set()) or set())
        return marks

    def _setup_compare_panes(self) -> None:
        """Wire the two compare panes to the CompareData players: skeletons,
        names, highlight marks, and ONE shared video stream (both panes show
        the same source frame, each with its own 2D overlay)."""
        players = self._compare_players
        pane = self.compare_pane
        self._stop_compare_stream()
        self._cmp_pane_img = [None] * len(players)
        marks = self._compare_marks()
        if self.preview is not None and self.preview.n_frames:
            marks |= self.preview.problem_frames()
        self.timeline.set_marks(marks)
        self.timeline.set_contact_frames(set())
        for i, (p, lab, sv) in enumerate(zip(players, pane.vid, pane.skel)):
            names, frames, root = p.skeleton()
            sv.set_skeleton(names, frames, root)
            sv._compact = True
            sv._highlight = False
            sv._title = p.name
            sv.set_frame(self._frame_index)
            lab.setVisible(True)
            lab.setAccessibleName(p.name)
        for i in range(len(players), 2):
            pane.vid[i].setVisible(False)
            pane.skel[i].setVisible(False)
        # one video stream shared by both panes (same video / timeline)
        if players:
            self._cmp_stream = players[0].stream()

    def _seek_compare(self, t: int) -> None:
        players = self._compare_players
        n = max((p.n_frames for p in players), default=0)
        if n <= 0:
            return
        t = max(0, min(int(t), n - 1))
        self._frame_index = t
        self.timeline.set_frame(t)
        for sv in self.compare_pane.skel:
            sv.set_frame(t)
        if t == self._last_frame_render:
            return
        self._pending_frame = t
        if not self._try_show_compare(t) and not self._playing:
            self._play_timer.start()

    def _try_show_compare(self, t: int) -> bool:
        """Draw the compare frame t if the shared video frame is buffered.
        Each pane gets the video + its backend's 2D overlay and the 3D
        skeleton is painted directly into that pane (no offscreen widgets)."""
        players = self._compare_players
        stream = self._cmp_stream
        if not players or stream is None:
            return False
        img = stream.take(t)
        if img is None:
            stream.request(t)
            return False
        self._pending_frame = -1
        self._last_frame_render = t
        pane = self.compare_pane
        for i, p in enumerate(players[:2]):
            frame = p.preview.overlay.frame(t, img, draw=True)
            if frame is None:
                frame = img
            frame = frame.copy()
            hl = t in getattr(p, "highlights", set())
            if hl:
                cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 165, 255), 5)
            self._label_top(frame, f"{p.name}" + ("  [highlight]" if hl else ""),
                            (0, 165, 255) if hl else (240, 240, 240))
            if i < len(self._cmp_pane_img):
                self._cmp_pane_img[i] = frame
            self._set_pane_image(pane.vid[i], frame)
            # skeleton pane: 3D state + orange frame border when highlighted
            sv = pane.skel[i]
            sv.set_frame(t)
            sv._highlight = bool(hl)
            sv._title = f"{p.name}  3D (BVH)  step {self._fmt_step(p.step_deg(t))}"
            sv.update()
        # keep the single-view QImage in sync for tests/diagnostics
        self._show_image_compare_frame(img)
        return True

    def _show_image_compare_frame(self, img_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._video_qimage = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()

    def _set_pane_image(self, label: QLabel, img_bgr: np.ndarray) -> None:
        """Scale the BGR pane image into its label: fast while playing, smooth
        when paused."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
        lw, lh = max(label.width(), 10), max(label.height(), 10)
        mode = (Qt.TransformationMode.FastTransformation if self._playing
                else Qt.TransformationMode.SmoothTransformation)
        pm = QPixmap.fromImage(qimg).scaled(QSize(lw, lh), Qt.AspectRatioMode.KeepAspectRatio, mode)
        label.setPixmap(pm)

    def _render_compare_now(self) -> None:
        """Re-scale the compare panes to the new size / mode (resize, pause,
        play start).  Uses the stored pane images of the current frame, so no
        decode happens; a pending frame is requested again if needed."""
        if not (self._compare_view and self._compare_players):
            return
        pane = self.compare_pane
        stored = getattr(self, "_cmp_pane_img", None) or []
        if stored and any(im is not None for im in stored):
            for i, im in enumerate(stored[:2]):
                if im is not None:
                    self._set_pane_image(pane.vid[i], im)
            for sv in pane.skel:
                sv.update()
            return
        if self._frame_index != self._last_frame_render:
            self._pending_frame = self._frame_index
            if not self._try_show_compare(self._frame_index) and not self._playing:
                self._play_timer.start()

    def _render_compare_frame(self, t: int, width: int | None = None) -> np.ndarray | None:
        """Composite for frame t (for diagnostics/screenshots/tests): left =
        video frame with each backend's 2D keypoints (columns, one per
        backend); right = side-by-side 3D skeleton views of each backend's
        exported BVH at the same frame.  Highlighted frames are framed in
        orange and labelled per backend.  Rendering uses SkeletonView's
        offscreen image paint (no extra widgets)."""
        players = self._compare_players
        if not players:
            return None
        tiles: list[np.ndarray] = []
        for p in players:
            img = p.frame(t, with_keypoints=True)
            if img is None:
                img = np.full((360, 240, 3), 30, np.uint8)
            img = img.copy()
            hl = t in p.highlights
            if hl:
                cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 165, 255), 5)
            self._label_top(img, f"{p.name}" + ("  [highlight]" if hl else ""), (0, 165, 255) if hl else (240, 240, 240))
            tiles.append(img)
        left = np.concatenate(tiles, axis=1)
        h = left.shape[0]
        tw = max(160, int(round(h * 0.75)))
        skel_imgs: list[np.ndarray] = []
        sv = SkeletonView()
        sv._compact = True
        for p in players:
            names, frames, root = p.skeleton()
            sv.set_skeleton(names, frames, None)
            sv.set_frame(t)
            qimg = sv.render_to_image(tw, h)
            si = self._qimage_to_bgr(qimg)
            hl = t in p.highlights
            if hl:
                cv2.rectangle(si, (0, 0), (si.shape[1] - 1, si.shape[0] - 1), (0, 165, 255), 5)
            self._label_top(si, f"{p.name}  3D (BVH)  step {self._fmt_step(p.step_deg(t))}",
                            (0, 165, 255) if hl else (240, 240, 240))
            skel_imgs.append(si)
        right = np.concatenate(skel_imgs, axis=1)
        canvas = np.concatenate([left, right], axis=1)
        self._label_top(canvas, f"frame {t}   {t / max(players[0].fps, 1e-6):.2f} s", (240, 240, 240))
        if width is not None and width > 0 and canvas.shape[1] > width:
            sc = width / canvas.shape[1]
            canvas = cv2.resize(canvas, (width, max(1, int(canvas.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        return canvas

    @staticmethod
    def _qimage_to_bgr(qimg: QImage) -> np.ndarray:
        """QImage Format_RGB888 -> BGR uint8 array (copy)."""
        w, h = qimg.width(), qimg.height()
        bpl = qimg.bytesPerLine()
        ptr = qimg.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8, count=bpl * h).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3)
        return cv2.cvtColor(arr.copy(), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _fmt_step(v: float | None) -> str:
        return "-" if v is None else f"{v:.1f} deg"

    @staticmethod
    def _label_top(img: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
        cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)

    def jump_problem(self, direction: int) -> None:
        if self.preview is None:
            return
        marks = self.preview.marked_frames()
        if not marks:
            return
        cur = self._frame_index
        if direction > 0:
            nxt = [m for m in marks if m > cur]
            self.seek(nxt[0] if nxt else marks[0])
        else:
            prv = [m for m in marks if m < cur]
            self.seek(prv[-1] if prv else marks[-1])

    def _on_problem_clicked(self, item: QListWidgetItem) -> None:
        try:
            self.seek(int(item.data(Qt.ItemDataRole.UserRole)))
        except (TypeError, ValueError):
            pass

    def _fill_quality(self, metrics: dict, marks: set[int]) -> None:
        ql = self.quality_labels
        n = metrics.get("n_frames", 0)
        det = metrics.get("detected_frames", 0)
        ql["detection"].setText(f"{det}/{n} ({100 * metrics.get('detection_rate', 0):.1f}%)")
        pr = metrics.get("person") or {}
        if pr and ql.get("person") is not None:
            sel = pr.get("selected_display")
            sel_txt = (f"selected at {sel[0]:.0f},{sel[1]:.0f}" if sel
                       else "auto (largest on frame 0)")
            parts = [sel_txt, f"{pr.get('first_candidates', 0)} on frame 0",
                     f"tracked {pr.get('frames_tracked', 0)}/{pr.get('frames', 0)}"]
            lost_f = int(pr.get("frames_lost", 0) or 0)
            if lost_f:
                parts.append(f"IDENTITY LOST {lost_f} frame(s)")
            if int(pr.get("reacquisitions", 0) or 0):
                parts.append(f"re-acquired {pr.get('reacquisitions', 0)}x (unverified)")
            ql["person"].setText("; ".join(parts))
        elif ql.get("person") is not None:
            ql["person"].setText("-")
        det_arr = metrics.get("detected") or []
        missing = [i for i, v in enumerate(det_arr) if not v]
        ql["gaps"].setText(f"{len(missing)} frame(s) without detection" +
                           (f" (frames {missing[:8]}{'...' if len(missing) > 8 else ''})" if missing else ""))
        fit = metrics.get("fit") or {}
        cl = fit.get("cleanup") or {}
        fl = cl.get("flagged") or {}
        ff = cl.get("flagged_frames") or []
        ql["bone"].setText(f"{cl.get('total_flagged', 0)} joint-frames in {len(ff)} frame(s)"
                           + (": " + ", ".join(f"{k}:{v}" for k, v in list(fl.items())[:6]) if fl else ""))
        step = self.preview.step_deg if self.preview is not None and self.preview.step_deg is not None else None
        if step is not None and len(step):
            mx = float(np.max(step))
            i = int(np.argmax(step))
            ql["step"].setText(f"{mx:.1f} deg at frame {i} (cap 59 deg)")
        else:
            ql["step"].setText("-")
        ql["fit"].setText(f"{fit.get('fit_error_cm', float('nan')):.2f} cm mean, stretch "
                          f"{fit.get('stretch_ratio', float('nan')):.3f}" if fit else "-")
        c = metrics.get("cleanup") or {}
        ql["cleanup"].setText(f"low-conf {c.get('low_conf_joint_frames', 0)}, outliers "
                              f"{c.get('outlier_joint_frames', 0)}, filled {c.get('filled_joint_frames', 0)}, "
                              f"long gaps {c.get('long_gaps', 0)}" if c else "-")
        rm = metrics.get("root_motion") or {}
        if rm:
            rng = rm.get("root_range_m") or [0, 0, 0]
            ql["root"].setText(f"range x {rng[0]:.2f} / z {rng[2]:.2f} m, body-size drift "
                               f"{100 * rm.get('drift', 0):.1f}% (approximate!)")
        else:
            ql["root"].setText("off")
        cm = metrics.get("camera_motion") or {}
        from ..camera_motion import camera_summary

        ql["camera"].setText(camera_summary(cm) if cm else "-")
        m4 = metrics.get("m4") or {}
        if m4.get("enabled"):
            g = m4.get("ground") or {}
            anti = m4.get("antiskate") or {}
            n_cf = sum(1 for v in (m4.get("contact_frames") or []) if v > 0)
            cb = anti.get("contact_by_point") or {}
            ql["feet"].setText(
                f"floor shift {g.get('floor_shift_m', 0):.2f} m, crouch "
                f"{100 * g.get('crouch_max_m', 0):.1f} cm; contact on {n_cf} frame(s) "
                + "(" + ", ".join(f"{k} {v}" for k, v in cb.items()) + ")"
                if cb else f"floor shift {g.get('floor_shift_m', 0):.2f} m; no foot contact detected")
            sb = anti.get("speed_before_ms")
            sa = anti.get("speed_after_ms")
            if sb and sa:
                txt = (f"{anti.get('plants', 0)} plant(s), {anti.get('plant_frames', 0)} frame(s); speed before "
                       f"{sb.get('median', 0):.3f} / {sb.get('max', 0):.3f} m/s (med/max) -> after "
                       f"{sa.get('median', 0):.3f} / {sa.get('max', 0):.3f} m/s; target "
                       f"< {anti.get('target_speed_ms', 0.02):.2f} m/s: "
                       + ("met" if anti.get("meets_target") else "NOT met"))
                ac = anti.get("all_contact_speed_after_ms")
                if ac:
                    txt += (f"; all contact frames after (incl. lift-off transition): "
                            f"{ac.get('median', 0):.3f} / {ac.get('max', 0):.3f} m/s")
                ql["skate"].setText(txt)
            else:
                ql["skate"].setText("no plant frames (no contact run >= min_run_frames)")
            lim = m4.get("limits") or {}
            parts = []
            for side in ("r", "l"):
                kr = lim.get(f"knee_{side}")
                er = lim.get(f"elbow_{side}")
                if kr and er:
                    parts.append(f"{side}: knee {kr['min_deg']:.0f}-{kr['max_deg']:.0f} "
                                 f"(clamped {kr['clamped_low'] + kr['clamped_high']}), elbow "
                                 f"{er['min_deg']:.0f}-{er['max_deg']:.0f} "
                                 f"(clamped {er['clamped_low'] + er['clamped_high']})")
            up = m4.get("upright") or {}
            ql["limits"].setText(
                ("; ".join(parts) + f"; flips damped {lim.get('bend_plane_flips_damped', 0)}; "
                 f"torso tilt max {up.get('max_tilt_deg', 0):.1f} deg (clamped {up.get('clamped_frames', 0)})")
                if parts else "-")
            sc = m4.get("self_collision") or {}
            if sc.get("enabled") and ql.get("self_collision") is not None:
                b, a = sc.get("before") or {}, sc.get("after") or {}
                em = sc.get("extra_joint_motion_cm") or {}
                ql["self_collision"].setText(
                    f"frames with interpenetration {b.get('frames', 0)} -> {a.get('frames', 0)}; "
                    f"limbs moved on {sc.get('frames_moved', 0)} frames, mean {em.get('mean_overall', 0):.1f} cm "
                    f"(max {em.get('max', 0):.1f} cm)")
            elif ql.get("self_collision") is not None:
                ql["self_collision"].setText("off (Avoid self-intersection unchecked)")
        elif m4:
            ql["feet"].setText("off (Ground and feet unchecked)")
            ql["skate"].setText("off")
            ql["limits"].setText("off")
        else:
            ql["feet"].setText("-")
            ql["skate"].setText("-")
            ql["limits"].setText("-")
        hm = metrics.get("hands")
        if hm:
            lr, rr = hm.get("l_det_rate", 0.0), hm.get("r_det_rate", 0.0)
            fit_h = (hm.get("fit") or {}).get("hand_fit_error_cm") or {}
            parts = [f"L {100 * lr:.1f}% / R {100 * rr:.1f}% of frames detected"]
            if hm.get("l_mean_score") is not None:
                parts.append(f"mean conf L {hm['l_mean_score']:.2f} / R {(hm.get('r_mean_score') or 0):.2f}")
            for s, lab in (("l", "L"), ("r", "R")):
                st = (hm.get(s) or {}).get("states")
                if st:
                    parts.append(f"{lab} states: " + ", ".join(f"{k} {v}" for k, v in st.items()))
            if hm.get("plausibility_flagged") is not None:
                parts.append(f"shape check flagged {hm.get('plausibility_flagged', 0)}"
                             f" / rejected {hm.get('plausibility_rejected', 0)}")
            if fit_h:
                fe = []
                for s in ("l", "r"):
                    if fit_h.get(s) is not None:
                        fe.append(f"{s.upper()} {fit_h[s]:.1f} cm")
                if fe:
                    parts.append("landmark fit " + ", ".join(fe) + " (fidelity, not accuracy)")
            parts.append("fingers may be noisy at small hand size")
            ql["hands"].setText("; ".join(parts))
        else:
            ql["hands"].setText("off" if "hands" in metrics else "-")
        fm = metrics.get("face")
        if fm:
            parts = [f"detected {100 * fm.get('detection_rate', 0):.1f}%",
                     f"hidden {fm.get('hidden_frames', 0)} frame(s)",
                     f"turned away {fm.get('turned_away_frames', 0)}"]
            hf = fm.get("head_fit") or {}
            if hf.get("rotation_override_frames"):
                parts.append(f"head twist max {hf.get('max_twist_deg', 0):.1f} deg")
            ql["face"].setText("; ".join(parts))
        else:
            ql["face"].setText("off" if "face" in metrics else "-")
        self.warn_list.clear()
        for w in metrics.get("warnings") or []:
            self.warn_list.addItem(str(w))
        if not (metrics.get("warnings") or []):
            self.warn_list.addItem("no warnings")
        self.problem_list.clear()
        if marks:
            frames = sorted(marks)
            ffset = set(ff)
            for f in frames[:200]:
                why = "bone-length outlier" if f in ffset else (
                    "rotation step at cap" if (step is not None and len(step) > f and step[f] >= 58.5)
                    else "no detection")
                it = QListWidgetItem(f"frame {f}: {why}")
                it.setData(Qt.ItemDataRole.UserRole, f)
                self.problem_list.addItem(it)
        else:
            self.problem_list.addItem("no problem frames")

    # ------------------------------------------------------- batch queue
    def _batch_refresh(self) -> None:
        self.batch_list.clear()
        for it in getattr(self, "_batch", []):
            txt = f"[{it.status}] {Path(it.video).name}"
            if it.message and it.status == "error":
                txt += f" - {it.message[:60]}"
            li = QListWidgetItem(txt)
            li.setData(Qt.ItemDataRole.UserRole, it.video)
            self.batch_list.addItem(li)

    @property
    def _batch(self) -> list[BatchItem]:
        if not hasattr(self, "_batch_items"):
            self._batch_items: list[BatchItem] = []
        return self._batch_items

    def _on_add_batch(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Add videos to batch", str(real_dir(self.cfg)) if real_dir(self.cfg).is_dir() else "",
            "Videos (*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.mpg *.mpeg);;All files (*)")
        self.add_batch_files(files)

    def add_batch_files(self, files: list[str]) -> None:
        settings = self.collect_settings()
        if not self.w_batch_glb.isChecked():
            settings = dict(settings)
            settings["export_glb"] = False
        existing = {it.video for it in self._batch}
        for f in files:
            if f in existing:
                continue
            self._batch.append(BatchItem(video=f, out_bvh=self._output_bvh_path(f, settings),
                                         settings=dict(settings)))
        self._batch_refresh()
        self.tabs.setCurrentWidget(self.batch_list.parentWidget())

    def _on_add_real(self) -> None:
        from ..real_clips import list_real_clips

        clips = [str(p) for p in list_real_clips(self.cfg)]
        if not clips:
            QMessageBox.information(self, "samples/real/",
                                    f"No videos in {real_dir(self.cfg)} yet. Drop your clip there first.")
        self.add_batch_files(clips)

    def _on_remove_batch(self) -> None:
        sel = self.batch_list.selectedItems()
        sel_videos = {i.data(Qt.ItemDataRole.UserRole) for i in sel}
        if sel_videos:
            self._batch_items = [it for it in self._batch if it.video not in sel_videos or it.status == "running"]
            self._batch_refresh()

    def _on_clear_finished(self) -> None:
        self._batch_items = [it for it in self._batch if it.status in ("pending", "running")]
        self._batch_refresh()

    def run_queue(self) -> None:
        if self._worker is not None:
            return
        pending = [it for it in self._batch if it.status in ("pending", "error", "cancelled")]
        if not pending:
            QMessageBox.information(self, "Batch", "No pending videos in the queue. Add videos first.")
            return
        for it in pending:
            it.status = "pending"
            it.message = ""
        self._batch_refresh()
        self._run_next_pending()

    def _run_next_pending(self) -> None:
        for it in self._batch:
            if it.status == "pending":
                self._job_log = []
                self._run_item(it)
                return
        self.status.showMessage("Batch finished", 5000)

    def _advance_queue(self) -> None:
        if self._worker is not None:
            return
        QTimer.singleShot(50, self._run_next_pending)

    # ------------------------------------------------------------- export
    def _exp_folder_text(self) -> str:
        """Output folder currently shown in the Export section ('' = next to the video)."""
        folder = self.w_exp_folder.text() if hasattr(self, "w_exp_folder") else ""
        return "" if folder in ("", "(next to the video)") else folder

    def export_options(self) -> dict:
        """Export options from the Export section (same keys as pipeline.write_export)."""
        opt = gs.export_options(self.collect_settings())
        folder = self.w_exp_folder.text()
        opt["output_folder"] = "" if folder in ("", "(next to the video)") else folder
        return opt

    def _update_export_summary(self, *_args) -> None:
        """One-line preview of what 'Export selected' will write for the current video."""
        lab = getattr(self, "export_summary", None)
        if lab is None:
            return
        try:
            st = self.collect_settings()
            opt = gs.export_options(st)
            opt["output_folder"] = self._exp_folder_text()
            folder = opt["output_folder"] or (str(Path(self._current_video).parent)
                                               if self._current_video else "(video folder)")
            base_name = opt["base_name"] or (Path(self._current_video).stem
                                              if self._current_video else "<video>")
            kinds = []
            if opt["bvh"]:
                kinds.append(".bvh")
            if opt["glb"]:
                kinds.append(".glb")
            if opt["retarget_map"] and (opt["glb"] or opt["bvh"]):
                kinds.append(".retarget.json")
            if not kinds:
                kinds = [".bvh"]
            units = "m" if float(st["scale"]) >= 0.5 else "cm"
            lab.setText(f"Writes {base_name}{{{', '.join(kinds)}}} in {folder} | "
                        f"{opt['rest_pose']} rest, fingers {'on' if opt['include_fingers'] else 'off'}, "
                        f"root {'on' if opt['root_motion'] else 'off'}, {units}, {opt['axis_convention']}")
        except Exception:  # noqa: BLE001 - the summary must never break the UI
            pass

    def _on_pick_export_folder(self) -> None:
        cur = self.w_exp_folder.text()
        start = cur if cur and cur != "(next to the video)" else (self.settings.get("output_folder") or "")
        d = QFileDialog.getExistingDirectory(self, "Export folder", start)
        if d:
            self.w_exp_folder.setText(d)
            self.w_out.setText(d)
            self._update_export_summary()

    def set_export_folder(self, folder: str) -> None:
        """Set the output folder in both the Export section and the Settings panel."""
        txt = folder or "(next to the video)"
        self.w_exp_folder.setText(txt)
        self.w_out.setText(txt)
        self._update_export_summary()

    def export_current_bvh(self) -> None:
        """'Export selected': run the current video (if needed) and write the
        selected files with the Export section options; the worker read-back
        result is shown under the files list."""
        if not self._current_video:
            QMessageBox.information(self, "Export", "No video open.")
            return
        if self._worker is not None:
            QMessageBox.information(self, "Export", "A run is in progress; wait or cancel it first.")
            return
        opt = self.export_options()
        missing = self._tracking_missing_models()
        if missing:
            self.run_current()  # shows the missing-model warning with the download command
            return
        st = self.collect_settings()
        video = self._current_video
        out_bvh = self._output_bvh_path(video, st)
        self._save_settings()
        item = BatchItem(video=video, out_bvh=out_bvh, settings=st)
        self._job_log = []
        self._append_log(f"[gui] export selected: {out_bvh} "
                         f"(bvh={opt['bvh']}, glb={opt['glb']}, retarget={opt['retarget_map']}, "
                         f"rest={opt['rest_pose']}, fingers={opt['include_fingers']}, "
                         f"root={opt['root_motion']}, scale={opt['scale']}, axis={opt['axis_convention']})")
        self._run_item(item)

    def _output_folder(self) -> Path | None:
        item = self._job_current or self._current_item
        if item is not None:
            return Path(item.out_bvh).parent
        if self._current_video:
            folder = self.w_exp_folder.text()
            if folder not in ("", "(next to the video)"):
                return Path(folder)
            return Path(self._current_video).parent
        return None

    def open_output_folder(self) -> None:
        d = self._output_folder()
        if d is None:
            QMessageBox.information(self, "Output folder", "Run a clip first.")
            return
        d.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(d))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(d)])
            else:
                subprocess.Popen(["xdg-open", str(d)])
        except Exception as exc:  # noqa: BLE001
            self._append_log(f"[gui] cannot open output folder: {exc}")

    # ------------------------------------------------------------- compare
    def _compare_dir(self) -> Path:
        """Folder for the compare outputs (BVH + 2D keypoints per backend):
        next to the run output, or the temp folder when the output folder is
        the samples/real folder (job and temp files stay out of samples/real)."""
        from ..real_clips import real_dir

        out_dir = Path(self._output_bvh_path(self._current_video or "run.mp4", self.settings)).parent
        try:
            if out_dir.resolve() == real_dir(self.cfg).resolve():
                out_dir = Path(tempfile.gettempdir()) / "LightMocap" / "compare"
        except OSError:
            pass
        return out_dir

    def run_compare(self) -> None:
        if not self._current_video:
            QMessageBox.information(self, "Compare", "Open a video first.")
            return
        if self._worker is not None:
            QMessageBox.information(self, "Compare", "A run is in progress; wait or cancel it first.")
            return
        from .. import config as cfgmod

        cdir = self._compare_dir()
        cdir.mkdir(parents=True, exist_ok=True)
        out_json = str(cdir / f"{Path(self._current_video).stem}.compare.json")
        job = {"task": "compare", "video": self._current_video, "out_json": out_json,
               "out_dir": str(cdir),
               "config_path": str(self._config_path or cfgmod.DEFAULT_CONFIG),
               "settings": self.collect_settings(),
               "backends": list(BACKENDS)}
        job_path = cdir / f"{Path(self._current_video).stem}.compare.job.json"
        job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
        self._append_log(f"[gui] compare backends on {Path(self._current_video).name} ...")
        self._set_running(True)
        self._job_current = None
        self._compare_mode = True
        self.stage_label.setText("stage: compare")
        self._start_worker(job_path)

    def _compare_done(self, metrics: dict) -> None:
        rows = metrics.get("rows") or []
        runs = metrics.get("runs") or []
        self._append_log("[gui] compare finished")
        self._fill_compare_table(rows)
        self.progress.setValue(100)
        self.stage_label.setText("compare done")
        self.eta_label.setText("")
        self._set_running(False)
        if runs:
            # build the side-by-side players from the per-backend BVHs the
            # worker wrote, and switch the centre pane to the compare view
            cfg = gs.apply_settings(self.cfg, self.collect_settings())
            self._close_compare_players()
            players = []
            try:
                for r in runs:
                    bvh = r["bvh"]
                    kp = str(Path(bvh).with_suffix(".kp2d.npz"))
                    cd = CompareData(r["name"], r["metrics"].get("video") or self._current_video or "",
                                     bvh, cfg, kp_path=kp, metrics=r["metrics"])
                    if cd.preview.load_error:
                        self._append_log(f"[gui] compare {r['name']}: {cd.preview.load_error}")
                    players.append(cd)
                self._compare_players = players
                self._compare_runs = runs
            except Exception as exc:  # noqa: BLE001
                self._append_log(f"[gui] compare view failed: {exc}")
            if players and self._current_video:
                self.show_compare_view(0)
        if rows:
            self.tabs.setCurrentIndex(1)

    def _fill_compare_table(self, rows: list[dict]) -> None:
        tbl = self.compare_table
        cols = [r["backend"] for r in rows]
        tbl.setColumnCount(1 + len(cols))
        tbl.setHorizontalHeaderLabels(["metric"] + cols)
        m0 = rows[0]["metrics"]
        keys = [
            ("detection rate", "frames with a detected person / all frames",
             lambda m: f"{m['detected_frames']}/{m['frames']} ({100 * m['detection_rate']:.1f}%)"),
            ("2D jitter raw", "2D keypoint jitter before cleanup (% of body size)",
             lambda m: f"{m['jitter_2d_raw_pct_body']:.2f}"),
            ("2D jitter clean", "2D keypoint jitter after cleanup (% of body size)",
             lambda m: f"{m['jitter_2d_clean_pct_body']:.2f}"),
            ("3D jitter raw", "3D jitter before cleanup/smoothing (% of body size)",
             lambda m: f"{m.get('jitter_3d_raw_pct_body', float('nan')):.2f}"),
            ("3D jitter smooth", "3D jitter after cleanup and smoothing (% of body size)",
             lambda m: f"{m.get('jitter_3d_pct_body', float('nan')):.2f}"),
            ("bone CV raw", "mean bone-length coefficient of variation before cleanup",
             lambda m: f"{m['bone_length_cv_raw_mean']:.3f}"),
            ("bone CV clean", "mean bone-length coefficient of variation after cleanup+smoothed",
             lambda m: f"{m['bone_length_cv_mean']:.3f}"),
            ("fit error cm", "FK round-trip error mean, cm (fidelity to the fitted skeleton, not accuracy)",
             lambda m: f"{m['fit_error_cm']:.2f}"),
            ("stretch ratio", "mean bone scale applied by the fitter (1.0 = rest lengths)",
             lambda m: f"{m['stretch_ratio']:.3f}"),
            ("max rot step deg", "largest frame-to-frame BVH joint rotation (degrees)",
             lambda m: f"{m.get('rotation_max_step_deg', float('nan')):.1f}"),
            ("step > 50 deg", "frames with a BVH rotation step above 50 deg",
             lambda m: str(m.get('rotation_steps_gt_50', '-'))),
            ("step > 60 deg", "frames with a BVH rotation step above 60 deg",
             lambda m: str(m.get('rotation_steps_gt_60', '-'))),
            ("step > 90 deg", "frames with a BVH rotation step above 90 deg",
             lambda m: str(m.get('rotation_steps_gt_90', '-'))),
            ("pose FPS", "pose stage frames per second",
             lambda m: f"{m['pose_fps']:.1f}"),
            ("model load (s)", "model load time (s)",
             lambda m: f"{m['model_load_s']:.2f}"),
            ("wall (s)", "wall time for the whole run (s)",
             lambda m: f"{m['wall_s']:.2f}"),
            ("peak RAM (MB)", "peak process RSS (MB)",
             lambda m: f"{m['peak_mb']:.0f}"),
            ("lifter", "temporal lifter and inference provider",
             lambda m: (f"{(m.get('lifter') or {}).get('lifter', '-')} "
                        f"({(m.get('lifter') or {}).get('provider', '-')})")),
            ("cleanup outliers", "joint-frames flagged as outliers by 2D cleanup",
             lambda m: f"{m['cleanup']['outlier_joint_frames']}"),
            ("cleanup filled", "joint-frames filled by 2D cleanup",
             lambda m: f"{m['cleanup']['filled_joint_frames']}"),
        ]
        tbl.setRowCount(len(keys))
        for r, (name, tip, fn) in enumerate(keys):
            it0 = QTableWidgetItem(name)
            it0.setToolTip(tip)
            tbl.setItem(r, 0, it0)
            for c, row in enumerate(rows, start=1):
                try:
                    val = fn(row["metrics"])
                except Exception:  # noqa: BLE001
                    val = "-"
                it = QTableWidgetItem(val)
                it.setToolTip(f"{name}: {val} - {tip}")
                tbl.setItem(r, c, it)
        # columns are Stretch mode: no resizeColumnsToContents here
        tbl.resizeRowsToContents()

    # ------------------------------------------------------------ diagnostics
    def save_diagnostics(self, path: str | Path | None = None) -> Path | None:
        """Write one zip: settings, metrics, timings, peak RAM, warnings, log
        and 6 preview PNGs (including the worst frames)."""
        item = self._job_current or self._current_item
        metrics = getattr(self, "_last_job_metrics", None) or (item.metrics if item else {})
        if path is None:
            d = QFileDialog.getSaveFileName(self, "Save diagnostics",
                                            str(Path(self._output_bvh_path(
                                                self._current_video or "run.mp4", self.settings)).with_suffix(".diagnostics.zip")),
                                            "Zip (*.zip)")
            if not d or not d[0]:
                return None
            path = d[0]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("settings.json", json.dumps(gs.settings_to_dict(self.settings), indent=2))
            zf.writestr("metrics.json", json.dumps(metrics, indent=2, default=str))
            zf.writestr("log.txt", "\n".join(self._job_log))
            zf.writestr("environment.txt",
                        f"python {sys.version}\nplatform {platform.platform()}\n"
                        f"machine {platform.machine()}\nlight-mocap {__version__}\n")
            zf.writestr("README.txt",
                        "Light Mocap diagnostics\n"
                        "settings.json   GUI settings and the config keys they map to\n"
                        "metrics.json    run metrics (detection, fit, cleanup, timings, peak RAM, warnings)\n"
                        "log.txt         worker/GUI log\n"
                        "png/frame_XX.png  six video|skeleton frames, including the worst frames\n")
            if self.preview is not None and self.preview.n_frames:
                n = self.preview.n_frames
                marks = self.preview.marked_frames()
                picks: list[int] = []
                for f in ([0, n // 3, 2 * n // 3, n - 1] + marks[:4] + sorted(marks, reverse=True)[:4]):
                    if 0 <= f < n and f not in picks:
                        picks.append(f)
                    if len(picks) >= 6:
                        break
                for f in picks:
                    png = self._render_side_by_side(f)
                    if png is not None:
                        zf.writestr(f"png/frame_{f:04d}.png", png)
        self._append_log(f"[gui] diagnostics written to {path}")
        return path

    def _render_side_by_side(self, t: int, size: tuple[int, int] = (640, 360)) -> bytes | None:
        """Composite video (with keypoints) | skeleton view at frame t as PNG bytes."""
        if self.preview is None or not self.preview.n_frames:
            return None
        img = self.preview.video_frame(t, with_keypoints=True)
        if img is None:
            img = np.full((360, 640, 3), 30, np.uint8)
        h, w = img.shape[:2]
        target = (size[0], size[1])
        scale = min(target[0] / max(w, 1), target[1] / max(h, 1))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        left = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        # render the skeleton widget offscreen to an image
        self.skel_view.set_frame(t)
        self.skel_view.resize(target[0], target[1])
        pm = self.skel_view.grab(QRect(0, 0, target[0], target[1]))
        right = self._pixmap_to_bgr(pm)
        canvas = np.full((target[1], target[0] * 2, 3), 24, np.uint8)
        y0 = (target[1] - nh) // 2
        x0 = (target[0] - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = left
        canvas[:, target[0]:] = right
        cv2.putText(canvas, f"frame {t}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".png", canvas)
        return buf.tobytes() if ok else None

    @staticmethod
    def _pixmap_to_bgr(pm: QPixmap) -> np.ndarray:
        img = pm.toImage().convertToFormat(QImage.Format.Format_RGB888)
        w, h = img.width(), img.height()
        ptr = img.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8, count=h * img.bytesPerLine()).reshape(h, img.bytesPerLine())
        arr = arr[:, :w * 3].reshape(h, w, 3)
        return cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)

    # ---------------------------------------------------------------- about
    def show_about(self) -> None:
        from ..licenses import license_summary

        text = (
            f"<b>Light Mocap {__version__}</b><br>Offline markerless motion capture. "
            "No network access, no telemetry, no GPU required.<br><br>"
            + license_summary()
        )
        box = QMessageBox(self)
        box.setWindowTitle("About Light Mocap")
        box.setIcon(QMessageBox.Icon.Information)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(text)
        box.exec()

    # ------------------------------------------------------------ shutdown
    def closeEvent(self, ev):  # noqa: N802
        self._play_timer.stop()
        self._playing = False
        if self._worker is not None:
            try:
                self._cancelled = True
                self._worker.kill()
                self._worker.waitForFinished(2000)
            except Exception:  # noqa: BLE001
                pass
        if self._people_worker is not None:
            try:
                self._people_worker.kill()
                self._people_worker.waitForFinished(1000)
            except Exception:  # noqa: BLE001
                pass
            self._people_worker = None
        if self._people_job_path is not None:
            try:
                Path(self._people_job_path).unlink(missing_ok=True)
            except OSError:
                pass
            self._people_job_path = None
        self._stop_compare_stream()
        if self.preview is not None:
            self.preview.close()
        # preview proxies live in the system temp folder; remove the current
        # clip's proxy and stale ones on exit
        try:
            from ..io.preview_source import cleanup, remove_proxy

            v = self.cfg.get("video", {})
            if self._current_video:
                remove_proxy(self._current_video, v.get("max_side", 960), v.get("constant_fps"))
            cleanup()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.settings_path_is_writable():
                self._save_settings()
        except Exception:  # noqa: BLE001
            pass
        super().closeEvent(ev)

    def settings_path_is_writable(self) -> bool:
        return True
