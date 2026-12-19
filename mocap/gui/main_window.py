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
from PySide6.QtCore import QProcess, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..compare import BACKENDS
from ..config import load_config, project_root, resolve
from ..io import video_reader
from ..real_clips import real_dir, startup_check
from . import settings as gs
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


class TimelineBar(QWidget):
    """Scrubber with playhead + red ticks for problem frames."""
    seekRequested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(30)
        self.setMaximumHeight(34)
        self._n = 0
        self._frame = 0
        self._marks: set[int] = set()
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

    def _x_to_frame(self, x: float) -> int:
        w = max(self.width() - 16, 1)
        f = int(round((x - 8) / w * max(self._n - 1, 0)))
        return max(0, min(f, max(self._n - 1, 0)))

    def paintEvent(self, ev):  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#2a2f37"))
        g = 16
        if self._n > 1:
            span = w - 2 * g
            mid = h * 0.55
            p.setPen(QPen(QColor("#4a5260"), 3))
            p.drawLine(g, mid, g + span, mid)
            # red ticks for problem frames (merge dense marks into bands)
            p.setPen(QPen(QColor("#e05a5a"), 2))
            marks = sorted(m for m in self._marks if 0 <= m < self._n)
            last_x = None
            for m in marks:
                x = g + span * m / (self._n - 1)
                if last_x is not None and abs(x - last_x) < 1.2:
                    continue
                last_x = x
                p.drawLine(int(x), 4, int(x), h - 4)
            # playhead
            x = g + span * self._frame / (self._n - 1)
            p.setPen(QPen(QColor("#4f9cf0"), 3))
            p.drawLine(int(x), 2, int(x), h - 2)
        p.setPen(QColor("#c8d0dc"))
        p.drawText(g, h - 2, f"{self._frame}/{max(self._n, 1)}")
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
        self.setMinimumHeight(56)
        self.setStyleSheet(
            "QLabel{border:2px dashed #5a6474;border-radius:6px;color:#c8d0dc;padding:6px;}"
            "QLabel:hover{border-color:#4f9cf0;}")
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


class MainWindow(QMainWindow):
    logLine = Signal(str)
    workerMessage = Signal(dict)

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
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(33)
        self._play_timer.timeout.connect(self._advance_playback)
        self._frame_index = 0
        self._video_qimage: QImage | None = None
        self._video_pixmap: QPixmap | None = None
        self._last_frame_render = -1
        self.logLine.connect(self._append_log)
        self.workerMessage.connect(self._on_worker_message)
        self._build_ui()
        self._apply_settings_to_widgets()
        self._apply_theme()
        if auto_check:
            QTimer.singleShot(0, self._startup_check)

    # ------------------------------------------------------------------ UI
    def _apply_theme(self) -> None:
        self.setStyleSheet("""
            QWidget { background: #20242b; color: #d6dce6; font-size: 12px; }
            QGroupBox { border: 1px solid #3a424e; border-radius: 5px; margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #9fb3c8; }
            QPushButton { background: #2f3844; border: 1px solid #4a5668; border-radius: 4px; padding: 5px 10px; }
            QPushButton:hover { background: #3a4657; }
            QPushButton:disabled { color: #6a7482; }
            QPushButton#primary { background: #2e5c9a; border-color: #4f9cf0; font-weight: bold; }
            QPushButton#primary:hover { background: #3a6db5; }
            QPlainTextEdit, QListWidget, QTableWidget { background: #171a1f; border: 1px solid #333b46; }
            QProgressBar { border: 1px solid #3a424e; border-radius: 4px; text-align: center; background: #171a1f; }
            QProgressBar::chunk { background: #4f9cf0; }
            QScrollArea { border: none; }
        """)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        # ---- top: drop area + file info + buttons ---------------------------
        top = QHBoxLayout()
        left_top = QVBoxLayout()
        self.drop = DropArea("Drop a video here (or click) - Open video")
        self.drop.fileDropped.connect(self.open_video)
        self.drop.clicked.connect(self._on_open_video)
        left_top.addWidget(self.drop)
        self.info_label = QLabel("No video loaded")
        self.info_label.setWordWrap(True)
        left_top.addWidget(self.info_label)
        top.addLayout(left_top, 1)
        btns = QVBoxLayout()
        self.btn_open = QPushButton("Open video")
        self.btn_open.clicked.connect(self._on_open_video)
        btns.addWidget(self.btn_open)
        self.btn_run = QPushButton("Run")
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(self.run_current)
        btns.addWidget(self.btn_run)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_run)
        btns.addWidget(self.btn_cancel)
        top.addLayout(btns, 0)
        root.addLayout(top)

        # ---- main splitter: left settings / center preview / right quality --
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split, 1)

        # Settings panel (collapsible via checkable group box)
        self.settings_box = QGroupBox("Settings")
        self.settings_box.setCheckable(True)
        self.settings_box.setChecked(bool(self.settings.get("show_settings", True)))
        self.settings_box.toggled.connect(self._on_settings_toggled)
        sb = QScrollArea()
        sb.setWidgetResizable(True)
        sb.setMinimumWidth(290)
        sb.setMaximumWidth(360)
        self.settings_body = QWidget()
        form = QVBoxLayout(self.settings_body)
        form.setContentsMargins(4, 4, 4, 4)
        sb.setWidget(self.settings_body)
        box_l = QVBoxLayout(self.settings_box)
        box_l.addWidget(sb)
        split.addWidget(self.settings_box)

        # -- settings widgets
        f = QFormLayout()
        self.w_backend = QComboBox()
        self.w_backend.addItems([
            "MediaPipe - provisional default (real-clip compare: 1 clip)",
            "RTMPose + pinhole lift (legacy M2)",
            "RTMPose + 3D lifter (M3)",
        ])
        f.addRow("Pose backend", self.w_backend)
        self.w_provider = QComboBox()
        self.w_provider.addItems(["Auto (benchmark once)", "CPU", "OpenVINO CPU", "OpenVINO GPU"])
        f.addRow("Lifter provider", self.w_provider)
        self.w_smooth = QSlider(Qt.Orientation.Horizontal)
        self.w_smooth.setRange(1, 5)
        self.w_smooth.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.w_smooth.setTickInterval(1)
        self.w_smooth_lbl = QLabel("3")
        self.w_smooth.valueChanged.connect(lambda v: self.w_smooth_lbl.setText(str(v)))
        row = QHBoxLayout()
        row.addWidget(self.w_smooth, 1)
        row.addWidget(self.w_smooth_lbl)
        f.addRow("Smoothness (1 raw .. 5 heavy)", row)
        self.w_root = QCheckBox("Root motion (approximate X/Z from 2D hips)")
        f.addRow("", self.w_root)
        self.w_fov = QDoubleSpinBox()
        self.w_fov.setRange(10, 150)
        self.w_fov.setSuffix(" deg")
        f.addRow("Camera FOV", self.w_fov)
        self.w_height = QDoubleSpinBox()
        self.w_height.setRange(1.0, 2.5)
        self.w_height.setSingleStep(0.05)
        self.w_height.setSuffix(" m")
        f.addRow("Subject height", self.w_height)
        self.w_fps = QSpinBox()
        self.w_fps.setRange(0, 240)
        self.w_fps.setSpecialValueText("clip fps")
        f.addRow("Output frame rate", self.w_fps)
        self.w_scale = QComboBox()
        self.w_scale.addItems(["metres (1.0)", "centimetres (0.01)"])
        f.addRow("Output scale", self.w_scale)
        self.w_axis = QComboBox()
        self.w_axis.addItems(["Y-up", "Z-up"])
        f.addRow("Axis convention", self.w_axis)
        out_row = QHBoxLayout()
        self.w_out = QLabel("(next to the video)")
        self.w_out.setWordWrap(False)
        self.w_out.setStyleSheet("color:#9fb3c8;")
        btn_out = QPushButton("...")
        btn_out.setFixedWidth(30)
        btn_out.clicked.connect(self._on_pick_output)
        out_row.addWidget(self.w_out, 1)
        out_row.addWidget(btn_out)
        f.addRow("Output folder", out_row)
        self.w_threads = QComboBox()
        self.w_threads.addItems(["Balanced (4)", "All cores", "Custom"])
        f.addRow("Threads", self.w_threads)
        self.w_threads_n = QSpinBox()
        self.w_threads_n.setRange(1, 128)
        f.addRow("  custom threads", self.w_threads_n)
        self.w_mem = QSpinBox()
        self.w_mem.setRange(256, 65536)
        self.w_mem.setSingleStep(250)
        self.w_mem.setSuffix(" MB")
        f.addRow("Memory limit", self.w_mem)
        form.addLayout(f)
        self.btn_save_settings = QPushButton("Save settings")
        self.btn_save_settings.clicked.connect(self._save_settings)
        form.addWidget(self.btn_save_settings)
        self.btn_reset_settings = QPushButton("Reset to defaults")
        self.btn_reset_settings.clicked.connect(self._reset_settings)
        form.addWidget(self.btn_reset_settings)
        form.addStretch(1)

        # -- center: preview splitter (video | skeleton), timeline, playback
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        self.preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.video_label = QLabel("Video + 2D keypoints")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(280, 240)
        self.video_label.setStyleSheet("background:#111418;")
        self.video_label.setSizePolicy(self.video_label.sizePolicy().horizontalPolicy(),
                                       self.video_label.sizePolicy().verticalPolicy())
        self.skel_view = SkeletonView()
        self.preview_splitter.addWidget(self.video_label)
        self.preview_splitter.addWidget(self.skel_view)
        self.preview_splitter.setStretchFactor(0, 1)
        self.preview_splitter.setStretchFactor(1, 1)
        cv.addWidget(self.preview_splitter, 1)
        self.timeline = TimelineBar()
        cv.addWidget(self.timeline)
        pl = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.clicked.connect(self.toggle_play)
        pl.addWidget(self.btn_play)
        self.btn_prev = QPushButton("<<")
        self.btn_prev.clicked.connect(lambda: self.seek(self._frame_index - 1))
        pl.addWidget(self.btn_prev)
        self.btn_next = QPushButton(">>")
        self.btn_next.clicked.connect(lambda: self.seek(self._frame_index + 1))
        pl.addWidget(self.btn_next)
        self.btn_prev_bad = QPushButton("Prev problem")
        self.btn_prev_bad.clicked.connect(lambda: self.jump_problem(-1))
        pl.addWidget(self.btn_prev_bad)
        self.btn_next_bad = QPushButton("Next problem")
        self.btn_next_bad.clicked.connect(lambda: self.jump_problem(+1))
        pl.addWidget(self.btn_next_bad)
        self.btn_reset_view = QPushButton("Reset 3D view")
        self.btn_reset_view.clicked.connect(self.skel_view.reset_view)
        pl.addWidget(self.btn_reset_view)
        self.btn_compare_view = QPushButton("Back to single view")
        self.btn_compare_view.setEnabled(False)
        self.btn_compare_view.clicked.connect(self._back_to_single_view)
        pl.addWidget(self.btn_compare_view)
        pl.addStretch(1)
        cv.addLayout(pl)
        split.addWidget(center)
        split.setStretchFactor(1, 1)

        # -- right: tabs (Quality, Export, Batch, Compare, Log)
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(320)
        self.tabs.setMaximumWidth(460)
        split.addWidget(self.tabs)
        split.setStretchFactor(2, 0)

        # Quality tab
        qw = QWidget()
        ql = QVBoxLayout(qw)
        self.quality_labels: dict[str, QLabel] = {}
        qform = QFormLayout()
        for key, name in (
            ("detection", "Detection rate"), ("gaps", "Detection gaps"),
            ("bone", "Bone-length outliers"), ("step", "Max rotation step"),
            ("fit", "Fit (FK round-trip, not accuracy)"), ("cleanup", "Cleanup (2D)"),
            ("root", "Root motion (approx)"),
        ):
            lab = QLabel("-")
            lab.setWordWrap(True)
            self.quality_labels[key] = lab
            qform.addRow(name, lab)
        ql.addLayout(qform)
        self.warn_list = QListWidget()
        self.warn_list.setMaximumHeight(110)
        ql.addWidget(QLabel("Warnings (result.warnings) and problems"))
        ql.addWidget(self.warn_list)
        self.problem_list = QListWidget()
        self.problem_list.setMaximumHeight(110)
        self.problem_list.itemClicked.connect(self._on_problem_clicked)
        ql.addWidget(QLabel("Problem frames (red ticks) - click to jump"))
        ql.addWidget(self.problem_list)
        ql.addStretch(1)
        self.tabs.addTab(qw, "Quality")

        # Export tab
        ew = QWidget()
        el = QVBoxLayout(ew)
        b = QPushButton("Export BVH for current video")
        b.clicked.connect(self.export_current_bvh)
        el.addWidget(b)
        b = QPushButton("Open output folder")
        b.clicked.connect(self.open_output_folder)
        el.addWidget(b)
        b = QPushButton("Compare backends (MediaPipe vs RTMPose + lifter)")
        b.clicked.connect(self.run_compare)
        el.addWidget(b)
        b = QPushButton("Open compare view (side by side, synced)")
        b.clicked.connect(self.show_compare_view)
        el.addWidget(b)
        el.addWidget(QLabel("Compare metrics (fit error is fidelity to the detector, NOT accuracy)"))
        b = QPushButton("Save diagnostics (zip)")
        b.clicked.connect(self.save_diagnostics)
        el.addWidget(b)
        el.addWidget(QLabel("Compare report"))
        self.compare_table = QTableWidget(0, 3)
        self.compare_table.setHorizontalHeaderLabels(["metric", "mediapipe", "rtmpose"])
        self.compare_table.horizontalHeader().setStretchLastSection(True)
        el.addWidget(self.compare_table, 1)
        self.tabs.addTab(ew, "Export & Compare")

        # Batch tab
        bw = QWidget()
        bl = QVBoxLayout(bw)
        row = QHBoxLayout()
        b = QPushButton("Add videos...")
        b.clicked.connect(self._on_add_batch)
        row.addWidget(b)
        b = QPushButton("Add samples/real/")
        b.clicked.connect(self._on_add_real)
        row.addWidget(b)
        b = QPushButton("Remove selected")
        b.clicked.connect(self._on_remove_batch)
        row.addWidget(b)
        bl.addLayout(row)
        self.batch_list = QListWidget()
        self.batch_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        bl.addWidget(self.batch_list, 1)
        row = QHBoxLayout()
        self.btn_batch_run = QPushButton("Run queue")
        self.btn_batch_run.clicked.connect(self.run_queue)
        row.addWidget(self.btn_batch_run)
        b = QPushButton("Clear finished")
        b.clicked.connect(self._on_clear_finished)
        row.addWidget(b)
        bl.addLayout(row)
        self.tabs.addTab(bw, "Batch")

        # Log tab
        lw = QWidget()
        ll = QVBoxLayout(lw)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        ll.addWidget(self.log_view)
        self.tabs.addTab(lw, "Log")

        # status bar + progress
        self.status = self.statusBar()
        self.stage_label = QLabel("")
        self.eta_label = QLabel("")
        self.status.addPermanentWidget(self.stage_label)
        self.status.addPermanentWidget(self.eta_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedHeight(14)
        root.addWidget(self.progress)

        self.timeline.seekRequested.connect(self.seek)

        # menu: About (licenses)
        mb = self.menuBar()
        helpm = mb.addMenu("Help")
        act_about = QAction("About / licenses", self)
        act_about.triggered.connect(self.show_about)
        helpm.addAction(act_about)
        act_real = QAction("Real clips folder...", self)
        act_real.triggered.connect(self._show_real_folder)
        helpm.addAction(act_real)

    # ------------------------------------------------------- settings glue
    def _apply_settings_to_widgets(self) -> None:
        s = self.settings
        idx = {"mediapipe": 0, "rtmpose": 1, "rtmpose_lifter": 2}.get(s["backend"], 0)
        self.w_backend.setCurrentIndex(idx)
        self.w_provider.setCurrentIndex({"auto": 0, "cpu": 1, "openvino_cpu": 2,
                                         "openvino_gpu": 3}.get(s["lifter_provider"], 0))
        self.w_smooth.setValue(int(s["smoothness"]))
        self.w_root.setChecked(bool(s["root_motion"]))
        self.w_fov.setValue(float(s["fov_deg"]))
        self.w_height.setValue(float(s["body_height_m"]))
        self.w_fps.setValue(int(s["output_fps"]))
        self.w_scale.setCurrentIndex(0 if float(s["scale"]) >= 0.5 else 1)
        self.w_axis.setCurrentText(s["axis_convention"])
        self.w_out.setText(s.get("output_folder") or "(next to the video)")
        self.w_threads.setCurrentIndex({"balanced": 0, "all": 1, "custom": 2}.get(s["threads_mode"], 0))
        self.w_threads_n.setValue(int(s["threads_custom"]))
        self.w_mem.setValue(int(s["memory_limit_mb"]))
        self.settings_box.setChecked(bool(s.get("show_settings", True)))

    def collect_settings(self) -> dict:
        s = dict(self.settings)
        s["backend"] = ["mediapipe", "rtmpose", "rtmpose_lifter"][self.w_backend.currentIndex()]
        s["lifter_provider"] = ["auto", "cpu", "openvino_cpu", "openvino_gpu"][self.w_provider.currentIndex()]
        s["smoothness"] = int(self.w_smooth.value())
        s["root_motion"] = bool(self.w_root.isChecked())
        s["fov_deg"] = float(self.w_fov.value())
        s["body_height_m"] = float(self.w_height.value())
        s["output_fps"] = int(self.w_fps.value())
        s["scale"] = 1.0 if self.w_scale.currentIndex() == 0 else 0.01
        s["axis_convention"] = self.w_axis.currentText()
        s["output_folder"] = "" if self.w_out.text() == "(next to the video)" else self.w_out.text()
        s["threads_mode"] = ["balanced", "all", "custom"][self.w_threads.currentIndex()]
        s["threads_custom"] = int(self.w_threads_n.value())
        s["memory_limit_mb"] = int(self.w_mem.value())
        s["show_settings"] = bool(self.settings_box.isChecked())
        return gs.sanitize(s)

    def _on_settings_toggled(self, on: bool) -> None:
        self.settings_body.setVisible(on)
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

    def _on_pick_output(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output folder")
        if d:
            self.w_out.setText(d)

    # ------------------------------------------------------------ startup
    def _startup_check(self) -> None:
        d, clips, msg = startup_check(self.cfg)
        if clips:
            self._append_log(f"[gui] {msg}")
        else:
            self._append_log(f"[gui] warning: {msg}")
            self.warn_list.addItem(msg)
            self.status.showMessage(f"No real clip in {d} - drop a moving-person video there", 8000)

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
        return True

    def _preview_video_frame(self, cfg: dict, keypoints: np.ndarray | None = None,
                             confidence: np.ndarray | None = None, t: int = 0) -> None:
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
        self._show_image(img)

    def _show_image(self, img_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self._video_qimage = qimg
        self._render_video_label()

    def _render_video_label(self) -> None:
        if self._video_qimage is None:
            return
        lw, lh = max(self.video_label.width(), 10), max(self.video_label.height(), 10)
        pm = QPixmap.fromImage(self._video_qimage).scaled(
            QSize(lw, lh), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(pm)

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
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
               "config_path": str(cfg_path), "project_root": root, "settings": item.settings}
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
        self._save_settings()
        item = BatchItem(video=self._current_video,
                         out_bvh=self._output_bvh_path(self._current_video, self.settings),
                         settings=self.collect_settings())
        self._job_log = []
        self._run_item(item)

    def _output_bvh_path(self, video: str, settings: dict) -> str:
        p = Path(video)
        folder = settings.get("output_folder") or ""
        out_dir = Path(folder) if folder else p.parent
        return str(out_dir / (p.stem + ".bvh"))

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
        self.status.showMessage("Run finished - playing back the exported BVH", 5000)
        self._advance_queue()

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
        kp, cf = self._load_keypoints_2d(video, cfg, metrics.get("backend", ""))
        self.preview.keypoints2d = kp
        self.preview.confidence = cf
        marks = self.preview.problem_frames()
        self.timeline.set_range(self.preview.n_frames, marks)
        self.skel_view.set_skeleton(self.preview.names, self.preview.frames, self.preview.root)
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

    def _load_keypoints_2d(self, video: str, cfg: dict, backend: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        """2D keypoints overlay for the preview: detector 2D (before cleanup)
        is not kept by the worker; redetect only if the clip is short, else
        the overlay shows the cleaned keypoints stored beside the run."""
        side = Path(self._output_bvh_path(video, {"output_folder": self.settings.get("output_folder", "")}))
        kp_path = side.with_suffix(".kp2d.npz")
        if kp_path.is_file():
            try:
                z = np.load(kp_path)
                return z["kp"], z["conf"]
            except Exception:  # noqa: BLE001
                pass
        return None, None

    def seek(self, t: int) -> None:
        if self._compare_view and self._compare_players:
            self._seek_compare(t)
            return
        if self.preview is None or not self.preview.n_frames:
            return
        t = max(0, min(int(t), self.preview.n_frames - 1))
        self._frame_index = t
        self.timeline.set_frame(t)
        self.skel_view.set_frame(t)
        if t != self._last_frame_render:
            self._last_frame_render = t
            img = self.preview.video_frame(t, with_keypoints=True)
            if img is not None:
                self._show_image(img)
        if self._current_item and t < len(self._current_item.metrics.get("detected", []) or []):
            pass

    def toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText("Play")
        else:
            if self._compare_view:
                if not self._compare_players:
                    return
                n = max(p.n_frames for p in self._compare_players)
            else:
                if self.preview is None or not self.preview.n_frames:
                    return
                n = self.preview.n_frames
            if self._frame_index >= n - 1:
                self.seek(0)
            self._play_timer.start()
            self.btn_play.setText("Pause")

    def _advance_playback(self) -> None:
        if self._compare_view:
            if not self._compare_players:
                self._play_timer.stop()
                return
            n = max(p.n_frames for p in self._compare_players)
        else:
            if self.preview is None or not self.preview.n_frames:
                self._play_timer.stop()
                return
            n = self.preview.n_frames
        t = self._frame_index + 1
        if t >= n:
            t = 0
        self.seek(t)

    # ------------------------------------------------------ compare view
    def _close_compare_players(self) -> None:
        self._compare_view = False
        for p in getattr(self, "_compare_players", []) or []:
            try:
                p.close()
            except Exception:  # noqa: BLE001
                pass
        self._compare_players = []
        if hasattr(self, "btn_compare_view"):
            self.btn_compare_view.setEnabled(False)

    def _back_to_single_view(self) -> None:
        self._play_timer.stop()
        self.btn_play.setText("Play")
        self._close_compare_players()
        if hasattr(self, "skel_view"):
            self.skel_view.setVisible(True)
        if self.preview is not None and self.preview.n_frames:
            self.video_label.setPixmap(QPixmap())
            self.skel_view.set_skeleton(self.preview.names, self.preview.frames, self.preview.root)
            self.timeline.set_range(self.preview.n_frames, self.preview.problem_frames())
            self.seek(min(self._frame_index, self.preview.n_frames - 1))

    def show_compare_view(self, t: int | None = None) -> bool:
        """Switch the centre pane to the side-by-side compare view of the last
        compare run: one video frame with both backends' keypoints on the
        left, one 3D skeleton view per backend on the right, one shared
        timeline.  Returns False when there is no compare result."""
        runs = getattr(self, "_compare_runs", None) or []
        if not runs:
            self.status.showMessage("No compare result yet - run 'Compare backends' first", 4000)
            return False
        self._compare_view = True
        # the compare composite is one wide image: give the video label the
        # whole centre pane (single view uses video | skeleton side by side)
        if hasattr(self, "preview_splitter") and hasattr(self, "skel_view"):
            self.skel_view.setVisible(False)
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText("Play")
        self._frame_index = 0 if t is None else int(t)
        self._last_frame_render = -1
        n_frames = max((p.n_frames for p in (self._compare_players or [])), default=0)
        if n_frames <= 0:
            n_frames = max((int(r.get("n_frames", 0)) for r in runs), default=0)
        self.timeline.set_range(n_frames, set())
        self.btn_compare_view.setEnabled(True)
        self.tabs.setCurrentWidget(self.compare_table.parentWidget())
        self.seek(self._frame_index)
        return True

    def _seek_compare(self, t: int) -> None:
        players = self._compare_players
        n = max((p.n_frames for p in players), default=0)
        if n <= 0:
            return
        t = max(0, min(int(t), n - 1))
        self._frame_index = t
        self.timeline.set_frame(t)
        if t == self._last_frame_render:
            return
        self._last_frame_render = t
        img = self._render_compare_frame(t)
        if img is not None:
            self._show_image(img)

    def _render_compare_frame(self, t: int, width: int | None = None) -> np.ndarray | None:
        """Composite for frame t: left = video frame with each backend's 2D
        keypoints (columns, one per backend); right = side-by-side 3D
        skeleton views of each backend's exported BVH at the same frame.
        Highlighted frames are framed in orange and labelled per backend."""
        players = self._compare_players
        if not players:
            return None
        k = len(players)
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
        # skeleton views: render each backend's BVH through the same
        # SkeletonView widget offscreen (software painter, no OpenGL)
        h = left.shape[0]
        tw = max(160, int(round(h * 0.75)))
        skel_imgs: list[np.ndarray] = []
        saved_compact = getattr(self.skel_view, "_compact", False)
        for p in players:
            from .skeleton3d import SkeletonView

            sv = SkeletonView()
            sv.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            sv._compact = True
            sv.resize(tw, h)
            names, frames, root = p.skeleton()
            sv.set_skeleton(names, frames, None)
            sv.set_frame(t)
            sv.show()
            QApplication.processEvents()
            pm = sv.grab(QRect(0, 0, tw, h))
            sv.hide()
            sv.deleteLater()
            si = self._pixmap_to_bgr(pm)
            hl = t in p.highlights
            if hl:
                cv2.rectangle(si, (0, 0), (si.shape[1] - 1, si.shape[0] - 1), (0, 165, 255), 5)
            self._label_top(si, f"{p.name}  3D (BVH)  step {self._fmt_step(p.step_deg(t))}",
                            (0, 165, 255) if hl else (240, 240, 240))
            skel_imgs.append(si)
        right = np.concatenate(skel_imgs, axis=1)
        self.skel_view._compact = saved_compact
        canvas = np.concatenate([left, right], axis=1)
        self._label_top(canvas, f"frame {t}   {t / max(players[0].fps, 1e-6):.2f} s", (240, 240, 240))
        if width is not None and width > 0 and canvas.shape[1] > width:
            sc = width / canvas.shape[1]
            canvas = cv2.resize(canvas, (width, max(1, int(canvas.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        return canvas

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
    def export_current_bvh(self) -> None:
        if not self._current_video:
            QMessageBox.information(self, "Export", "No video open.")
            return
        self.run_current()

    def _output_folder(self) -> Path | None:
        item = self._job_current or self._current_item
        if item is not None:
            return Path(item.out_bvh).parent
        if self._current_video:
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
            ("detection rate", lambda m: f"{m['detected_frames']}/{m['frames']} ({100 * m['detection_rate']:.1f}%)"),
            ("2D jitter raw", lambda m: f"{m['jitter_2d_raw_pct_body']:.2f}"),
            ("2D jitter after cleanup", lambda m: f"{m['jitter_2d_clean_pct_body']:.2f}"),
            ("3D jitter raw", lambda m: f"{m.get('jitter_3d_raw_pct_body', float('nan')):.2f}"),
            ("3D jitter after cleanup/smooth", lambda m: f"{m.get('jitter_3d_pct_body', float('nan')):.2f}"),
            ("bone-length CV raw", lambda m: f"{m['bone_length_cv_raw_mean']:.3f}"),
            ("bone-length CV after cleanup+smooth", lambda m: f"{m['bone_length_cv_mean']:.3f}"),
            ("fit error (cm, round-trip)", lambda m: f"{m['fit_error_cm']:.2f}"),
            ("stretch ratio", lambda m: f"{m['stretch_ratio']:.3f}"),
            ("max BVH rotation step (deg)", lambda m: f"{m.get('rotation_max_step_deg', float('nan')):.1f}"),
            ("frames with rotation step > 50 deg", lambda m: str(m.get('rotation_steps_gt_50', '-'))),
            ("frames with rotation step > 60 deg", lambda m: str(m.get('rotation_steps_gt_60', '-'))),
            ("frames with rotation step > 90 deg", lambda m: str(m.get('rotation_steps_gt_90', '-'))),
            ("pose FPS", lambda m: f"{m['pose_fps']:.1f}"),
            ("model load (s)", lambda m: f"{m['model_load_s']:.2f}"),
            ("wall time (s)", lambda m: f"{m['wall_s']:.2f}"),
            ("peak RAM (MB)", lambda m: f"{m['peak_mb']:.0f}"),
            ("lifter (provider)", lambda m: (f"{(m.get('lifter') or {}).get('lifter', '-')} "
                                              f"({(m.get('lifter') or {}).get('provider', '-')})")),
            ("cleanup outliers", lambda m: f"{m['cleanup']['outlier_joint_frames']}"),
            ("cleanup filled", lambda m: f"{m['cleanup']['filled_joint_frames']}"),
        ]
        tbl.setRowCount(len(keys))
        for r, (name, fn) in enumerate(keys):
            tbl.setItem(r, 0, QTableWidgetItem(name))
            for c, row in enumerate(rows, start=1):
                try:
                    val = fn(row["metrics"])
                except Exception:  # noqa: BLE001
                    val = "-"
                tbl.setItem(r, c, QTableWidgetItem(val))
        tbl.resizeColumnsToContents()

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
        if self._worker is not None:
            try:
                self._cancelled = True
                self._worker.kill()
                self._worker.waitForFinished(2000)
            except Exception:  # noqa: BLE001
                pass
        if self.preview is not None:
            self.preview.close()
        try:
            if self.settings_path_is_writable():
                self._save_settings()
        except Exception:  # noqa: BLE001
            pass
        super().closeEvent(ev)

    def settings_path_is_writable(self) -> bool:
        return True
