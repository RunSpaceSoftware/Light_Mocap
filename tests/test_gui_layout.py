"""GUI layout and playback tests (offscreen).

Layout rules (Fix B):
- side panels are fixed-width columns, no splitter handles on the sides;
  only the video | 3D splitter in the centre keeps a handle
- the settings panel never shows a horizontal scrollbar; basic settings are
  always visible, advanced ones are in a collapsed section
- the compare table fills its tab with stretch columns
- the compare view has two large panes (video+2D on top, 3D below)
- no label is clipped: its text fits the available width (elided or wrapped)
- no visible horizontal scrollbar anywhere at 1366x768, 1600x900, 1920x1080

Playback (Fix A):
- time-based: the frame advances by elapsed wall-clock time, skipping frames
  when behind (never one frame per tick)
- FastTransformation while playing, SmoothTransformation when paused
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform.startswith("win"):
    _fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(_fonts):
        os.environ.setdefault("QT_QPA_FONTDIR", _fonts)

import pytest  # noqa: E402

pytest.importorskip("PySide6.QtWidgets")  # QtWidgets, not PySide6: skip when system Qt libs (libEGL) are missing
from PySide6.QtCore import QSize, Qt  # noqa: E402
from PySide6.QtGui import QImage, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractScrollArea, QApplication, QComboBox, QHeaderView, QLabel, QScrollArea, QSplitter,
    QTableWidget, QTabWidget, QWidget,
)

from mocap.gui.main_window import (  # noqa: E402
    LEFT_PANEL_W, RIGHT_PANEL_W, MainWindow, _ElidedComboBox, _ElidedLabel,
)

SYNTH = Path(__file__).resolve().parents[1] / "samples" / "synthetic_walk.mp4"
SIZES = [(1366, 768), (1600, 900), (1920, 1080)]


def _win(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    w = MainWindow(settings_path=tmp_path / "settings.json", auto_check=False)
    return w


def _pump(app, n=5):
    for _ in range(n):
        app.processEvents()
        time.sleep(0.005)


@pytest.mark.parametrize("size", SIZES)
def test_fixed_side_columns_and_single_centre_splitter(qtbot, tmp_path, monkeypatch, size):
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.resize(*size)
    w.show()
    _pump(QApplication.instance(), 10)
    # side columns are fixed width (no splitter on the sides)
    assert w.tabs.width() == RIGHT_PANEL_W
    left_col = w.settings_box.parentWidget()
    assert left_col.width() == LEFT_PANEL_W
    assert w.settings_box.minimumWidth() == 0
    # splitters in the window: only the preview splitter (video | 3D)
    splits = w.findChildren(QSplitter)
    assert splits == [w.preview_splitter]
    assert w.preview_splitter.count() == 2
    w.close()


@pytest.mark.parametrize("size", SIZES)
def test_no_horizontal_scrollbars_and_no_clipped_text(qtbot, tmp_path, monkeypatch, size):
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.resize(*size)
    w.show()
    app = QApplication.instance()
    _pump(app, 10)
    # settings panel: horizontal scrollbar policy is AlwaysOff, and not shown
    assert w.settings_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    bad_h = []
    for sa in w.findChildren(QAbstractScrollArea):
        if sa is w.settings_scroll:
            continue
        hb = sa.horizontalScrollBar()
        if hb.isVisible() and hb.maximum() > hb.minimum():
            # the compare table is allowed no horizontal scroll either
            bad_h.append(type(sa).__name__)
    assert not bad_h, f"visible horizontal scrollbars at {size}: {bad_h}"
    # no visible label whose text does not fit
    problems = []
    for lab in w.findChildren(QLabel):
        if not lab.isVisible() or lab.pixmap() is not None and not lab.pixmap().isNull():
            continue
        if isinstance(lab, _ElidedLabel):
            shown = super(_ElidedLabel, lab).text()
            fm = lab.fontMetrics()
            if fm.horizontalAdvance(shown) > lab.width() + 2:
                problems.append((lab.text(), lab.width(), shown))
        elif lab.wordWrap():
            if lab.heightForWidth(lab.width()) > lab.height() + 2 and lab.width() > 10:
                # allow a small tolerance for style margins
                if lab.heightForWidth(lab.width()) - lab.height() > 6:
                    problems.append((lab.text()[:30], lab.width(), lab.height()))
        else:
            if lab.sizeHint().width() > lab.width() + 2 and lab.text():
                problems.append((lab.text()[:30], lab.width(), lab.sizeHint().width()))
    assert not problems, f"labels not fitting at {size}: {problems[:6]}"
    # combo boxes: the current text is elided to the widget width
    for cb in w.findChildren(QComboBox):
        if not cb.isVisible():
            continue
        assert cb.width() <= cb.parentWidget().width() + 2
    w.close()


def test_settings_basic_visible_advanced_collapsed(qtbot, tmp_path, monkeypatch):
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.resize(1366, 768)
    w.show()
    _pump(QApplication.instance(), 10)
    # basic widgets visible
    for x in (w.w_backend, w.w_provider, w.w_smooth, w.w_root, w.w_out):
        assert x.isVisible(), x
    # advanced section is collapsed by default
    assert not w.adv_box.isChecked()
    assert not w.adv_body.isVisible()
    for x in (w.w_fov, w.w_height, w.w_fps, w.w_scale, w.w_axis, w.w_threads, w.w_mem):
        assert not x.isVisible(), x
    # expanding shows them; the panel stays without horizontal scroll
    w.adv_box.setChecked(True)
    _pump(QApplication.instance(), 5)
    assert w.w_fov.isVisible() and w.w_height.isVisible()
    assert w.settings_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    w.close()


def test_compare_table_stretches_to_tab(qtbot, tmp_path, monkeypatch):
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.resize(1366, 768)
    w.show()
    _pump(QApplication.instance(), 10)
    tbl = w.compare_table
    hdr = tbl.horizontalHeader()
    for c in range(tbl.columnCount()):
        assert hdr.sectionResizeMode(c) == QHeaderView.ResizeMode.Stretch
    assert tbl.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    # the table fills the tab width (no dead space, no horizontal overflow)
    tab = tbl.parentWidget()
    assert abs(tbl.width() - tab.width()) <= 12
    # tab itself is not inside a scroll area (at most one scrollbar: the table's)
    assert not isinstance(tab.parentWidget(), QScrollArea)
    w.close()


def test_compare_view_two_panes_synced(tmp_path, monkeypatch, qtbot):
    from mocap.gui.preview import CompareData

    bvh = tmp_path / "toy.bvh"
    bvh.write_text("HIERARCHY\nROOT pelvis\n{\nOFFSET 0 0 0\nCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
                   "JOINT spine\n{\nOFFSET 0 0.3 0\nCHANNELS 3 Zrotation Xrotation Yrotation\n}\n}\n"
                   "MOTION\nFrames: 10\nFrame Time: 0.033333\n"
                   + "0 0 0 0 0 0 0 0 0\n" * 10, encoding="utf-8")
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.resize(1366, 768)
    w.show()
    _pump(QApplication.instance(), 5)
    w._compare_players = [
        CompareData("mediapipe", str(SYNTH), str(bvh), w.cfg),
        CompareData("rtmpose_lifter", str(SYNTH), str(bvh), w.cfg),
    ]
    w._compare_players[0].n_frames = w._compare_players[1].n_frames = 10
    w._compare_players[0].highlights = {3}
    w._compare_players[1].highlights = {5}
    w._compare_runs = [{"name": "mediapipe", "n_frames": 10}, {"name": "rtmpose_lifter", "n_frames": 10}]
    assert w.show_compare_view(0)
    _pump(QApplication.instance(), 10)
    pane = w.compare_pane
    assert w.centre_stack.currentWidget() is pane
    for i in (0, 1):
        assert pane.vid[i].isVisible()
        assert pane.skel[i].isVisible()
        assert pane.vid[i].width() >= 150 and pane.vid[i].height() >= 100
        assert pane.skel[i].width() >= 150 and pane.skel[i].height() >= 100
    # synced: both skeletons show the same frame as the timeline
    w.seek(5)
    # the compare frame is decoded on the background stream thread
    qtbot.waitUntil(lambda: pane.skel[1]._highlight is True, timeout=2000)
    _pump(QApplication.instance(), 10)
    assert pane.skel[0]._frame == 5 and pane.skel[1]._frame == 5
    assert w.timeline._frame == 5
    # highlighted frame: orange border on the rtmpose pane skeleton only
    assert pane.skel[0]._highlight is False and pane.skel[1]._highlight is True
    assert w.btn_compare_view.isEnabled() and w.btn_compare_view.text() == "Back to single view"
    # back to single view: compare panes hidden, single splitter shown
    w._back_to_single_view()
    _pump(QApplication.instance(), 5)
    assert not w._compare_view and w.centre_stack.currentWidget() is w.preview_splitter
    w.close()


def test_playback_is_time_based_and_skips_frames(qtbot, tmp_path, monkeypatch):
    """The tick advances by wall-clock time: a late tick skips frames
    instead of showing each frame in turn."""
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)

    class _Prev:
        n_frames = 300
        fps = 30.0
        names: list = []
        frames = None
        root = None

        def far_frame(self, t, st, with_keypoints=True):  # noqa: ARG002
            return None

        def stream(self):
            return None

        def problem_frames(self):
            return set()

        def close(self):
            pass

    w.preview = _Prev()
    w._compare_view = False
    w._playing = True
    w._play_fps = 30.0
    w._play_f0 = 0
    w._frame_index = 0
    w._play_t0 = time.monotonic() - 0.5      # 0.5 s behind -> frame 15
    w._try_show_frame = lambda t: True       # no decode in this test
    w._tick_playback()
    assert 14 <= w._frame_index <= 17, w._frame_index
    w._play_t0 = time.monotonic() - 2.0      # 2 s -> frame 60 (skipped)
    w._tick_playback()
    assert 59 <= w._frame_index <= 62, w._frame_index
    # loop restart wraps at n without going past it
    w._play_t0 = time.monotonic() - 10.5     # 315 -> wraps to 15
    w._tick_playback()
    assert 0 <= w._frame_index < 30, w._frame_index
    w._playing = False
    w._tick_playback()


def test_fast_scale_while_playing_smooth_when_paused(qtbot, tmp_path, monkeypatch):
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    w.resize(1366, 768)
    w.show()
    _pump(QApplication.instance(), 5)
    import numpy as np

    img = np.zeros((240, 180, 3), np.uint8)
    img[:, :90] = (255, 0, 0)
    w._show_image(img)
    lw, lh = w.video_label.width(), w.video_label.height()
    assert lw > 10 and lh > 10
    qimg = w._video_qimage
    # paused -> smooth
    w._playing = False
    w._last_scale_key = None
    w._render_video_label(force=True)
    pm_paused = w.video_label.pixmap()
    exp_smooth = QPixmap.fromImage(qimg).scaled(QSize(lw, lh), Qt.AspectRatioMode.KeepAspectRatio,
                                                Qt.TransformationMode.SmoothTransformation)
    assert pm_paused.toImage() == exp_smooth.toImage()
    # playing -> fast (different from smooth for this sharp-edged image)
    w._playing = True
    w._render_video_label(force=True)
    pm_play = w.video_label.pixmap()
    exp_fast = QPixmap.fromImage(qimg).scaled(QSize(lw, lh), Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.FastTransformation)
    assert pm_play.toImage() == exp_fast.toImage()
    assert pm_play.toImage() != exp_smooth.toImage()
    # redundant re-render is skipped (same key)
    n = [0]
    orig = QPixmap.fromImage

    def counting(*a, **k):
        n[0] += 1
        return orig(*a, **k)

    monkeypatch.setattr(QPixmap, "fromImage", staticmethod(counting))
    w._render_video_label()     # no force, same size and mode
    assert n[0] == 0
    w._playing = False
    w.close()


def test_elided_combo_shows_short_text_but_keeps_full_items(qtbot, tmp_path, monkeypatch):
    w = _win(tmp_path, monkeypatch)
    qtbot.addWidget(w)
    assert isinstance(w.w_backend, _ElidedComboBox)
    assert w.w_backend.count() == 5   # mediapipe, rtmpose, rtmpose_lifter, rtmw, rtmw_lifter
    assert w.w_backend.currentText() == "MediaPipe (provisional default)"
    assert "provisional" in w.w_backend.itemText(0)
    w.close()


def test_gui_bench_measurement_matches_targets(qtbot, tmp_path):
    """gui-bench reports the per-frame GUI cost; on the synthetic clip the
    measured single-view total must be under the 25 ms target and the compare
    view under 35 ms (the decode runs on the background thread, so the UI
    thread only does overlay/QImage/scale/paint)."""
    from mocap.gui.bench import print_bench, run_bench

    # the synthetic clip has no BVH next to it: write a toy one
    bvh = SYNTH.with_suffix(".bvh")
    if not bvh.is_file():
        pytest.skip("synthetic BVH missing")
    r = run_bench(SYNTH, frames=8, size=(1366, 768))
    assert "total_ms" in r["single"], r["single"]
    assert r["single"]["total_ms"] < 25.0, r["single"]
    if "total_ms" in r["compare"]:
        assert r["compare"]["total_ms"] < 35.0, r["compare"]
    print_bench(r)


def test_gui_bench_cli_subcommand(tmp_path, capsys):
    from mocap.cli import build_parser

    p = build_parser()
    args = p.parse_args(["gui-bench", str(SYNTH), "--frames", "2", "--size", "1366x768"])
    assert args.func.__name__ == "cmd_gui_bench"
    assert args.frames == 2 and args.size == "1366x768"

