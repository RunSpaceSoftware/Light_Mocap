"""Smoke test / screenshot driver for the GUI, run with QT_QPA_PLATFORM=offscreen.

Usage: python scripts/gui_smoke.py [video] [--out shots/] [--wait-done]

Opens the window, loads the clip, runs the pipeline through the worker
process, waits for the result, grabs a few screenshots and prints the RSS of
the GUI process (window process only) and of the worker (reported by the
worker via metrics.peak_mb).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform.startswith("win"):
    _fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(_fonts):
        os.environ.setdefault("QT_QPA_FONTDIR", _fonts)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

from mocap.gui.main_window import MainWindow  # noqa: E402
from mocap.runtime import memory  # noqa: E402


def pump(app, seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default="samples/synthetic_walk.mp4")
    ap.add_argument("--out", default="_shots")
    ap.add_argument("--settings", default="_smoke_settings.json")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fps", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow(settings_path=a.settings, auto_check=True)
    win.resize(1360, 880)
    win.show()
    pump(app, 0.3)
    rss_idle = memory.current_mb()
    win.grab().save(str(out / "01_startup.png"))
    win.open_video(a.video)
    pump(app, 0.3)
    if a.backend:
        win.w_backend.setCurrentIndex({"mediapipe": 0, "rtmpose": 1, "rtmpose_lifter": 2}[a.backend])
    if a.fps:
        win.w_fps.setValue(a.fps)
    win.grab().save(str(out / "02_opened.png"))
    t0 = time.time()
    win.run_current()
    peak_rss_gui = rss_idle
    while win._worker is not None and time.time() - t0 < 600:
        app.processEvents()
        peak_rss_gui = max(peak_rss_gui, memory.current_mb())
        time.sleep(0.01)
    app.processEvents()
    time.sleep(0.2)
    app.processEvents()
    wall = time.time() - t0
    metrics = getattr(win, "_last_job_metrics", {}) or {}
    print(f"run done in {wall:.1f}s; gui idle {rss_idle:.0f} MB, gui peak {peak_rss_gui:.0f} MB, "
          f"worker peak {metrics.get('peak_mb', float('nan')):.0f} MB, frames {metrics.get('n_frames')}")
    pump(app, 0.3)
    win.grab().save(str(out / "03_result.png"))
    # seek to the worst frame (max rotation step) for a screenshot
    step = win.preview.step_deg if win.preview is not None else None
    if step is not None and len(step):
        worst = int(step.argmax())
        win.seek(worst)
        pump(app, 0.2)
        win.grab().save(str(out / "04_worst_frame.png"))
    # play/pause via the timer
    win.toggle_play()
    pump(app, 0.6)
    win.toggle_play()
    pump(app, 0.1)
    # tabs
    second = win.tabs.widget(1)
    win.tabs.setCurrentIndex(1)
    pump(app, 0.1)
    win.grab().save(str(out / "05_export_tab.png"))
    win.tabs.setCurrentIndex(2)
    pump(app, 0.1)
    win.grab().save(str(out / "06_batch_tab.png"))
    win.tabs.setCurrentIndex(3)
    pump(app, 0.1)
    win.grab().save(str(out / "07_log_tab.png"))
    # diagnostics zip
    zp = win.save_diagnostics(out / "diagnostics.zip")
    print("diagnostics:", zp, zp.stat().st_size if zp and zp.is_file() else "missing")
    win.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
