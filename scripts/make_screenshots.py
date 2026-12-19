"""Render README/USER_GUIDE screenshots offscreen (QT_QPA_PLATFORM=offscreen).

Usage: python scripts/make_screenshots.py [--out docs/screenshots]
Writes PNGs for the GUI states (startup, clip open, result, worst frame,
export/compare tab with the compare table filled, batch, log).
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
    ap.add_argument("--video", default="samples/synthetic_walk.mp4")
    ap.add_argument("--out", default="docs/screenshots")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow(settings_path=out / "_settings.json", auto_check=True)
    win.resize(1360, 880)
    win.show()
    pump(app, 0.3)
    win.grab().save(str(out / "01_startup.png"))
    win.open_video(a.video)
    pump(app, 0.3)
    win.grab().save(str(out / "02_video_opened.png"))
    win.w_out.setText(str(out / "_out"))
    win.run_current()
    t0 = time.time()
    while win._worker is not None and time.time() - t0 < 600:
        app.processEvents()
        time.sleep(0.01)
    pump(app, 0.3)
    win.grab().save(str(out / "03_result_quality.png"))
    step = win.preview.step_deg
    win.seek(int(step.argmax()))
    pump(app, 0.2)
    win.grab().save(str(out / "04_worst_frame.png"))
    # rotate the 3D view to show orbit
    win.skel_view._yaw = 35.0
    win.skel_view._pitch = 18.0
    win.skel_view.update()
    pump(app, 0.2)
    win.grab().save(str(out / "05_orbit_view.png"))
    win.skel_view.reset_view()
    # compare table (from the last saved compare report, if present)
    import json
    rows = None
    cmp_json = ROOT / "compare_report.json"
    if cmp_json.is_file():
        rows = json.loads(cmp_json.read_text(encoding="utf-8"))
    if rows:
        win._fill_compare_table(rows)
    win.tabs.setCurrentIndex(1)
    pump(app, 0.2)
    win.grab().save(str(out / "06_export_compare.png"))
    win.add_batch_files([a.video, "samples/walk_6s.mp4"])
    win.tabs.setCurrentIndex(2)
    pump(app, 0.2)
    win.grab().save(str(out / "07_batch.png"))
    win.tabs.setCurrentIndex(3)
    pump(app, 0.2)
    win.grab().save(str(out / "08_log.png"))
    print("screenshots written to", out, "gui rss", round(memory.current_mb()), "MB")
    win.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
