"""GUI entry point: `python -m mocap.gui` / `mocap-gui`.

Uses the "basic" Qt platform plugin by default (software rendered, no OpenGL
requirement - works on an Intel UHD 730).  Set QT_QPA_PLATFORM=offscreen for
headless tests/screenshots.
"""
from __future__ import annotations

import argparse
import os
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mocap-gui", description="Light Mocap desktop GUI")
    ap.add_argument("video", nargs="?", help="optional video to open on start")
    ap.add_argument("--config", help="config.yaml path")
    ap.add_argument("--offscreen", action="store_true", help="run without a display (tests/screenshots)")
    ap.add_argument("--settings", help="settings JSON path (default: per-user config dir)")
    a = ap.parse_args(argv)

    if a.offscreen and not os.environ.get("QT_QPA_PLATFORM"):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    if a.offscreen and sys.platform.startswith("win"):
        # Qt does not bundle fonts; point the offscreen platform at the
        # Windows font directory so text renders in headless screenshots.
        fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        if os.path.isdir(fonts):
            os.environ.setdefault("QT_QPA_FONTDIR", fonts)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Light Mocap")
    win = MainWindow(settings_path=a.settings, config_path=a.config)
    win.show()
    if a.video:
        win.open_video(a.video)
    return int(app.exec())


def run_worker_main() -> int:
    """Entry for frozen builds: `LightMocap.exe --worker --job <json>`."""
    from .worker import main as worker_main

    argv = sys.argv[1:]
    if argv and argv[0] == "--worker":
        argv = argv[1:]
    return worker_main(argv)
