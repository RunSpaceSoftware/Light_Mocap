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
    ap.add_argument("--smoke", action="store_true",
                    help="launch, report model status + first-run dialog, then exit "
                         "(used to test the frozen build on a clean folder)")
    ap.add_argument("--smoke-out", help="write the --smoke report to this file "
                                        "(the windowed exe has no console)")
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
    if a.smoke:
        _install_smoke(app, win, a)
    return int(app.exec())


def _install_smoke(app, win, a) -> None:
    """Frozen-build launch test: write the resolved paths, model status and
    whether the first-run download dialog appeared, then dismiss it (Later)
    and quit.  Never clicks Download: the test must stay offline."""
    from pathlib import Path

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .. import __version__
    from ..config import project_root
    from ..model_download import first_run_models

    report: list[str] = []

    def out(line: str) -> None:
        report.append(line)
        print(line, flush=True)

    out(f"[smoke] version {__version__} frozen={getattr(sys, 'frozen', False)}")
    out(f"[smoke] config {win.cfg['_path']}")
    out(f"[smoke] project_root {project_root(win.cfg)}")
    ents = first_run_models(win.cfg)
    out("[smoke] first-run models: " + ", ".join(
        f"{e['name']}={'found' if Path(e['path']).is_file() else 'MISSING'}({e['path']})"
        for e in ents))

    def inspect() -> None:
        w = QApplication.activeModalWidget()
        if w is not None:
            txt = w.informativeText() if hasattr(w, "informativeText") else ""
            out(f"[smoke] first-run dialog appeared: title={w.windowTitle()!r}")
            out(f"[smoke] dialog info: {txt!r}")
            w.reject()  # same as clicking "Later": no download
        else:
            out("[smoke] no modal dialog")

    def finish() -> None:
        status = win.track_status.text()
        out(f"[smoke] tracking status: {status}")
        if a.smoke_out:
            Path(a.smoke_out).write_text("\n".join(report) + "\n", encoding="utf-8")
        print("[smoke] exit 0", flush=True)
        app.quit()

    QTimer.singleShot(800, inspect)
    QTimer.singleShot(1800, finish)


def run_worker_main() -> int:
    """Entry for frozen builds: `LightMocap.exe --worker --job <json>`."""
    from .worker import main as worker_main

    argv = sys.argv[1:]
    if argv and argv[0] == "--worker":
        argv = argv[1:]
    return worker_main(argv)
