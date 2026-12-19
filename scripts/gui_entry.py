"""PyInstaller entry point for the GUI (also the worker entry).

`LightMocap.exe`      -> GUI
`LightMocap.exe --worker --job x.json` -> worker process (same exe)
"""
from __future__ import annotations

import sys


def main() -> int:
    if "--worker" in sys.argv[1:]:
        from mocap.gui.app import run_worker_main
        return run_worker_main()
    from mocap.gui.app import main as gui_main
    return gui_main()


if __name__ == "__main__":
    raise SystemExit(main())
