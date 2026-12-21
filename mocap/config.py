"""Load config.yaml and resolve paths relative to the project root."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path or DEFAULT_CONFIG)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    return cfg


def project_root(cfg: dict) -> Path:
    """Root that relative paths (models/, outputs, samples/) resolve against.

    In a PyInstaller one-folder build (`sys.frozen`), the bundle lives under
    `sys._MEIPASS` (`_internal`) while the user-visible folder is next to
    `LightMocap.exe`: models/ and outputs/ resolve there, so the downloaded
    models are visible beside the exe and survive a rebuild of `_internal`.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return (Path(cfg["_path"]).parent / cfg.get("project_root", "..")).resolve()


def resolve(cfg: dict, rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else project_root(cfg) / p
