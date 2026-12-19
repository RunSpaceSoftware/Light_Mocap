"""Load config.yaml and resolve paths relative to the project root."""
from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path or DEFAULT_CONFIG)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    return cfg


def project_root(cfg: dict) -> Path:
    """Root that relative paths (models/, outputs) resolve against."""
    return (Path(cfg["_path"]).parent / cfg.get("project_root", "..")).resolve()


def resolve(cfg: dict, rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else project_root(cfg) / p
