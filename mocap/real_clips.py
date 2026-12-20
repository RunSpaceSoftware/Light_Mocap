"""Real-clip inbox: `samples/real/` is where the user drops their own footage.

Shared by `mocap bench` and the GUI startup check.  No network, no uploads:
this only scans a local folder.
"""
from __future__ import annotations

from pathlib import Path

from .config import load_config, project_root, resolve

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mpg", ".mpeg", ".wmv"}
REAL_REL = "samples/real"

# Suffixes of job files the GUI worker writes next to its outputs: they must
# not stay in the samples/real folder.
JOB_SUFFIXES = (".job.json", ".compare.job.json")


def cleanup_real_temp(cfg: dict | None = None, directory: str | Path | None = None) -> list[Path]:
    """Delete our own job files left in the real-clip inbox (never videos,
    never README, never BVH/keypoint outputs).  Returns the removed paths."""
    d = Path(directory) if directory is not None else real_dir(cfg)
    removed: list[Path] = []
    if not d.is_dir():
        return removed
    for p in d.iterdir():
        if p.is_file() and p.name.lower().endswith(JOB_SUFFIXES):
            p.unlink(missing_ok=True)
            removed.append(p)
    return removed


def real_dir(cfg: dict | None = None) -> Path:
    cfg = cfg if cfg is not None else load_config()
    return resolve(cfg, REAL_REL)


def list_real_clips(cfg: dict | None = None, directory: str | Path | None = None) -> list[Path]:
    d = Path(directory) if directory is not None else real_dir(cfg)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir()
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def tracking_model_status(cfg: dict | None = None) -> dict:
    """Model availability of the optional hands/face stages for the GUI header
    and startup check.  Returns {"hands": {...}, "face": {...}} with keys
    enabled, model (path), found (bool), download (the exact command)."""
    cfg = cfg if cfg is not None else load_config()
    tr = cfg.get("tracking") or {}
    out = {}
    for name, key in (("hands", "hands"), ("face", "face")):
        sec = tr.get(key) or {}
        rel = sec.get("model") or ""
        path = resolve(cfg, rel) if rel else Path("")
        found = bool(rel) and Path(path).is_file()
        out[name] = {
            "enabled": bool(sec.get("enabled", False)),
            "model": str(path),
            "found": found,
            "download": f"python scripts/download_models.py --only {name}",
        }
    return out


def tracking_model_message(status: dict) -> str:
    """One-line GUI header text for Hands and Face status (on/off + model)."""
    parts = []
    for key, label in (("hands", "Hands"), ("face", "Face")):
        st = status.get(key) or {}
        on = "ON" if st.get("enabled") else "OFF"
        model = "model found" if st.get("found") else "MODEL MISSING"
        parts.append(f"{label}: {on} ({model})")
    return "   |   ".join(parts)


def startup_check(cfg: dict | None = None,
                  directory: str | Path | None = None) -> tuple[Path, list[Path], str]:
    """Return (dir, clips, message).  The message warns when the inbox is empty."""
    cfg = cfg if cfg is not None else load_config()
    d = Path(directory) if directory is not None else real_dir(cfg)
    clips = list_real_clips(cfg, d)
    if clips:
        names = ", ".join(p.name for p in clips[:5])
        more = "" if len(clips) <= 5 else f" (+{len(clips) - 5} more)"
        msg = f"Real clips in {d}: {names}{more}"
    else:
        msg = (f"No real clip in {d} yet - drop your own moving-person video there. "
               "All measurements and the MediaPipe-vs-RTMPose recommendation are "
               "PROVISIONAL (synthetic clip only) until a clip from samples/real/ "
               "is measured.")
    return d, clips, msg
