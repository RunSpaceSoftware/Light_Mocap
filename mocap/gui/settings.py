"""Per-user GUI settings: a small JSON file mapping to mocap/config.yaml keys.

The file lives in the OS config dir (`%APPDATA%\\LightMocap\\gui_settings.json`
on Windows, `~/.config/LightMocap/gui_settings.json` elsewhere).  `apply_settings`
copies the values onto a loaded config dict (the same keys the CLI reads), so
the GUI and the CLI run identical pipeline code.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

DEFAULTS: dict = {
    "backend": "mediapipe",        # mediapipe | rtmpose | rtmpose_lifter (M3) | rtmw | rtmw_lifter
    "lifter_provider": "auto",     # auto (benchmarked) | cpu | openvino_cpu | openvino_gpu
    "smoothness": 3,               # 1..5 slider; maps to cleanup + rotation smoothing
    "root_motion": True,
    "ground_and_feet": True,       # M4: ground plane, foot contact, anti-skate, joint limits
    "avoid_self_intersection": False,  # optional capsule self-collision resolver (m4.self_collision.enabled)
    "hands_enabled": True,        # hand palm-orientation tracking (tracking.hands.enabled)
    "fingers_enabled": False,     # tracked fingers (tracking.hands.fingers); off = relaxed fingers follow the palm
    "face_enabled": False,         # head orientation + face blendshapes (experimental)
    "fov_deg": 60.0,
    "body_height_m": 1.6,
    "output_fps": 0,               # 0 = keep the clip's fps
    "scale": 1.0,                  # metres -> output unit (1.0 m, 0.01 cm)
    "axis_convention": "Y-up",     # Y-up (BVH/glTF standard, Blender importer converts) | Z-up (raw Z-up coords)
    "output_folder": "",           # "" = next to the video
    # Export section defaults (also used by Run and the Batch queue)
    "export_bvh": True,           # write <base>.bvh
    "export_glb": True,           # write <base>.glb (glTF 2.0 binary)
    "export_retarget_map": True,  # write <base>.retarget.json
    "export_rest_pose": "tpose",  # tpose | frame0 (output.bvh.rest_pose)
    "export_include_fingers": True,  # False = 24-joint skeleton, no finger joints
    "export_base_name": "",        # "" = video file name
    "threads_mode": "balanced",    # balanced (4) | all | custom
    "threads_custom": 4,
    "memory_limit_mb": 3500,
    "show_settings": True,
    "calibration_profile": "",     # profile JSON path (mocap calibrate); "" = none
    "calib_height_cm": 0.0,        # tape measurements for creating a profile (0 = unset)
    "calib_arm_cm": 0.0,
    "calib_leg_cm": 0.0,
    "calib_finger_cm": 0.0,
}
_INTS = {"smoothness": (1, 5), "output_fps": (0, 240), "memory_limit_mb": (256, 65536),
         "threads_custom": (1, 128)}
_FLOATS = {"fov_deg": (10.0, 150.0), "body_height_m": (1.0, 2.5), "scale": (0.001, 100.0),
           "calib_height_cm": (0.0, 230.0), "calib_arm_cm": (0.0, 110.0),
           "calib_leg_cm": (0.0, 130.0), "calib_finger_cm": (0.0, 16.0)}


def settings_path() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "LightMocap" / "gui_settings.json"


def sanitize(s: dict) -> dict:
    """Clamp / coerce a settings dict, filling missing keys from DEFAULTS."""
    out = copy.deepcopy(DEFAULTS)
    for k, v in (s or {}).items():
        if k not in DEFAULTS:
            continue
        d = DEFAULTS[k]
        try:
            if isinstance(d, bool):
                out[k] = bool(v)
            elif isinstance(d, int):
                out[k] = int(round(float(v)))
            elif isinstance(d, float):
                out[k] = float(v)
            else:
                out[k] = str(v) if v is not None else ""
        except (TypeError, ValueError):
            continue
    for k, (lo, hi) in _INTS.items():
        out[k] = max(lo, min(hi, int(out[k])))
    for k, (lo, hi) in _FLOATS.items():
        out[k] = max(lo, min(hi, float(out[k])))
    if out["backend"] not in ("mediapipe", "rtmpose", "rtmpose_lifter", "rtmw", "rtmw_lifter"):
        out["backend"] = "mediapipe"
    if out["threads_mode"] not in ("balanced", "all", "custom"):
        out["threads_mode"] = "balanced"
    if out["axis_convention"] not in ("Y-up", "Z-up"):
        out["axis_convention"] = "Y-up"
    if out["lifter_provider"] not in ("auto", "cpu", "openvino_cpu", "openvino_gpu"):
        out["lifter_provider"] = "auto"
    if out["export_rest_pose"] not in ("tpose", "frame0"):
        out["export_rest_pose"] = "tpose"
    if out["export_base_name"]:
        out["export_base_name"] = Path(str(out["export_base_name"]).strip()).name
    return out


def export_options(s: dict) -> dict:
    """Export options (the keys of pipeline.write_export opts) from GUI settings."""
    s = sanitize(s)
    if not (s["export_bvh"] or s["export_glb"]):
        s["export_bvh"] = True
    return {
        "bvh": bool(s["export_bvh"]),
        "glb": bool(s["export_glb"]),
        "retarget_map": bool(s["export_retarget_map"]),
        "rest_pose": s["export_rest_pose"],
        "include_fingers": bool(s["export_include_fingers"]),
        "root_motion": bool(s["root_motion"]),
        "scale": float(s["scale"]),
        "axis_convention": s["axis_convention"],
        "base_name": s["export_base_name"] or None,
    }


def output_base(settings: dict, video: str | Path) -> Path:
    """Output folder + base name for a video: <output_folder>/<base>.<ext>."""
    p = Path(video)
    folder = settings.get("output_folder") or ""
    out_dir = Path(folder) if folder else p.parent
    base = settings.get("export_base_name") or p.stem
    return out_dir / base


def load_settings(path: str | Path | None = None) -> dict:
    p = Path(path) if path is not None else settings_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    return sanitize(data)


def save_settings(s: dict, path: str | Path | None = None) -> Path:
    p = Path(path) if path is not None else settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sanitize(s), indent=2), encoding="utf-8")
    return p


# Smoothness slider (1 = raw ... 5 = heavy) -> cleanup + rotation smoothing.
# Smoothness 3 is the CLI default configuration (SMOOTH_PRESETS[3] matches
# config.yaml: cleanup One Euro 1.0/0.05, skeleton_fit.smooth savgol 5/2).
SMOOTH_PRESETS: dict[int, dict] = {
    1: {"min_cutoff": 4.0, "beta": 0.20, "window": 3, "polyorder": 1},
    2: {"min_cutoff": 2.0, "beta": 0.10, "window": 4, "polyorder": 2},
    3: {"min_cutoff": 1.0, "beta": 0.05, "window": 5, "polyorder": 2},
    4: {"min_cutoff": 0.5, "beta": 0.02, "window": 9, "polyorder": 2},
    5: {"min_cutoff": 0.25, "beta": 0.01, "window": 13, "polyorder": 2},
}


def resolve_threads(s: dict) -> int:
    """'balanced' -> 4, 'all' -> 0 (resolve_threads(0) = all cores), 'custom' -> n."""
    mode = s.get("threads_mode", "balanced")
    if mode == "balanced":
        return 4
    if mode == "all":
        return 0
    return max(1, int(s.get("threads_custom", 4)))


def backend_name(s: dict) -> str:
    b = s.get("backend", "mediapipe")
    return {"rtmpose_lifter": "rtmpose", "rtmw_lifter": "rtmw"}.get(b, b)


def apply_settings(cfg: dict, s: dict) -> dict:
    """Return a deep copy of the loaded config with GUI settings applied.
    Only keys that exist in config.yaml are touched."""
    s = sanitize(s)
    c = copy.deepcopy(cfg)
    p2 = c.setdefault("pose2d", {})
    p2["backend"] = backend_name(s)
    rtm = p2.setdefault("rtmpose", {})
    rtm["fov_deg"] = float(s["fov_deg"])
    rtm["body_height_m"] = float(s["body_height_m"])
    if "lifter" in p2:
        p2["lifter"]["provider"] = s["lifter_provider"]
        # "rtmpose"/"rtmw" in the GUI = legacy pinhole lift, "*_lifter" = M3
        p2["lifter"]["enabled"] = s["backend"] in ("rtmpose_lifter", "rtmw_lifter")
    cl = c.setdefault("cleanup", {})
    sm = c.setdefault("skeleton_fit", {}).setdefault("smooth", {})
    if cl.get("enabled", True) and sm.get("type", "savgol") not in (None, "none", ""):
        preset = SMOOTH_PRESETS[int(s["smoothness"])]
        cl["min_cutoff"] = preset["min_cutoff"]
        cl["beta"] = preset["beta"]
        sm["window"] = preset["window"]
        sm["polyorder"] = preset["polyorder"]
    rm = c.setdefault("root_motion", {})
    rm["fov_deg"] = float(s["fov_deg"])
    rm["body_height_m"] = float(s["body_height_m"])
    rm["mode"] = "approx" if s["root_motion"] else "off"
    m4 = c.setdefault("m4", {})
    m4["enabled"] = bool(s["ground_and_feet"])
    m4.setdefault("self_collision", {})["enabled"] = bool(s["avoid_self_intersection"])
    tr = c.setdefault("tracking", {})
    tr.setdefault("hands", {})["enabled"] = bool(s["hands_enabled"])
    tr["hands"]["fingers"] = bool(s.get("fingers_enabled", False))
    tr.setdefault("face", {})["enabled"] = bool(s["face_enabled"])
    out = c.setdefault("output", {})
    out["root_motion"] = bool(s["root_motion"])
    # output.fps None means "keep the clip's fps"
    out["fps"] = int(s["output_fps"]) if int(s["output_fps"]) > 0 else None
    out["scale"] = float(s["scale"])
    out["axis_convention"] = s["axis_convention"]
    if s.get("calibration_profile"):
        try:
            from ..calibration import apply_profile, load_profile
            apply_profile(c, load_profile(s["calibration_profile"]))
        except Exception:
            pass  # missing/bad profile: GUI surfaces it; never break a run here
    b = c.setdefault("bench", {})
    b["threads"] = resolve_threads(s)
    b["memory_limit_mb"] = int(s["memory_limit_mb"])
    return c


def settings_to_dict(s: dict, cfg: dict | None = None) -> dict:
    """Flat JSON-safe summary for diagnostics (settings + the config keys they map to)."""
    s = sanitize(s)
    d = {"settings": s, "mapped": {
        "pose2d.backend": backend_name(s),
        "pose2d.lifter.enabled": s["backend"] in ("rtmpose_lifter", "rtmw_lifter"),
        "pose2d.lifter.provider": s["lifter_provider"],
        "cleanup.min_cutoff": SMOOTH_PRESETS[int(s["smoothness"])]["min_cutoff"],
        "cleanup.beta": SMOOTH_PRESETS[int(s["smoothness"])]["beta"],
        "skeleton_fit.smooth.window": SMOOTH_PRESETS[int(s["smoothness"])]["window"],
        "skeleton_fit.smooth.polyorder": SMOOTH_PRESETS[int(s["smoothness"])]["polyorder"],
        "root_motion.mode": "approx" if s["root_motion"] else "off",
        "m4.enabled": bool(s["ground_and_feet"]),
        "m4.self_collision.enabled": bool(s["avoid_self_intersection"]),
        "tracking.hands.enabled": bool(s["hands_enabled"]),
        "tracking.hands.fingers": bool(s.get("fingers_enabled", False)),
        "tracking.face.enabled": bool(s["face_enabled"]),
        "output.fps": int(s["output_fps"]) or "clip fps",
        "output.scale": s["scale"],
        "output.axis_convention": s["axis_convention"],
        "output.bvh.rest_pose": s["export_rest_pose"],
        "export": export_options(s),
        "bench.threads": resolve_threads(s),
        "bench.memory_limit_mb": s["memory_limit_mb"],
    }}
    return d
