"""Worker process: runs the pipeline and the comparison in a separate process.

The GUI launches it as `python -m mocap.gui.worker --job <request.json>`; it
is never imported to do heavy work in the GUI process.  It uses the exact same
functions as the CLI (`mocap.pipeline.run_pipeline` / `export_bvh`,
`mocap.compare.compare_clip`).

Messages to the GUI: one JSON object per line on stdout, prefixed "@@MSG ":
  {"type": "log", "text": "..."}
  {"type": "log_progress", "done": 12, "total": 180}
  {"type": "stage", "name": "pose", "fraction": 0.42}
  {"type": "done", "metrics": {...}}
  {"type": "error", "kind": "NoPersonError", "message": "..."}

The request JSON carries the GUI settings; `apply_settings` maps them onto the
loaded config the same way the CLI reads it.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PREFIX = "@@MSG "


def _json_default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _emit(obj: dict) -> None:
    try:
        sys.stdout.write(PREFIX + json.dumps(obj, default=_json_default) + "\n")
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        pass


def _config_for_worker(config_path: str | None, project_root: str | None, settings: dict) -> dict:
    from ..config import load_config
    from .settings import apply_settings

    base = load_config(config_path) if config_path else load_config()
    return apply_settings(base, settings)


def _absolutize(cfg: dict) -> dict:
    """Make model paths absolute (configs are resolved against project root)."""
    from ..config import resolve

    def fix(section: dict | None):
        if not isinstance(section, dict):
            return
        for key, val in list(section.items()):
            if isinstance(val, str) and (key.endswith("model") or key.endswith("model_fallback")) and val:
                section[key] = str(resolve(cfg, val))

    p2 = cfg.get("pose2d") or {}
    fix(p2.get("mediapipe"))
    fix(p2.get("rtmpose"))
    fix(p2.get("lifter"))
    tr = cfg.get("tracking") or {}
    fix(tr.get("hands"))
    fix(tr.get("face"))
    return cfg


def _pipeline_job(req: dict) -> int:
    from ..errors import MocapError
    from ..pipeline import export_bvh, run_pipeline
    from .settings import export_options

    video = req["video"]
    out_bvh = req["out_bvh"]
    settings = req["settings"]
    cfg = _absolutize(_config_for_worker(req.get("config_path"), req.get("project_root"), settings))
    # the GUI export options (BVH / glTF / retarget map checkboxes, rest pose,
    # fingers, root motion, units, axis, base name) are passed to the same
    # exporter the CLI uses (cfg['export'] + output.gltf.enabled)
    eopt = export_options(settings)
    cfg["export"] = eopt
    cfg.setdefault("output", {}).setdefault("gltf", {})["enabled"] = bool(eopt["glb"])
    cfg["output"]["gltf"]["retarget_maps"] = bool(eopt["retarget_map"])
    cfg["output"].setdefault("bvh", {})["rest_pose"] = eopt["rest_pose"]
    backend_name = req.get("backend_name")
    _emit({"type": "log", "text": f"[worker] {Path(video).name} -> {out_bvh}"})
    t0 = time.perf_counter()
    state = {"last": 0.0}

    def progress(done: int, total: int | None) -> None:
        now = time.perf_counter()
        if total and (done == 1 or done == total or now - state["last"] >= 0.25):
            state["last"] = now
            _emit({"type": "log_progress", "done": int(done), "total": int(total)})

    def stage(name: str, frac: float | None = None) -> None:
        _emit({"type": "stage", "name": name, "fraction": frac})

    person = req.get("person")
    person = (float(person[0]), float(person[1])) if person else None
    try:
        res = run_pipeline(video, cfg, progress=progress, backend_name=backend_name, stage=stage,
                           person=person)
        Path(out_bvh).parent.mkdir(parents=True, exist_ok=True)
        # export_bvh already used cfg['export'] (= GUI options); write again
        # with the read-back verification switched on
        if hasattr(res, "export_report") and res.export_report:
            from ..pipeline import write_export
            from ..skeleton.definition import from_config

            skel = from_config(cfg["skeleton"])
            names, parents = skel.joints, skel.parents
            if res.fit.hand_report.get("fingers") and res.fit.hand_report.get("joints"):
                names = res.fit.hand_report["joints"]
                parents = res.fit.hand_report["parents"]
            write_export(res, res.fit, names, parents, skel.channels, out_bvh,
                         eopt, fps=res.fps, verify=True)
        else:
            export_bvh(res, cfg, out_bvh, stage=stage)
        for w in res.warnings:
            _emit({"type": "log", "text": f"warning: {w}"})
    except MocapError as exc:
        _emit({"type": "error", "message": str(exc), "kind": type(exc).__name__})
        return 1
    except MemoryError:
        _emit({"type": "error", "kind": "MemoryError",
               "message": "Out of memory in the worker process. Close other apps or "
                          "lower the memory limit / video.max_side, then retry."})
        return 1
    wall = time.perf_counter() - t0
    metrics = pipeline_metrics(res, out_bvh, backend_name or cfg["pose2d"].get("backend"), wall)
    metrics["video"] = str(video)
    # cleaned 2D keypoints for the GUI's video overlay (not part of the BVH)
    _save_sidecar_overlay(res, out_bvh)
    _emit({"type": "log", "text": f"[worker] wrote {out_bvh} ({res.n_frames} frames)"})
    _emit({"type": "done", "metrics": metrics})
    return 0


def _save_sidecar_overlay(res, out_bvh) -> None:
    """Save the cleaned 2D keypoints (+ tracked hand landmarks/states when
    hands are on) next to the BVH for the GUI preview overlay."""
    try:
        # overlay confidence is the cleaned one (when cleanup ran) so joints
        # the cleaned track actually used (e.g. rescued low-confidence legs)
        # are drawn as tracked instead of hollow/red
        _conf = getattr(res, "confidence_cleaned", None)
        if _conf is None:
            _conf = res.confidence
        data = {"kp": res.keypoints2d.astype(np.float32),
                "conf": _conf.astype(np.float32)}
        tr = getattr(res, "hand_tracks", None)
        if tr:
            for side in ("l", "r"):
                data[f"hand_{side}"] = np.asarray(tr[side]["pts2d"], dtype=np.float32)
                data[f"hand_{side}_conf"] = np.asarray(tr[side]["score"], dtype=np.float32)
                data[f"hand_{side}_state"] = np.asarray(tr[side]["state"], dtype=np.int8)
        ft = getattr(res, "face_tracks", None)
        if ft:
            data["face_pts"] = np.asarray(ft.get("pts2d"), dtype=np.float32)
            data["face_blendshapes"] = np.asarray(ft.get("blendshapes"), dtype=np.float32)
            names = list(ft.get("blendshape_names") or [])
            if names:
                data["face_names"] = np.asarray(names, dtype="U32")
            data["face_state"] = np.asarray(ft.get("state"), dtype=np.int8)
        np.savez_compressed(Path(out_bvh).with_suffix(".kp2d.npz"), **data)
    except OSError:
        pass


def pipeline_metrics(res, out_bvh, backend_name, wall: float) -> dict:
    """Metrics dict sent to the GUI for one finished run (also used by the
    compare job so both views show the same numbers)."""
    st = res.stage_times
    fit = res.fit
    cleanup = res.cleanup_stats
    return {
        "video": str(getattr(res, "video", "") or getattr(res, "video_path", "") or ""),
        "bvh": str(out_bvh),
        "backend": getattr(res, "backend", backend_name or "mediapipe"),
        "n_frames": int(res.n_frames),
        "fps": float(res.fps),
        "width": int(res.width),
        "height": int(res.height),
        "duration": float(res.duration),
        "detected_frames": int(res.detected_frames),
        "detection_rate": float(res.detected_frames / max(res.n_frames, 1)),
        "peak_mb": float(res.peak_mb),
        "wall_s": float(wall),
        "stage_times": {"total": st.total, "decode_wait": st.decode_wait,
                        "pose": st.pose, "model_load": st.model_load,
                        "hands": getattr(st, "hands", 0.0), "face": getattr(st, "face", 0.0)},
        "warnings": [str(w) for w in res.warnings],
        "hands": dict(getattr(res, "hand_report", None) or {}) or None,
        "face": dict(getattr(res, "face_report", None) or {}) or None,
        "lifter": dict(getattr(res, "lifter_report", None) or {}) or None,
        "root_motion": dict(res.root_motion or {}),
        "camera_motion": dict(getattr(res, "camera_motion", None) or {}),
        "m4": dict(getattr(res, "m4", None) or {}),
        "person": dict(getattr(res, "person_report", None) or {}) or None,
        "export": dict(getattr(res, "export_report", None) or {}) or None,
        "gltf": dict(getattr(res, "gltf_report", None) or {}) or None,
        "fit": ({"fit_error_cm": float(fit.fit_error_cm),
                 "stretch_ratio": float(fit.stretch_ratio),
                 "per_joint_cm": fit.per_joint_cm,
                 "cleanup": fit.cleanup,
                 "smooth": fit.smooth} if fit is not None else None),
        "cleanup": ({"low_conf_joint_frames": int(cleanup.low_conf_joint_frames),
                     "outlier_joint_frames": int(cleanup.outlier_joint_frames),
                     "filled_joint_frames": int(cleanup.filled_joint_frames),
                     "long_gaps": int(cleanup.long_gaps)} if cleanup is not None else None),
        "detected": res.detected.astype(int).tolist() if res.detected is not None else None,
    }


def _compare_job(req: dict) -> int:
    """Run each backend on the clip in THIS worker process (one after the
    other, same config), write one BVH + 2D keypoints per backend and the
    metrics of each run, so the GUI can play both results side by side on the
    same video frames."""
    from ..compare import CompareRow, format_report, metrics_from_run
    from ..pipeline import run_backend_to_bvh

    cfg = _absolutize(_config_for_worker(req.get("config_path"), req.get("project_root"), req["settings"]))
    video = req["video"]
    out_dir = Path(req["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(req.get("backends") or ("mediapipe", "rtmpose_lifter"))
    runs: list[dict] = []
    reports = []
    for i, b in enumerate(names):
        _emit({"type": "stage", "name": f"compare {b}", "fraction": i / max(len(names), 1)})
        bvh = out_dir / f"compare_{b}.bvh"
        t0 = time.perf_counter()
        try:
            res = run_backend_to_bvh(video, cfg, b, bvh)
        except Exception as exc:  # noqa: BLE001
            _emit({"type": "error", "kind": type(exc).__name__, "message": f"{b}: {exc}"})
            return 1
        wall = time.perf_counter() - t0
        _save_sidecar_overlay(res, bvh)
        # the compare report metrics also carry the worst-frame lists the
        # compare view highlights (bone-length outliers, rotation steps)
        m = metrics_from_run(b, res, bvh, wall, cfg)
        m["video"] = str(video)
        runs.append({"name": b, "bvh": str(bvh), "metrics": m})
        reports.append(CompareRow(backend=b, metrics=m))
        _emit({"type": "log", "text": f"[worker] compare {b}: {res.n_frames} frames, {wall:.1f} s -> {bvh}"})
    report = format_report(reports, video)
    Path(req["out_json"]).with_suffix(".md").write_text(report, encoding="utf-8")
    _emit({"type": "stage", "name": "compare", "fraction": 1.0})
    _emit({"type": "done", "metrics": {
        "report": report,
        "rows": [{"backend": r.backend, "metrics": r.metrics} for r in reports],
        "runs": runs,
    }})
    return 0


def _people_job(req: dict) -> int:
    """People on one frame (first frame by default) for the GUI click-to-track
    preview and `mocap people`; runs in this worker process so the GUI never
    loads a model."""
    from ..pipeline import detect_people

    cfg = _absolutize(_config_for_worker(req.get("config_path"), req.get("project_root"),
                                         req.get("settings") or {}))
    rep = detect_people(cfg, req["video"], frame=int(req.get("frame", 0) or 0))
    _emit({"type": "log", "text": f"[worker] people on frame {rep['frame']}: "
                                  f"{len(rep['candidates'])}"})
    _emit({"type": "done", "metrics": rep})
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="mocap.gui.worker")
    ap.add_argument("--job", required=True, help="JSON request file")
    a = ap.parse_args(argv)
    try:
        req = json.loads(Path(a.job).read_text(encoding="utf-8"))
        if req.get("task") == "compare":
            return _compare_job(req)
        if req.get("task") == "people":
            return _people_job(req)
        return _pipeline_job(req)
    except Exception as exc:  # noqa: BLE001 - report every failure to the GUI
        _emit({"type": "error", "kind": type(exc).__name__, "message": str(exc),
               "traceback": traceback.format_exc()[-2000:]})
        return 1
    finally:
        # the job file is a temp file: remove it once the worker is done
        try:
            Path(a.job).unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
