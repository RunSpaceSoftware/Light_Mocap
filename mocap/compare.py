"""M2: `mocap compare` - run two pose backends on the same clip and write a
report with detection rate, 2D jitter, bone-length variance and per-stage
timing (plus peak RAM and fit error).

Each backend runs in its own subprocess so that peak RAM and model-load
times are measured cleanly per backend (no shared models, no shared RSS)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BACKENDS = ("mediapipe", "rtmpose_lifter")


def jitter3d_score(pos3d: np.ndarray) -> float:
    """3D temporal jitter in % of the 3D body extent per frame^2: RMS of the
    second temporal difference of the root-centred 3D joint paths, averaged
    over joints, divided by the clip-median 3D body extent (max-min over
    joints, like the 2D body height)."""
    if pos3d.ndim != 3 or pos3d.shape[0] < 3:
        return float("nan")
    p = pos3d.astype(float)
    root = p[:, :1]
    p = p - root
    extent = np.max(p, axis=(1, 2)) - np.min(p, axis=(1, 2))
    body = float(np.nanmedian(extent))
    if not np.isfinite(body) or body <= 1e-6:
        return float("nan")
    acc = p[2:] - 2.0 * p[1:-1] + p[:-2]
    vals = np.sqrt(np.mean(np.sum(acc * acc, axis=2), axis=0))  # (J,)
    return float(np.nanmean(vals) / body * 100.0)


def rotation_step_stats(bvh_path: str | Path, top: int = 10) -> dict:
    """Local rotation step stats of an exported BVH (degrees per frame) plus
    the worst frames: `rotation_top` is a list of dicts (frame, joint, deg)
    for the `top` largest per-frame maxima (one row per frame)."""
    from .export.bvh import parse_bvh, rotation_steps_deg, rotation_steps_per_joint

    try:
        d = parse_bvh(str(bvh_path))
        steps = rotation_steps_deg(d)
        per_joint = rotation_steps_per_joint(d)
    except Exception:  # noqa: BLE001 - metrics are best-effort
        return {}
    if steps.size == 0:
        return {}
    names = d["names"]
    worst: list[dict] = []
    for t in np.argsort(steps)[::-1][:max(int(top), 0)]:
        t = int(t)
        if steps[t] <= 0:
            break
        j = int(np.argmax(per_joint[t]))
        worst.append({"frame": t, "joint": names[j] if j < len(names) else str(j),
                      "deg": float(per_joint[t, j])})
    return {
        "rotation_max_step_deg": float(steps.max()),
        "rotation_steps_gt_50": int((steps > 50.0).sum()),
        "rotation_steps_gt_60": int((steps > 60.0).sum()),
        "rotation_steps_gt_90": int((steps > 90.0).sum()),
        "rotation_frames": int(steps.size),
        "rotation_top": worst,
        "rotation_steps": [float(v) for v in steps],
    }


def bone_length_frame_stats(pos3d: np.ndarray, parents: list[int], joints: list[str],
                            max_rel_dev: float = 0.25, top: int = 10,
                            exclude: tuple[str, ...] = ()) -> dict:
    """Per-frame bone-length outliers of raw 3D positions: for every bone, the
    frames where its length deviates more than `max_rel_dev` from the clip
    median (the same check the fit cleanup uses).  Returns the worst `top`
    frames (count of outlier bones, the joints, the max deviation) and the
    flagged frame list.  `exclude` drops joints (e.g. derived hands/toes)."""
    p = np.asarray(pos3d, dtype=float)
    T, J = p.shape[:2]
    per = np.full((T, J - 1), np.nan)       # relative deviation per non-root joint
    for j in range(1, J):
        if j < len(joints) and joints[j] in exclude:
            continue
        par = parents[j]
        L = np.linalg.norm(p[:, j] - p[:, par], axis=1)
        med = float(np.median(L))
        if med > 1e-6:
            per[:, j - 1] = np.abs(L - med) / med
    flagged = np.nan_to_num(per, nan=0.0) > max_rel_dev
    counts = flagged.sum(axis=1)
    maxdev = np.nanmax(np.where(np.isnan(per), -1.0, per), axis=1)
    order = np.argsort(counts + 1e-6 * maxdev)[::-1][:max(int(top), 0)]
    worst = []
    for t in order:
        t = int(t)
        if counts[t] <= 0 and maxdev[t] <= 0:
            break
        js = [joints[j + 1] if j + 1 < len(joints) else str(j + 1)
              for j in np.nonzero(flagged[t])[0]]
        worst.append({"frame": t, "count": int(counts[t]), "max_dev": float(maxdev[t]),
                      "joints": js[:8]})
    return {"flagged_frames": [int(t) for t in np.nonzero(counts > 0)[0]],
            "top": worst}


def body_scale_px(kp2d: np.ndarray, conf: np.ndarray, conf_gate: float = 0.3) -> np.ndarray:
    """Per-frame body height in pixels (2D bounding-box height of the visible
    joints); used to normalise jitter so clips of different sizes compare."""
    kp = kp2d.astype(float).copy()
    kp[conf < conf_gate] = np.nan
    if kp.ndim != 3 or kp.shape[0] == 0:
        return np.zeros(0)
    if conf.shape[1] < 2:
        return np.zeros(len(kp))
    hi = np.nanmax(kp[:, :, 1], axis=1)
    lo = np.nanmin(kp[:, :, 1], axis=1)
    span = hi - lo
    med = np.nanmedian(span)
    if not np.isfinite(med) or med <= 1.0:
        # degenerate (synthetic single-row test data): fall back to the
        # y range or the x range, then to 1 px
        rng = np.nanmax(kp[:, :, 1]) - np.nanmin(kp[:, :, 1])
        if np.isfinite(rng) and rng > 1.0:
            return np.full(len(kp), rng)
        rng = np.nanmax(kp[:, :, 0]) - np.nanmin(kp[:, :, 0])
        if np.isfinite(rng) and rng > 1.0:
            return np.full(len(kp), rng)
        return np.ones(len(kp))
    return np.where(np.isfinite(span) & (span > 1.0), span, med)


def jitter_score(kp2d: np.ndarray, conf: np.ndarray, conf_gate: float = 0.3) -> float:
    """2D temporal jitter in % of body height per frame^2: RMS of the second
    temporal difference of each joint's 2D path (only across frames where the
    joint is confident on both sides), averaged over joints, divided by the
    clip median body height in px."""
    scale = body_scale_px(kp2d, conf, conf_gate)
    if scale.size == 0:
        return float("nan")
    body = float(np.nanmedian(scale))
    if not np.isfinite(body) or body <= 0:
        return float("nan")
    good = conf >= conf_gate
    kp = kp2d.astype(float)
    acc = kp[2:] - 2.0 * kp[1:-1] + kp[:-2]
    ok = good[2:] & good[1:-1] & good[:-2]
    vals = []
    for j in range(kp.shape[1]):
        a = acc[:, j][ok[:, j]]
        if len(a):
            vals.append(np.sqrt(np.mean(np.sum(a * a, axis=1))))
    if not vals:
        return float("nan")
    return float(np.mean(vals) / body * 100.0)


def bone_length_variance(pos3d: np.ndarray, parents: list[int], valid: np.ndarray | None = None) -> dict:
    """Per-bone relative std of the 3D bone length over the clip (std/median),
    averaged over bones.  Returns mean, max and the per-bone dict."""
    T, J, _ = pos3d.shape
    per = {}
    for j in range(J):
        p = parents[j]
        if p < 0:
            continue
        v = np.linalg.norm(pos3d[:, j] - pos3d[:, p], axis=1)
        if valid is not None:
            v = v[valid[:, j] & valid[:, p]]
        if len(v) < 2:
            continue
        med = float(np.median(v))
        if med <= 1e-6:
            continue
        per[j] = float(np.std(v) / med)
    if not per:
        return {"mean": float("nan"), "max": float("nan"), "per_bone": {}}
    return {"mean": float(np.mean(list(per.values()))),
            "max": float(np.max(list(per.values()))), "per_bone": per}


def _run_backend_worker(video: str, cfg_path: str | None, backend: str, out_json: str) -> int:
    """Subprocess entry: run one backend, dump metrics as JSON."""
    from .config import load_config
    from .pipeline import export_bvh, run_pipeline

    cfg = load_config(cfg_path)
    if cfg["video"].get("constant_fps") is None:
        # compare uses the clip's own fps
        pass
    t0 = time.perf_counter()
    res = run_pipeline(video, cfg, backend_name=backend)
    wall = time.perf_counter() - t0
    bvh_tmp = Path(out_json).with_suffix(".bvh")
    export_bvh(res, cfg, bvh_tmp)
    metrics = metrics_from_run(backend, res, bvh_tmp, wall, cfg)
    try:
        kp_tmp = bvh_tmp.with_suffix(".kp2d.npz")
        np.savez_compressed(kp_tmp, kp=res.keypoints2d.astype(np.float32),
                            conf=res.confidence.astype(np.float32))
        metrics["kp2d"] = str(kp_tmp)
    except OSError:
        pass
    Path(out_json).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


def metrics_from_run(backend: str, res, bvh_path: str | Path, wall: float, cfg: dict) -> dict:
    """Metrics of one finished run (res: pipeline.RunResult, BVH exported at
    `bvh_path`): detection, jitter, bone-length CV, fit fidelity, BVH rotation
    steps, timings, peak RAM, warnings and the worst frames."""
    from .cli import fit_offsets_parents
    from .skeleton.cleanup import DERIVED_JOINTS

    joints = list(cfg["skeleton"]["joints"])
    parents = fit_offsets_parents(cfg, joints)
    bvh_tmp = Path(bvh_path)
    # 2D jitter: computed on the RAW detector output in the pipeline?  The
    # pipeline cleans the keypoints it returns; jitter of the raw stream is
    # measured separately from the cleaned positions, see raw_jitter_kp.
    raw_kp = getattr(res, "raw_keypoints2d", None)
    raw_conf = getattr(res, "raw_confidence", None)
    kp_use = raw_kp if raw_kp is not None else res.keypoints2d
    conf_use = raw_conf if raw_conf is not None else res.confidence
    jit_raw = jitter_score(kp_use, conf_use)
    jit_clean = jitter_score(res.keypoints2d, res.confidence)
    blv = bone_length_variance(res.positions3d, parents)
    # bone-length variance of the RAW 3D (before the bone-length outlier
    # rejection and quaternion smoothing) for a fair before/after comparison
    raw_pos = getattr(res, "raw_positions3d", None)
    blv_raw = bone_length_variance(raw_pos, parents) if raw_pos is not None else blv
    jit3d = jitter3d_score(res.positions3d)
    jit3d_raw = jitter3d_score(raw_pos) if raw_pos is not None else float("nan")
    rot = rotation_step_stats(bvh_tmp)
    # per-frame worst frames: bone-length outliers of the raw 3D (what the
    # pre-fit cleanup sees) without the derived hand/toe joints, and the
    # largest rotation steps of the exported BVH
    bl = bone_length_frame_stats(raw_pos if raw_pos is not None else res.positions3d,
                                 parents, joints, exclude=DERIVED_JOINTS)
    st = res.stage_times
    return {
        "backend": getattr(res, "backend", backend),
        "frames": int(res.n_frames),
        "fps": float(res.fps),
        "resolution": [int(res.width), int(res.height)],
        "detected_frames": int(res.detected_frames),
        "detection_rate": float(res.detected_frames / max(res.n_frames, 1)),
        "jitter_2d_raw_pct_body": jit_raw,
        "jitter_2d_clean_pct_body": jit_clean,
        "jitter_3d_raw_pct_body": jit3d_raw,
        "jitter_3d_pct_body": jit3d,
        "bone_length_cv_mean": blv["mean"],
        "bone_length_cv_max": blv["max"],
        "bone_length_cv_raw_mean": blv_raw["mean"],
        "bone_length_cv_raw_max": blv_raw["max"],
        "bone_length_per_bone": {joints[j]: v for j, v in blv["per_bone"].items()},
        "bone_length_worst_frames": bl["top"],
        "bone_length_flagged_frames": bl["flagged_frames"],
        "fit_error_cm": float(res.fit.fit_error_cm) if res.fit is not None else float("nan"),
        "stretch_ratio": float(res.fit.stretch_ratio) if res.fit is not None else float("nan"),
        "rotation_max_step_deg": rot.get("rotation_max_step_deg", float("nan")),
        "rotation_steps_gt_50": rot.get("rotation_steps_gt_50", -1),
        "rotation_steps_gt_60": rot.get("rotation_steps_gt_60", -1),
        "rotation_steps_gt_90": rot.get("rotation_steps_gt_90", -1),
        "rotation_frames": rot.get("rotation_frames", -1),
        "rotation_worst_frames": rot.get("rotation_top", []),
        "rotation_steps": rot.get("rotation_steps", []),
        "lifter": getattr(res, "lifter_report", None) or None,
        "camera_motion": dict(getattr(res, "camera_motion", None) or {}),
        "m4": dict(getattr(res, "m4", None) or {}),
        "video": str(getattr(res, "video", "") or ""),
        "wall_s": wall,
        "model_load_s": st.model_load,
        "pose_s": st.pose,
        "decode_wait_s": st.decode_wait,
        "loop_s": st.total,
        "pose_fps": res.n_frames / max(st.pose, 1e-6),
        "peak_mb": float(res.peak_mb),
        "cleanup": {
            "low_conf_joint_frames": int(getattr(res.cleanup_stats, "low_conf_joint_frames", 0) or 0),
            "outlier_joint_frames": int(getattr(res.cleanup_stats, "outlier_joint_frames", 0) or 0),
            "filled_joint_frames": int(getattr(res.cleanup_stats, "filled_joint_frames", 0) or 0),
            "long_gaps": int(getattr(res.cleanup_stats, "long_gaps", 0) or 0),
        },
        "warnings": [str(w) for w in res.warnings],
        "warnings_detail": [{"message": str(w),
                             "missing_frames": int(getattr(w, "missing_frames", 0) or 0),
                             "total_frames": int(getattr(w, "total_frames", 0) or 0)}
                            for w in res.warnings],
        "bvh": str(bvh_tmp),
    }


@dataclass
class CompareRow:
    backend: str
    metrics: dict


def compare_clip(video: str | Path, cfg_path: str | None = None,
                 backends: tuple[str, ...] = BACKENDS,
                 keep_dir: str | Path | None = None) -> list[CompareRow]:
    """Run each backend in a subprocess and collect its metrics.

    keep_dir: when given, the per-backend BVH and 2D keypoints are written
    there (compare_<backend>.bvh / .kp2d.npz) and their paths stored in the
    metrics (`bvh`, `kp2d`) so the worst-frame preview can be rendered;
    without it everything lives in a temporary folder that is removed."""
    import shutil
    import tempfile

    rows: list[CompareRow] = []
    with tempfile.TemporaryDirectory(prefix="mocap_cmp_") as td:
        for b in backends:
            out = Path(td) / f"{b}.json"
            cmd = [sys.executable, "-m", "mocap.compare", "--worker",
                   "--backend", b, "--out", str(out), str(video)]
            if cfg_path:
                cmd += ["--config", str(cfg_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if proc.returncode not in (0, 1) or not out.is_file():
                err = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
                raise RuntimeError(f"compare worker for {b} failed:\n" + "\n".join(err))
            m = json.loads(out.read_text(encoding="utf-8"))
            if keep_dir is not None:
                kd = Path(keep_dir)
                kd.mkdir(parents=True, exist_ok=True)
                src_bvh = Path(m["bvh"])
                dst_bvh = kd / f"compare_{b}.bvh"
                if src_bvh.resolve() != dst_bvh.resolve():
                    shutil.copyfile(src_bvh, dst_bvh)
                m["bvh"] = str(dst_bvh)
                src_kp = Path(m.get("kp2d") or "")
                if str(src_kp) and src_kp.is_file():
                    dst_kp = kd / f"compare_{b}.kp2d.npz"
                    shutil.copyfile(src_kp, dst_kp)
                    m["kp2d"] = str(dst_kp)
            rows.append(CompareRow(backend=b, metrics=m))
    return rows


def _camera_cell(cm: dict) -> str:
    """Short table cell for the camera-motion diagnostic."""
    if not cm:
        return "n/a"
    if not cm.get("available", False):
        return "off" if cm.get("skipped") else "unavailable"
    if cm.get("inconclusive"):
        return "inconclusive (flat background)"
    state = "moving" if cm.get("camera_moved") else "static"
    return (f"{state} (pan {100.0 * cm.get('pan_frac', 0.0):.1f}% w, "
            f"zoom {100.0 * cm.get('zoom_change', 0.0):.1f}%, "
            f"roll {cm.get('rotation_max_deg', 0.0):.2f} deg)")


def _m4_ground_cell(m4: dict) -> str:
    if not m4:
        return "n/a"
    if not m4.get("enabled"):
        return "off"
    g = m4.get("ground") or {}
    return f"floor shift {g.get('floor_shift_m', 0.0):.2f} m, crouch {100 * g.get('crouch_max_m', 0.0):.1f} cm"


def _m4_contact_cell(m4: dict) -> str:
    if not m4:
        return "n/a"
    if not m4.get("enabled"):
        return "off"
    cf = m4.get("contact_frames") or []
    n = sum(1 for v in cf if v > 0)
    cb = (m4.get("antiskate") or {}).get("contact_by_point") or {}
    detail = ", ".join(f"{k} {v}" for k, v in cb.items())
    return f"{n} frame(s)" + (f" ({detail})" if detail else "")


def _m4_skate_cell(m4: dict) -> str:
    if not m4:
        return "n/a"
    if not m4.get("enabled"):
        return "off"
    a = m4.get("antiskate") or {}
    if not a.get("enabled"):
        return "off"
    sb = a.get("speed_before_ms")
    sa = a.get("speed_after_ms")
    if not sb or not sa:
        return "no plant frames"
    txt = (f"{sb.get('median', 0):.3f}/{sb.get('max', 0):.3f} -> "
           f"{sa.get('median', 0):.3f}/{sa.get('max', 0):.3f} m/s, "
           f"{a.get('plants', 0)} plant(s), target < {a.get('target_speed_ms', 0.02):.2f}: "
           + ("met" if a.get("meets_target") else "NOT met"))
    ac = a.get("all_contact_speed_after_ms")
    if ac:
        txt += (f"; all contact frames after (incl. transitions): "
                f"{ac.get('median', 0):.3f}/{ac.get('max', 0):.3f}")
    return txt


def _m4_limits_cell(m4: dict) -> str:
    if not m4:
        return "n/a"
    if not m4.get("enabled"):
        return "off"
    lim = m4.get("limits") or {}
    up = m4.get("upright") or {}
    parts = []
    for side in ("r", "l"):
        k = lim.get(f"knee_{side}")
        e = lim.get(f"elbow_{side}")
        if k and e:
            parts.append(f"{side} knee {k['min_deg']:.0f}-{k['max_deg']:.0f} "
                         f"(clamped {k['clamped_low'] + k['clamped_high']}), elbow "
                         f"{e['min_deg']:.0f}-{e['max_deg']:.0f} "
                         f"(clamped {e['clamped_low'] + e['clamped_high']})")
    return ("; ".join(parts) + f"; flips damped {lim.get('bend_plane_flips_damped', 0)}; "
            f"torso tilt max {up.get('max_tilt_deg', 0):.1f} deg (clamped {up.get('clamped_frames', 0)})")


def format_report(rows: list[CompareRow], video: str) -> str:
    cols = [r.backend for r in rows]
    hdr = ["metric"] + cols

    def fmt(v):
        if isinstance(v, float):
            return "nan" if not np.isfinite(v) else f"{v:.2f}"
        if isinstance(v, (int, np.integer)):
            return str(v)
        return str(v)

    m0 = rows[0].metrics
    table = [
        ("detection rate", [f"{r.metrics['detected_frames']}/{r.metrics['frames']} "
                            f"({100 * r.metrics['detection_rate']:.1f}%)" for r in rows]),
        ("camera motion (background flow)",
         [_camera_cell(r.metrics.get("camera_motion") or {}) for r in rows]),
        ("M4 ground: floor shift / crouch",
         [_m4_ground_cell(r.metrics.get("m4") or {}) for r in rows]),
        ("M4 foot contact frames",
         [_m4_contact_cell(r.metrics.get("m4") or {}) for r in rows]),
        ("M4 anti-skate foot speed before -> after (median/max, m/s)",
         [_m4_skate_cell(r.metrics.get("m4") or {}) for r in rows]),
        ("M4 joint limits (deg) / torso tilt",
         [_m4_limits_cell(r.metrics.get("m4") or {}) for r in rows]),
        ("2D jitter raw (% body height / frame^2)",
         [f"{r.metrics['jitter_2d_raw_pct_body']:.3f}" for r in rows]),
        ("2D jitter after cleanup (% body height / frame^2)",
         [f"{r.metrics['jitter_2d_clean_pct_body']:.3f}" for r in rows]),
        ("3D jitter raw (% 3D body extent / frame^2)",
         [f"{r.metrics.get('jitter_3d_raw_pct_body', float('nan')):.3f}" for r in rows]),
        ("3D jitter after cleanup/smooth (% 3D body extent / frame^2)",
         [f"{r.metrics.get('jitter_3d_pct_body', float('nan')):.3f}" for r in rows]),
        ("bone-length variance mean (CV, raw 3D)",
         [f"{r.metrics.get('bone_length_cv_raw_mean', r.metrics['bone_length_cv_mean']):.3f}" for r in rows]),
        ("bone-length variance max (CV, raw 3D)",
         [f"{r.metrics.get('bone_length_cv_raw_max', r.metrics['bone_length_cv_max']):.3f}" for r in rows]),
        ("bone-length variance mean (CV, after cleanup+smooth)",
         [f"{r.metrics['bone_length_cv_mean']:.3f}" for r in rows]),
        ("bone-length variance max (CV, after cleanup+smooth)",
         [f"{r.metrics['bone_length_cv_max']:.3f}" for r in rows]),
        ("fit error (cm, FK round-trip, not accuracy)",
         [f"{r.metrics['fit_error_cm']:.2f}" for r in rows]),
        ("stretch ratio (mean 3D bone length / rest length)",
         [f"{r.metrics['stretch_ratio']:.3f}" for r in rows]),
        ("max BVH rotation step (deg/frame)",
         [f"{r.metrics.get('rotation_max_step_deg', float('nan')):.1f}" for r in rows]),
        ("frames with a rotation step > 50 deg",
         [f"{r.metrics.get('rotation_steps_gt_50', -1)}" for r in rows]),
        ("frames with a rotation step > 60 deg",
         [f"{r.metrics.get('rotation_steps_gt_60', -1)}" for r in rows]),
        ("frames with a rotation step > 90 deg",
         [f"{r.metrics.get('rotation_steps_gt_90', -1)}" for r in rows]),
        ("rotation steps checked (frames)",
         [f"{r.metrics.get('rotation_frames', -1)}" for r in rows]),
        ("model load (s)", [f"{r.metrics['model_load_s']:.2f}" for r in rows]),
        ("pose stage (s)", [f"{r.metrics['pose_s']:.2f}" for r in rows]),
        ("decode wait (s)", [f"{r.metrics['decode_wait_s']:.2f}" for r in rows]),
        ("stream loop (s)", [f"{r.metrics['loop_s']:.2f}" for r in rows]),
        ("wall time (s)", [f"{r.metrics['wall_s']:.2f}" for r in rows]),
        ("pose FPS", [f"{r.metrics['pose_fps']:.1f}" for r in rows]),
        ("peak RAM (MB)", [f"{r.metrics['peak_mb']:.0f}" for r in rows]),
        ("cleanup: outlier joint-frames", [str(r.metrics["cleanup"]["outlier_joint_frames"]) for r in rows]),
        ("cleanup: filled joint-frames", [str(r.metrics["cleanup"]["filled_joint_frames"]) for r in rows]),
        ("cleanup: long gaps", [str(r.metrics["cleanup"]["long_gaps"]) for r in rows]),
    ]
    lines = ["# Mocap backend comparison", "",
             f"Clip: `{video}`  ({m0['frames']} frames @ {m0['fps']:.0f} fps, "
             f"{m0['resolution'][0]}x{m0['resolution'][1]})", "",
             "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for name, vals in table:
        lines.append("| " + name + " | " + " | ".join(vals) + " |")
    lines += ["", "## Worst frames", ""]
    for r in rows:
        m = r.metrics
        lines.append(f"### {r.backend}")
        lines.append("")
        lines.append("Bone-length outliers (raw 3D, joints derived from the lifter ignored):")
        bw = m.get("bone_length_worst_frames") or []
        if bw:
            for w in bw[:10]:
                lines.append(f"- frame {w['frame']}: {w['count']} bone(s), max deviation "
                             f"{100 * w['max_dev']:.0f}% ({', '.join(w['joints'])})")
        else:
            lines.append("- none")
        lines.append("")
        lines.append("Largest local rotation steps in the exported BVH (deg/frame):")
        rw = m.get("rotation_worst_frames") or []
        if rw:
            for w in rw[:10]:
                lines.append(f"- frame {w['frame']}: {w['deg']:.1f} deg at {w['joint']}")
        else:
            lines.append("- none")
        lines.append("")
    lines += ["", "Warnings:"]
    for r in rows:
        ws = r.metrics.get("warnings") or []
        if ws:
            lines += [f"- {r.backend}: {w}" for w in ws]
        else:
            lines.append(f"- {r.backend}: none")
    lines += ["", "Notes:",
              "- 2D jitter = RMS of the second temporal difference of 2D joint paths, "
              "as % of body height per frame^2 (lower = smoother 2D). Raw = detector output, "
              "after cleanup = confidence-gated, gap-filled, One-Euro-filtered.",
              "- Bone-length variance = std/median of the 3D bone length over the clip, averaged "
              "over bones (CV; 0 = perfectly rigid bones).",
              "- Fit error = mean 3D distance between the fitted FK skeleton and the detector's "
              "3D (or lifted) target; it measures fit fidelity to the detector output, NOT "
              "accuracy against ground truth.",
              "- No ground-truth motion data was used; numbers only compare the two detectors "
              "to each other on this clip."]
    return "\n".join(lines) + "\n"


def write_sheet(video: str | Path, cfg: dict, runs: list[dict], out_png: str | Path,
                top: int = 4, max_cols: int = 3, tile_h: int = 320) -> Path:
    """PNG contact sheet of the worst frames, BOTH backends on the same
    frame side by side: every ROW is a highlighted frame (interleaved worst
    bone-length outlier / rotation-step frames of each backend, see
    `highlight_pick`), every COLUMN GROUP is one backend (name written in
    the top header tile of that column): video frame with that backend's
    2D keypoints + skeleton from its exported BVH (FK, y-up world axes,
    orthographic x/-y).  Coloured border on the backend whose metric flagged
    the frame: blue = bone-length outlier, orange = rotation step."""
    import cv2

    from .cli import fit_offsets_parents
    from .export.bvh import fk_from_parsed
    from .gui.preview import draw_keypoints
    from .io import video_reader

    picks = highlight_pick(runs, top=top)
    # rows: frame, then the backends that highlight it; a frame is shown once
    row_frames: list[int] = []
    for f in (picks.get(r["name"], []) for r in runs):
        for x in f:
            if x not in row_frames:
                row_frames.append(x)
    row_frames = row_frames[:max_cols * 2]
    need = sorted(row_frames)
    frames: dict[int, np.ndarray] = {}
    if need:
        for i, fr in enumerate(video_reader.iter_frames(
                str(video), max_side=cfg["video"].get("max_side", 960),
                target_fps=cfg["video"].get("constant_fps"))):
            if i in frames or (need[0] <= i <= need[-1]):
                frames[i] = fr.image.copy()
            if i > need[-1]:
                break
    joints = list(cfg["skeleton"]["joints"])
    parents = fit_offsets_parents(cfg, joints)
    focus = ("l_heel", "l_toe", "r_heel", "r_toe", "l_elbow", "l_wrist", "r_elbow", "r_wrist",
             "l_knee", "r_knee", "l_ankle", "r_ankle", "hand_l", "hand_r")
    pos = []
    for r in runs:
        d = parse_bvh_text(Path(r["bvh"]).read_text(encoding="utf-8"))
        pos.append(fk_from_parsed(d))
    kps = [_kp_path_for(r) for r in runs]
    rows_img: list[np.ndarray] = []
    for f in row_frames:
        img = frames.get(f)
        if img is None:
            continue
        vt = _fit_tile(img, tile_h)
        cells = []
        for k, r in enumerate(runs):
            m = r["metrics"]
            bl_frames = {int(x["frame"]): x for x in (m.get("bone_length_worst_frames") or [])[:top]}
            rot_frames = {int(x["frame"]): x for x in (m.get("rotation_worst_frames") or [])[:top]}
            kp = kps[k]
            vk = draw_keypoints(vt, kp[0][f] if kp and f < len(kp[0]) else None,
                                kp[1][f] if kp and f < len(kp[1]) else None)
            why = []
            border = None
            if f in bl_frames:
                why.append(f"bone outliers: {bl_frames[f]['max_dev'] * 100:.0f}% "
                           f"({', '.join(bl_frames[f]['joints'][:3])})")
                border = (40, 80, 230)
            if f in rot_frames:
                why.append(f"rot step {rot_frames[f]['deg']:.1f} deg at {rot_frames[f]['joint']}")
                border = (0, 165, 255) if border is None else (0, 80, 255)
            _text2(vk, f"f{f}  {f / max(m.get('fps', 30.0), 1e-6):.2f}s  {r['name']}", (8, 20), 0.4)
            if why:
                _text2(vk, " | ".join(why), (8, 40), 0.36)
            if border:
                cv2.rectangle(vk, (0, 0), (vk.shape[1] - 1, vk.shape[0] - 1), border, 5)
            sk = _draw_skeleton_tile(pos[k][min(f, len(pos[k]) - 1)], joints, parents,
                                     (tile_h, int(tile_h * 0.8)), focus)
            if border:
                cv2.rectangle(sk, (0, 0), (sk.shape[1] - 1, sk.shape[0] - 1), border, 5)
            cells.append(np.concatenate([vk, sk], axis=1))
        if cells:
            rows_img.append(np.concatenate(cells, axis=1))
    if not rows_img:
        raise RuntimeError("no highlighted frames to draw")
    sheet = np.concatenate(rows_img, axis=0)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    return out


def _fit_tile(img: np.ndarray, h: int) -> np.ndarray:
    import cv2

    ih, iw = img.shape[:2]
    s = h / max(ih, 1)
    return cv2.resize(img, (max(1, int(iw * s)), h), interpolation=cv2.INTER_AREA)


def _text2(img: np.ndarray, text: str, org: tuple[int, int], scale: float) -> None:
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)


def _kp_path_for(run: dict):
    p = Path(run["bvh"]).with_suffix(".kp2d.npz")
    if not p.is_file():
        return None
    try:
        z = np.load(p)
        return z["kp"], z["conf"]
    except Exception:  # noqa: BLE001
        return None


def _draw_skeleton_tile(points: np.ndarray, joints: list[str], parents: list[int],
                        shape: tuple[int, int], focus: tuple[str, ...] = ()) -> np.ndarray:
    """Draw a 3D skeleton (metres, y-up world axes; x right, y up, z towards
    the viewer) projected orthographically as (x, -y), scaled to the tile.
    Joints named in `focus` are marked larger so a bad bone is easy to spot."""
    import cv2

    h, w = shape
    img = np.full((h, w, 3), 28, np.uint8)
    p = np.asarray(points, dtype=float)
    lo = p[:, :2].min(axis=0)
    hi = p[:, :2].max(axis=0)
    span = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), 0.3)
    sc = 0.8 * min(w, h) / span
    cx = 0.5 * (lo[0] + hi[0])
    cy = 0.5 * (lo[1] + hi[1])

    def xy(k: int) -> tuple[int, int]:
        return (int(w / 2 + (p[k, 0] - cx) * sc), int(h / 2 - (p[k, 1] - cy) * sc))

    for j in range(1, len(joints)):
        par = parents[j]
        if par < 0:
            continue
        cv2.line(img, xy(par), xy(j), (240, 156, 79), 3, cv2.LINE_AA)
    for k in range(len(joints)):
        cv2.circle(img, xy(k), 4, (90, 90, 224), -1, cv2.LINE_AA)
    for k, nm in enumerate(joints):
        if nm in focus:
            cv2.circle(img, xy(k), 6, (60, 200, 255), -1, cv2.LINE_AA)
    cv2.putText(img, "BVH FK: x right, y up", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (170, 170, 170), 1, cv2.LINE_AA)
    return img


def parse_bvh_text(text: str) -> dict:
    """parse_bvh for BVH text already in memory."""
    import tempfile

    from .export.bvh import parse_bvh

    with tempfile.NamedTemporaryFile("w", suffix=".bvh", delete=False, encoding="utf-8") as fh:
        fh.write(text)
        name = fh.name
    try:
        return parse_bvh(name)
    finally:
        Path(name).unlink(missing_ok=True)


def highlight_pick(runs: list[dict], top: int = 4) -> dict[str, list[int]]:
    """Frames to show per backend in the worst-frame sheet: the worst `top`
    bone-length outlier frames and the worst `top` rotation-step frames
    (interleaved, without duplicates)."""
    out: dict[str, list[int]] = {}
    for r in runs:
        m = r["metrics"]
        bl = [int(x["frame"]) for x in (m.get("bone_length_worst_frames") or [])[:top]]
        rot = [int(x["frame"]) for x in (m.get("rotation_worst_frames") or [])[:top]]
        seq: list[int] = []
        for i in range(top):
            for src in (bl, rot):
                if i < len(src) and src[i] not in seq:
                    seq.append(src[i])
        out[r["name"]] = seq
    return out


def write_worst_preview(video: str | Path, cfg: dict, rows: list, out_mp4: str | Path,
                        context: int = 21, max_clips: int = 12) -> Path:
    """Side-by-side MP4 preview of the worst frames on the real clip.

    `rows` is a list of CompareRow (from compare_clip with keep_dir).  For
    each backend the worst bone-length-outlier frames and worst rotation-step
    frames are collected (`highlight_pick`, up to 10 each), a clip of
    `context` frames on each side is played for every highlighted frame
    (clips play in time order, the timeline jumps over gaps), and every
    rendered frame shows the SAME source video frame in all columns:

        [ source video | backend A: keypoints over video + BVH skeleton +
          backend B: keypoints over video + BVH skeleton ]

    The playing column is full brightness, the other backend is dimmed at
    the highlight frame (same frame, both backends).  The highlight frame is
    framed in orange and labelled with the reason (bone outliers % joints /
    rotation step deg joint).  Text on the video lists the highlight.  For
    the morph: compare the skeleton shapes between the two backend columns at
    the same frame."""
    import cv2

    from .compare import _draw_skeleton_tile, _fit_tile, _kp_path_for, _text2, highlight_pick
    from .cli import fit_offsets_parents
    from .export.bvh import fk_from_parsed
    from .gui.preview import draw_keypoints
    from .io import video_reader

    runs = [{"name": r.backend, "bvh": r.metrics.get("bvh"),
             "kp2d": r.metrics.get("kp2d"), "metrics": r.metrics} for r in rows]
    picks = highlight_pick(runs, top=10)
    # time-ordered clip list: (run index, highlight frame, start, end)
    clips = []
    for ri, r in enumerate(runs):
        # a backend's worst rotation step AND bone outlier often land on the
        # same frame: keep one clip per frame, attribute it to the backend
        # with the larger metric there
        for f in picks[r["name"]]:
            clips.append((f, ri))
    clips.sort()
    # de-duplicate frames: keep the first backend for the frame
    seen = set()
    uniq = []
    for f, ri in clips:
        if f in seen:
            continue
        seen.add(f)
        uniq.append((f, ri))
    clips = uniq
    n_frames = int(runs[0]["metrics"].get("frames", 0))
    timeline = []
    t_cur = 0
    for f, ri in clips:
        a = max(0, f - context)
        b = min(n_frames - 1, f + context)
        if b <= a:
            continue
        # start right after the previous clip or `context` before the frame
        a = max(a, min(t_cur, b - 1))
        timeline.append((f, ri, a, b))
        t_cur = b
    need = sorted({t for _, _, a, b in timeline for t in range(a, b + 1)})
    frames: dict[int, np.ndarray] = {}
    for i, fr in enumerate(video_reader.iter_frames(
            str(video), max_side=cfg["video"].get("max_side", 960),
            target_fps=cfg["video"].get("constant_fps"))):
        if i in frames or (need and need[0] <= i <= need[-1]):
            frames[i] = fr.image.copy()
        if need and i >= need[-1]:
            break
    fk = []
    kps = []
    for r in runs:
        d = parse_bvh_text(Path(r["bvh"]).read_text(encoding="utf-8"))
        fk.append(fk_from_parsed(d))
        kps.append(_kp_path_for(r))
    joints = list(cfg["skeleton"]["joints"])
    parents = fit_offsets_parents(cfg, joints)
    focus = ("l_heel", "l_toe", "r_heel", "r_toe", "l_elbow", "l_wrist", "r_elbow", "r_wrist",
             "l_knee", "r_knee", "l_ankle", "r_ankle", "hand_l", "hand_r")
    fps = float(runs[0]["metrics"].get("fps", 30.0))
    sample = frames[min(need)] if need else next(iter(frames.values()))
    tile_w, vh = _fit_tile(sample, 360).shape[1], 360
    sw = (vh, int(vh * 0.8))
    W = tile_w + len(runs) * (tile_w + sw[1])
    out = Path(out_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    from .io.video_writer import Mp4Writer

    # H.264 yuv420p (even dims enforced by the writer) with faststart, so the
    # clip plays in common players; falls back to mp4v when ffmpeg is absent
    writer = Mp4Writer(out, fps, (W, vh + 30), crf=23, preset="veryfast")
    m_prev = 0
    try:
        for ci, (f, ri, a, b) in enumerate(timeline):
            for t in range(a, b + 1):
                raw = frames.get(t)
                if raw is None:
                    continue
                v = _fit_tile(raw, 360)
                cols = [v]
                m = runs[ri]["metrics"]
                bl = {int(x["frame"]): x for x in (m.get("bone_length_worst_frames") or [])[:10]}
                rt = {int(x["frame"]): x for x in (m.get("rotation_worst_frames") or [])[:10]}
                for k, r in enumerate(runs):
                    kp = kps[k]
                    vk = draw_keypoints(v, kp[0][t] if kp and t < len(kp[0]) else None,
                                        kp[1][t] if kp and t < len(kp[1]) else None)
                    sk = _draw_skeleton_tile(fk[k][min(t, len(fk[k]) - 1)], joints, parents, sw, focus)
                    cell = np.concatenate([vk, sk], axis=1)
                    if k != ri:
                        cell = (cell.astype(np.float32) * 0.4).astype(np.uint8)
                    if t == f and k == ri:
                        cv2.rectangle(cell, (0, 0), (cell.shape[1] - 1, cell.shape[0] - 1),
                                      (0, 165, 255), 4)
                    label = r["name"] + ("  [playing]" if k == ri else "  [same frame]")
                    _text2(cell, label, (8, 20), 0.5)
                    if t == f and k == ri:
                        yy = 44
                        if f in bl:
                            _text2(cell, f"bone outliers: {bl[f]['max_dev'] * 100:.0f}% "
                                         f"({', '.join(bl[f]['joints'][:3])})", (8, yy), 0.45)
                            yy += 20
                        if f in rt:
                            _text2(cell, f"rotation step: {rt[f]['deg']:.1f} deg at {rt[f]['joint']}",
                                   (8, yy), 0.45)
                            yy += 20
                    cols.append(cell)
                row = np.concatenate(cols, axis=1)
                banner = np.zeros((30, row.shape[1], 3), np.uint8)
                _text2(banner, f"frame {t}  ({t / fps:.2f} s)   clip {ci + 1}/{len(timeline)}   "
                               f"highlight: {runs[ri]['name']} frame {f}", (10, 21), 0.55)
                row = np.concatenate([banner, row], axis=0)
                if t == f:  # hold the highlight frame 3x
                    for _ in range(3):
                        writer.write(row)
                else:
                    writer.write(row)
    finally:
        writer.release()
    return out


def cmd_compare(args) -> int:
    from .config import load_config
    from .export.bvh import parse_bvh

    cfg_path = args.config
    video = Path(args.video)
    if not video.is_file():
        print(f"error: video file not found: {video}", file=sys.stderr)
        return 2
    backends = args.backends.split(",") if args.backends else list(BACKENDS)
    try:
        rows = compare_clip(video, cfg_path, tuple(backends), keep_dir=args.keep)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = format_report(rows, str(video))
    out = Path(args.out) if args.out else Path("compare_report.md")
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {out}")
    if args.json:
        Path(args.json).write_text(
            json.dumps([{"backend": r.backend, "metrics": r.metrics} for r in rows], indent=2),
            encoding="utf-8")
    if args.sheet:
        from .cli import fit_offsets_parents  # noqa: F401

        cfg = load_config(cfg_path)
        runs = [{"name": r.backend, "bvh": r.metrics["bvh"], "metrics": r.metrics} for r in rows]
        p = write_sheet(video, cfg, runs, args.sheet)
        print(f"Wrote {p}")
    if args.preview:
        cfg = load_config(cfg_path)
        p = write_worst_preview(video, cfg, rows, args.preview)
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(prog="mocap.compare")
    ap.add_argument("video")
    ap.add_argument("--backend", dest="backend", default=None)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--backends", default=None)
    ap.add_argument("--keep", default=None)
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--preview", default=None)
    a = ap.parse_args()
    if a.worker:
        raise SystemExit(_run_backend_worker(a.video, a.config, a.backend, a.out))
    raise SystemExit(cmd_compare(a))
