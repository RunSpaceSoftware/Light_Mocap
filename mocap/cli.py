"""Command line entry point: `mocap run`, `mocap bench`."""
from __future__ import annotations

import argparse
import sys

import time
from pathlib import Path

import numpy as np

from . import __version__
from .config import load_config, resolve
from .errors import MocapError


def _make_progress(enabled: bool):
    state = {"last": 0.0}

    def report(done: int, total: int | None) -> None:
        now = time.monotonic()
        if total and (done == 1 or done == total or now - state["last"] >= 0.25):
            state["last"] = now
            sys.stderr.write(f"\r  pose {done}/{total} frames")
            sys.stderr.flush()

    return report if enabled else None


def _parse_person(text: str | None):
    """'x,y' (display video pixels) -> (x, y) or None."""
    if not text:
        return None
    try:
        parts = [float(v) for v in str(text).replace(";", ",").split(",")]
    except ValueError as exc:
        raise ValueError(f"--person expects x,y in pixels, got '{text}'") from exc
    if len(parts) != 2:
        raise ValueError(f"--person expects x,y in pixels, got '{text}'")
    return (parts[0], parts[1])


def cmd_run(args) -> int:
    from .pipeline import export_bvh, run_pipeline

    cfg = load_config(args.config)
    if getattr(args, "calibration", None):
        from .calibration import apply_profile, load_profile
        apply_profile(cfg, load_profile(args.calibration))
    src = Path(args.video)
    if not src.is_file():
        print(f"error: video file not found: {src}", file=sys.stderr)
        return 2
    try:
        person = _parse_person(getattr(args, "person", None))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "gltf", False):
        cfg.setdefault("output", {}).setdefault("gltf", {})["enabled"] = True
    if getattr(args, "hands", None) is not None:
        cfg.setdefault("tracking", {}).setdefault("hands", {})["enabled"] = bool(args.hands)
    if getattr(args, "fingers", None) is not None:
        cfg.setdefault("tracking", {}).setdefault("hands", {})["fingers"] = bool(args.fingers)
    if getattr(args, "depth_fusion", None) is not None:
        cfg.setdefault("skeleton", {}).setdefault("depth_fusion", {})["enabled"] = \
            bool(args.depth_fusion)
    out = Path(args.out) if args.out else src.with_suffix(".bvh")
    t0 = time.perf_counter()
    progress = _make_progress(sys.stderr.isatty())
    result = run_pipeline(src, cfg, progress=progress, person=person,
                          backend_name=getattr(args, 'backend', None))
    if progress:
        sys.stderr.write("\n")
    export_bvh(result, cfg, out)
    dt = time.perf_counter() - t0
    print(f"Wrote {out}  ({result.n_frames} frames, {result.fps:.0f} fps, "
          f"person in {result.detected_frames}/{result.n_frames} frames)")
    fit = result.fit
    if fit is not None:
        print(f"Fit: FK round-trip error {fit.fit_error_cm:.2f} cm mean, "
              f"stretch ratio {fit.stretch_ratio:.3f} (1.000 = no stretch)")
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"Time {dt:.1f}s for {result.duration:.1f}s of video  "
          f"({dt / max(result.duration, 1e-6):.2f}x realtime), peak RAM {result.peak_mb:.0f} MB")
    return 0


def cmd_people(args) -> int:
    """List the people detected on one frame (for `--person x,y` and the GUI)."""
    import json

    from .pipeline import detect_people

    cfg = load_config(args.config)
    src = Path(args.video)
    if not src.is_file():
        print(f"error: video file not found: {src}", file=sys.stderr)
        return 2
    rep = detect_people(cfg, src, frame=int(getattr(args, "frame", 0) or 0))
    cands = rep["candidates"]
    vw, vh = rep["video_size"]
    print(f"{src.name}: frame {rep['frame']} ({vw}x{vh}, analysis {rep['analysis_size'][0]}x"
          f"{rep['analysis_size'][1]}), backend {rep['backend']}: {len(cands)} person(s)")
    for i, c in enumerate(cands):
        cx, cy = c["center_display"]
        b = c["box_display"]
        print(f"  person {i + 1}: centre {cx:.0f},{cy:.0f}  box {b[0]:.0f},{b[1]:.0f} - {b[2]:.0f},{b[3]:.0f}"
              f"  score {c.get('score', 0)}")
    if cands:
        print("Track one with:  mocap run <video> --person x,y   (display video pixels)")
    if getattr(args, "json", None):
        Path(args.json).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


def cmd_bench(args) -> int:
    from .pipeline import run_pipeline
    from .real_clips import startup_check
    from .runtime import memory

    cfg = load_config(args.config)
    src = Path(args.video)
    if not src.is_file():
        print(f"error: video file not found: {src}", file=sys.stderr)
        return 2
    _dir, _clips, msg = startup_check(cfg)
    if _clips:
        print(f"Real clips: {msg}")
    else:
        print(f"warning: {msg}", file=sys.stderr)
    t0 = time.perf_counter()
    result = run_pipeline(src, cfg)
    wall = time.perf_counter() - t0
    st = result.stage_times
    n = max(result.n_frames, 1)
    rows = [
        ("wall", wall),
        ("model load", st.model_load),
        ("stream loop", st.total),
        ("  pose", st.pose),
        ("  decode wait", st.decode_wait),
        ("  other", st.other),
    ]
    print(f"\nBenchmark: {src.name}")
    print(f"  {result.width}x{result.height} @ {result.fps:.0f} fps, {result.n_frames} frames "
          f"({result.duration:.1f}s), backend={cfg['pose2d']['backend']}, "
          f"threads={cfg['bench'].get('threads', 4)}")
    print(f"  {'stage':<14}{'sec':>9}{'ms/frame':>11}{'x realtime':>12}")
    for name, sec in rows:
        rate = sec / result.duration if result.duration > 0 else 0.0
        print(f"  {name:<14}{sec:>9.3f}{1000 * sec / n:>11.2f}{rate:>11.2f}x")
    print(f"  {'pose FPS':<14}{n / max(st.pose, 1e-6):>9.1f}")
    print(f"  {'peak RAM':<14}{max(result.peak_mb, memory.current_mb()):>9.0f} MB")
    for w in result.warnings:
        print(f"  warning: {w}")
    return 0


def cmd_preview(args) -> int:
    """Render video | fitted skeleton side by side (Gate 1 check)."""
    from .io import video_reader
    from .preview import render_preview
    from .pipeline import export_bvh, run_pipeline

    cfg = load_config(args.config)
    if getattr(args, "hands", None) is not None:
        cfg.setdefault("tracking", {}).setdefault("hands", {})["enabled"] = bool(args.hands)
    if getattr(args, "fingers", None) is not None:
        cfg.setdefault("tracking", {}).setdefault("hands", {})["fingers"] = bool(args.fingers)
    src = Path(args.video)
    if not src.is_file():
        print(f"error: video file not found: {src}", file=sys.stderr)
        return 2
    result = run_pipeline(src, cfg)
    bvh_tmp = Path(args.bvh) if args.bvh else src.with_suffix(".bvh")
    export_bvh(result, cfg, bvh_tmp)
    fit = result.fit
    frames = [fr.image for fr in video_reader.iter_frames(
        str(src), max_side=cfg["video"].get("max_side", 960),
        target_fps=cfg["video"].get("constant_fps"))]
    # draw the fitted positions from the BVH convention (FK, root-inclusive)
    joints = list(cfg["skeleton"]["joints"])
    parents = list(fit_offsets_parents(cfg, joints))
    pos = fit.positions  # (T, J, 3) world axes, already includes root path
    out = render_preview(frames, pos, joints, parents, args.out or "preview.mp4",
                         fps=float(result.fps), max_frames=args.max_frames)
    print(f"Wrote {out}  ({min(len(frames), len(pos))} frames)")
    if fit is not None:
        print(f"Fit: FK round-trip error {fit.fit_error_cm:.2f} cm mean, stretch {fit.stretch_ratio:.3f}")
    return 0


def fit_offsets_parents(cfg: dict, joints: list[str]) -> list[int]:
    skel = cfg["skeleton"]
    return [joints.index(skel["parents"][j]) if skel["parents"][j] != -1 else -1 for j in joints]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mocap", description="Offline markerless motion capture")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="process a video and write a BVH")
    run.add_argument("video")
    run.add_argument("-o", "--out", help="output BVH path (default: next to the video)")
    run.add_argument("--person", help="track the person at x,y (display video pixels, e.g. --person 420,310); "
                                      "default: the largest person on the first frame (mocap people <video> lists them)")
    run.add_argument("--gltf", action="store_true",
                     help="also write .glb (skeleton + face morph targets) and .retarget.json")
    run.add_argument("--config", help="config.yaml path")
    run.add_argument("--backend", help="pose backend override: mediapipe | rtmpose | rtmw | instanthmr")
    run.add_argument("--calibration", help="calibration profile JSON (mocap calibrate); "
                                           "true height/bone lengths/finger size for this person")
    run.add_argument("--hands", action=argparse.BooleanOptionalAction, default=None,
                     help="hand palm-orientation tracking on/off (default: tracking.hands.enabled in config)")
    run.add_argument("--fingers", action=argparse.BooleanOptionalAction, default=None,
                     help="tracked fingers on/off (default off: relaxed fingers follow the palm; "
                          "tracked fingers need hands large in frame)")
    run.add_argument("--depth-fusion", action=argparse.BooleanOptionalAction, default=None,
                     help="arm depth fusion on/off (default: skeleton.depth_fusion.enabled; "
                          "2D foreshortening fused into elbow/wrist depth)")
    run.set_defaults(func=cmd_run)

    ppl = sub.add_parser("people", help="list the people detected on one frame (x,y for --person)")
    ppl.add_argument("video")
    ppl.add_argument("--frame", type=int, default=0, help="frame index (default 0)")
    ppl.add_argument("--config", help="config.yaml path")
    ppl.add_argument("--json", help="write the candidates as JSON here")
    ppl.set_defaults(func=cmd_people)

    bench = sub.add_parser("bench", help="time each stage and report peak RAM")
    bench.add_argument("video")
    bench.add_argument("--config", help="config.yaml path")
    bench.set_defaults(func=cmd_bench)

    prev = sub.add_parser("preview", help="render video | skeleton side-by-side MP4")
    prev.add_argument("video")
    prev.add_argument("-o", "--out", help="output MP4 path (default: preview.mp4)")
    prev.add_argument("--bvh", help="also write the BVH here")
    prev.add_argument("--max-frames", type=int, default=240)
    prev.add_argument("--config", help="config.yaml path")
    prev.add_argument("--hands", action=argparse.BooleanOptionalAction, default=None,
                     help="hand palm-orientation tracking on/off (default: tracking.hands.enabled in config)")
    prev.add_argument("--fingers", action=argparse.BooleanOptionalAction, default=None,
                     help="tracked fingers on/off (default off: relaxed fingers follow the palm; "
                          "tracked fingers need hands large in frame)")
    prev.set_defaults(func=cmd_preview)

    cmp_ = sub.add_parser("compare", help="run two backends on one clip and write a comparison report")
    cmp_.add_argument("video")
    cmp_.add_argument("-o", "--out", default="compare_report.md", help="report path (markdown)")
    cmp_.add_argument("--json", help="also write raw metrics as JSON here")
    cmp_.add_argument("--backends", help="comma-separated backends (default: mediapipe,rtmpose_lifter)")
    cmp_.add_argument("--keep", help="folder to keep each backend's BVH and 2D keypoints in "
                                     "(needed by --sheet / --preview)")
    cmp_.add_argument("--sheet", help="also write a PNG sheet of the worst frames per backend")
    cmp_.add_argument("--preview", help="also write a side-by-side MP4 of the worst frames "
                                        "(same video frame, both backends, highlight marked)")
    cmp_.add_argument("--config", help="config.yaml path")
    cmp_.set_defaults(func=_cmd_compare)

    gb = sub.add_parser("gui-bench", help="per-frame cost of the GUI preview pipeline (ms)")
    gb.add_argument("video")
    gb.add_argument("--bvh", help="BVH to play back (default: next to the video)")
    gb.add_argument("--frames", type=int, default=60, help="frames to time (default 60)")
    gb.add_argument("--size", default="1366x768", help="window size WxH (default 1366x768)")
    gb.add_argument("--smooth", action="store_true", help="measure the paused (smooth) scale mode")
    gb.add_argument("--backends", help="comma-separated compare backends")
    gb.add_argument("--json", help="also write the numbers as JSON here")
    gb.set_defaults(func=cmd_gui_bench)

    cb = sub.add_parser("calibrate-bvh", help="write the calibration BVH set + expected positions")
    cb.add_argument("--out", default="tmp/calibration", help="output folder")
    cb.set_defaults(func=cmd_calibrate_bvh)

    cal = sub.add_parser("calibrate", help="one-time A-pose calibration: photo(s) or video + measurements (cm) -> profile JSON")
    cal.add_argument("inputs", nargs="*", help="A-pose photo(s) jpg/png/webp (1-3, medianed; "
                     "easy default) OR one A-pose video (docs/CALIBRATION.md); "
                     "omit with --measurements-only")
    cal.add_argument("--measurements-only", action="store_true",
                     help="interim profile from tape measurements alone, no A-pose "
                     "photo/video yet (widths/floor/torso stay clip-estimated)")
    cal.add_argument("--height-cm", type=float, required=True, help="standing height, floor to top of head")
    cal.add_argument("--arm-cm", type=float, required=True, help="shoulder joint to wrist, arm straight")
    cal.add_argument("--leg-cm", type=float, required=True, help="hip joint to ankle, leg straight")
    cal.add_argument("--finger-cm", type=float, required=True, help="middle finger, base knuckle to fingertip")
    cal.add_argument("--upper-arm-cm", type=float, help="shoulder to elbow (optional)")
    cal.add_argument("--forearm-cm", type=float, help="elbow to wrist (optional)")
    cal.add_argument("--thigh-cm", type=float, help="hip to knee (optional)")
    cal.add_argument("--shin-cm", type=float, help="knee to ankle (optional)")
    cal.add_argument("--hand-cm", type=float, help="wrist to middle fingertip (optional)")
    cal.add_argument("--name", default="", help="person name stored in the profile")
    cal.add_argument("-o", "--out", default="calibration_profile.json", help="profile JSON to write")
    cal.add_argument("--config", help="config.yaml path")
    cal.set_defaults(func=cmd_calibrate)

    chk = sub.add_parser("check-bvh", help="independent FK check of a BVH (second parser)")
    chk.add_argument("bvh")
    chk.add_argument("--expected", help="expected positions JSON (calibration_expected.json)")
    chk.add_argument("--second", help="second BVH; compare posed world positions")
    chk.add_argument("--json", help="write the report as JSON here")
    chk.set_defaults(func=cmd_check_bvh)

    hd = sub.add_parser("hands-diag", help="hand diagnostics: twist, palm sign, foreshortening, steps, plots, worst 20 frames")
    hd.add_argument("video", nargs="?", help="video clip (hands tracking forced on)")
    hd.add_argument("--from-npz", help="diagnose a saved capture npz (instead of running the video)")
    hd.add_argument("--out", default="validation_out/hands_diag", help="output folder")
    hd.add_argument("--config", help="config.yaml path")
    hd.add_argument("--jump-deg", type=float, default=20.0, help="rotation step (deg/frame) counted as a jump")
    hd.add_argument("--save-npz", help="also save the hand tracks + fitted skeleton to this npz")
    hd.set_defaults(func=cmd_hands_diag)

    sce = sub.add_parser("self-collision-check",
                         help="report capsule self-intersections of a BVH (before/after)")
    sce.add_argument("bvh")
    sce.add_argument("--resolved", help="also report a resolved BVH (frame0 offsets/euler)")
    sce.add_argument("--json", help="write the report as JSON here")
    sce.set_defaults(func=cmd_self_collision)
    return p


def cmd_hands_diag(args) -> int:
    """Per-frame hand diagnostics (wrist twist, palm sign, palm-to-camera angle,
    finger foreshortening, score/state, rotation steps), plots and worst-20
    frames."""
    import json as _json

    from .hand_diag import diagnose_capture, plot_capture, report_json

    out = Path(args.out or "validation_out/hands_diag")
    out.mkdir(parents=True, exist_ok=True)
    if args.from_npz:
        arr = np.load(args.from_npz)
        stem = Path(args.from_npz).stem
        fps = float(arr["fps"]) if "fps" in arr else 30.0
    else:
        if not args.video:
            raise MocapError("hands-diag needs a video or --from-npz <file>.npz")
        vid = Path(args.video)
        cfg = load_config(args.config) if args.config else load_config()
        cfg.setdefault("tracking", {}).setdefault("hands", {})["enabled"] = True
        from .pipeline import export_bvh, run_pipeline

        res = run_pipeline(vid, cfg)
        export_bvh(res, cfg, out / (vid.stem + ".bvh"))
        arr = {"fps": np.array(res.fps), "width": np.array(res.width), "height": np.array(res.height)}
        for side in ("l", "r"):
            tr = res.hand_tracks[side]
            for k in ("state", "detected", "score", "score_detected", "pts2d", "world_rel", "weight", "fist"):
                if k in tr:
                    arr[f"{side}_{k}"] = np.asarray(tr[k])
        arr["euler"] = np.asarray(res.fit.euler)
        arr["offsets"] = np.asarray(res.fit.offsets)
        arr["positions"] = np.asarray(res.fit.positions)
        arr["names"] = np.array(list(res.fit.hand_report.get("joints") or []))
        arr["parents"] = np.array(list(res.fit.hand_report.get("parents") or []))
        fps = float(res.fps)
        stem = vid.stem
        if args.save_npz:
            np.savez_compressed(args.save_npz, **arr)
            print(f"Saved capture {args.save_npz}")
        # extra report: hand fit fidelity and wrist clamp counts
        rep = res.hand_report or {}
        rep_path = out / f"{stem}_hand_report.json"
        rep_path.write_text(_json.dumps(rep, indent=1), encoding="utf-8")
    diag = diagnose_capture(arr, {}, jump_deg=float(args.jump_deg))
    plots = plot_capture(diag, out, stem=stem, fps=fps)
    js = report_json(diag)
    (out / f"{stem}_diag.json").write_text(_json.dumps(js, indent=1), encoding="utf-8")
    worst_path = out / f"{stem}_worst20.json"
    worst_path.write_text(_json.dumps({s: diag[s]["summary"]["worst20"] for s in ("l", "r")}, indent=1), encoding="utf-8")
    for side in ("l", "r"):
        sm = diag[side]["summary"]
        print(f"{stem} hand {side.upper()}: detected {sm['detected_frames']}/{diag[side]['n_frames']}, "
              f"twist wrap flips {sm['twist_wrap_flips']}, palm sign flips {sm['palm_sign_flips']}, "
              f"jump frames (>{sm['jump_deg']:.0f} deg) {sm['jump_frames']}, "
              f"max |twist| {sm['max_twist_abs_deg']:.1f} deg, "
              f"wrist step max {sm['wrist_step_max_deg']:.1f}, finger step max {sm['finger_step_max_deg']:.1f} deg, "
              f"flicker {sm['flicker_deg']:.2f} deg")
    print(f"Wrote {out}: plots {plots['l']}, {plots['r']}; diag JSON; worst 20 -> {worst_path}")
    return 0


def cmd_self_collision(args) -> int:
    """Report self-intersection statistics of a BVH's posed body joints (Y-up,
    metres) using the capsule proxy of `mocap.self_collision`.  With
    --resolved the second BVH is measured too (before/after)."""
    import json as _json

    from .export.bvh import fk_from_parsed, parse_bvh
    from .self_collision import _count_pen

    def measure(path):
        d = parse_bvh(path)
        pos = fk_from_parsed(d)
        names = [n.lower() for n in d["names"]]
        i = {n: k for k, n in enumerate(names)}
        need = ["pelvis", "spine", "thorax", "neck", "head", "l_shoulder", "l_elbow", "l_wrist",
                "r_shoulder", "r_elbow", "r_wrist", "l_hip", "l_knee", "l_ankle",
                "r_hip", "r_knee", "r_ankle"]
        if any(n not in i for n in need):
            raise MocapError(f"{path}: missing body joints for the self-collision check")
        return _count_pen(pos, i, 0.13, 0.11, 0.045, 0.07)

    rep = {"bvh": str(args.bvh), "before": measure(args.bvh)}
    if args.resolved:
        rep["resolved"] = str(args.resolved)
        rep["after"] = measure(args.resolved)
    print(f"Self-collision check {args.bvh}:")
    for tag in ("before", "after"):
        if tag in rep:
            b = rep[tag]
            print(f"  {tag:6s} frames with interpenetration {b['frames']}  "
                  f"pairs {b['by_category']}  min dist (m) {b['min_dist_m']}")
    if args.json:
        Path(args.json).write_text(_json.dumps(rep, indent=1), encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


def cmd_gui_bench(args) -> int:
    """Print ms per frame of the GUI preview pipeline (read, overlay, QImage,
    scale, 3D paint, total) for the single view and the compare view."""
    import json as _json

    from .gui.bench import print_bench, run_bench

    try:
        w, h = (int(x) for x in str(args.size).lower().split("x"))
    except ValueError:
        print(f"error: --size must look like 1366x768, got {args.size!r}", file=sys.stderr)
        return 2
    backends = tuple(x.strip() for x in args.backends.split(",")) if args.backends else None
    r = run_bench(args.video, bvh=args.bvh, frames=int(args.frames), size=(w, h),
                  backends=backends, smooth=bool(args.smooth))
    print_bench(r)
    if args.json:
        Path(args.json).write_text(_json.dumps(r, indent=2), encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


def _cmd_compare(args) -> int:
    from .compare import cmd_compare

    return cmd_compare(args)


def cmd_calibrate_bvh(args) -> int:
    """Write the calibration BVH set + expected world positions JSON."""
    from .calibrate import write_calibration

    out = Path(args.out or "tmp/calibration")
    s = write_calibration(out)
    print(f"Wrote calibration BVHs + expected positions to {out}")
    for name, c in s["cases"].items():
        print(f"  {name:<13} {c['frames']:>3} frames  {c['description']}")
        print(f"                BVH round-trip max |error| {c['roundtrip_max_abs_m']:.2e} m")
    print(f"  expected JSON: {out / 'calibration_expected.json'}")
    return 0


def cmd_calibrate(args) -> int:
    """One-time calibration: A-pose photo(s)/video + measurements -> profile."""
    from .calibration import (CalibrationError, build_measurements_only_profile,
                              build_profile, classify_inputs,
                              detect_apose_photos, save_profile)
    from .pipeline import run_pipeline

    cfg = load_config(args.config)
    meas = {k: getattr(args, k) for k in
            ("height_cm", "arm_cm", "leg_cm", "finger_cm", "upper_arm_cm",
             "forearm_cm", "thigh_cm", "shin_cm", "hand_cm")}
    if args.measurements_only:
        profile = build_measurements_only_profile(
            meas, name=args.name or "", cfg=cfg.get("calibration") or {})
        out = save_profile(profile, args.out)
        print(f"Wrote measurements-only calibration profile {out}")
        print("  interim: height/arm/leg/finger from tape; shoulder/hip widths, "
              "torso lengths and floor stay clip-estimated until an A-pose "
              "photo/video replaces this profile (docs/CALIBRATION.md)")
        print(f"Use it with:  mocap run <clip.mp4> --calibration {out}")
        return 0
    if not args.inputs:
        print("error: give A-pose photo(s) or one A-pose video, or "
              "--measurements-only for an interim profile from tape "
              "measurements alone", file=sys.stderr)
        return 2
    try:
        kind = classify_inputs(args.inputs)
    except CalibrationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    srcs = [Path(p) for p in args.inputs]
    for src in srcs:
        if not src.is_file():
            print(f"error: calibration file not found: {src}", file=sys.stderr)
            return 2
    # body pose only: hands/face add nothing to the profile and slow it down
    cfg.setdefault("tracking", {}).setdefault("hands", {})["enabled"] = False
    cfg["tracking"].setdefault("face", {})["enabled"] = False
    joints = list(cfg["skeleton"]["joints"])
    parents = fit_offsets_parents(cfg, joints)
    if kind in ("photo", "photos"):
        P, conf, kp2d, size = detect_apose_photos(srcs, cfg)
        profile = build_profile(
            P, joints, parents, meas, confidence=conf, keypoints2d=kp2d,
            image_size=size, name=args.name or "", source_type=kind,
            source_files=[s.name for s in srcs],
            cfg=cfg.get("calibration") or {})
    else:
        result = run_pipeline(srcs[0], cfg)
        profile = build_profile(
            result.positions3d, joints, parents, meas,
            confidence=result.confidence, keypoints2d=result.keypoints2d,
            image_size=(result.width, result.height),
            name=args.name or "", source_video=srcs[0].name,
            source_type="video", source_files=[srcs[0].name],
            cfg=cfg.get("calibration") or {})
    out = save_profile(profile, args.out)
    d, q = profile["derived"], profile["quality"]
    print(f"Wrote calibration profile {out}")
    print(f"  height {d['height_m'] * 100:.0f} cm, shoulder width {d['shoulder_width_m'] * 100:.1f} cm, "
          f"hip width {d['hip_width_m'] * 100:.1f} cm, pelvis height {d['pelvis_height_m'] * 100:.1f} cm")
    unit = "photos" if kind in ("photo", "photos") else "frames"
    print(f"  A-pose quality ({kind}): {q['good_frames']}/{q['frames']} good {unit}, "
          f"pose wander {q['median_joint_std_m'] * 100:.1f} cm")
    print(f"Use it with:  mocap run <clip.mp4> --calibration {out}")
    return 0


def cmd_check_bvh(args) -> int:
    """Independent FK check of a BVH (separate parser path, pure Python)."""
    from .export.independent_fk import check_bvh

    rep = check_bvh(args.bvh, expected=args.expected)
    print(f"BVH {args.bvh}: {rep['n_frames']} frames, {rep['n_joints']} joints, "
          f"order {rep['rot_order']}")
    if "expected_positions" in rep:
        print(f"  vs expected: max abs error {rep['expected_positions']['max_abs_m']:.3e} m "
              f"(n={rep['expected_positions']['frames_compared']} frames)")
    if "bvh2" in rep:
        print(f"  vs {rep['bvh2']}: max abs error {rep['vs_second']['max_abs_m']:.3e} m "
              f"({rep['vs_second']['frames_compared']} frames)")
    if rep.get("rest_state"):
        t = rep["rest_state"]
        print(f"  rest pose: l_elbow x {t['l_elbow_x']:+.3f}, r_elbow x {t['r_elbow_x']:+.3f} "
              f"(left mirror of right: {t['mirror_ok']}); arms horizontal: {t['arms_horizontal']}")
    if args.json:
        import json as _json
        Path(args.json).write_text(_json.dumps(rep, indent=1), encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except MocapError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except MemoryError:
        print("error: out of memory. Close other apps or lower video.max_side, then retry.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
