"""Score the *dynamic* hand segments of the controlled gesture clip: slow wrist
rotation (palm up -> palm down), fingers pointing at the camera, and hands
crossing.  These are not finger-state gestures, so they are scored from the
hand diagnostics (`mocap/hand_diag.py`, same numbers as `mocap hands-diag`):

  wrist_rotation      twist range, twist wrap flips, palm sign flips, max wrist step
  fingers_at_camera   foreshortened frames, finger step on those frames, bend-plane
                      flips, curl plausibility (state), detection rate
  hands_crossing      detection rate per side, max wrist step, jumps

Usage (PowerShell):
  python scripts/validate_hands_dynamics.py --labels docs/validation_labels_hands_gestures.json --out validation_out
  python scripts/validate_hands_dynamics.py --labels ... --from-npz validation_out/hands_gestures.npz
  python scripts/validate_hands_dynamics.py --labels ... --from-capture tmp/ab/hands_after_dance_street.npz

The clip is one person, one camera, single-camera 3D; results are agreement
with YOUR timestamps, not accuracy against ground truth.  The capture npz is
the one written by `mocap hands-diag <video> --save-npz out.npz`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _seg_frames(fps: float, n: int, a_s: float, b_s: float) -> tuple[int, int]:
    a = min(max(n - 1, 0), max(0, int(round(float(a_s) * fps))))
    b = min(n, int(round(float(b_s) * fps)))
    if b <= a:
        b = min(n, a + 1)
    return a, b


def capture_for_clip(clip: Path, out_dir: Path) -> dict:
    """Run the pipeline with hands forced on and return the capture dict (the
    same arrays `mocap hands-diag --save-npz` stores)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mocap.config import load_config
    from mocap.pipeline import export_bvh, run_pipeline

    cfg = load_config()
    cfg["tracking"]["hands"]["enabled"] = True
    res = run_pipeline(clip, cfg)
    export_bvh(res, cfg, out_dir / (clip.stem + ".bvh"))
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
    return arr


def score_events(diag: dict, labels: dict, fps: float) -> list[dict]:
    rows = []
    for ev in labels.get("events", []):
        kind = str(ev.get("kind", ""))
        side = str(ev.get("side", "r"))
        sides = ("l", "r") if side == "both" else (side,)
        row = {"kind": kind, "name": ev.get("name", ""), "side": side,
               "start_s": ev.get("start_s"), "end_s": ev.get("end_s"), "expect": ev.get("expect", ""),
               "sides": {}}
        for sd in sides:
            d = diag[sd]
            n = int(d["n_frames"])
            a, b = _seg_frames(fps, n, ev.get("start_s", 0.0), ev.get("end_s", 0.0))
            sl = slice(a, b)
            st = np.asarray(d["state"])[sl]
            active = np.isin(st, (1, 2, 3, 4))
            det = np.asarray(d["detected"])[sl].astype(bool)
            ratio = np.asarray(d["foreshorten"])[sl]
            fore = active & (ratio < 0.45)
            tw = np.asarray(d["twist_deg"])[sl]
            sm = d["summary"]
            row["sides"][sd] = {
                "frames": int(b - a),
                "detected_frames": int(det.sum()),
                "detection_rate": round(float(det.mean()), 3) if det.size else None,
                "active_frames": int(active.sum()),
                "twist_min_deg": round(float(tw[active].min()), 1) if active.any() else None,
                "twist_max_deg": round(float(tw[active].max()), 1) if active.any() else None,
                "twist_range_deg": (round(float(tw[active].max() - tw[active].min()), 1)
                                    if active.any() else None),
                "twist_wrap_flips": int(sum(1 for t in sm["twist_wrap_flip_frames"] if a <= t < b)),
                "palm_sign_flips": int(sum(1 for t in sm["palm_sign_flip_frames"] if a <= t < b)),
                "wrist_step_max_deg": (round(float(np.asarray(d["wrist_step_deg"])[sl][active].max()), 1)
                                       if active.any() else None),
                "finger_step_max_deg": (round(float(np.asarray(d["finger_step_deg"])[sl][active].max()), 1)
                                        if active.any() else None),
                "foreshortened_frames": int(fore.sum()),
                "finger_step_max_foreshortened_deg": (round(float(np.asarray(d["finger_step_deg"])[sl][fore].max()), 1)
                                                     if fore.any() else None),
                "foreshorten_min": round(float(ratio[active].min()), 2) if active.any() else None,
                "bend_flips": int(sm["bend_flips"]),
                "bend_flips_foreshortened": int(sm["bend_flips_foreshortened"]),
                "flicker_deg": round(float(sm["flicker_deg"]), 2),
                "scores": (round(float(np.asarray(d["score"])[sl][det].mean()), 3) if det.any() else None),
            }
        rows.append(row)
    return rows


def write_report(rows: list[dict], labels: dict, out_dir: Path) -> Path:
    lines = ["# Hand dynamics validation (agreement with labelled segments)", "",
             f"Clip: `{labels.get('clip', '')}`  ",
             "Single camera, single person. Numbers are agreement with the supplied "
             "timestamps and diagnostics of the fitted output; NOT accuracy against ground truth.",
             ""]
    for r in rows:
        lines.append(f"## {r['kind']} — {r['name']} ({r['start_s']}–{r['end_s']} s)")
        if r.get("expect"):
            lines.append(f"Expectation: {r['expect']}")
        lines.append("")
        lines.append("| side | det rate | active | twist range (deg) | twist flips | palm sign flips | wrist step max | finger step max | fore frames | fore finger step max | bend flips | flicker |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for sd, v in r["sides"].items():
            lines.append(
                f"| {sd} | {v['detection_rate']} ({v['detected_frames']}/{v['frames']}) | {v['active_frames']} | "
                f"{v['twist_min_deg']}..{v['twist_max_deg']} | {v['twist_wrap_flips']} | {v['palm_sign_flips']} | "
                f"{v['wrist_step_max_deg']} | {v['finger_step_max_deg']} | {v['foreshortened_frames']} | "
                f"{v['finger_step_max_foreshortened_deg']} | {v['bend_flips']} ({v['bend_flips_foreshortened']} fore) | "
                f"{v['flicker_deg']} |")
        lines.append("")
    out = out_dir / "hands_dynamics_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score hand dynamic segments (wrist rotation, fingers at camera, crossing)")
    ap.add_argument("--labels", default="docs/validation_labels_hands_gestures.json")
    ap.add_argument("--from-npz", help="saved capture npz (skip running the video)")
    ap.add_argument("--from-capture", help="alias of --from-npz")
    ap.add_argument("--clip", help="video path (default: labels['clip'])")
    ap.add_argument("--out", default="validation_out")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    src = args.from_npz or args.from_capture
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mocap.hand_diag import diagnose_capture, plot_capture, report_json

    if src:
        arr = np.load(src)
        stem = Path(src).stem
        fps = float(arr["fps"]) if "fps" in arr else 30.0
    else:
        clip = Path(args.clip or labels.get("clip", "samples/real/hands_gestures.mp4"))
        if not clip.is_file():
            print(f"clip not found: {clip}. Record the clip and put it there, or pass --from-capture <npz>.")
            return 2
        print(f"running hands on {clip} ...", flush=True)
        arr = capture_for_clip(clip, out_dir)
        np.savez_compressed(out_dir / (clip.stem + ".npz"), **arr)
        stem = clip.stem
        fps = float(arr["fps"])
    diag = diagnose_capture(arr, {})
    plot_capture(diag, out_dir / "hands_diag", stem=stem, fps=fps)
    (out_dir / "hands_diag" / f"{stem}_diag.json").write_text(
        json.dumps(report_json(diag), indent=1), encoding="utf-8")
    rows = score_events(diag, labels, fps)
    rep = {"clip": labels.get("clip"), "source": str(src or args.clip),
           "note": labels.get("_comment", ""), "events": rows}
    (out_dir / "hands_dynamics.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    md = write_report(rows, labels, out_dir)
    for r in rows:
        for sd, v in r["sides"].items():
            print(f"{r['kind']:17s} {sd}: det {v['detection_rate']} twist {v['twist_min_deg']}..{v['twist_max_deg']} "
                  f"flips {v['twist_wrap_flips']} wrist_step {v['wrist_step_max_deg']} "
                  f"finger_step {v['finger_step_max_deg']} fore {v['foreshortened_frames']} "
                  f"fore_step {v['finger_step_max_foreshortened_deg']} bend_flips {v['bend_flips']}")
    print("wrote", md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
