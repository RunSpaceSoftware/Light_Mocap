"""Validate hands gestures and face expressions on controlled clips.

Expected clips (put them in samples/real/):
  hands_gestures.mp4   open palm, fist, peace sign, thumbs up, counting 1-5, pointing
  face_expressions.mp4 mouth open, smile, blink, brows up, look left, look right

Usage:
  python scripts/validate_hands_face.py
  python scripts/validate_hands_face.py --labels docs/validation_labels_example.json
  python scripts/validate_hands_face.py --hands samples/real/hands_gestures.mp4 \
      --face samples/real/face_expressions.mp4 --out validation_out

Without --labels the script lists candidate gesture/expression segments from
the detections and writes preview sheets so you can confirm the timestamps;
re-run with a labels JSON containing confirmed start/end seconds.

Reported metrics (never called "accuracy" except agreement against labels):
  - hands: detection rate, per-finger flexion (bend degrees, chord ratio),
    extended/curled/partial state per finger, pattern agreement with the
    labelled gesture and a confusion-style table of predicted vs labelled
    gesture classes (agreement with labelled gestures).
  - face: jawOpen / mouthSmile / eyeBlink / browInnerUp (plus eye-gaze and
    head yaw for look left/right) responses per labelled segment against the
    timeline baseline, with a plot and a detectable / not-detectable call.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Expected finger states: E = extended, C = curled, * = either
TEMPLATES = {
    "open_palm": {"thumb": "E", "index": "E", "middle": "E", "ring": "E", "pinky": "E"},
    "fist": {"thumb": "*", "index": "C", "middle": "C", "ring": "C", "pinky": "C"},
    "peace": {"thumb": "*", "index": "E", "middle": "E", "ring": "C", "pinky": "C"},
    "thumbs_up": {"thumb": "E", "index": "C", "middle": "C", "ring": "C", "pinky": "C"},
    "pointing": {"thumb": "*", "index": "E", "middle": "C", "ring": "C", "pinky": "C"},
    "count_1": {"thumb": "*", "index": "E", "middle": "C", "ring": "C", "pinky": "C"},
    "count_2": {"thumb": "*", "index": "E", "middle": "E", "ring": "C", "pinky": "C"},
    "count_3": {"thumb": "*", "index": "E", "middle": "E", "ring": "E", "pinky": "C"},
    "count_4": {"thumb": "C", "index": "E", "middle": "E", "ring": "E", "pinky": "E"},
    "count_5": {"thumb": "E", "index": "E", "middle": "E", "ring": "E", "pinky": "E"},
}
# name aliases the user may write in labels
_ALIASES = {
    "open": "open_palm", "palm": "open_palm", "peace_sign": "peace", "victory": "peace",
    "thumb_up": "thumbs_up", "point": "pointing", "count1": "count_1",
    "count2": "count_2", "count3": "count_3", "count4": "count_4", "count5": "count_5",
    "counting_1": "count_1", "counting_2": "count_2", "counting_3": "count_3",
    "counting_4": "count_4", "counting_5": "count_5",
}
# Classifier priority when two templates have identical constraints
# (open_palm == count_5, pointing == count_1).
_PRIORITY = ("thumbs_up", "fist", "peace", "pointing", "count_1", "count_2",
             "count_3", "count_4", "open_palm", "count_5")
_STATE_WORD = {"E": "extended", "C": "curled"}

FACE_EXPR_ALIASES = {
    "mouth_open": "mouth_open", "jaw_open": "mouth_open", "jawopen": "mouth_open",
    "smile": "smile", "mouth_smile": "smile", "blink": "blink", "eye_blink": "blink",
    "brows_up": "brows_up", "brow_up": "brows_up", "browinnerup": "brows_up",
    "brows": "brows_up", "look_left": "look_left", "look_right": "look_right",
}


def norm_gesture(name: str) -> str:
    k = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    return _ALIASES.get(k, k)


def norm_expression(name: str) -> str:
    k = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    return FACE_EXPR_ALIASES.get(k, k)


def template_violations(states: dict, template: dict) -> tuple[int, int]:
    """(violations, specified fingers) for one frame's finger states."""
    bad = 0
    spec = 0
    for f in FINGERS:
        exp = template.get(f, "*")
        if exp == "*":
            continue
        spec += 1
        if states.get(f) != _STATE_WORD[exp]:
            bad += 1
    return bad, spec


def classify_gesture(states: dict) -> tuple[str, list[str]]:
    """Return (canonical label, all matching templates).  A frame matches a
    template when all its specified fingers are in the expected state; frames
    with partial/curled mismatches return ('unclear', [])."""
    matches = [name for name in _PRIORITY
               if template_violations(states, TEMPLATES[name])[0] == 0]
    if not matches:
        return "unclear", []
    for name in _PRIORITY:
        if name in matches:
            return name, matches
    return "unclear", []


# --------------------------------------------------------------- hands part
def eval_hands_clip(clip: str, labels: list[dict] | None, out_dir: Path,
                    preview_every: float = 0.75) -> dict:
    import cv2
    from mocap.config import load_config
    from mocap.pipeline import run_pipeline
    from mocap.tracking.hands import hand_curl_metrics

    cfg = load_config()
    cfg["video"]["constant_fps"] = 30
    cfg["tracking"]["hands"]["enabled"] = True
    cfg["tracking"]["hands"]["fingers"] = True
    cfg["tracking"]["face"]["enabled"] = False
    res = run_pipeline(clip, cfg)
    hcfg = cfg["tracking"]["hands"]
    n = res.n_frames
    fps = float(res.fps)
    out = {"clip": str(clip), "n_frames": int(n), "fps": fps,
           "hands_enabled": True, "labels_given": bool(labels),
           "detection": {}, "segments": [], "confusion": {}, "preview": None,
           "note": ("Agreement with labelled gestures is computed against the "
                    "timestamps you supplied; hand tracking is single-camera and "
                    "provisional.")}
    per_side = {}
    for side in ("l", "r"):
        tr = res.hand_tracks[side]
        det = tr["detected"].astype(bool)
        st_all = np.empty(n, dtype=object)
        metrics_all = [None] * n
        for t in range(n):
            st = {}
            if det[t]:
                m = hand_curl_metrics(tr["pts2d"][t], hcfg)
                st = {f: m["state"].get(f, "partial") for f in FINGERS}
                metrics_all[t] = m
            else:
                st = {f: "missing" for f in FINGERS}
            st_all[t] = st
        rep = res.hand_report.get(side, {})
        per_side[side] = {"det": det, "states": st_all, "metrics": metrics_all}
        out["detection"][side] = {
            "detected_frames": int(det.sum()),
            "detection_rate": round(float(det.mean()), 4),
            "non_real_share": round(1.0 - float(rep.get("states", {}).get("tracked", 0)) / max(n, 1), 4),
            "states": rep.get("states", {}),
            "fist_detected_frames": rep.get("fist_detected_frames"),
            "propagation": res.hand_report.get("propagation", {}).get("accepted"),
        }
    # auto-list proposed segments when no labels
    proposed = []
    frame_pred = ["unclear"] * n
    for t in range(n):
        best_side = "l" if per_side["l"]["det"][t] and (
            not per_side["r"]["det"][t]) else ("r" if per_side["r"]["det"][t] else None)
        if best_side is None:
            continue
        name, _m = classify_gesture(per_side[best_side]["states"][t])
        frame_pred[t] = name
    if not labels:
        i = 0
        while i < n:
            lab = frame_pred[i]
            j = i + 1
            while j < n and frame_pred[j] == lab:
                j += 1
            dur = (j - i) / fps
            if lab != "unclear" and dur >= 0.25:
                proposed.append({"gesture": lab, "start": round(i / fps, 2),
                                 "end": round(j / fps, 2),
                                 "duration_s": round(dur, 2), "auto": True})
            i = j
        labels_use = proposed
        out["proposed_segments"] = proposed
    else:
        labels_use = []
        for seg in labels:
            s = dict(seg)
            g = norm_gesture(s.get("gesture", s.get("label", "")))
            if g not in TEMPLATES:
                print(f"warning: unknown hand gesture label '{s.get('gesture')}' skipped")
                continue
            s["gesture"] = g
            labels_use.append(s)
        out["proposed_segments"] = proposed

    confusion = {lab: {} for lab in sorted({s["gesture"] for s in labels_use})}
    for seg in labels_use:
        g = seg["gesture"]
        t0 = float(seg.get("start_s", seg.get("start", 0.0)))
        t1 = float(seg.get("end_s", seg.get("end", t0 + 0.5)))
        a = max(0, int(round(t0 * fps)))
        b = min(n, int(round(t1 * fps)))
        if b <= a:
            b = min(n, a + 1)
        side = seg.get("side")
        if side not in ("l", "r"):
            det_l = float(per_side["l"]["det"][a:b].mean()) if b > a else 0.0
            det_r = float(per_side["r"]["det"][a:b].mean()) if b > a else 0.0
            side = "l" if det_l >= det_r else "r"
        ps = per_side[side]
        idx = [t for t in range(a, b) if ps["det"][t]]
        det_rate = len(idx) / max(b - a, 1)
        tpl = TEMPLATES[g]
        finger_stats = {}
        match_frames = 0
        pred_counts: dict[str, int] = {}
        for f in FINGERS:
            bends = [ps["metrics"][t]["bend_deg"][f] for t in idx]
            chords = [ps["metrics"][t]["chord"][f] for t in idx]
            states = [ps["states"][t][f] for t in idx]
            exp = tpl[f]
            agree = None if exp == "*" else (
                float(np.mean([s == _STATE_WORD[exp] for s in states])) if states else None)
            finger_stats[f] = {
                "mean_bend_deg": round(float(np.mean(bends)), 1) if bends else None,
                "sd_bend_deg": round(float(np.std(bends)), 1) if bends else None,
                "mean_chord_ratio": round(float(np.mean(chords)), 3) if chords else None,
                "extended_frac": round(float(np.mean([s == "extended" for s in states])), 3) if states else 0.0,
                "curled_frac": round(float(np.mean([s == "curled" for s in states])), 3) if states else 0.0,
                "partial_frac": round(float(np.mean([s == "partial" for s in states])), 3) if states else 0.0,
                "expected": {"E": "extended", "C": "curled"}.get(exp, "any"),
                "agreement": None if agree is None else round(agree, 3),
            }
        for t in idx:
            bad, _spec = template_violations(ps["states"][t], tpl)
            if bad == 0:
                match_frames += 1
            pred, _all = classify_gesture(ps["states"][t])
            pred_counts[pred] = pred_counts.get(pred, 0) + 1
            confusion.setdefault(g, {})
            confusion[g][pred] = confusion[g].get(pred, 0) + 1
        # all predictions including unclear for the table
        row = {
            "gesture": g,
            "side": side,
            "start_s": round(t0, 2), "end_s": round(t1, 2),
            "frames": int(b - a),
            "detected_frames": len(idx),
            "detection_rate": round(det_rate, 3),
            "finger_agreement": {f: finger_stats[f]["agreement"] for f in FINGERS},
            "pattern_match_rate": round(match_frames / max(len(idx), 1), 3) if idx else None,
            "fingers": finger_stats,
            "predicted_counts": pred_counts,
            "auto": bool(seg.get("auto", False)),
        }
        out["segments"].append(row)
    out["confusion"] = confusion
    out["confusion_note"] = ("rows = labelled gesture, columns = gesture classified from "
                             "finger states; open_palm and count_5 have identical finger "
                             "states, as do pointing and count_1, so those label pairs "
                             "cannot be separated from finger geometry alone.")
    # preview sheet with timestamps for confirmation
    try:
        preview = make_preview_sheet(clip, n, fps, labels_use, out_dir / "hands_preview.png",
                                     preview_every)
        out["preview"] = str(preview) if preview else None
    except Exception as exc:  # pragma: no cover - preview is best effort
        out["preview_error"] = str(exc)
    return out


def make_preview_sheet(clip: str, n: int, fps: float, segments: list[dict],
                       out_png: Path, every: float = 0.75):
    import cv2
    times = []
    for seg in segments:
        t0 = float(seg.get("start_s", seg.get("start", 0.0)))
        t1 = float(seg.get("end_s", seg.get("end", t0 + 0.2)))
        times.append(0.5 * (t0 + t1))
    if not segments:
        times = list(np.arange(0.0, n / fps, every))
    times = sorted(set(round(float(x), 2) for x in times))
    if not times:
        return None
    wanted = sorted(set(min(n - 1, max(0, int(round(t * fps)))) for t in times))
    cap = cv2.VideoCapture(str(clip))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    want_map: dict[int, list[int]] = {}
    for t in wanted:
        si = min(int(round((t / fps) * fps_src)),
                 max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1, 0))
        want_map.setdefault(si, []).append(t)
    frames: dict[int, np.ndarray] = {}
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i in want_map:
            for t in want_map[i]:
                frames[t] = img.copy()
        i += 1
    cap.release()
    if not frames:
        return None
    cell_w, cell_h = 220, 300
    cols = 4
    rows = (len(wanted) + cols - 1) // cols
    sheet = np.zeros((rows * cell_h, cols * cell_w, 3), np.uint8)
    for k, t in enumerate(wanted):
        img = frames.get(t)
        if img is None:
            continue
        h, w = img.shape[:2]
        sc = min(cell_w / w, (cell_h - 24) / h)
        rs = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        r, c = divmod(k, cols)
        y0, x0 = r * cell_h + 24, c * cell_w + (cell_w - rs.shape[1]) // 2
        sheet[y0:y0 + rs.shape[0], x0:x0 + rs.shape[1]] = rs
        cv2.putText(sheet, f"{t / fps:.2f}s (f{t})", (c * cell_w + 5, r * cell_h + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    return out_png


# ---------------------------------------------------------------- face part
def face_signals(face_tracks: dict) -> dict:
    bs = np.asarray(face_tracks.get("blendshapes"), dtype=np.float64)
    names = [str(x) for x in face_tracks.get("blendshape_names") or []]
    idx = {nm: i for i, nm in enumerate(names)}

    def col(name):
        return bs[:, idx[name]] if name in idx else np.zeros(bs.shape[0])

    sig = {
        "jawOpen": col("jawOpen"),
        "mouthSmile": 0.5 * (col("mouthSmileLeft") + col("mouthSmileRight")),
        "eyeBlink": 0.5 * (col("eyeBlinkLeft") + col("eyeBlinkRight")),
        "browInnerUp": col("browInnerUp"),
        "eyeLookLeft": 0.5 * (col("eyeLookOutLeft") + col("eyeLookInRight")),
        "eyeLookRight": 0.5 * (col("eyeLookInLeft") + col("eyeLookOutRight")),
        "yaw": np.asarray(face_tracks.get("yaw", np.zeros(bs.shape[0])), dtype=np.float64),
        "pitch": np.asarray(face_tracks.get("pitch", np.zeros(bs.shape[0])), dtype=np.float64),
    }
    return sig


def _baseline(sig: np.ndarray, a: int, b: int) -> float:
    keep = np.ones(len(sig), dtype=bool)
    keep[a:b] = False
    if not keep.any():
        return float(np.median(sig))
    return float(np.median(sig[keep]))


def detect_face_segments(sig: dict, fps: float, names: list[str]):
    """Propose candidate expression segments from signal peaks (for clips
    without labels)."""
    res = []
    n = len(sig["jawOpen"])
    probes = [("mouth_open", "jawOpen", 0.25), ("smile", "mouthSmile", 0.15),
              ("blink", "eyeBlink", 0.25), ("brows_up", "browInnerUp", 0.12)]
    for expr, key, thr in probes:
        s = sig[key]
        base = float(np.median(s))
        above = s > base + thr
        i = 0
        while i < n:
            if not above[i]:
                i += 1
                continue
            j = i + 1
            while j < n and above[j]:
                j += 1
            res.append({"expression": expr, "start": round(i / fps, 2),
                        "end": round(j / fps, 2),
                        "peak": round(float(s[i:j].max()), 3), "auto": True})
            i = j
    # look left / right: eye gaze + yaw deviation from baseline
    yaw = sig["yaw"]
    base = float(np.median(yaw))
    for expr, key, sign in (("look_left", "eyeLookLeft", 1.0),
                            ("look_right", "eyeLookRight", 1.0)):
        s = sig[key]
        above = (s > float(np.median(s)) + 0.10) | (sign * (yaw - base) > 12.0)
        i = 0
        while i < n:
            if not above[i]:
                i += 1
                continue
            j = i + 1
            while j < n and above[j]:
                j += 1
            res.append({"expression": expr, "start": round(i / fps, 2),
                        "end": round(j / fps, 2),
                        "auto": True})
            i = j
    return res


def eval_face_clip(clip: str, labels: list[dict] | None, out_dir: Path) -> dict:
    from mocap.config import load_config
    from mocap.pipeline import run_pipeline

    cfg = load_config()
    cfg["video"]["constant_fps"] = 30
    cfg["tracking"]["hands"]["enabled"] = False
    cfg["tracking"]["face"]["enabled"] = True
    res = run_pipeline(clip, cfg)
    n = res.n_frames
    fps = float(res.fps)
    sig = face_signals(res.face_tracks)
    out = {"clip": str(clip), "n_frames": int(n), "fps": fps,
           "face_detection": res.face_report.get("detection_rate"),
           "face_states": res.face_report.get("states"),
           "labels_given": bool(labels), "segments": [], "plot": None,
           "note": ("Responses are MediaPipe blendshape weights (0..1) and head "
                    "yaw degrees; blink is a short peak so it is judged on peak "
                    "response, other expressions on mean/peak above baseline.")}
    if not labels:
        labels_use = detect_face_segments(sig, fps, [])
        out["proposed_segments"] = labels_use
    else:
        labels_use = []
        for seg in labels:
            e = norm_expression(seg.get("expression", seg.get("gesture", seg.get("label", ""))))
            s = dict(seg)
            s["expression"] = e
            labels_use.append(s)
    all_idx = set()
    windows = []
    for seg in labels_use:
        t0 = float(seg.get("start_s", seg.get("start", 0.0)))
        t1 = float(seg.get("end_s", seg.get("end", t0 + 0.4)))
        a = max(0, int(round(t0 * fps)))
        b = min(n, max(a + 1, int(round(t1 * fps))))
        windows.append((a, b))
        all_idx.update(range(a, b))
    any_lab = np.zeros(n, dtype=bool)
    for i in all_idx:
        if 0 <= i < n:
            any_lab[i] = True
    base_mask = ~any_lab
    for seg, (a, b) in zip(labels_use, windows):
        if b > n:
            b = n
        expr = seg["expression"]
        t0, t1 = a / fps, b / fps

        def stat(key):
            s = sig[key]
            segv = s[a:b]
            bv = s[base_mask] if base_mask.any() else s
            return {"mean": round(float(np.mean(segv)), 4),
                    "peak": round(float(np.max(segv)), 4),
                    "baseline_median": round(float(np.median(bv)), 4),
                    "delta_mean": round(float(np.mean(segv) - np.median(bv)), 4),
                    "delta_peak": round(float(np.max(segv) - np.median(bv)), 4)}

        row = {"expression": expr, "start_s": round(t0, 2), "end_s": round(t1, 2),
               "frames": int(b - a), "auto": bool(seg.get("auto", False))}
        if expr == "mouth_open":
            st = stat("jawOpen"); row["jawOpen"] = st
            row["detectable"] = bool(st["peak"] >= 0.15 and st["delta_peak"] >= 0.10)
        elif expr == "smile":
            st = stat("mouthSmile"); row["mouthSmile"] = st
            row["detectable"] = bool(st["peak"] >= 0.12 and st["delta_peak"] >= 0.08)
        elif expr == "blink":
            st = stat("eyeBlink"); row["eyeBlink"] = st
            row["detectable"] = bool(st["peak"] >= 0.25 and st["delta_peak"] >= 0.15)
        elif expr == "brows_up":
            st = stat("browInnerUp"); row["browInnerUp"] = st
            row["detectable"] = bool(st["peak"] >= 0.08 and st["delta_peak"] >= 0.05)
        elif expr in ("look_left", "look_right"):
            key = "eyeLookLeft" if expr == "look_left" else "eyeLookRight"
            eg = stat(key); yw = stat("yaw")
            row["eyeGaze"] = eg; row["yaw_deg"] = yw
            row["detectable"] = bool(
                (eg["peak"] >= 0.10 and eg["delta_peak"] >= 0.06)
                or abs(yw["delta_mean"]) >= 8.0)
        else:
            row["detectable"] = False
            row["note"] = f"unknown expression '{expr}'"
        out["segments"].append(row)
    det = sum(1 for r in out["segments"] if r.get("detectable"))
    out["detectable_segments"] = int(det)
    out["total_segments"] = len(out["segments"])
    # plot
    try:
        out["plot"] = str(make_face_plot(sig, fps, labels_use, res.face_report,
                                         out_dir / "face_response.png"))
    except Exception as exc:  # pragma: no cover
        out["plot_error"] = str(exc)
    return out


def make_face_plot(sig: dict, fps: float, labels: list[dict], face_report: dict,
                   out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(sig["jawOpen"])
    t = np.arange(n) / fps
    fig, axes = plt.subplots(5, 1, figsize=(11, 10), sharex=True)
    panels = [("jawOpen", "jawOpen"), ("mouthSmile", "mouthSmile"),
              ("eyeBlink", "eyeBlink"), ("browInnerUp", "browInnerUp")]
    for ax, (key, title) in zip(axes[:4], panels):
        ax.plot(t, sig[key], lw=1.0, label=title)
        ax.set_ylabel(title)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        for seg in labels:
            t0 = float(seg.get("start_s", seg.get("start", 0.0)))
            t1 = float(seg.get("end_s", seg.get("end", t0 + 0.2)))
            ax.axvspan(t0, t1, color="tab:orange", alpha=0.15)
            ax.text(0.5 * (t0 + t1), 0.95, norm_expression(seg.get("expression", "")),
                    ha="center", va="top", fontsize=7, rotation=0)
    ax = axes[4]
    ax.plot(t, sig["yaw"], lw=1.0, label="head yaw (deg)")
    ax.plot(t, sig["pitch"], lw=0.8, label="head pitch (deg)", alpha=0.6)
    ax.plot(t, sig["eyeLookLeft"], lw=0.8, label="eyeLookLeft")
    ax.plot(t, sig["eyeLookRight"], lw=0.8, label="eyeLookRight")
    ax.set_ylabel("yaw deg / gaze")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=4, loc="upper right")
    for seg in labels:
        t0 = float(seg.get("start_s", seg.get("start", 0.0)))
        t1 = float(seg.get("end_s", seg.get("end", t0 + 0.2)))
        ax.axvspan(t0, t1, color="tab:green", alpha=0.10)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"Face expression responses (face detection rate "
                 f"{100 * float(face_report.get('detection_rate') or 0):.1f}%)", fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


# ------------------------------------------------------------------- report
def write_markdown(rep: dict, out_md: Path):
    lines = ["# Hands / face validation report", ""]
    for k, v in rep.items():
        lines.append(f"## {k}: {v.get('clip')}")
        if v.get("missing"):
            lines.append(f"- **MISSING**: {v.get('message')}")
            lines.append("")
            continue
        if k == "hands":
            lines.append(f"- frames: {v['n_frames']} @ {v['fps']:.0f} fps")
            for side in ("l", "r"):
                d = v["detection"][side]
                lines.append(f"- {side.upper()} detection rate: {100 * d['detection_rate']:.1f}% "
                             f"(non-real share {100 * d['non_real_share']:.1f}%)")
            if v.get("proposed_segments") is not None and not v["labels_given"]:
                lines.append("- labels were not supplied; proposed segments from detections:")
                lines.append("```json")
                lines.append(json.dumps(v["proposed_segments"], indent=1))
                lines.append("```")
            if v["segments"]:
                lines.append("")
                lines.append("| gesture | side | start-end (s) | det% | thumb | index | middle | ring | pinky | pattern match |")
                lines.append("|---|---|---|---|---|---|---|---|---|---|")
                for seg in v["segments"]:
                    fs = seg["fingers"]
                    cell = " | ".join(
                        f"{fs[f]['expected'][0]} {fs[f]['extended_frac']:.2f}/{fs[f]['curled_frac']:.2f}"
                        for f in FINGERS)
                    pm = seg["pattern_match_rate"]
                    lines.append(f"| {seg['gesture']} | {seg['side'].upper()} | "
                                 f"{seg['start_s']:.2f}-{seg['end_s']:.2f} | "
                                 f"{100 * seg['detection_rate']:.0f} | {cell} | "
                                 f"{'n/a' if pm is None else f'{100 * pm:.0f}%'} |")
                lines.append("")
                lines.append("Finger cells: expected state initial (E=extended, C=curled) then "
                             "extended fraction / curled fraction per detected frame; partial "
                             "is the remainder.")
                lines.append("")
                lines.append("Confusion-style table (rows labelled, columns predicted):")
                lines.append("```json")
                lines.append(json.dumps(v["confusion"], indent=1))
                lines.append("```")
                lines.append(v["confusion_note"])
            if v.get("preview"):
                lines.append(f"- preview sheet: `{v['preview']}`")
        elif k == "face":
            lines.append(f"- frames: {v['n_frames']} @ {v['fps']:.0f} fps, face detection rate "
                         f"{100 * float(v.get('face_detection') or 0):.1f}%")
            if not v["labels_given"]:
                lines.append("- labels were not supplied; proposed segments from signal peaks:")
                lines.append("```json")
                lines.append(json.dumps(v.get("proposed_segments", []), indent=1))
                lines.append("```")
            if v["segments"]:
                lines.append("")
                lines.append("| expression | start-end (s) | response | baseline | peak delta | detectable |")
                lines.append("|---|---|---|---|---|---|")
                for seg in v["segments"]:
                    key = {"mouth_open": "jawOpen", "smile": "mouthSmile", "blink": "eyeBlink",
                           "brows_up": "browInnerUp"}.get(seg["expression"])
                    if key and key in seg:
                        st = seg[key]
                        lines.append(f"| {seg['expression']} | {seg['start_s']:.2f}-{seg['end_s']:.2f} "
                                     f"| mean {st['mean']:.3f} / peak {st['peak']:.3f} "
                                     f"| {st['baseline_median']:.3f} "
                                     f"| {st['delta_peak']:.3f} | {seg['detectable']} |")
                    elif seg["expression"] in ("look_left", "look_right"):
                        eg, yw = seg["eyeGaze"], seg["yaw_deg"]
                        lines.append(f"| {seg['expression']} | {seg['start_s']:.2f}-{seg['end_s']:.2f} "
                                     f"| gaze peak {eg['peak']:.3f}, yaw mean {yw['mean']:.1f} deg "
                                     f"| yaw base {yw['baseline_median']:.1f} "
                                     f"| gaze {eg['delta_peak']:.3f} | {seg['detectable']} |")
                    else:
                        lines.append(f"| {seg['expression']} | {seg['start_s']:.2f}-{seg['end_s']:.2f} "
                                     f"| - | - | - | {seg['detectable']} |")
                lines.append("")
                lines.append(f"Detectable: {v['detectable_segments']}/{v['total_segments']} segments.")
            if v.get("plot"):
                lines.append(f"- plot: `{v['plot']}`")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate hands gestures / face expressions on controlled clips")
    ap.add_argument("--hands", default="samples/real/hands_gestures.mp4")
    ap.add_argument("--face", default="samples/real/face_expressions.mp4")
    ap.add_argument("--labels", help="labels JSON with {'hands': [...], 'face': [...]} segments "
                                     "(start/end in seconds)")
    ap.add_argument("--out", default="validation_out", help="output folder for report/plots")
    ap.add_argument("--preview-every", type=float, default=0.75)
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8")) if args.labels else {}
    if isinstance(labels, list):
        labels = {"hands": labels}
    rep = {}
    h_lab = labels.get("hands")
    f_lab = labels.get("face")
    if Path(args.hands).is_file():
        print(f"running hands validation on {args.hands} ...", flush=True)
        rep["hands"] = eval_hands_clip(args.hands, h_lab, out_dir, args.preview_every)
    else:
        rep["hands"] = {"clip": args.hands, "missing": True,
                        "message": (f"clip not found: {args.hands}. Put hands_gestures.mp4 "
                                    "in samples/real/ and rerun: python "
                                    "scripts/validate_hands_face.py")}
    if Path(args.face).is_file():
        print(f"running face validation on {args.face} ...", flush=True)
        rep["face"] = eval_face_clip(args.face, f_lab, out_dir)
    else:
        rep["face"] = {"clip": args.face, "missing": True,
                       "message": (f"clip not found: {args.face}. Put face_expressions.mp4 "
                                   "in samples/real/ and rerun: python "
                                   "scripts/validate_hands_face.py")}
    (out_dir / "validation.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    write_markdown(rep, out_dir / "validation_report.md")
    if rep["hands"].get("missing"):
        print(rep["hands"]["message"])
    else:
        for side in ("l", "r"):
            d = rep["hands"]["detection"][side]
            print(f"hands {side}: detection rate {100 * d['detection_rate']:.1f}%, "
                  f"segments {len(rep['hands']['segments'])}")
        print("wrote", out_dir / "validation_report.md")
    if rep["face"].get("missing"):
        print(rep["face"]["message"])
    else:
        print(f"face: detection rate {100 * float(rep['face'].get('face_detection') or 0):.1f}%, "
              f"detectable segments {rep['face']['detectable_segments']}/"
              f"{rep['face']['total_segments']}")
        print("wrote", out_dir / "validation_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
