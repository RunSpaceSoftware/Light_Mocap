"""Hand diagnostics for wrist/palm orientation and finger jumps.

Per hand, per frame (computed from a hand track + the fitted skeleton):
  - twist_deg        signed wrist twist about the forearm axis (measured palm
                     normal relative to the body-pose predicted palm normal),
                     degrees, wrapped to (-180, 180]
  - palm_sign        +1 when the measured palm normal points to the body side
                     opposite the outward body direction (back of hand faces
                     outward = body prior), -1 when it points outward
  - palm_cam_deg     angle between the measured palm normal and the camera
                     axis (world Z, towards the camera), degrees 0..90
  - edge_on          |palm normal . camera axis| (0 = edge-on, 1 = facing)
  - foreshorten      mean over the four fingers of the 2D finger chain length
                     divided by the 3D chain length x pixels-per-metre, scaled
                     so the clip's least-foreshortened frame is 1.0
                     (projected finger length / expected)
  - score, state     detection score and state machine code
  - wrist_step_deg   geodesic rotation step of the hand joint per frame
  - finger_step_deg  max geodesic step over the 20 finger joints (and the
                     per-finger arrays)
  - jumps            frames where wrist_step or finger_step > jump_deg

`diagnose_hands(arr, hcfg, jump_deg)` returns {"l": {...}, "r": {...}} with the
per-frame arrays and summaries (sign flips, jump frames, worst 20 frames).
`plot_hand(diag, side, path)` writes a PNG (matplotlib, Agg backend).
`compare_reports(before, after)` prints/returns the sign-flip and jump changes.

This is a diagnostic tool, not part of the runtime pipeline path; the pipeline
imports only small helpers from here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .skeleton.hand_model import FINGER_LANDMARKS, PALM_LANDMARKS, frame_from_forearm, hand_frame
from .skeleton.rotations import euler_to_matrix
from .tracking.hands import STATE_NAMES

_FINGERS4 = ("index", "middle", "ring", "pinky")


def _body_frames(arr, side: str):
    """(W_all, u_meas, F_rest, w_i, e_i, hand_i, names) from a saved fit.
    W_all: (T, J, 3, 3) world rotations of every fitted joint."""
    names = [str(n) for n in arr["names"]]
    parents = [int(p) for p in arr["parents"]]
    euler = np.asarray(arr["euler"], dtype=np.float64)
    offsets = np.asarray(arr["offsets"], dtype=np.float64)
    pos = np.asarray(arr["positions"], dtype=np.float64)
    loc = euler_to_matrix(euler, "ZXY")
    W = np.zeros_like(loc)
    for j in range(len(parents)):
        p = parents[j]
        W[:, j] = loc[:, j] if p < 0 else W[:, p] @ loc[:, j]
    w_i, e_i = names.index(f"{side}_wrist"), names.index(f"{side}_elbow")
    hand_i = names.index(f"hand_{side}")
    u = pos[:, w_i] - pos[:, e_i]
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    rest = np.zeros((len(names), 3))
    for j in range(1, len(names)):
        rest[j] = rest[parents[j]] + offsets[j]
    F_rest = frame_from_forearm(rest[w_i] - rest[e_i])
    return W, u, F_rest, w_i, e_i, hand_i, names


def _foreshorten(pts2d, world_rel, side=None):
    """Thin wrapper around wrist_fit.finger_foreshorten (single definition)."""
    from .skeleton.wrist_fit import finger_foreshorten
    return finger_foreshorten(pts2d, world_rel)

def _steps(euler: np.ndarray, names: list[str], side: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Per-frame geodesic rotation step (deg) of hand_{side} and every finger
    joint from the fitted local Euler triples."""
    idx = {n: i for i, n in enumerate(names)}
    out: dict[str, np.ndarray] = {}
    T = euler.shape[0]
    joints = [f"hand_{side}"] + [f"{side}_{f}_{seg}" for f, segs in (
        ("thumb", ("cmc", "mcp", "ip", "tip")), ("index", ("mcp", "pip", "dip", "tip")),
        ("middle", ("mcp", "pip", "dip", "tip")), ("ring", ("mcp", "pip", "dip", "tip")),
        ("pinky", ("mcp", "pip", "dip", "tip"))) for seg in segs]
    for nm in joints:
        if nm not in idx:
            continue
        R = euler_to_matrix(euler[:, idx[nm]], "ZXY")
        step = np.zeros(T)
        for t in range(1, T):
            rel = R[t - 1].T @ R[t]
            c = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
            step[t] = float(np.degrees(np.arccos(c)))
        out[nm] = step
    wrist = out.get(f"hand_{side}", np.zeros(T))
    fingers = {k: v for k, v in out.items() if k.startswith(f"{side}_")}
    fmax = np.max(np.stack(list(fingers.values())), axis=0) if fingers else np.zeros(T)
    return wrist, {"max": fmax, **fingers}


def _fitted_hand_frames(arr, side: str):
    """Hand frames of the FITTED skeleton: F = R_hand_world @ F_rest (so the
    palm normal is the fitted palm normal, columns x/y/z as hand_frame)."""
    W, u, F_rest, w_i, e_i, hand_i, names = _body_frames(arr, side)
    return np.matmul(W[:, hand_i], F_rest[None]), W, u, F_rest, w_i, e_i, hand_i, names


def _flicker(arr, side: str, active: np.ndarray, hand_i: int, names: list[str]) -> float:
    """Mean frame-to-frame finger-bone direction change (deg) on active
    consecutive frame pairs (the Step 8 flicker metric, from the fitted
    positions)."""
    pos = np.asarray(arr["positions"], dtype=np.float64)
    parents = [int(p) for p in arr["parents"]]
    idx = {n: i for i, n in enumerate(names)}
    bones = []
    for n in names:
        if not n.startswith(f"{side}_"):
            continue
        parts = n.split("_")
        if len(parts) == 3 and parts[1] in ("thumb", "index", "middle", "ring", "pinky"):
            bones.append((idx[n], parents[idx[n]]))
    if not bones:
        return 0.0
    T = pos.shape[0]
    dirs = np.zeros((T, len(bones), 3))
    for k, (c, p) in enumerate(bones):
        d = pos[:, c] - pos[:, p]
        dirs[:, k] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    vals = []
    for t in range(1, T):
        if active[t] and active[t - 1]:
            c = np.clip(np.sum(dirs[t] * dirs[t - 1], axis=1), -1.0, 1.0)
            vals.append(np.degrees(np.arccos(c)))
    return float(np.mean(vals)) if vals else 0.0


def _bend_flips(arr, side: str, active: np.ndarray, fore: np.ndarray) -> tuple[int, int, list]:
    """Frames where a finger's 3D bend plane flips between consecutive active
    frames (bend > 15 deg at both frames and the bend-plane normal reverses).
    Returns (flips_all, flips_foreshortened, frame_list)."""
    pos = np.asarray(arr["positions"], dtype=np.float64)
    names = [str(n) for n in arr["names"]]
    idx = {n: i for i, n in enumerate(names)}
    T = pos.shape[0]
    flips = []
    n_fore = 0
    for finger in ("index", "middle", "ring", "pinky"):
        try:
            a = idx[f"{side}_{finger}_mcp"]
            b = idx[f"{side}_{finger}_pip"]
            c = idx[f"{side}_{finger}_dip"]
        except KeyError:
            continue
        v1 = pos[:, b] - pos[:, a]
        v2 = pos[:, c] - pos[:, b]
        l1 = np.maximum(np.linalg.norm(v1, axis=1), 1e-9)
        l2 = np.maximum(np.linalg.norm(v2, axis=1), 1e-9)
        bend = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=1) / (l1 * l2), -1.0, 1.0)))
        n = np.cross(v1, v2)
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        for t in range(1, T):
            if not (active[t] and active[t - 1]):
                continue
            if bend[t] > 15.0 and bend[t - 1] > 15.0 and float(np.dot(n[t], n[t - 1])) < 0.0:
                flips.append(t)
                if fore[t] or fore[t - 1]:
                    n_fore += 1
    return len(flips), n_fore, flips


def diagnose_side(arr, side: str, hcfg: dict | None = None, jump_deg: float = 20.0) -> dict:
    """Diagnostics for one hand from a saved capture dict/npz.  Orientation
    columns are measured on the FITTED hand (the exported result); the raw
    measured values are kept as *_raw for reference."""
    world_rel = np.asarray(arr[f"{side}_world_rel"], dtype=np.float64)
    pts2d = np.asarray(arr[f"{side}_pts2d"], dtype=np.float64)
    state = np.asarray(arr[f"{side}_state"])
    detected = np.asarray(arr[f"{side}_detected"], dtype=bool)
    score = np.asarray(arr[f"{side}_score"], dtype=np.float64)
    pos = np.asarray(arr["positions"], dtype=np.float64)
    T = world_rel.shape[0]
    F_fit, W, u, F_rest, w_i, e_i, hand_i, names = _fitted_hand_frames(arr, side)
    n_rest = F_rest[:, 2]
    tri = names.index("thorax") if "thorax" in names else (names.index("spine") if "spine" in names else 0)
    twist = np.zeros(T)
    twist_raw = np.zeros(T)
    palm_sign = np.zeros(T)
    palm_sign_raw = np.zeros(T)
    palm_cam = np.full(T, np.nan)
    edge_on = np.zeros(T)
    edge_on_raw = np.zeros(T)
    for t in range(T):
        ut = u[t]
        pred = W[t, w_i] @ n_rest
        z = pred - ut * float(np.dot(ut, pred))
        nz = float(np.linalg.norm(z))
        if nz < 1e-6:
            z = W[t, w_i][:, 0] - ut * float(np.dot(ut, W[t, w_i][:, 0]))
            nz = max(float(np.linalg.norm(z)), 1e-9)
        z = z / nz
        x = np.cross(ut, z)
        x = x / max(float(np.linalg.norm(x)), 1e-9)
        G = np.column_stack([x, ut, z])
        Fm = F_fit[t]
        Fraw = hand_frame(world_rel[t], side)
        for F, n, acc_t, acc_s in ((Fm, Fm[:, 2], twist, palm_sign),
                                   (Fraw, Fraw[:, 2], twist_raw, palm_sign_raw)):
            # twist about the forearm axis = twist component of the swing-twist
            # decomposition of L = G^T F about y:
            # tw = atan2(L02 - L20, L00 + L22)
            L = G.T @ F
            # twist of L = Rz(dev) Rx(flex) Ry(twist): remove flex and dev
            flex = float(np.arcsin(np.clip(L[2, 1], -1.0, 1.0)))
            dev = float(np.arctan2(-L[0, 1], L[1, 1]))
            cd, sd = np.cos(-dev), np.sin(-dev)
            cf, sf = np.cos(-flex), np.sin(-flex)
            Rz = np.array([[cd, -sd, 0.0], [sd, cd, 0.0], [0.0, 0.0, 1.0]])
            Rx = np.array([[1.0, 0.0, 0.0], [0.0, cf, -sf], [0.0, sf, cf]])
            Ry = Rx @ Rz @ L
            tw = float(np.arctan2(Ry[0, 2], Ry[0, 0]))
            acc_t[t] = np.degrees(tw)
            out = pos[t, w_i] - pos[t, tri]
            o = out - ut * float(np.dot(ut, out))
            if np.linalg.norm(o) > 1e-6:
                acc_s[t] = 1.0 if float(np.dot(n, -o)) >= 0.0 else -1.0
        edge_on[t] = abs(float(Fm[2, 2]))
        edge_on_raw[t] = abs(float(Fraw[2, 2]))
        palm_cam[t] = np.degrees(np.arccos(np.clip(edge_on[t], 0.0, 1.0)))
    ratio, raw_ratio = _foreshorten(pts2d, world_rel, side)
    wrist_step, finger_steps = _steps(np.asarray(arr["euler"], dtype=np.float64), names, side)
    fmax = finger_steps["max"]
    active = np.isin(state, (1, 2, 3, 4)) if state.dtype.kind in "iu" else np.ones(T, bool)
    # sign flips: palm_sign changes between consecutive active frames AND the
    # fitted palm normal turned by more than 90 degrees
    flips = []
    raw_flips = []
    for t in range(1, T):
        if active[t] and active[t - 1]:
            ang = np.degrees(np.arccos(np.clip(float(F_fit[t][:, 2] @ F_fit[t - 1][:, 2]), -1.0, 1.0)))
            if palm_sign[t] != 0 and palm_sign[t - 1] != 0 and palm_sign[t] != palm_sign[t - 1] and ang > 90.0:
                flips.append(t)
            if palm_sign_raw[t] != 0 and palm_sign_raw[t - 1] != 0 and palm_sign_raw[t] != palm_sign_raw[t - 1]:
                raw_flips.append(t)
    twist_flips = [t for t in range(1, T)
                   if active[t] and active[t - 1] and abs(twist[t] - twist[t - 1]) > 90.0]
    jump_mask = (wrist_step > jump_deg + 1e-6) | (fmax > jump_deg + 1e-6)
    jump_frames = [int(t) for t in np.nonzero(jump_mask)[0]]
    score_jump = np.maximum(wrist_step, fmax)
    worst = []
    for t in np.argsort(-score_jump)[:20]:
        if score_jump[t] <= 0:
            continue
        names_sorted = sorted(finger_steps.items(), key=lambda kv: -float(kv[1][t]))[:3]
        worst.append({
            "frame": int(t), "time_s": round(float(t / max(float(arr.get("fps", 30.0)), 1.0)), 3),
            "wrist_step_deg": round(float(wrist_step[t]), 2),
            "finger_max_step_deg": round(float(fmax[t]), 2),
            "top_fingers": {k: round(float(v[t]), 1) for k, v in names_sorted},
            "state": (STATE_NAMES[int(state[t])] if 0 <= int(state[t]) < len(STATE_NAMES) else str(state[t])),
            "score": round(float(score[t]), 3),
            "twist_deg": round(float(twist[t]), 1),
            "foreshorten": round(float(ratio[t]), 2),
            "edge_on": round(float(edge_on[t]), 2),
        })
    return {
        "side": side, "n_frames": int(T),
        "twist_deg": twist, "twist_raw_deg": twist_raw,
        "palm_sign": palm_sign, "palm_sign_raw": palm_sign_raw,
        "palm_cam_deg": palm_cam, "edge_on": edge_on, "edge_on_raw": edge_on_raw,
        "foreshorten": ratio, "foreshorten_raw": raw_ratio,
        "score": score, "state": np.asarray(state), "detected": detected,
        "wrist_step_deg": wrist_step, "finger_step_deg": fmax,
        "finger_steps": finger_steps,
        "flicker_deg": _flicker(arr, side, active, hand_i, names),
        "summary": {
            "active_frames": int(active.sum()),
            "detected_frames": int(detected.sum()),
            "palm_sign_flips": len(flips), "palm_sign_flip_frames": flips,
            "palm_sign_flips_raw": len(raw_flips),
            "twist_wrap_flips": len(twist_flips), "twist_wrap_flip_frames": twist_flips,
            "jump_frames": len(jump_frames), "jump_frame_list": jump_frames,
            "jump_deg": float(jump_deg),
            "max_twist_abs_deg": float(np.max(np.abs(twist[active]))) if active.any() else 0.0,
            "raw_max_twist_abs_deg": float(np.max(np.abs(twist_raw[active]))) if active.any() else 0.0,
            "twist_out_of_range_frames": int((np.abs(twist[active]) > 90.0 + 1.5).sum()) if active.any() else 0,
            "wrist_step_max_deg": float(wrist_step[active].max()) if active.any() else 0.0,
            "wrist_step_p95_deg": float(np.percentile(wrist_step[active], 95)) if active.any() else 0.0,
            "finger_step_max_deg": float(fmax[active].max()) if active.any() else 0.0,
            "finger_step_p95_deg": float(np.percentile(fmax[active], 95)) if active.any() else 0.0,
            "flicker_deg": _flicker(arr, side, active, hand_i, names),
            "low_foreshorten_frames": int((ratio[active] < 0.45).sum()) if active.any() else 0,
            "edge_on_frames": int((edge_on_raw[active] < 0.25).sum()) if active.any() else 0,
            "foreshorten_min": float(ratio[active].min()) if active.any() else 1.0,
            "foreshorten_finger_step_max_deg": (float(fmax[active & (ratio < 0.45)].max())
                                                 if (active & (ratio < 0.45)).any() else 0.0),
            "depth_mean_abs_z_m": float(np.mean(np.abs(world_rel[:, :, 2][active]))) if active.any() else 0.0,
            "depth_max_abs_z_m": float(np.max(np.abs(world_rel[:, :, 2][active]))) if active.any() else 0.0,
            "det_rate_on_foreshortened": (float(detected[active & (ratio < 0.45)].mean())
                                           if (active & (ratio < 0.45)).any() else None),
            "bend_flips": _bend_flips(arr, side, active, ratio < 0.45)[0],
            "bend_flips_foreshortened": _bend_flips(arr, side, active, ratio < 0.45)[1],
            "worst20": worst,
        },
    }


_BODY_CENTER_KEYS = ("thorax",)


def _body_center(arr, names: list[str], t: int) -> np.ndarray:
    """Body centre (thorax if present, else pelvis) at frame t, world coords."""
    pos = np.asarray(arr["positions"], dtype=np.float64)
    for nm in ("thorax", "spine", "pelvis"):
        if nm in names:
            return pos[t, names.index(nm)]
    return pos[t, 0]


def diagnose_capture(arr, hcfg: dict | None = None, jump_deg: float = 20.0) -> dict:
    """Diagnostics for both hands from a capture dict/npz (keys l_/r_ + fit)."""
    return {"l": diagnose_side(arr, "l", hcfg, jump_deg),
            "r": diagnose_side(arr, "r", hcfg, jump_deg)}


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = (np.round(v, 4).tolist() if v.dtype.kind in "fiu"
                      else v.tolist())
        elif isinstance(v, dict):
            out[k] = _jsonable(v)
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def report_json(diag: dict) -> dict:
    """JSON-safe subset of a diagnose_capture report (arrays + summary)."""
    return {"l": _jsonable(diag["l"]), "r": _jsonable(diag["r"])}


def compare_reports(before: dict, after: dict) -> dict:
    """Sign flip / jump / step comparison before -> after per hand."""
    out = {}
    for side in ("l", "r"):
        b = before[side]["summary"]
        a = after[side]["summary"]
        out[side] = {
            "palm_sign_flips": [b["palm_sign_flips"], a["palm_sign_flips"]],
            "twist_wrap_flips": [b["twist_wrap_flips"], a["twist_wrap_flips"]],
            "jump_frames": [b["jump_frames"], a["jump_frames"]],
            "wrist_step_max_deg": [round(b["wrist_step_max_deg"], 2), round(a["wrist_step_max_deg"], 2)],
            "finger_step_max_deg": [round(b["finger_step_max_deg"], 2), round(a["finger_step_max_deg"], 2)],
            "twist_out_of_range_frames": [b["twist_out_of_range_frames"], a["twist_out_of_range_frames"]],
            "detected_frames": [b["detected_frames"], a["detected_frames"]],
        }
    return out


def plot_hand(diag: dict, side: str, path: str | Path, fps: float = 30.0) -> Path:
    """Per-frame diagnostic plots for one hand (PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = diag[side]
    s = d["summary"]
    T = d["n_frames"]
    t = np.arange(T) / max(fps, 1.0)
    state = np.asarray(d["state"])
    fig, axes = plt.subplots(6, 1, figsize=(14, 15), sharex=True)
    ax = axes[0]
    ax.plot(t, d["twist_deg"], lw=1.0, color="#1f77b4")
    ax.axhline(90, color="r", ls="--", lw=0.8)
    ax.axhline(-90, color="r", ls="--", lw=0.8)
    ax.set_ylabel("wrist twist (deg)")
    ax.set_title(f"Hand {side.upper()} diagnostics — palm sign flips {s['palm_sign_flips']}, "
                 f"twist wrap flips {s['twist_wrap_flips']}, jump frames {s['jump_frames']} "
                 f"(>{s['jump_deg']:.0f} deg)")
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(t, d["palm_sign"], lw=1.0, color="#2ca02c", label="palm sign (body prior)")
    ax.plot(t, d["edge_on"], lw=1.0, color="#ff7f0e", label="|n . camera axis|")
    ax.set_ylim(-1.1, 1.1)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("sign / edge-on")
    ax.grid(alpha=0.3)
    ax = axes[2]
    ax.plot(t, d["palm_cam_deg"], lw=1.0, color="#9467bd")
    ax.set_ylabel("palm normal to camera (deg)")
    ax.set_ylim(0, 90)
    ax.grid(alpha=0.3)
    ax = axes[3]
    ax.plot(t, d["foreshorten"], lw=1.0, color="#8c564b")
    ax.axhline(0.45, color="r", ls="--", lw=0.8, label="low-confidence threshold")
    ax.set_ylabel("2D/3D finger ratio")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[4]
    ax.plot(t, d["score"], lw=1.0, color="#17becf", label="detection score")
    ax.plot(t, state, lw=0.8, color="gray", alpha=0.7, label="state code")
    ax.set_ylabel("score / state")
    ax.set_ylim(-0.2, 1.05)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[5]
    ax.plot(t, d["wrist_step_deg"], lw=1.0, color="#d62728", label="wrist step (deg/frame)")
    ax.plot(t, d["finger_step_deg"], lw=0.8, color="#1f77b4", label="max finger step")
    ax.axhline(s["jump_deg"], color="k", ls=":", lw=0.8)
    ax.set_ylabel("rotation step (deg)")
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def plot_capture(diag: dict, out_dir: str | Path, stem: str = "hands", fps: float = 30.0) -> dict:
    """Write <out_dir>/<stem>_l.png and _r.png."""
    out = Path(out_dir)
    return {"l": str(plot_hand(diag, "l", out / f"{stem}_l.png", fps)),
            "r": str(plot_hand(diag, "r", out / f"{stem}_r.png", fps))}
