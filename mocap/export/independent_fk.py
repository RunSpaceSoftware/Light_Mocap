"""Independent BVH forward-kinematics check.

Deliberately a SECOND code path: it reads the BVH text with its own small
tokenizer, converts channel degrees itself and multiplies its own rotation
matrices — it shares no parser or FK code with `mocap.export.bvh` / the
fitter.  If our writer/reader and the fitter agreed by accident (same bug),
this check (and `scripts/blender_check_bvh.py`, which does the same in Blender)
would catch it.

Semantics of the standard BVH rotation channels (also what Blender's importer
implements): the channel triple (e.g. Zrotation Xrotation Yrotation) means the
rotation matrix R = R_Z @ R_X @ R_Y; a joint's world rotation R_world[j] =
R_world[parent] @ R_local[j] carries the OFFSETS of its CHILDREN:
pos[j] = pos[parent] + R_world[parent] @ OFFSET[j] (the root adds its
Xposition Yposition Zposition channel to its OFFSET, normally zero).  An End
Site offset is in its joint's own local frame: end[j] = pos[j] + R_world[j] @
END_OFFSET[j].

The check reports:
  - per-joint max/mean position error against a second BVH (e.g. the tpose and
    frame0 exports of the same clip: the posed positions must be identical),
  - against an expected-positions JSON (calibration set, frame by frame),
  - a T-pose / left-right mirror check of the hierarchy OFFSETs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _tokenize(text: str):
    """Return (hierarchy tokens, motion lines) split manually."""
    lines = [ln.strip() for ln in text.splitlines()]
    hi = None
    mi = None
    for k, ln in enumerate(lines):
        u = ln.upper()
        if hi is None and u == "HIERARCHY":
            hi = k
        if u == "MOTION":
            mi = k
            break
    if hi is None or mi is None:
        raise ValueError("not a BVH: missing HIERARCHY or MOTION")
    return lines[hi + 1:mi], lines[mi + 1:]


def parse_independent(path: str | Path) -> dict:
    """Parse a BVH with a self-contained stack machine (no shared code)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    hlines, mlines = _tokenize(text)
    joints: list[dict] = []
    stack: list[int] = []          # open joint (and End Site) scopes
    in_end = False
    for ln in hlines:
        if not ln:
            continue
        parts = ln.split()
        key = parts[0].upper()
        if key in ("ROOT", "JOINT"):
            # parent = the innermost enclosing JOINT scope (-1 entries are
            # End Site scopes, which are not joints)
            parent = next((s for s in reversed(stack) if s >= 0), -1)
            joints.append({"name": ln[len(parts[0]):].strip(), "parent": parent,
                           "offset": [0.0, 0.0, 0.0], "channels": [], "end_offset": [0.0, 0.0, 0.0]})
            stack.append(len(joints) - 1)
            in_end = False
        elif key == "{":
            continue
        elif key == "OFFSET":
            v = [float(parts[1]), float(parts[2]), float(parts[3])]
            if in_end:
                joints[stack[-1]]["end_offset"] = v
            else:
                joints[stack[-1]]["offset"] = v
        elif key == "CHANNELS":
            n = int(parts[1])
            joints[stack[-1]]["channels"] = [p.lower() for p in parts[2:2 + n]]
        elif key == "END":
            # End Site opens its own scope whose closing brace must not pop
            # the owning joint; the joint scope stays on the stack.
            in_end = True
            stack.append(-1)
        elif key == "}":
            if stack:
                stack.pop()
            in_end = False
    n_frames = None
    ftime = None
    rows_start = len(mlines)
    for k, ln in enumerate(mlines):
        u = ln.upper()
        if u.startswith("FRAMES"):
            n_frames = int(ln.split(":")[1])
        elif u.startswith("FRAME TIME"):
            ftime = float(ln.split(":")[1])
        elif ln:
            rows_start = k
            break
    rows = [np.fromstring(mlines[k], sep=" ") for k in range(rows_start, len(mlines)) if mlines[k]]
    data = np.vstack(rows) if rows else np.zeros((0, 0))
    if n_frames is not None and len(data) != n_frames:
        raise ValueError(f"declared {n_frames} frames, found {len(data)} rows")
    return {"names": [j["name"] for j in joints],
            "parents": [j["parent"] for j in joints],
            "offsets": np.asarray([j["offset"] for j in joints], dtype=np.float64),
            "channels": [j["channels"] for j in joints],
            "ends": np.asarray([j["end_offset"] for j in joints], dtype=np.float64),
            "data": data, "frame_time": ftime, "n_frames": len(data)}


def _axis_rot(letter: str, deg: np.ndarray) -> np.ndarray:
    """(T,) degrees -> (T, 3, 3) rotation about X/Y/Z."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    one = np.ones_like(c)
    zero = np.zeros_like(c)
    if letter == "X":
        m = np.stack([np.stack([one, zero, zero], -1), np.stack([zero, c, -s], -1),
                      np.stack([zero, s, c], -1)], -2)
    elif letter == "Y":
        m = np.stack([np.stack([c, zero, s], -1), np.stack([zero, one, zero], -1),
                      np.stack([-s, zero, c], -1)], -2)
    else:
        m = np.stack([np.stack([c, -s, zero], -1), np.stack([s, c, zero], -1),
                      np.stack([zero, zero, one], -1)], -2)
    return m


def fk_independent_tokens(d: dict) -> dict:
    """FK from the independent parse.  Returns positions (T, J, 3), world
    rotations (T, J, 3, 3), end-site positions (T, J, 3), root (T, 3)."""
    data = np.asarray(d["data"], dtype=np.float64)
    T = data.shape[0]
    J = len(d["names"])
    pos = np.zeros((T, J, 3))
    rot = np.zeros((T, J, 3, 3))
    endp = np.zeros((T, J, 3))
    root = np.zeros((T, 3))
    col = 0
    cstart = []
    for j in range(J):
        cstart.append(col)
        col += len(d["channels"][j])
    for j in range(J):
        cols = d["channels"][j]
        R = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
        tr = np.zeros((T, 3))
        # walk the channel list in file order: each rotation channel is
        # right-multiplied (R = R @ R_c -> first listed is the outermost
        # rotation, the standard BVH meaning R_Z @ R_X @ R_Y), each position
        # channel sets the translation component in its letter order
        for k, c in enumerate(cols):
            val = data[:, cstart[j] + k]
            if c.endswith("rotation"):
                R = R @ _axis_rot(c[0].upper(), val)
            elif c.endswith("position"):
                tr[:, {"x": 0, "y": 1, "z": 2}[c[0]]] = val
        par = d["parents"][j]
        if par < 0:
            rot[:, j] = R
            root = root + tr          # (was `root += tr`: in-place alias below)
            pos[:, j] = d["offsets"][j] + tr
        else:
            rot[:, j] = rot[:, par] @ R
            pos[:, j] = pos[:, par] + np.einsum(
                "tij,tj->ti", rot[:, par], d["offsets"][j][None, :] + tr)
        endp[:, j] = pos[:, j] + np.einsum("tij,j->ti", rot[:, j], d["ends"][j])
    return {"positions": pos, "rotations": rot, "ends": endp, "root": root}


def _rest_positions(d: dict) -> np.ndarray:
    rest = np.zeros((len(d["names"]), 3))
    for j, par in enumerate(d["parents"]):
        rest[j] = d["offsets"][j] if par < 0 else rest[par] + d["offsets"][j]
    return rest


def check_bvh(path: str | Path, expected: str | Path | None = None,
              second: str | Path | None = None) -> dict:
    """Independent FK report for one BVH (and optionally an expected JSON and
    a second BVH to compare posed positions against)."""
    d = parse_independent(path)
    fk = fk_independent_tokens(d)
    pos = fk["positions"]
    rep: dict = {
        "bvh": str(path), "n_frames": int(d["n_frames"]), "n_joints": len(d["names"]),
        "rot_order": "".join(c[0].upper() for c in d["channels"][0] if c.endswith("rotation")),
        "frame_time": d["frame_time"],
        "root_path_range": {ax: round(float(pos[:, 0, i].max() - pos[:, 0, i].min()), 4)
                            for i, ax in enumerate(("x", "y", "z"))},
        "joints": d["names"],
        "rest_state": {},
    }
    rest = _rest_positions(d)
    names = d["names"]
    if "l_elbow" in names and "r_elbow" in names and "l_shoulder" in names:
        li, ri = names.index("l_elbow"), names.index("r_elbow")
        ls, rs = names.index("l_shoulder"), names.index("r_shoulder")
        lx, rx = float(rest[li, 0] - rest[ls, 0]), float(rest[ri, 0] - rest[rs, 0])
        rep["rest_state"] = {
            "l_elbow_x": lx, "r_elbow_x": rx,
            # mirror = the rest arms point to opposite sides along X (left +X,
            # right -X).  Symmetric LENGTHS are a separate fact: a real subject's
            # left/right arms differ by a few cm, so abs(lx+rx) is not 0.
            "mirror_ok": bool(lx > 0.0 and rx < 0.0),
            "symmetric_lengths": bool(abs(lx + rx) < 1e-3),
            "arms_horizontal": bool(abs(rest[li, 1] - rest[ls, 1]) < 1e-3
                                    and abs(rest[ri, 1] - rest[rs, 1]) < 1e-3),
            "l_wrist_x": float(rest[names.index("l_wrist"), 0] - rest[li, 0]) if "l_wrist" in names else None,
        }
    if expected:
        ej = json.loads(Path(expected).read_text(encoding="utf-8"))
        ex = np.asarray(ej["positions"], dtype=np.float64)
        jnames = ej["joints"]
        # every frame in the expected JSON (frame index mod / exact)
        idx = [names.index(nm) for nm in jnames]
        n = min(len(ex), pos.shape[0])
        # frames beyond the expected list repeat the last (still cases)
        ex_full = np.stack([ex[min(t, len(ex) - 1)] for t in range(pos.shape[0])])
        err = np.abs(pos[:, idx] - ex_full[:, :len(jnames)]).max(axis=2)   # (T, Jexp)
        rep["expected_positions"] = {
            "source": str(expected), "frames_compared": int(pos.shape[0]),
            "max_abs_m": float(err.max()),
            "mean_abs_m": float(err.mean()),
            "per_joint_max_m": {nm: float(err[:, k].max()) for k, nm in enumerate(jnames)},
        }
    if second:
        d2 = parse_independent(second)
        fk2 = fk_independent_tokens(d2)
        common = [n for n in names if n in d2["names"]]
        n = min(pos.shape[0], fk2["positions"].shape[0])
        a = pos[:n, [names.index(c) for c in common]]
        b = fk2["positions"][:n, [d2["names"].index(c) for c in common]]
        err = np.abs(a - b).max(axis=2)
        rep["bvh2"] = str(second)
        rep["vs_second"] = {
            "frames_compared": int(n), "joints_compared": len(common),
            "max_abs_m": float(err.max()), "mean_abs_m": float(err.mean()),
            "per_joint_max_m": {c: float(err[:, k].max()) for k, c in enumerate(common)},
        }
        # end-site positions too (what a Blender leaf bone would see)
        ea = fk["ends"][:n, [names.index(c) for c in common]]
        eb = fk2["ends"][:n, [d2["names"].index(c) for c in common]]
        rep["vs_second"]["end_site_max_abs_m"] = float(np.abs(ea - eb).max())
    return rep
