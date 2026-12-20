"""BVH writer and reader for the unified skeleton.

Writer: hierarchy from parents + rest OFFSETs (parent-relative, never
stretched), per-joint rotation channels in the configured order (default ZXY:
first letter outermost, R = Rz @ Rx @ Ry), root Xposition Yposition Zposition
(file units, * scale, zeroed when root_motion=False).  Every joint ends in an
End Site.  Euler angles are written from the fitted motion in degrees.

Reader: parse_bvh(path) returns the hierarchy and the motion rows (exact
channel order from the file header), plus euler (T, J, 3) radians in the
file's channel order and root translation.  Used by the FK round-trip test.

Keyframes: export_keyframe_bvh writes source frames with the given
interpolation; currently linear interpolation of all channels between the
key frames (M2 gap-fill cuts), i.e. the file holds only the key frames.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..errors import MocapError

_ROT_LETTERS = ("X", "Y", "Z")


def _check_channels(channels: str) -> str:
    order = channels.upper()
    if len(order) != 3 or len(set(order)) != 3 or any(c not in _ROT_LETTERS for c in order):
        raise MocapError(f"Unsupported BVH channel order {channels!r} (need 3 distinct of X/Y/Z).")
    return order


def write_bvh(path: str, offsets: np.ndarray, euler: np.ndarray,
              parents: Sequence[int], names: Sequence[str], fps: float,
              root_translation: np.ndarray | None = None, scale: float = 1.0,
              channels: str = "ZXY", root_motion: bool = True,
              axis_convention: str = "Y-up") -> None:
    """Write a BVH file. euler: (T, J, 3) radians in `channels` order.

    axis_convention: "Y-up" writes the data as given (the project convention).
    "Z-up" rotates the whole skeleton -90 deg about X (y-up -> z-up: old +Y
    becomes +Z, old +Z becomes -Y): the root local rotation gets R_up on the
    left on EVERY frame (unwrapped so the Euler channels stay continuous) and
    the root translation is rotated; every other joint's local rotation and
    the offsets are unchanged (with rot' = R_up @ rot, rot' @ offset already
    equals R_up @ (rot @ offset)).
    """
    z_up = axis_convention.upper() == "Z-UP"
    if z_up:
        eu0 = np.asarray(euler, dtype=np.float64)
        R_up = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        eu = eu0.copy()
        if eu.shape[0] > 0:
            from ..skeleton.rotations import euler_to_matrix, matrix_to_euler, unwrap_euler
            R0 = euler_to_matrix(eu[:, 0], channels)          # (T, 3, 3)
            eu_new, fl = matrix_to_euler(R_up @ R0, channels, return_flips=True)
            eu[:, 0] = unwrap_euler(eu_new, channels, flips=fl)
        euler = eu
        # FK convention: pos[j] = pos[parent] + rot[j] @ offset[j] with
        # rot[j] = rot[parent] @ local[j].  With rot'[root] = R_up @ rot[root]
        # (every child local unchanged) the world rotations become
        # rot'[j] = R_up @ rot[j], so rot'[j] @ offset[j] = R_up @ (rot[j] @
        # offset[j]) with the offsets LEFT UNCHANGED.  Only the root
        # translation is rotated: root' = R_up @ root (row vector @ R_up.T).
        # (Rotating the offsets too would rotate the limb vectors a second
        # time; checked by FK against the Y-up file:
        # max |p_z - R_up p_y| = 2e-16 m on the calibration set.)
        if root_translation is not None:
            root_translation = np.asarray(root_translation, dtype=np.float64) @ R_up.T
    return _write_bvh(path, offsets, euler, parents, names, fps,
                      root_translation=root_translation, scale=scale,
                      channels=channels, root_motion=root_motion)


def _write_bvh(path: str, offsets: np.ndarray, euler: np.ndarray,
               parents: Sequence[int], names: Sequence[str], fps: float,
               root_translation: np.ndarray | None = None, scale: float = 1.0,
               channels: str = "ZXY", root_motion: bool = True) -> None:
    """Write a BVH file. euler: (T, J, 3) radians in `channels` order."""
    off = np.asarray(offsets, dtype=np.float64)
    eu = np.asarray(euler, dtype=np.float64)
    parents = list(parents)
    names = [str(n) for n in names]
    n = len(names)
    if off.shape != (n, 3):
        raise MocapError(f"offsets must be ({n}, 3), got {off.shape}")
    if eu.ndim != 3 or eu.shape[1:] != (n, 3):
        raise MocapError(f"euler must be (frames, {n}, 3), got {eu.shape}")
    if eu.shape[0] < 1:
        raise MocapError("no frames to export.")
    if not np.isfinite(off).all() or not np.isfinite(eu).all():
        raise MocapError("motion contains NaN or infinite values; cannot export.")
    if n == 0 or parents[0] != -1 or any(pj >= j for j, pj in enumerate(parents)):
        raise MocapError("joints must be listed before their parents with the root at index 0.")
    order = _check_channels(channels)
    if root_translation is None:
        rt = np.zeros((eu.shape[0], 3))
    else:
        rt = np.asarray(root_translation, dtype=np.float64)
        if rt.shape != (eu.shape[0], 3):
            raise MocapError(f"root_translation must be ({eu.shape[0]}, 3), got {rt.shape}")
        if not np.isfinite(rt).all():
            raise MocapError("root translation contains NaN or infinite values.")
        if not root_motion:
            rt = np.zeros_like(rt)

    rot_names = " ".join(f"{c}rotation" for c in order)
    children: list[list[int]] = [[] for _ in range(n)]
    for j, pj in enumerate(parents):
        if pj >= 0:
            children[pj].append(j)

    lines = ["HIERARCHY"]
    order_out: list[int] = []   # joint indices, depth-first write order

    def emit(j: int, depth: int) -> None:
        ind = "\t" * depth
        lines.append(f"{ind}{'ROOT' if j == 0 else 'JOINT'} {names[j]}")
        lines.append(ind + "{")
        order_out.append(j)
        if j == 0:
            lines.append(f"{ind}\tOFFSET 0.000000 0.000000 0.000000")
            lines.append(f"{ind}\tCHANNELS 6 Xposition Yposition Zposition {rot_names}")
        else:
            o = off[j] * scale
            lines.append(f"{ind}\tOFFSET {o[0]:.6f} {o[1]:.6f} {o[2]:.6f}")
            lines.append(f"{ind}\tCHANNELS 3 {rot_names}")
        for c in children[j]:
            emit(c, depth + 1)
        if not children[j]:
            lines.append(ind + "\tEnd Site")
            lines.append(ind + "\t{")
            lines.append(f"{ind}\t\tOFFSET 0.000000 0.000000 0.000000")
            lines.append(ind + "\t}")
        lines.append(ind + "}")   # close the joint block

    emit(0, 0)
    lines.append("MOTION")
    lines.append(f"Frames: {eu.shape[0]}")
    lines.append(f"Frame Time: {1.0 / fps:.6f}")

    deg = np.degrees(eu)
    for t in range(eu.shape[0]):
        vals = [f"{rt[t, 0] * scale:.6f}", f"{rt[t, 1] * scale:.6f}", f"{rt[t, 2] * scale:.6f}"]
        for j in order_out:
            vals.extend(f"{x:.6f}" for x in deg[t, j])
        lines.append(" ".join(vals))

    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def fk_from_parsed(d: dict) -> np.ndarray:
    """Forward kinematics from a parsed BVH dict (written by write_bvh):
    returns (T, J, 3) joint positions in the parsed joint order, using the
    project's convention pos[j] = pos[parent] + rot[j] @ offset[j],
    rot[j] = rot[parent] @ local[j]."""
    from ..skeleton.rotations import euler_to_matrix

    eu = d["euler"]
    rot_order = d["rot_order"]
    off = np.asarray(d["offsets"], dtype=np.float64)
    parents = np.asarray(d["parents"], dtype=int)
    n = len(parents)
    T = eu.shape[0]
    out = np.zeros((T, n, 3))
    for t in range(T):
        rot = np.zeros((n, 3, 3))
        for j in range(n):
            par = parents[j]
            local = euler_to_matrix(eu[t, j], rot_order)
            if par < 0:
                rot[j] = local
                out[t, j] = d["root"][t]
            else:
                rot[j] = rot[par] @ local
                out[t, j] = out[t, par] + rot[j] @ off[j]
    return out


def world_rotations_from_parsed(d: dict) -> np.ndarray:
    """World rotation matrices of every joint, (T, J, 3, 3), same convention
    as fk_from_parsed: rot[j] = rot[parent] @ local[j]."""
    from ..skeleton.rotations import euler_to_matrix

    eu = d["euler"]
    local = euler_to_matrix(eu, d["rot_order"])
    parents = np.asarray(d["parents"], dtype=int)
    n = len(parents)
    T = eu.shape[0]
    out = np.zeros((T, n, 3, 3))
    for j in range(n):
        par = parents[j]
        out[:, j] = local[:, j] if par < 0 else np.matmul(out[:, par], local[:, j])
    return out


def rotation_steps_per_joint(d: dict) -> np.ndarray:
    """Geodesic rotation step (degrees) between consecutive frames of every
    LOCAL joint rotation; shape (T, J), first frame 0."""
    from ..skeleton.rotations import euler_to_matrix

    eu = d["euler"]
    R = euler_to_matrix(eu, d["rot_order"])       # (T, J, 3, 3)
    T, J = R.shape[:2]
    out = np.zeros((T, J))
    if T < 2:
        return out
    rel = np.swapaxes(R[:-1], -1, -2) @ R[1:]     # R[t]^T @ R[t+1]
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    out[1:] = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    return out


def rotation_steps_deg(d: dict) -> np.ndarray:
    """Per-frame max geodesic rotation step (degrees) of the LOCAL joint
    rotations between consecutive frames; shape (T,), first frame 0."""
    per = rotation_steps_per_joint(d)
    return per.max(axis=1) if per.size else np.zeros(per.shape[0])


def parse_bvh(path: str) -> dict:
    """Parse a BVH file written by write_bvh (also standard BVH files).

    Returns dict:
      names, parents (J,), offsets (J, 3) file units, rot_order (str),
      frame_time, euler (T, J, 3) radians in `rot_order` order (i.e. column
      k is the angle of channel k), root (T, 3) translation in file units.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read().splitlines()
    except UnicodeDecodeError as exc:
        raise MocapError(f"not a BVH file (not UTF-8 text: {exc}).") from exc
    i = 0
    while i < len(raw) and raw[i].strip().upper() != "HIERARCHY":
        i += 1
    if i >= len(raw):
        raise MocapError("not a BVH file (missing HIERARCHY).")
    i += 1
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channel_lists: list[list[str]] = []
    stack: list[int] = []

    def next_tok() -> str:
        nonlocal i
        while i < len(raw):
            s = raw[i].strip()
            i += 1
            if s:
                return s
        raise MocapError("unexpected end of BVH hierarchy.")

    while i < len(raw):
        ln = raw[i].strip()
        up = ln.upper()
        if up == "MOTION":
            i += 1
            break
        if up.startswith(("ROOT ", "JOINT ")):
            names.append(ln.split(None, 1)[1].strip())
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            channel_lists.append([])
            i += 1
            if next_tok() != "{":
                raise MocapError(f"expected '{{' after {ln!r}.")
            stack.append(len(names) - 1)
        elif up.startswith("OFFSET"):
            vals = [float(x) for x in ln.split()[1:4]]
            offsets[stack[-1]] = vals
            i += 1
        elif up.startswith("CHANNELS"):
            parts = ln.split()
            cnt = int(parts[1])
            channel_lists[stack[-1]] = [c.lower() for c in parts[2:2 + cnt]]
            i += 1
        elif up == "END SITE":
            i += 1
            if next_tok() != "{":
                raise MocapError("expected '{' after End Site.")
            while next_tok() != "}":
                pass
        elif up == "}":
            if stack:
                stack.pop()
            i += 1
        else:
            i += 1

    if not names:
        raise MocapError("BVH hierarchy is empty.")
    first = [c for c in channel_lists[0] if c.endswith("rotation")]
    rot_order = "".join(c[0].upper() for c in first)
    if len(rot_order) != 3 or len(set(rot_order)) != 3:
        raise MocapError(f"cannot parse rotation channels from {channel_lists[0]!r}.")

    # per-joint counts and whether the root has a position triplet
    counts = [len(c) for c in channel_lists]
    root_has_pos = any(c.endswith("position") for c in channel_lists[0])

    def read_header(prefix: str) -> str:
        nonlocal i
        while i < len(raw):
            s = raw[i].strip()
            i += 1
            if s.upper().startswith(prefix.upper()):
                return s
        raise MocapError(f"missing '{prefix}' line after MOTION.")

    fr = read_header("FRAMES")
    n_frames = int(fr.split(":")[1])
    ft = read_header("FRAME TIME")
    frame_time = float(ft.split(":")[1])
    rows = []
    while i < len(raw):
        s = raw[i].strip()
        i += 1
        if s:
            rows.append([float(x) for x in s.split()])
    if len(rows) != n_frames:
        raise MocapError(f"BVH declares {n_frames} frames but has {len(rows)} rows.")
    total = sum(counts)
    for k, row in enumerate(rows):
        if len(row) != total:
            raise MocapError(f"motion row {k} has {len(row)} values, expected {total}.")
    data = np.array(rows, dtype=np.float64).reshape(n_frames, total)
    n = len(names)
    euler = np.zeros((n_frames, n, 3))
    root = np.zeros((n_frames, 3))
    col = 0
    for j in range(n):
        # rotation channels: column a (in channel order of the file) holds the
        # angle of channel rot_order[a]; euler[:, j, k] is the angle of the
        # k-th channel in rot_order.
        rot_cols = []
        for c in channel_lists[j]:
            if c.endswith("position"):
                root[:, {"x": 0, "y": 1, "z": 2}[c[0]]] = data[:, col]
            elif c.endswith("rotation"):
                rot_cols.append(np.radians(data[:, col]))
            col += 1
        order_pos = [c[0].upper() for c in channel_lists[j] if c.endswith("rotation")]
        for a, letter in enumerate(order_pos):
            euler[:, j, rot_order.index(letter)] = rot_cols[a]
    return {
        "names": names,
        "parents": np.array(parents, dtype=int),
        "offsets": np.array(offsets, dtype=np.float64),
        "rot_order": rot_order,
        "frame_time": frame_time,
        "n_frames": n_frames,
        "euler": euler,
        "root": root,
        "root_has_pos": root_has_pos,
    }
