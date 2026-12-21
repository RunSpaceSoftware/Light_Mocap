"""glTF 2.0 binary (.glb) export: skeleton animation + face morph targets.

Skeleton:
  - one glTF node per joint (the 24-joint body skeleton, or the 64-joint
    skeleton with fingers when hand fitting is enabled);
  - STANDARD skeleton transforms (the same convention as the BVH files):
    every node's (constant) translation is its rest offset, its rotation is
    the animated local rotation, and the root's translation carries the root
    path.  World transform: pos[j] = pos[parent] + R_world[parent] @ offset[j]
    (a joint's rotation orients its children).  `mocap.export.rest.to_standard`
    converts the fitter's internal rotations before writing, so the .glb and
    the BVH carry the same standard skeleton and `verify_glb` compares them
    directly.  Blender imports the rest pose from the node transforms
    (T-pose with the default T-pose offsets) and the animation from the
    rotation tracks.
  - a skinned marker mesh (one small octahedron per joint, 100% weighted to
    that joint) so Blender/Unity/Unreal import an armature/skeleton instead
    of disconnected animated nodes.  It is a placeholder visual, not a body
    mesh.

Face:
  - the 52 ARKit blendshape weights of `face_tracks` become morph-target
    animation of a placeholder head mesh (ellipsoid, 16x10 grid, 52 morph
    targets named after the blendshapes).  Only some targets (jawOpen,
    jawLeft/Right/Forward, mouthSmileLeft/Right, eyeBlinkLeft/Right,
    browInnerUp, and a few nearby shapes) have hand-shaped deltas; the rest
    are valid zero or near-zero deltas.  This transfers the animation data
    correctly; replace the placeholder mesh with a real character head if
    you need a visible face.  The mesh node follows the `head` joint.
  - face weights are written as a `weights` animation channel (sampler
    output is the flattened T x N_weights scalar array).

`verify_glb` reads a written .glb back, recomputes FK from the node
hierarchy + animation and compares it with the BVH (or fit) to report the
round-trip error, and compares morph weights with the face data.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from ..errors import MocapError
from ..skeleton.rotations import euler_to_matrix
from ..skeleton.smoothing import quat_from_matrix, matrix_from_quat

# ARKit 52 blendshape names (same order as MediaPipe FaceLandmarker)
ARKIT_52 = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward",
    "jawLeft", "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
]

_CTYPE = {5120: ("i1", 1), 5121: ("u1", 1), 5122: ("<i2", 2), 5123: ("<u2", 2),
          5125: ("<u4", 4), 5126: ("<f4", 4)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class _GLB:
    """Small glTF binary buffer/accessor builder."""

    def __init__(self):
        self.bin = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def _view(self, raw: bytes, target: int | None = None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        self.bin.extend(raw)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            v["target"] = target
        self.views.append(v)
        return len(self.views) - 1

    def add(self, arr, ctype: str, atype: str, target: int | None = None,
            minmax: bool = False) -> int:
        """Add an accessor.  ctype is a glTF componentType int; atype is the
        accessor type string."""
        dt, _sz = _CTYPE[ctype]
        a = np.asarray(arr)
        ncomp = _NCOMP[atype]
        flat = a.reshape(-1).astype(dt) if ncomp == 1 else a.reshape(-1, ncomp).astype(dt)
        raw = np.ascontiguousarray(flat).tobytes()
        view = self._view(raw, target)
        count = int(a.reshape(-1, ncomp).shape[0]) if ncomp > 1 else int(a.size)
        acc = {"bufferView": view, "componentType": ctype, "count": count, "type": atype}
        if minmax:
            v = np.asarray(a, dtype=np.float64).reshape(-1, ncomp)
            acc["min"] = [float(x) for x in v.min(axis=0)]
            acc["max"] = [float(x) for x in v.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _octahedron_joint_mesh(names, rest_pos, offsets, parents):
    """One small octahedron per joint, skinned 100% to that joint."""
    dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                    dtype=np.float64)
    # marker size scales with the skeleton height so it is visible in metres
    height = float(rest_pos[:, 1].max() - rest_pos[:, 1].min()) if len(rest_pos) else 1.7
    rad = max(0.008, 0.007 * max(height, 1.0))
    verts, jidx, weights, tris = [], [], [], []
    faces = ((0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
             (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5))
    for j in range(len(names)):
        base = len(verts)
        for d in dirs:
            verts.append(rest_pos[j] + rad * d)
            jidx.append([j, 0, 0, 0])
            weights.append([1.0, 0.0, 0.0, 0.0])
        for f in faces:
            tris.append([base + f[0], base + f[1], base + f[2]])
    return (np.asarray(verts, dtype=np.float64), np.asarray(jidx, dtype=np.uint16),
            np.asarray(weights, dtype=np.float64), np.asarray(tris, dtype=np.uint16))


def _ellipsoid_grid(n_lon: int = 16, n_lat: int = 10):
    """UV ellipsoid-ish unit sphere grid: returns unit dirs (N,3), tris."""
    verts = [[0.0, 1.0, 0.0]]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        for k in range(n_lon):
            th = 2.0 * np.pi * k / n_lon
            verts.append([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)])
    verts.append([0.0, -1.0, 0.0])
    tris = []
    top = 0
    bot = len(verts) - 1

    def vid(i, k):
        return 1 + (i - 1) * n_lon + (k % n_lon)

    for k in range(n_lon):
        tris.append([top, vid(1, k), vid(1, k + 1)])
    for i in range(1, n_lat - 1):
        for k in range(n_lon):
            a, b, c, d = vid(i, k), vid(i, k + 1), vid(i + 1, k + 1), vid(i + 1, k)
            tris.append([a, d, c])
            tris.append([a, c, b])
    for k in range(n_lon):
        tris.append([bot, vid(n_lat - 1, k + 1), vid(n_lat - 1, k)])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.uint16)


def _gauss(p, c, s):
    d = (p - np.asarray(c, dtype=np.float64)) / np.asarray(s, dtype=np.float64)
    return np.exp(-0.5 * np.sum(d * d, axis=1))


def _face_mesh(blend_names: list[str]):
    """Placeholder head ellipsoid + 52 morph-target delta arrays (metres, in
    the head joint's local frame; face front = +z, up = +y)."""
    unit, tris = _ellipsoid_grid()
    center = np.array([0.0, 0.055, 0.0])
    rad = np.array([0.075, 0.105, 0.085])
    p = center + unit * rad
    zf = unit[:, 2] > -0.15
    y = p[:, 1] - center[1]
    x = p[:, 0]
    z = p[:, 2]
    lower = np.clip(-(y + 0.015) / 0.07, 0.0, 1.0) * zf
    mouth = _gauss(p, (0.0, 0.005, 0.082), (0.038, 0.020, 0.040))
    mouth_l = _gauss(p, (-0.030, 0.005, 0.075), (0.018, 0.014, 0.035))
    mouth_r = _gauss(p, (0.030, 0.005, 0.075), (0.018, 0.014, 0.035))
    eye_l = _gauss(p, (-0.030, 0.045, 0.078), (0.018, 0.010, 0.035))
    eye_r = _gauss(p, (0.030, 0.045, 0.078), (0.018, 0.010, 0.035))
    brow_in = _gauss(p, (0.0, 0.072, 0.075), (0.035, 0.012, 0.035))
    brow_l = _gauss(p, (-0.042, 0.070, 0.062), (0.020, 0.012, 0.030))
    brow_r = _gauss(p, (0.042, 0.070, 0.062), (0.020, 0.012, 0.030))
    cheek_l = _gauss(p, (-0.048, 0.018, 0.050), (0.025, 0.025, 0.030))
    cheek_r = _gauss(p, (0.048, 0.018, 0.050), (0.025, 0.025, 0.030))
    nose = _gauss(p, (0.0, 0.030, 0.095), (0.017, 0.022, 0.025))
    tongue = _gauss(p, (0.0, -0.012, 0.085), (0.018, 0.010, 0.025))
    zeros = np.zeros_like(p)
    delta = {}

    def put(name, w, vec):
        d = np.zeros_like(p)
        d[:, 0] = w * vec[0]
        d[:, 1] = w * vec[1]
        d[:, 2] = w * vec[2]
        delta[name] = d

    put("jawOpen", lower, (0.0, -0.075, 0.006))
    put("jawForward", lower, (0.0, -0.004, 0.020))
    put("jawLeft", lower * np.clip(-x / 0.05, -1, 1), (0.018, -0.004, 0.0))
    put("jawRight", lower * np.clip(x / 0.05, -1, 1), (0.018, -0.004, 0.0))
    put("mouthSmileLeft", mouth_l, (-0.016, 0.014, 0.004))
    put("mouthSmileRight", mouth_r, (0.016, 0.014, 0.004))
    put("mouthFrownLeft", mouth_l, (0.004, -0.016, 0.0))
    put("mouthFrownRight", mouth_r, (-0.004, -0.016, 0.0))
    put("mouthDimpleLeft", mouth_l, (-0.010, 0.0, -0.004))
    put("mouthDimpleRight", mouth_r, (0.010, 0.0, -0.004))
    put("mouthClose", mouth, (0.0, -0.004 * np.sign(y), 0.0))
    put("mouthFunnel", mouth, (0.0, 0.0, 0.014))
    put("mouthPucker", mouth, (0.0, 0.0, 0.016))
    put("mouthLeft", mouth, (-0.014, 0.0, 0.0))
    put("mouthRight", mouth, (0.014, 0.0, 0.0))
    put("mouthLowerDownLeft", mouth_l * np.clip(-(y + 0.01) / 0.03, 0, 1), (0.0, -0.018, 0.0))
    put("mouthLowerDownRight", mouth_r * np.clip(-(y + 0.01) / 0.03, 0, 1), (0.0, -0.018, 0.0))
    put("mouthUpperUpLeft", mouth_l * np.clip((y + 0.01) / 0.03, 0, 1), (0.0, 0.014, 0.0))
    put("mouthUpperUpRight", mouth_r * np.clip((y + 0.01) / 0.03, 0, 1), (0.0, 0.014, 0.0))
    put("mouthShrugLower", mouth * np.clip(-(y + 0.01) / 0.03, 0, 1), (0.0, 0.010, 0.0))
    put("mouthShrugUpper", mouth * np.clip((y + 0.01) / 0.03, 0, 1), (0.0, 0.010, 0.0))
    put("mouthPressLeft", mouth_l, (0.0, 0.004, -0.006))
    put("mouthPressRight", mouth_r, (0.0, 0.004, -0.006))
    put("mouthStretchLeft", mouth_l, (-0.014, -0.004, 0.0))
    put("mouthStretchRight", mouth_r, (0.014, -0.004, 0.0))
    put("mouthRollLower", mouth * np.clip(-(y + 0.01) / 0.03, 0, 1), (0.0, 0.006, -0.006))
    put("mouthRollUpper", mouth * np.clip((y + 0.01) / 0.03, 0, 1), (0.0, -0.006, -0.006))
    put("eyeBlinkLeft", eye_l, (0.0, -0.012, 0.0))
    put("eyeBlinkRight", eye_r, (0.0, -0.012, 0.0))
    put("eyeWideLeft", eye_l, (0.0, 0.010, 0.0))
    put("eyeWideRight", eye_r, (0.0, 0.010, 0.0))
    put("eyeSquintLeft", eye_l, (0.004, -0.005, 0.0))
    put("eyeSquintRight", eye_r, (-0.004, -0.005, 0.0))
    put("eyeLookUpLeft", eye_l, (0.0, 0.005, 0.0))
    put("eyeLookUpRight", eye_r, (0.0, 0.005, 0.0))
    put("eyeLookDownLeft", eye_l, (0.0, -0.005, 0.0))
    put("eyeLookDownRight", eye_r, (0.0, -0.005, 0.0))
    put("eyeLookInLeft", eye_l, (0.005, 0.0, 0.0))
    put("eyeLookInRight", eye_r, (-0.005, 0.0, 0.0))
    put("eyeLookOutLeft", eye_l, (-0.005, 0.0, 0.0))
    put("eyeLookOutRight", eye_r, (0.005, 0.0, 0.0))
    put("browDownLeft", brow_l, (0.0, -0.014, 0.0))
    put("browDownRight", brow_r, (0.0, -0.014, 0.0))
    put("browInnerUp", brow_in, (0.0, 0.016, 0.0))
    put("browOuterUpLeft", brow_l, (0.0, 0.014, 0.0))
    put("browOuterUpRight", brow_r, (0.0, 0.014, 0.0))
    put("cheekPuff", cheek_l + cheek_r, (0.010, 0.006, 0.008))
    put("cheekSquintLeft", cheek_l, (-0.004, 0.008, 0.004))
    put("cheekSquintRight", cheek_r, (0.004, 0.008, 0.004))
    put("noseSneerLeft", nose, (-0.002, 0.010, 0.003))
    put("noseSneerRight", nose, (0.002, 0.010, 0.003))
    put("tongueOut", tongue, (0.0, -0.015, 0.018))

    deltas = []
    target_names = []
    for nm in blend_names:
        target_names.append(nm)
        d = delta.get(nm)
        if d is None:
            d = zeros.copy()
        deltas.append(d)
    return p, tris, np.asarray(deltas, dtype=np.float64), target_names


def write_gltf(fit, names: list[str], parents: list[int], out_path: str | Path,
               fps: float, face_tracks: dict | None = None,
               channels: str = "ZXY", include_face_mesh: bool = True,
               offsets: np.ndarray | None = None, euler: np.ndarray | None = None,
               root_translation: np.ndarray | None = None,
               scale: float = 1.0, axis_convention: str = "Y-up") -> dict:
    """Write a .glb (glTF 2.0 binary) from a fitted motion.  Returns a small
    info dict (sizes, node/mesh/animation counts).

    offsets / euler / root_translation override the fit's rest offsets,
    local rotations and root path (the GUI exports the T-pose BVH rest and
    the root-motion / units / axis options this way).  `euler` are STANDARD
    local rotations (a joint's rotation orients its children), as produced by
    `mocap.export.rest.to_standard`.  scale multiplies all lengths (node
    translations, root translation, node rest positions).
    axis_convention == "Z-up" rotates the whole motion +90 deg about X (Y-up
    -> Z-up: (x, y, z) -> (x, -z, y), same convention as the BVH writer):
    the root rotation gets R_up on the left and the root translation is
    rotated; node offsets are unchanged."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [str(n) for n in names]
    parents = [int(p) for p in parents]
    J = len(names)
    scale = float(scale)
    offsets = np.asarray(fit.offsets if offsets is None else offsets, dtype=np.float64)
    euler = np.asarray(fit.euler if euler is None else euler, dtype=np.float64)
    T = int(euler.shape[0])
    root_tr = fit.root_translation if root_translation is None else root_translation
    root_tr = (np.zeros((T, 3)) if root_tr is None
               else np.asarray(root_tr, dtype=np.float64))
    if euler.shape[1] != J or offsets.shape != (J, 3):
        raise MocapError(f"glTF export: joint count mismatch ({euler.shape} vs {J} nodes)")
    if T < 1:
        raise MocapError("glTF export: no frames")

    # rest positions (identity rotations)
    rest_pos = np.zeros((J, 3), dtype=np.float64)
    for j in range(J):
        p = parents[j]
        rest_pos[j] = offsets[j] if p < 0 else rest_pos[p] + offsets[j]

    local_R = euler_to_matrix(euler, channels)          # (T, J, 3, 3)
    if str(axis_convention).upper() == "Z-UP" and T > 0:
        # rotate the whole motion +90 deg about X: (x, y, z) -> (x, -z, y),
        # Y-up -> Z-up (same as bvh.write_bvh): the root local rotation gets
        # R_up on the left on every frame and the root translation is rotated.
        # Standard FK then rotates every world rotation and position by R_up;
        # node offsets are LEFT UNCHANGED.
        R_up = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        local_R = local_R.copy()
        for j in range(J):
            if parents[j] < 0:
                local_R[:, j] = np.einsum("ij,tjk->tik", R_up, local_R[:, j])
        root_tr = root_tr @ R_up.T
    quat = quat_from_matrix(local_R)                    # (T, J, 4) xyzw
    for j in range(J):
        for t in range(1, T):
            if float(np.dot(quat[t, j], quat[t - 1, j])) < 0.0:
                quat[t, j] = -quat[t, j]
    offsets_s = offsets * scale
    rest_pos_s = rest_pos * scale
    root_s = root_tr * scale

    g = _GLB()
    time_acc = g.add(np.arange(T, dtype=np.float64) / float(max(fps, 1e-6)), 5126,
                     "SCALAR", minmax=True)
    rot_acc = []
    for j in range(J):
        rot_acc.append(g.add(quat[:, j, :], 5126, "VEC4"))
    # only the root has an animated translation (the root path); every other
    # node's translation is its constant rest offset (in the node TRS)
    root_is_animated = parents[0] < 0
    root_trans_acc = g.add(root_s, 5126, "VEC3") if root_is_animated else None

    nodes = []
    children = [[] for _ in range(J)]
    for j in range(J):
        if parents[j] >= 0:
            children[parents[j]].append(j)
    for j in range(J):
        if parents[j] < 0:
            # root: default translation = first root position (the animation
            # overrides it per frame); offset stays 0
            node = {"name": names[j], "translation": [float(x) for x in root_s[0]]}
        else:
            node = {"name": names[j], "translation": [float(x) for x in offsets_s[j]]}
        if children[j]:
            node["children"] = children[j]
        nodes.append(node)

    # pelvis-style marker mesh, skinned
    verts, jidx, weights, tris = _octahedron_joint_mesh(names, rest_pos_s, offsets_s, parents)
    pos_acc = g.add(verts, 5126, "VEC3", target=34962, minmax=True)
    jnt_acc = g.add(jidx, 5123, "VEC4", target=34962)
    wgt_acc = g.add(weights, 5126, "VEC4", target=34962)
    idx_acc = g.add(tris.reshape(-1), 5123, "SCALAR", target=34963)
    ibm = np.tile(np.eye(4), (J, 1, 1))
    for j in range(J):
        ibm[j, :3, 3] = -rest_pos_s[j]
    ibm_flat = np.stack([m.flatten(order="F") for m in ibm])
    ibm_acc = g.add(ibm_flat, 5126, "MAT4")

    materials = [{"name": "placeholder", "pbrMetallicRoughness": {
        "baseColorFactor": [0.75, 0.78, 0.85, 1.0], "metallicFactor": 0.0,
        "roughnessFactor": 0.8}, "doubleSided": True}]
    meshes = [{
        "name": "light_mocap_joint_markers",
        "primitives": [{
            "attributes": {"POSITION": pos_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
            "indices": idx_acc, "material": 0, "mode": 4,
        }],
    }]
    skins = [{"name": "light_mocap_skeleton", "joints": list(range(J)),
              "skeleton": 0, "inverseBindMatrices": ibm_acc}]
    marker_node = {"name": "skeleton_markers", "mesh": 0, "skin": 0}
    nodes.append(marker_node)
    marker_idx = J
    scene_roots = [0, marker_idx]

    anim_channels = []
    anim_samplers = []
    for j in range(J):
        anim_samplers.append({"input": time_acc, "output": rot_acc[j],
                              "interpolation": "LINEAR"})
        anim_channels.append({"sampler": len(anim_samplers) - 1,
                              "target": {"node": j, "path": "rotation"}})
    if root_is_animated:
        anim_samplers.append({"input": time_acc, "output": root_trans_acc,
                              "interpolation": "LINEAR"})
        anim_channels.append({"sampler": len(anim_samplers) - 1,
                              "target": {"node": 0, "path": "translation"}})

    # face: placeholder head mesh with 52 morph targets + weights animation
    face_info = {"morph_targets": 0, "blendshape_names": [], "weights_channel": False}
    if face_tracks is not None and include_face_mesh:
        bs_names = [str(n) for n in (face_tracks.get("blendshape_names") or ARKIT_52)]
        bs = np.asarray(face_tracks.get("blendshapes"), dtype=np.float64)
        if bs.ndim == 2 and bs.shape[0] > 0 and bs.shape[1] == len(bs_names):
            if bs.shape[0] < T:
                bs = np.vstack([bs, np.repeat(bs[-1:], T - bs.shape[0], axis=0)])
            elif bs.shape[0] > T:
                bs = bs[:T]
            fpos, ftris, fdeltas, target_names = _face_mesh(bs_names)
            fpos = fpos * scale
            fdeltas = fdeltas * scale
            fpos_acc = g.add(fpos, 5126, "VEC3", target=34962, minmax=True)
            ftri_acc = g.add(ftris.reshape(-1), 5123, "SCALAR", target=34963)
            targets = []
            for k in range(len(target_names)):
                dacc = g.add(fdeltas[k], 5126, "VEC3", target=34962, minmax=True)
                targets.append({"POSITION": dacc})
            meshes.append({
                "name": "face_head",
                "primitives": [{
                    "attributes": {"POSITION": fpos_acc},
                    "indices": ftri_acc, "material": 0, "mode": 4, "targets": targets,
                }],
                "weights": [0.0] * len(target_names),
                "extras": {"targetNames": target_names},
            })
            head_i = names.index("head") if "head" in names else 0
            face_node_idx = len(nodes)
            nodes.append({"name": "face_head", "mesh": len(meshes) - 1,
                          "extras": {"targetNames": target_names}})
            nodes[head_i].setdefault("children", []).append(face_node_idx)
            w_acc = g.add(bs.reshape(-1), 5126, "SCALAR")
            w_sampler = len(anim_samplers)
            anim_samplers.append({"input": time_acc, "output": w_acc,
                                  "interpolation": "LINEAR"})
            anim_channels.append({"sampler": w_sampler,
                                  "target": {"node": face_node_idx, "path": "weights"}})
            face_info = {"morph_targets": len(target_names),
                         "blendshape_names": target_names,
                         "weights_channel": True, "node": face_node_idx,
                         "mesh": len(meshes) - 1}
    elif face_tracks is not None:
        # fall back to morph targets even if weights are absent
        bs_names = [str(n) for n in (face_tracks.get("blendshape_names") or ARKIT_52)]
        face_info["blendshape_names"] = bs_names

    gltf = {
        "asset": {"version": "2.0", "generator": "Light Mocap glTF exporter"},
        "scene": 0,
        "scenes": [{"name": "light_mocap", "nodes": scene_roots}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "skins": skins,
        "animations": [{"name": "motion", "samplers": anim_samplers,
                        "channels": anim_channels}],
        "accessors": g.accessors,
        "bufferViews": g.views,
        "buffers": [{"byteLength": len(g.bin)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(js) % 4:
        js += b" "
    binc = bytes(g.bin)
    while len(binc) % 4:
        binc += b"\x00"
    total = 12 + 8 + len(js) + 8 + len(binc)
    with open(out_path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A))
        fh.write(js)
        fh.write(struct.pack("<II", len(binc), 0x004E4942))
        fh.write(binc)
    return {"path": str(out_path), "bytes": total, "frames": T, "joints": J,
            "nodes": len(nodes), "meshes": len(meshes), "materials": len(materials),
            "accessors": len(gltf["accessors"]), "fps": float(fps),
            "animation_channels": len(anim_channels),
            "skin_joints": J, "face": face_info}


# --------------------------------------------------------------- read back
def read_glb(path: str | Path) -> dict:
    """Parse a .glb file: returns {"json": ..., "bin": bytes, "arrays":
    accessor index -> numpy array}.  Raises MocapError on malformed files."""
    data = Path(path).read_bytes()
    if len(data) < 20:
        raise MocapError("glTF: file too short")
    magic, ver, total = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise MocapError("glTF: bad magic (not a .glb)")
    if ver != 2:
        raise MocapError(f"glTF: unsupported version {ver}")
    if total != len(data):
        raise MocapError(f"glTF: header length {total} != file size {len(data)}")
    off = 12
    js = None
    binb = b""
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        chunk = data[off:off + clen]
        off += clen
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            binb = chunk
    if js is None:
        raise MocapError("glTF: missing JSON chunk")
    arrays = {}
    for ai, acc in enumerate(js.get("accessors", [])):
        bv = js["bufferViews"][acc["bufferView"]]
        dt, sz = _CTYPE[acc["componentType"]]
        ncomp = _NCOMP[acc["type"]]
        start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        stride = int(bv.get("byteStride", sz * ncomp))
        if "byteStride" in bv and stride != sz * ncomp:
            raw = bytearray()
            for k in range(count):
                o = start + k * stride
                raw.extend(binb[o:o + sz * ncomp])
            arr = np.frombuffer(bytes(raw), dtype=dt)
        else:
            arr = np.frombuffer(binb, dtype=dt, count=count * ncomp, offset=start)
        arrays[ai] = arr.reshape(count, ncomp) if ncomp > 1 else arr.copy()
    return {"json": js, "bin": binb, "arrays": arrays}


def _mat_from_quat(q):
    R = matrix_from_quat(np.asarray(q, dtype=np.float64))
    M = np.eye(4)
    M[:3, :3] = R
    return M


def verify_glb(path: str | Path, bvh_path: str | Path | None = None,
               face_json: str | Path | None = None) -> dict:
    """Read the .glb back, recompute FK from its nodes + animation channels
    and compare with the BVH (position and world-rotation error), and compare
    the weights animation with the .face.json when supplied."""
    from .bvh import fk_from_parsed, parse_bvh, world_rotations_from_parsed

    gl = read_glb(path)
    js, arr = gl["json"], gl["arrays"]
    nodes = js["nodes"]
    n_nodes = len(nodes)
    parent = [-1] * n_nodes
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[c] = i
    anim = (js.get("animations") or [{}])[0]
    samplers = anim.get("samplers", [])
    channels = anim.get("channels", [])
    rot_ch = {}
    tr_ch = {}
    wt_ch = None
    time_ref = None
    for ch in channels:
        tgt = ch["target"]
        s = samplers[ch["sampler"]]
        inp = arr[s["input"]].astype(np.float64).reshape(-1)
        out = arr[s["output"]].astype(np.float64)
        if time_ref is None:
            time_ref = inp
        path_ = tgt["path"]
        if path_ == "rotation":
            rot_ch[tgt["node"]] = out.reshape(len(inp), 4)
        elif path_ == "translation":
            tr_ch[tgt["node"]] = out.reshape(len(inp), 3)
        elif path_ == "weights":
            wt_ch = (tgt["node"], out, len(inp))
    if time_ref is not None:
        T = len(time_ref)
        fps = float(1.0 / max(time_ref[1] - time_ref[0], 1e-9)) if T > 1 else 30.0
    else:
        T, fps = 0, 30.0
    # FK over all nodes
    world_pos = np.zeros((T, n_nodes, 3))
    world_rot = np.zeros((T, n_nodes, 3, 3))
    order = []
    seen = set()

    def visit(i):
        if i in seen:
            return
        if parent[i] >= 0 and parent[i] not in seen:
            visit(parent[i])
        seen.add(i)
        order.append(i)

    for i in range(n_nodes):
        visit(i)
    for t in range(T):
        for i in order:
            nd = nodes[i]
            tr = tr_ch[i][t] if i in tr_ch else np.asarray(nd.get("translation", [0, 0, 0]), float)
            q = rot_ch[i][t] if i in rot_ch else np.asarray(nd.get("rotation", [0, 0, 0, 1]), float)
            Rlocal = matrix_from_quat(q)
            if parent[i] < 0:
                world_pos[t, i] = tr
                world_rot[t, i] = Rlocal
            else:
                pa = parent[i]
                world_pos[t, i] = world_pos[t, pa] + world_rot[t, pa] @ tr
                world_rot[t, i] = world_rot[t, pa] @ Rlocal
    res = {"path": str(path), "n_nodes": n_nodes, "n_frames": T, "fps": round(fps, 3),
           "n_animation_channels": len(channels),
           "n_morph_targets": 0, "morph_target_names": [],
           "morph_animation": wt_ch is not None,
           "gltf_asset": js.get("asset")}
    meshes = js.get("meshes", [])
    for m in meshes:
        prims = m.get("primitives", [])
        if prims and prims[0].get("targets"):
            res["n_morph_targets"] = len(prims[0]["targets"])
            res["morph_target_names"] = (m.get("extras") or {}).get("targetNames") or \
                (prims[0].get("extras") or {}).get("targetNames") or []
    # find joint node names -> index
    node_by_name = {nd.get("name"): i for i, nd in enumerate(nodes)}
    if bvh_path is not None:
        d = parse_bvh(str(bvh_path))
        names = list(d["names"])
        idx = []
        for nm in names:
            if nm not in node_by_name:
                raise MocapError(f"glTF round-trip: joint '{nm}' not found in .glb")
            idx.append(node_by_name[nm])
        pos_bvh = fk_from_parsed(d)
        rot_bvh = world_rotations_from_parsed(d)
        ncmp = min(T, pos_bvh.shape[0])
        pos_gl = world_pos[:ncmp][:, idx, :]
        # Z-up exports carry the -90 deg X rotation on the root joint only
        # (the BVH writer does the same); world positions/rotations of the .glb
        # are the BVH's rotated by that constant, so compare after removing it
        # (the root-local rotation is still compared as-is)
        Rup = np.eye(3)
        if ncmp and len(idx) and idx[0] < n_nodes:
            Rg0 = world_rot[0, idx[0]]
            Rb0 = rot_bvh[0, 0]
            cand = Rb0.T @ Rg0
            if np.allclose(cand.T @ cand, np.eye(3), atol=1e-4) and float(np.trace(cand)) < 2.9:
                Rup = cand
        pos_bvh_c = pos_bvh[:ncmp] @ Rup.T
        err = np.linalg.norm(pos_gl - pos_bvh_c, axis=-1) * 1000.0
        Rg = world_rot[:ncmp][:, idx, :, :]
        Rb = np.einsum("ij,t...jk->t...ik", Rup.T, rot_bvh[:ncmp])
        rel = np.swapaxes(Rb, -1, -2) @ Rg
        tr = np.clip((rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1.0) / 2.0, -1, 1)
        rerr = np.degrees(np.arccos(tr))
        res["bvh_joints"] = len(names)
        res["axis_fix_deg"] = round(float(np.degrees(np.arccos(np.clip((np.trace(Rup) - 1.0) / 2.0, -1.0, 1.0)))), 3)
        res["frames_compared"] = int(ncmp)
        res["position_error_mm"] = {"mean": round(float(err.mean()), 4),
                                    "p95": round(float(np.percentile(err, 95)), 4),
                                    "max": round(float(err.max()), 4)}
        res["rotation_error_deg"] = {"mean": round(float(rerr.mean()), 4),
                                     "p95": round(float(np.percentile(rerr, 95)), 4),
                                     "max": round(float(rerr.max()), 4)}
        if wt_ch is not None and face_json is not None:
            fj = json.loads(Path(face_json).read_text(encoding="utf-8"))
            bs = np.asarray(fj.get("blendshapes", []), dtype=np.float64)
            n_w = res["n_morph_targets"]
            wat = wt_ch[1].reshape(-1, max(n_w, 1))
            ncmpw = min(len(wat), len(bs))
            if ncmpw > 0 and bs.size:
                werr = np.abs(wat[:ncmpw] - bs[:ncmpw])
                res["face_weight_error"] = {
                    "mean_abs": round(float(werr.mean()), 6),
                    "max_abs": round(float(werr.max()), 6),
                    "frames_compared": int(ncmpw),
                    "names_match": list(res["morph_target_names"]) == list(fj.get("blendshape_names", [])),
                }
    return res
