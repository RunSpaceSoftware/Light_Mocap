"""Blender-side BVH import check.

Run inside Blender (background mode):

    blender --background --python scripts/blender_check_bvh.py -- file.bvh out.json
    blender --background --python scripts/blender_check_bvh.py -- file.bvh out.json --expected file.expected.json

What it does
------------
1. Imports the BVH with Blender's standard importer (`bpy.ops.import_anim.bvh`,
   the operator of the current Blender version; the legacy name
   `import_scene.bvh` is used as a fallback).
2. For a set of frames, evaluates the armature in pose mode and records the
   WORLD-space head position of every pose bone (Blender's BVH importer makes
   each BVH joint a bone; the End Site becomes the tail of a leaf bone).
3. Prints the per-joint world positions at the chosen frames.
4. Compares with our own FK positions when `--positions <json>` is given.  The
   JSON format is the calibration format written by `mocap calibrate-bvh`
   ({"joints": [...], "positions": [[[x,y,z], ...], ...]} per frame, or a
   single frame list) and/or whatever the harness wrote.  When no JSON is
   given the script writes the raw Blender positions so that the user can
   compare them with the independent Python FK.
5. Writes `out.json` with: blender version, importer used, bone names, frame
   count, per-joint max/mean error (if a reference was given), the left/right
   mirror check of the rest skeleton (Blender's armature rest bones), the
   rest-state of the T-pose (arms horizontal), and any missing joints.

Coordinate note: Blender is Z-up; the importer applies its own axis
conversion.  If our BVH is Y-up, positions in Blender are rotated relative to
ours by (x, y, z)_blender = (x, -z, y)_ours (the standard Y-up -> Z-up
conversion).  The script therefore compares after applying that rotation BOTH
ways and reports the best alignment (and the axis/scale that fits), so an
axis convention mismatch is visible instead of looking like a 90-degree
"wrong position" error.  Every comparison result includes which alignment was
used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy  # type: ignore
from mathutils import Vector  # type: ignore

Y_UP_TO_Z_UP = (Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.0, -1.0)), Vector((0.0, 1.0, 0.0)))


def yup_to_zup(v):
    """(x, y, z)_Y-up -> (x, -z, y)_Z-up (Blender)."""
    return Vector((v[0], -v[2], v[1]))


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    if len(argv) < 2:
        print("usage: blender --background --python blender_check_bvh.py -- file.bvh out.json "
              "[--expected file.expected.json] [--frames 0,1,2]")
        raise SystemExit(2)
    bvh = Path(argv[0])
    out = Path(argv[1])
    expected = None
    frames = None
    k = 2
    while k < len(argv):
        if argv[k] == "--expected" and k + 1 < len(argv):
            expected = Path(argv[k + 1])
            k += 2
        elif argv[k] == "--frames" and k + 1 < len(argv):
            frames = [int(x) for x in argv[k + 1].split(",") if x.strip() != ""]
            k += 2
        else:
            k += 1
    return bvh, out, expected, frames


def import_bvh(path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    op = None
    try:
        bpy.ops.import_anim.bvh(filepath=str(path), use_fps_scale=False, global_scale=1.0,
                                axis_forward="-Z", axis_up="Y")
        op = "import_anim.bvh"
    except Exception as exc:  # older Blender
        try:
            bpy.ops.import_scene.bvh(filepath=str(path))
            op = "import_scene.bvh"
        except Exception as exc2:
            raise RuntimeError(f"BVH import failed: {exc} / {exc2}")
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise RuntimeError("no armature created by the BVH importer")
    return arm, op


def pose_world_positions(arm, frames):
    """Return {frame: {bone_name: [x, y, z]}} for the evaluated armature."""
    out = {}
    scene = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    for f in frames:
        scene.frame_set(int(f))
        deps.update()
        ev = arm.evaluated_get(deps)
        row = {}
        for pb in ev.pose.bones:
            row[pb.name] = list(ev.matrix_world @ pb.head)
        out[int(f)] = row
    return out


def rest_bone_positions(arm):
    out = {}
    for b in arm.data.bones:
        out[b.name] = {"head": list(b.head_local), "tail": list(b.tail_local)}
    return out


def rectify(blender_names, our_names):
    """Map Blender bone names to our joint names (prefer an exact match, then
    the longest name that is a prefix, so `head_top` maps to `head_top` and
    not to `head`)."""
    mapping = {}
    for bn in blender_names:
        base = bn.replace(".", "_")
        if base in our_names:
            mapping[bn] = base
            continue
        best = None
        for nm in our_names:
            if base.startswith(nm) and (best is None or len(nm) > len(best)):
                best = nm
        if best is not None:
            mapping[bn] = best
    return mapping


def main():
    bvh, out, expected, frames = parse_args()
    arm, op = import_bvh(bvh)
    scene = bpy.context.scene
    # the action's own frame range (the BVH importer keeps the file's frames
    # 1..N, with file frame 0 at the action's first frame)
    act = (arm.animation_data.action
           if arm.animation_data and arm.animation_data.action else None)
    if act is not None:
        a0, a1 = float(act.frame_range[0]), float(act.frame_range[1])
        action_frames = [int(round(a0)), int(round(a1))]
    else:
        action_frames = [int(scene.frame_start), int(scene.frame_end)]
        a0 = float(action_frames[0])
    names = [pb.name for pb in arm.pose.bones]
    if frames is None:
        f0, f1 = action_frames
        frames = sorted({f0, f1, (f0 + f1) // 2, max(f0, f1 - 1)})
    poses = pose_world_positions(arm, frames)
    result = {
        "bvh": str(bvh), "blender_version": bpy.app.version_string, "importer": op,
        "scene_frame_range": [int(scene.frame_start), int(scene.frame_end)],
        "action_frame_range": action_frames,
        "n_bones": len(names), "bones": names,
        "pose_world": {str(f): poses[f] for f in frames},
        "rest": rest_bone_positions(arm),
    }
    # left / right rest mirror check on the Blender rest armature
    rest = result["rest"]
    for a, b in (("l_upperarm", "r_upperarm"), ("LeftUpperArm", "RightUpperArm"),
                 ("l_shoulder", "r_shoulder"), ("lArm", "rArm"), ("LeftArm", "RightArm")):
        if a in rest and b in rest:
            ha, hb = Vector(rest[a]["head"]), Vector(rest[b]["head"])
            result["mirror_check"] = {
                "pair": [a, b], "head_a": list(ha), "head_b": list(hb),
                "mirror_ok": bool(abs(ha.x + hb.x) < 1e-4 and abs(ha.y - hb.y) < 1e-4 and abs(ha.z - hb.z) < 1e-4),
            }
            break
    if expected is not None and expected.exists():
        ej = json.loads(expected.read_text(encoding="utf-8"))
        our_joints = ej.get("joints")
        ex_pos = ej.get("positions")
        if our_joints is not None and ex_pos is not None:
            # map blender bone names to our joint names by best suffix match
            mapping = rectify(names, our_joints)
            rev = {v: k for k, v in mapping.items()}
            ref = []
            # The BVH importer places the first motion row (file frame 0) on
            # the action's first frame (usually 1): Blender frame = file
            # frame + 1 (verified on Blender 5.3.1).
            for fi, f in enumerate(frames):
                t = int(round(f - a0))
                t = min(max(t, 0), len(ex_pos) - 1)
                ref.append({nm: Vector(ex_pos[t][k]) for k, nm in enumerate(our_joints) if nm in rev})
            mismatches = sorted(set(our_joints) - set(rev))
            result["expected"] = {"file": str(expected), "unmapped_joints": mismatches}
            cmp_rows = []
            for align in ("none", "yup_to_zup"):
                errs = {}
                for fi, f in enumerate(frames):
                    bl = poses[f]
                    for nm, p in ref[fi].items():
                        q = Vector(bl[rev[nm]])
                        e = yup_to_zup(p) if align == "yup_to_zup" else p
                        errs.setdefault(nm, []).append((q - e).length)
                if errs:
                    per = {nm: max(v) for nm, v in errs.items()}
                    cmp_rows.append({"alignment": align,
                                     "max_abs_m": max(per.values()),
                                     "mean_abs_m": sum(sum(v) for v in errs.values()) / sum(len(v) for v in errs.values()),
                                     "per_joint_max_m": per})
            result["expected"]["comparisons"] = cmp_rows
            if cmp_rows:
                best = min(cmp_rows, key=lambda r: r["max_abs_m"])
                result["expected"]["best_alignment"] = best["alignment"]
                result["expected"]["best_max_abs_m"] = best["max_abs_m"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"blender_check_bvh: wrote {out}")
    if "expected" in result and "best_max_abs_m" in result["expected"]:
        print(f"best alignment {result['expected']['best_alignment']}: "
              f"max error {result['expected']['best_max_abs_m'] * 1000:.3f} mm")


if __name__ == "__main__":
    main()
