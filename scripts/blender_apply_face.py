"""Apply Light Mocap `.face.json` blendshape curves to a Blender mesh.

The BVH carries the body (and head/neck rotation); `.face.json` next to it
holds the 52 ARKit-named blendshape weights per frame.  This script creates the
missing shape keys (or reuses existing ones with matching names) on the chosen
mesh and inserts one keyframe per frame per shape key, using LINEAR
interpolation.

Run inside Blender (Scripting workspace > Open > Run Script, then fill the
parameters in the operator panel), or headless:

    blender --background --python scripts/blender_apply_face.py -- ^
        --face C:/path/clip.face.json --mesh FaceMesh

Pure helpers (parse_args, load_face, match_shape_key, rows_to_keys) do not
import bpy so they can be tested outside Blender.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


DEFAULT_SUFFIX_MAP = {
    "Left": (".L", "_L", "L"),
    "Right": (".R", "_R", "R"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Keyframe Blender shape keys from a Light Mocap .face.json file")
    p.add_argument("--face", required=True, help="path to the <clip>.face.json file")
    p.add_argument("--mesh", default="", help="target mesh object name (empty: use the active mesh)")
    p.add_argument("--start-frame", type=int, default=1, help="first Blender frame (default 1)")
    p.add_argument("--fps", type=float, default=0.0,
                   help="timeline fps (default: fps stored in the face file; must match the scene fps)")
    p.add_argument("--suffix-style", choices=["blender", "underscore", "none"], default="blender",
                   help="how ARKit Left/Right names map to Blender keys: mouthSmileLeft -> "
                        "mouthSmile.L (blender, default), mouthSmile_L (underscore), or require exact names (none)")
    p.add_argument("--create-missing", action="store_true", default=True,
                   help="create shape keys that do not exist yet (default on)")
    p.add_argument("--no-create-missing", dest="create_missing", action="store_false",
                   help="only drive shape keys that already exist on the mesh")
    p.add_argument("--clear-action", action="store_true",
                   help="clear the mesh's existing shape key keyframes before inserting new ones")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def load_face(path: str | Path) -> dict:
    """Read a .face.json file; returns dict with names, values (T x N floats), fps, n_frames."""
    p = Path(path)
    d = json.loads(p.read_text(encoding="utf-8"))
    names = list(d.get("blendshape_names") or [])
    values = d.get("blendshapes") or []
    if not names:
        raise ValueError(f"{p}: no blendshape_names in file")
    if values and len(values[0]) != len(names):
        raise ValueError(f"{p}: blendshapes rows have {len(values[0])} columns, "
                         f"expected {len(names)} names")
    return {
        "path": str(p),
        "format": d.get("format"),
        "fps": float(d.get("fps") or 30.0),
        "n_frames": int(d.get("n_frames") or len(values)),
        "names": names,
        "values": values,
        "states": d.get("states") or [],
        "yaw_deg": d.get("yaw_deg") or [],
        "pitch_deg": d.get("pitch_deg") or [],
    }


def candidate_names(name: str, suffix_style: str = "blender") -> list[str]:
    """Possible Blender shape-key names for an ARKit blendshape name, in order."""
    out = [name]
    if suffix_style == "none":
        return out
    for side, suffixes in DEFAULT_SUFFIX_MAP.items():
        if name.endswith(side):
            base = name[: -len(side)]
            for s in suffixes:
                out.append(base + s)
    return out


def match_shape_key(name: str, key_names: list[str] | set[str], suffix_style: str = "blender") -> str | None:
    """Return the existing shape-key name matching an ARKit blendshape name."""
    kset = set(key_names)
    for cand in candidate_names(name, suffix_style):
        if cand in kset:
            return cand
    low = {k.lower(): k for k in kset}
    for cand in candidate_names(name, suffix_style):
        if cand.lower() in low:
            return low[cand.lower()]
    return None


def rows_to_keys(face: dict) -> int:
    """Number of frames keyed (same as n_frames / row count)."""
    return int(min(int(face.get("n_frames") or 0), len(face.get("values") or [])) or len(face.get("values") or []))


def _target_mesh(mesh_name: str):
    import bpy  # noqa: PLC0415 - only inside Blender

    obj = bpy.data.objects.get(mesh_name) if mesh_name else bpy.context.active_object
    if obj is None:
        raise RuntimeError(f"mesh object not found: {mesh_name!r} (set --mesh Name)")
    if obj.type != "MESH":
        raise RuntimeError(f"object {obj.name!r} is a {obj.type}, expected MESH")
    return obj


def apply_face(face: dict, mesh_name: str = "", start_frame: int = 1,
               fps: float = 0.0, suffix_style: str = "blender",
               create_missing: bool = True, clear_action: bool = False,
               quiet: bool = False) -> dict:
    """Keyframe shape keys on the mesh from a loaded face dict.  Requires bpy.
    Returns a report dict: {"mesh", "keyed", "missing", "created", "n_frames"}."""
    import bpy  # noqa: PLC0415

    obj = _target_mesh(mesh_name)
    scene = bpy.context.scene
    fps_file = float(face.get("fps") or 30.0)
    fps_use = float(fps) if fps and fps > 0 else fps_file
    if abs(float(scene.render.fps) - fps_use) > 1e-3 and not quiet:
        print(f"[face] warning: scene fps {scene.render.fps} != face fps {fps_use:g}; "
              f"keyframes are inserted one per frame from frame {start_frame}. "
              f"Set Output Properties > Frame Rate to {fps_use:g} for real-time playback.")
    names = list(face["names"])
    values = list(face["values"])
    n_frames = rows_to_keys(face)

    keys = obj.data.shape_keys
    if keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
        keys = obj.data.shape_keys
    key_names = [kb.name for kb in keys.key_blocks]

    targets: dict[int, str] = {}
    missing: list[str] = []
    created: list[str] = []
    for ci, name in enumerate(names):
        kn = match_shape_key(name, key_names, suffix_style)
        if kn is None:
            if not create_missing:
                missing.append(name)
                continue
            kb = obj.shape_key_add(name=name, from_mix=False)
            kb.value = 0.0
            kn = kb.name
            key_names.append(kn)
            created.append(kn)
        targets[ci] = kn

    if clear_action and keys.animation_data and keys.animation_data.action:
        act = keys.animation_data.action
        for fc in list(act.fcurves):
            act.fcurves.remove(fc)

    blocks = {kb.name: kb for kb in keys.key_blocks}
    scale = float(fps_file) / float(fps_use) if fps_use > 0 else 1.0
    keyed_frames = 0
    for t in range(n_frames):
        frame = int(round(start_frame + t * scale))
        row = values[t]
        for ci, kn in targets.items():
            kb = blocks[kn]
            kb.value = float(row[ci])
            kb.keyframe_insert(data_path="value", frame=frame)
        keyed_frames += 1
    # linear interpolation keeps the dense per-frame curves exact
    ad = keys.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    rep = {"mesh": obj.name, "keyed": sorted(set(targets.values())),
           "missing": missing, "created": created, "n_frames": keyed_frames,
           "start_frame": int(start_frame), "end_frame": int(round(start_frame + max(n_frames - 1, 0) * scale))}
    if not quiet:
        print(f"[face] mesh {obj.name}: keyed {len(rep['keyed'])} shape keys, "
              f"{keyed_frames} frames (start {start_frame}, end {rep['end_frame']})")
        if created:
            print(f"[face] created {len(created)} shape keys: " + ", ".join(created[:8])
                  + (" ..." if len(created) > 8 else ""))
        if missing:
            print(f"[face] missing {len(missing)} shape keys (not on mesh, not created): "
                  + ", ".join(missing))
    return rep


def _run_from_operator() -> None:
    """Entry point when Run Script is clicked in Blender's Text Editor: use the
    script's own stored parameters or defaults; the console output goes to the
    Blender System Console.  Edit FACE_JSON / MESH_NAME below or use the
    headless command form."""
    face_path = globals().get("FACE_JSON", "")
    mesh_name = globals().get("MESH_NAME", "")
    if not face_path:
        print("[face] set FACE_JSON = r'C:/path/clip.face.json' at the top of this script, "
              "or run: blender --background --python scripts/blender_apply_face.py -- "
              "--face clip.face.json --mesh FaceMesh")
        return
    face = load_face(face_path)
    apply_face(face, mesh_name=mesh_name)


def main(argv: list[str] | None = None) -> int:
    if argv is None and "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    args = parse_args(argv)
    try:
        import bpy  # noqa: F401
    except ImportError:
        print("This script must be run inside Blender (bpy not found). "
              "Usage: blender --background --python scripts/blender_apply_face.py -- "
              "--face <clip.face.json> --mesh <MeshName>")
        return 2
    face = load_face(args.face)
    apply_face(face, mesh_name=args.mesh, start_frame=args.start_frame, fps=args.fps,
               suffix_style=args.suffix_style, create_missing=args.create_missing,
               clear_action=args.clear_action, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
        _in_blender = True
    except ImportError:
        _in_blender = False
    if _in_blender and "--" not in sys.argv:
        _run_from_operator()
    else:
        sys.exit(main())
