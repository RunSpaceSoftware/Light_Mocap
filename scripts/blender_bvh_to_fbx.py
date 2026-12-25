"""Convert a Light Mocap BVH to FBX for Unreal Engine, via Blender.

Unreal does not import BVH.  Its native skeletal-animation path is FBX
(glTF also imports through Interchange in UE5, but FBX is the most
battle-tested route for skeletal animation + IK Retargeter work).
This script runs INSIDE Blender (Blender is an external tool, GPL;
Light Mocap itself gains no dependency):

    blender --background --python scripts/blender_bvh_to_fbx.py -- \\
        in.bvh out.fbx [--rename-unreal]

What it does
------------
1. Imports the BVH with Blender's importer (axis_forward=-Z, axis_up=Y,
   no fps scaling), so bone world positions match the BVH FK.
2. Sets the scene fps from the BVH Frame Time (30 fps for DOOOOM), so
   the FBX animation duration is the clip duration, not rescaled.
3. Renames the armature object to `root` (Unreal turns the armature
   object into the root bone; `pelvis` stays its first child, which is
   the Manny/Quinn layout root > pelvis).
4. Optionally renames bones to UE5 Manny names (pelvis, spine_01,
   spine_03, neck_01, head, upperarm_l/r, lowerarm, hand, thigh, calf,
   foot, ball, thumb_01..03, ...) using mocap/retarget.py's map, so
   the IK Retargeter auto-maps most chains.  Helper joints with no
   Manny equivalent (heel, hand_l/hand_r palm helpers, head_top) keep
   their Light Mocap names.
5. Exports FBX with UE-oriented settings: unit conversion in the FBX
   header (FBX_SCALE_UNITS, so no 100x root scale in Unreal), no leaf
   bones, baked animation, primary bone axis Y / secondary X.

Verified 2026-12-25 with Blender 4.5.14 LTS headless on DOOOOM_best.bvh
(24 joints): FBX re-imported into Blender, 24 bones, scale 1.0, pose
positions within ~1 frame of interpolation of the BVH FK.  Import
into Unreal itself is unverified (no UE install here); see
docs/EXPORTING.md for the exact UE5 steps.
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy  # type: ignore

# Light Mocap joint -> UE5 Manny bone (mirrors mocap/retarget.py _BODY_UNREAL
# plus fingers; kept inline so the script runs in Blender's Python without
# the project package installed).
UNREAL_NAMES = {
    "pelvis": "pelvis", "spine": "spine_01", "thorax": "spine_03",
    "neck": "neck_01", "head": "head",
    "l_shoulder": "upperarm_l", "l_elbow": "lowerarm_l", "l_wrist": "hand_l",
    "r_shoulder": "upperarm_r", "r_elbow": "lowerarm_r", "r_wrist": "hand_r",
    "l_hip": "thigh_l", "l_knee": "calf_l", "l_ankle": "foot_l", "l_toe": "ball_l",
    "r_hip": "thigh_r", "r_knee": "calf_r", "r_ankle": "foot_r", "r_toe": "ball_r",
}
for _side in ("l", "r"):
    for _finger in ("thumb", "index", "middle", "ring", "pinky"):
        _segs = ("cmc", "mcp", "ip") if _finger == "thumb" else ("mcp", "pip", "dip")
        for _k, _seg in enumerate(_segs):
            UNREAL_NAMES[f"{_side}_{_finger}_{_seg}"] = f"{_finger}_{_k + 1:02d}_{_side}"


def bvh_fps(path: Path) -> float:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().lower().startswith("frame time:"):
            dt = float(line.split(":", 1)[1])
            return 1.0 / dt if dt > 0 else 30.0
    return 30.0


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        print("usage: blender --background --python blender_bvh_to_fbx.py -- "
              "in.bvh out.fbx [--rename-unreal]")
        raise SystemExit(2)
    bvh, fbx = Path(argv[0]), Path(argv[1])
    rename = "--rename-unreal" in argv[2:]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_anim.bvh(filepath=str(bvh), use_fps_scale=False,
                            global_scale=1.0, axis_forward="-Z", axis_up="Y")
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise RuntimeError("no armature created by the BVH importer")
    fps = bvh_fps(bvh)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))
    scene.render.fps_base = scene.render.fps / fps if fps else 1.0
    arm.name = "root"
    if rename:
        # rename via edit bones so pose/action channels follow
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        # palm helpers first: hand_l/hand_r would collide with the
        # renamed wrists (Manny hand_l/hand_r)
        for bone in arm.data.edit_bones:
            if bone.name in ("hand_l", "hand_r"):
                bone.name = "palm_" + bone.name[-1]
        for bone in arm.data.edit_bones:
            if bone.name in UNREAL_NAMES:
                bone.name = UNREAL_NAMES[bone.name]
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    fbx.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(
        filepath=str(fbx), use_selection=True, object_types={"ARMATURE"},
        apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS",
        axis_forward="-Z", axis_up="Y", add_leaf_bones=False,
        bake_anim=True, bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False,
        bake_anim_step=1.0, bake_anim_simplify_factor=0.0,
        primary_bone_axis="Y", secondary_bone_axis="X")
    print(f"blender_bvh_to_fbx: wrote {fbx} "
          f"({len(arm.data.bones)} bones, scene fps {fps:g}, "
          f"rename_unreal={rename})")


if __name__ == "__main__":
    main()
