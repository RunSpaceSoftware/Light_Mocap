# Exporting to Blender and Unreal Engine

Verified 2026-12-25 with Blender 4.5.14 LTS (headless, Linux) on the
owner's DOOOOM exports (24-joint and 64-joint hands). Unreal Engine is
not installed in the dev environment: the UE5 steps below follow Epic's
documented Interchange/FBX import behaviour and are marked unverified
where they have not been run in the editor.

## What the files contain

- **BVH** (`.bvh`): Y-up, metres, ZXY channels, T-pose rest (default),
  one motion row per source frame, root = `pelvis` with translation.
  24 joints, or 64 with hands/fingers.
- **glTF** (`.glb`): glTF 2.0 binary, Y-up, metres (glTF convention),
  one skin (`light_mocap_skeleton`, joints = the BVH joints), a
  placeholder joint-marker mesh skinned to it, one animation
  (`motion`: rotation per joint + root translation; plus a morph
  `weights` channel when face is on). Khronos glTF-Validator:
  0 errors / 0 warnings on both DOOOOM files.
- **Retarget map** (`.retarget.json`): joint correspondences for
  Mixamo / Rigify / Unity Humanoid / Unreal (Manny names). It does not
  bake rotations; the target rig's retargeter does axis alignment.

## Blender (verified)

BVH: `File > Import > Motion Capture (.bvh)` with the defaults
(forward -Z, up Y). The armature imports upright (Blender converts
Y-up to its Z-up), action frames 1..N (file frame 0 lands on Blender
frame 1), 24 or 64 bones with the Light Mocap names, rest pose is the
T-pose (arms horizontal, left/right mirrored). Measured: pose-bone
world positions vs the BVH FK at frames 1/60/120/180/230 agree to
max 0.001 mm (24 and 64 joints). Numerical check any time with:

```powershell
blender --background --python scripts/blender_check_bvh.py -- clip.bvh out.json
```

glTF: `File > Import > glTF 2.0 (.glb)`. Armature `light_mocap_skeleton`
plus the marker mesh (and `face_head` morph mesh when face is on).
Bone world positions match the BVH FK to max 0.001 mm at matching
times. Note the frame rate: glTF keys are in seconds, so Blender
rescales them to the scene fps (a 230-frame 30 fps clip shows an
action range of 0..183.2 at Blender's default 24 fps; duration is
preserved). Set the scene fps to the clip fps if you want
frame-for-frame keys.

Scale is metres in both files and imports at scale 1.0 (a ~1.6 m
character). Keep the export axis setting at Y-up (the default) for
Blender; the Z-up export option is for tools that expect raw Z-up.

## Unreal Engine 5

Unreal does not import BVH. Two routes:

### Route A: FBX via Blender (recommended, conversion verified)

```powershell
blender --background --python scripts/blender_bvh_to_fbx.py -- clip.bvh clip.fbx --rename-unreal
```

This renames the armature object to `root` (Unreal turns it into the
root bone, `pelvis` first child — the Manny layout), renames bones to
UE5 Manny names (`pelvis`, `spine_01`, `spine_03`, `neck_01`, `head`,
`upperarm_l/r`, `lowerarm`, `hand`, `thigh`, `calf`, `foot`, `ball`,
`thumb_01..03`, ...; heel/palm/head_top helpers keep Light Mocap
names, palm helpers become `palm_l/r`), sets the scene fps from the
BVH frame time, and exports FBX with unit conversion in the header
(no 100x root scale), no leaf bones, baked animation. Verified by
re-importing the FBX into Blender (24/64 bones, scale 1.0, poses
match the BVH). The FBX carries only the skeleton + animation (no
mesh): import it onto an existing Skeleton, or let UE create a
skeleton from it and retarget.

UE5 import (unverified in-editor): drag the `.fbx` into the Content
Browser. In the Interchange dialog keep Convert Scene / Convert
Scene Unit on, Import Animations on, sample rate 30 Hz (match the
clip). To play on Manny/Quinn: right-click the Anim Sequence >
Retarget Animations, or build an IK Rig for the imported skeleton
(pelvis = retarget root; chains Spine/Head/ArmL/ArmR/LegL/LegR —
names already match Manny, so auto-mapping should find them; there is
no clavicle and no `spine_02`, map spine_01->spine_01 and
spine_03->spine_03) and use an IK Retargeter against
`IK_UE5_Mannequin`. Enable Root Motion on the sequence only if you
want the pelvis travel to drive the capsule; note the root bone here
is the armature `root` at the origin and the travel is on `pelvis`,
so for gameplay root motion either retarget (the retargeter moves
pelvis motion onto Manny's root) or keep root motion off and move
the character in code.

### Route B: glTF via Interchange (UE5, unverified)

Drag the `.glb` into the Content Browser; Interchange (on by
default in UE5) imports glTF skeletal meshes + animations and
converts metres to centimetres. Expect a Skeletal Mesh (the marker
mesh), a Skeleton with Light Mocap bone names (not Manny names), and
one Anim Sequence (`motion`). The skeleton root is `pelvis` (no
ground-level `root` bone; rest pelvis sits at the origin with feet
below it, animation root translation lifts it to hip height), so
retargeting to Manny needs the IK Retargeter with pelvis as retarget
root, and root motion comes from the pelvis. If the marker mesh
splits or the face morph mesh confuses the import, use Route A.
Bone names can be renamed to Manny names only via the Blender FBX
route today.

### Units / axes summary

| | Light Mocap BVH/glTF | Blender | Unreal |
|---|---|---|---|
| Units | metres | metres (scale 1.0) | centimetres (importer converts) |
| Up | Y | Z (importer converts) | Z (importer converts) |
| Root | pelvis (+translation) | pelvis | root (FBX route) / pelvis (glTF route) |
| Rest pose | T-pose | T-pose | T-pose (Manny is A-pose: set retarget pose) |

Manny/Quinn rest in A-pose while Light Mocap exports T-pose: in the
IK Retargeter, use Edit Retarget Pose on the source to match, or the
arms will be offset by the T/A difference.
