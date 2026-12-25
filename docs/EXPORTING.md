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

## Retargeting onto a skinned character (verified)

Verified 2026-12-25 in Blender 4.5.14 headless: DOOOOM 24-joint BVH
retargeted onto CesiumMan (Khronos glTF Sample Assets, CC BY 4.0,
Cesium; 19-bone skinned mesh, A-pose rest) with world-space
rotation-delta transfer, root translation scaled by the
pelvis-to-ankle leg ratio (0.754). Three corrections were measured
necessary, in order of impact:

1. **Neutral offsets (neck/head, ankle/toe).** The head joint sits in
   front of the neck in posed frames, so neck/head carry a constant
   ~91 deg pitch delta vs the T-pose rest; ankle/toe carry a constant
   17-34 deg pitch offset vs a flat character foot. Plain delta
   transfer pitches the character's head fully forward and sinks the
   mesh 5-7 cm through the floor. Subtract each such joint's median
   delta over the clip first; motion variation around neutral is
   preserved.
2. **A-pose arm alignment.** Align the target's rest upper-arm and
   forearm directions to the source T-pose directions before transfer
   (27 deg / 40 deg on CesiumMan), or the arms stay biased down and
   inward, worst under elbow twist. Leg alignment was measured worse
   (stance straightened, mesh sank 3-5 cm) and is not recommended.
3. **Root scale + grounding lift.** Scale root translation by the
   leg-length ratio and lift ~3 cm so the soles, not the ankle
   joints, meet the floor.

After corrections: rotation-delta error 0.0 deg at sampled frames,
mesh lowest point within -2.1..+1.4 cm of the floor at sampled
frames, gestures (arms down -> forearms forward at chest -> arms
toward camera -> down) readable on the character. The retarget map
notes carry the neutral-offset warning for every target.

### Hands/fingers retarget (verified on MakeHuman, 2026-12-25)

DOOOOM 64-joint BVH retargeted onto the MakeHuman CC0 base mesh +
game-engine rig (53 bones, 3 joints/finger + thumb) in Blender.
Three corrections are required, in order of impact:

1. **Map `hand_l`/`hand_r` to the character hand bone, not
   `l_wrist`/`r_wrist`.**  In the standard BVH convention a joint's
   rotation orients its children: `l_wrist` orients the forearm bone,
   `hand_l` carries the palm orientation (twist/flex/deviation).
   Mapping the wrist joint to the hand bone discards the palm
   orientation entirely -- palms end up twisted the wrong way even
   though the BVH itself is correct.  Finger joints map directly
   (`l_index_mcp` -> `index_01_l`, ..., `l_thumb_cmc` -> `thumb_01_l`).
2. **Full palm-frame alignment for hand, finger and arm bones.**
   Direction-only rest alignment leaves roll arbitrary, so fingers
   curl sideways instead of toward the palm.  Build a palm frame per
   rig from knuckle positions (lat = index-pinky MCP, fwd = wrist ->
   middle MCP, nrm = lat x fwd; same formula on both rigs) and align
   with `align = palm_src @ palm_tgt^-1` for the hand bone; for finger
   and arm bones align frames of (bone direction, palm normal).
3. **Split wrist twist into the forearm** on rigs without twist
   bones: rotate the forearm bone by ~0.5x the hand twist about the
   forearm axis (hand/finger world orientations unchanged), or the
   full pronation/supination landing on the hand bone candy-wrappers
   the forearm skin.  A production rig with twist bones should
   distribute it there instead.

After corrections the DOOOOM gestures read on the character (palms
inward at chest, palms to camera with fingers spread, relaxed hanging
hands); remaining limits are tracking-side (single-frame depth flips,
thumb/curl underfit), not retarget-side.

Default exports (since 2026-12-25) carry tracked palm orientation plus a
relaxed finger pose (`tracking.hands.fingers: false`); the finger bones
above then receive a constant natural curl that follows the palm -- map
them as usual, no special handling.  Tracked fingers (`--fingers`) need
hands large in frame; at full-body distance they are unreliable (see
KNOWN_LIMITS).  In the exported BVH/glTF the palm rotation appears on the
`l_wrist`/`r_wrist` joint channels (standard convention shifts a joint's
rotation to its parent; `hand_l`/`hand_r` local channels are constant) --
retarget by world orientation, mapping `hand_l`/`hand_r` to the character
hand bone as above.
