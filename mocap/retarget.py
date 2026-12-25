"""Retarget maps from the Light Mocap skeleton to common rigs.

A retarget map is a JSON description of which source joint drives which
target bone / humanoid slot.  It does not bake rotations: bone axes, rest
poses and coordinate conventions differ between engines, so the target rig's
own retargeter (Mixamo auto-map, Rigify constraints, Unity Humanoid avatar,
Unreal IK Retargeter) still does the axis alignment.  The map gives exact
correspondences plus the unmapped helper joints and axis notes.

Targets:
  - mixamo:   mannequin bone names (mixamorig:*)
  - rigify:   Rigify human metarig deform bone names
  - unity_humanoid: Unity HumanBodyBones enum names
  - unreal:   Unreal mannequin / UE5 Manny skeleton names

Input source joints are the 24-joint body skeleton and, when fingers are
enabled, the 40 finger joints (`l_thumb_cmc` ... `r_pinky_tip`); the palm
helper joints hand_l / hand_r have no direct bone in any of these rigs and
are listed under `unmapped_source`.
"""
from __future__ import annotations

import json
from pathlib import Path

from .errors import MocapError

# body joint -> target name, or None when the target rig has no matching bone
_BODY_MIXAMO = {
    "pelvis": "mixamorig:Hips", "spine": "mixamorig:Spine", "thorax": "mixamorig:Spine2",
    "neck": "mixamorig:Neck", "head": "mixamorig:Head", "head_top": "mixamorig:HeadTop_End",
    "l_shoulder": "mixamorig:LeftArm", "l_elbow": "mixamorig:LeftForeArm",
    "l_wrist": "mixamorig:LeftHand",
    "r_shoulder": "mixamorig:RightArm", "r_elbow": "mixamorig:RightForeArm",
    "r_wrist": "mixamorig:RightHand",
    "l_hip": "mixamorig:LeftUpLeg", "l_knee": "mixamorig:LeftLeg", "l_ankle": "mixamorig:LeftFoot",
    "l_toe": "mixamorig:LeftToeBase", "l_heel": None,
    "r_hip": "mixamorig:RightUpLeg", "r_knee": "mixamorig:RightLeg", "r_ankle": "mixamorig:RightFoot",
    "r_toe": "mixamorig:RightToeBase", "r_heel": None,
    "hand_l": None, "hand_r": None,
}
_BODY_RIGIFY = {
    "pelvis": "hips", "spine": "spine", "thorax": "chest",
    "neck": "neck", "head": "head", "head_top": "head",
    "l_shoulder": "upper_arm.L", "l_elbow": "forearm.L", "l_wrist": "hand.L",
    "r_shoulder": "upper_arm.R", "r_elbow": "forearm.R", "r_wrist": "hand.R",
    "l_hip": "thigh.L", "l_knee": "shin.L", "l_ankle": "foot.L", "l_toe": "toe.L",
    "l_heel": "foot.L",
    "r_hip": "thigh.R", "r_knee": "shin.R", "r_ankle": "foot.R", "r_toe": "toe.R",
    "r_heel": "foot.R",
    "hand_l": None, "hand_r": None,
}
_BODY_UNITY = {
    "pelvis": "Hips", "spine": "Spine", "thorax": "Chest",
    "neck": "Neck", "head": "Head", "head_top": None,
    "l_shoulder": "LeftUpperArm", "l_elbow": "LeftLowerArm", "l_wrist": "LeftHand",
    "r_shoulder": "RightUpperArm", "r_elbow": "RightLowerArm", "r_wrist": "RightHand",
    "l_hip": "LeftUpperLeg", "l_knee": "LeftLowerLeg", "l_ankle": "LeftFoot",
    "l_toe": "LeftToes", "l_heel": None,
    "r_hip": "RightUpperLeg", "r_knee": "RightLowerLeg", "r_ankle": "RightFoot",
    "r_toe": "RightToes", "r_heel": None,
    "hand_l": None, "hand_r": None,
}
_BODY_UNREAL = {
    "pelvis": "pelvis", "spine": "spine_01", "thorax": "spine_03",
    "neck": "neck_01", "head": "head", "head_top": None,
    "l_shoulder": "upperarm_l", "l_elbow": "lowerarm_l", "l_wrist": "hand_l",
    "r_shoulder": "upperarm_r", "r_elbow": "lowerarm_r", "r_wrist": "hand_r",
    "l_hip": "thigh_l", "l_knee": "calf_l", "l_ankle": "foot_l", "l_toe": "ball_l",
    "l_heel": None,
    "r_hip": "thigh_r", "r_knee": "calf_r", "r_ankle": "foot_r", "r_toe": "ball_r",
    "r_heel": None,
    "hand_l": None, "hand_r": None,
}

_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_SEGS = ("cmc", "mcp", "pip", "dip", "ip", "tip")


def _finger_map(target: str, names: set[str]) -> dict[str, str | None]:
    """Finger joint map.  Source: {side}_{finger}_{seg}, 4 joints per finger
    (thumb cmc/mcp/ip/tip, others mcp/pip/dip/tip).  Target rigs have 3
    phalanx bones per finger; the tip joint is a leaf and is unmapped."""
    out: dict[str, str | None] = {}
    for side, S in (("l", "Left"), ("r", "Right")):
        for fi, finger in enumerate(_FINGERS):
            segs = ("cmc", "mcp", "ip", "tip") if finger == "thumb" else ("mcp", "pip", "dip", "tip")
            for k, seg in enumerate(segs):
                src = f"{side}_{finger}_{seg}"
                if src not in names:
                    continue
                bone3 = k < 3
                if target == "mixamo":
                    tname = (f"mixamorig:{S}Hand{finger.capitalize()}{k + 1}"
                             if bone3 else None)
                elif target == "rigify":
                    fn = "thumb" if finger == "thumb" else finger
                    tname = f"{fn}.{k + 1:02d}.{side.upper()}" if bone3 else None
                elif target == "unity_humanoid":
                    un_f = {"thumb": "Thumb", "index": "Index", "middle": "Middle",
                            "ring": "Ring", "pinky": "Little"}[finger]
                    slots = ("Proximal", "Intermediate", "Distal")
                    tname = f"{S} {un_f} {slots[k]}" if bone3 else None
                elif target == "unreal":
                    fn = "thumb" if finger == "thumb" else finger
                    tname = f"{fn}_{k + 1:02d}_{side}" if bone3 else None
                else:
                    tname = None
                out[src] = tname
    return out


def build_retarget_maps(joints: list[str]) -> dict:
    """Return {target: {...}} maps for the given source joint names."""
    names = set(joints)
    maps = {}
    for target, body in (("mixamo", _BODY_MIXAMO), ("rigify", _BODY_RIGIFY),
                         ("unity_humanoid", _BODY_UNITY), ("unreal", _BODY_UNREAL)):
        jmap: dict[str, str | None] = {}
        for j in joints:
            if j in body:
                jmap[j] = body[j]
            elif any(j == f"{s}_{f}_{seg}" for s in ("l", "r") for f in _FINGERS for seg in _SEGS):
                jmap[j] = _finger_map(target, names).get(j)
            else:
                jmap[j] = None
        maps[target] = {
            "joints": {k: v for k, v in jmap.items() if v is not None},
            "unmapped_source": [k for k, v in jmap.items() if v is None],
            "notes": _NOTES[target] + _NEUTRAL_NOTE,
        }
    return {"format": "light_mocap_retarget_map_v1", "source_joints": list(joints),
            "maps": maps}


# Measured retargeting onto a skinned character (CesiumMan, Blender,
# DOOOOM 24-joint BVH): the head joint sits in front of the neck in
# posed frames, so neck/head carry a constant ~90 deg pitch delta vs
# the T-pose rest, and ankle/toe carry a constant ~17-34 deg pitch
# offset vs a flat character foot.  A plain rotation-delta transfer
# pitches the character's head fully forward and sinks its feet;
# subtract each such joint's median (neutral) delta first.
_NEUTRAL_NOTE = (" Neutral offsets: neck/head carry a constant ~90 deg pitch delta vs rest "
                 "(head joint sits in front of the neck) and ankle/toe a constant ~17-34 deg "
                 "pitch offset; subtract each joint's median delta before retargeting or "
                 "the character's head pitches forward and its feet sink.  Align A-pose "
                 "target arm rest directions to the source T-pose before transfer.")

_NOTES = {
    "mixamo": ("Mixamo has no clavicle-free equivalent of the project's l_shoulder/r_shoulder "
               "joints: they map to LeftArm/RightArm (upper arm), l_wrist/r_wrist to LeftHand/"
               "RightHand.  hand_l/hand_r are palm-centre helpers: parent the finger chains under "
               "LeftHand/RightHand in Blender.  Axis: Y-up, right-handed, -Z forward; Mixamo uses "
               "Y-up with +Z facing forward, so rotate the armature 180 deg about Y if the character "
               "faces backwards."),
    "rigify": ("Rigify metarig deform bones (spine/chest/neck/head, upper_arm, forearm, hand, "
               "thigh, shin, foot, toe).  Rigify has no separate heel or palm helper bone.  "
               "Finger bones are thumb.01-03.L etc.  Y-up Blender scene; apply object rotation if "
               "needed."),
    "unity_humanoid": ("Unity HumanBodyBones names; configure these in the Avatar Humanoid "
                       "mapping (or map automatically by name).  Unity is Y-up but left-handed "
                       "(Z forward); convert handedness by negating Z on translations and "
                       "inverting Z rotations.  The 4th (tip) joint of each finger has no "
                       "Humanoid slot."),
    "unreal": ("Unreal mannequin (UE4/UE5) skeleton names (pelvis, spine_01/03, upperarm, "
               "lowerarm, hand, thigh, calf, foot, ball, thumb_01-03, index_01-03, ...).  Unreal "
               "is Z-up left-handed (cm units); rotate Y-up -> Z-up (x, z, -y) and scale metres "
               "to centimetres (x100) before retargeting with an IK Retargeter."),
}


def write_retarget_maps(out_path: str | Path, joints: list[str]) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(build_retarget_maps(list(joints)), indent=1),
                        encoding="utf-8")
    return out_path
