# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Test humanoid rigs for the ``agent.mocap`` tests: bone names in several conventions, any
proportions, T- or A-pose, and helpers that key and read their poses.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import bpy
from mathutils import Quaternion, Vector

__all__ = (
    "Body",
    "angle",
    "armature_bones",
    "build",
    "cmu",
    "direction",
    "key_location",
    "key_rotation",
    "key_walk",
    "leg_length",
    "mixamo",
    "pose_bone",
    "ue",
    "vrm",
)

Naming = Callable[[str, int], str]


def ue(slot: str, index: int) -> str:
    """Unreal's mannequin."""
    side = slot[-1] if slot[-2:] in ("_l", "_r") else ""
    part = slot[:-2] if side else slot
    named = {"hips": "pelvis", "forearm": "lowerarm", "toe": "ball"}.get(part, part)
    if part in ("spine", "neck"):
        return f"{part}_{index + 1:02d}"
    if part in ("index", "thumb"):
        return f"{part}_{index + 1:02d}_{side}"
    return f"{named}_{side}" if side else named


def mixamo(slot: str, index: int) -> str:
    side = {"l": "Left", "r": "Right"}.get(slot[-1], "") if slot[-2:] in ("_l", "_r") else ""
    part = slot[:-2] if side else slot
    if part == "spine":
        return "mixamorig:Spine" + (str(index) if index else "")
    if part in ("index", "thumb"):
        return f"mixamorig:{side}Hand{part.title()}{index + 1}"
    named = {"hips": "Hips", "neck": "Neck", "head": "Head", "clavicle": "Shoulder", "upperarm": "Arm",
             "forearm": "ForeArm", "hand": "Hand", "thigh": "UpLeg", "calf": "Leg", "foot": "Foot",
             "toe": "ToeBase"}[part]
    return f"mixamorig:{side}{named}"


def cmu(slot: str, index: int) -> str:
    """CMU's BVH files (with LHipJoint bones between the hips and the thighs)."""
    if slot == "hipjoint_l":
        return "LHipJoint"
    if slot == "hipjoint_r":
        return "RHipJoint"
    if slot == "spine":
        return ("LowerBack", "Spine", "Spine1")[index]
    if slot == "neck":
        return ("Neck", "Neck1")[index]
    return mixamo(slot, index).removeprefix("mixamorig:")


def vrm(slot: str, index: int) -> str:
    side = slot[-1].upper() if slot[-2:] in ("_l", "_r") else "C"
    part = slot[:-2] if side != "C" else slot
    if part == "spine":
        return ("J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest")[index]
    if part in ("index", "thumb"):
        return f"J_Bip_{side}_{part.title()}{index + 1}"
    named = {"hips": "Hips", "neck": "Neck", "head": "Head", "clavicle": "Shoulder", "upperarm": "UpperArm",
             "forearm": "LowerArm", "hand": "Hand", "thigh": "UpperLeg", "calf": "LowerLeg", "foot": "Foot",
             "toe": "ToeBase"}[part]
    return f"J_Bip_{side}_{named}"


@dataclass
class Body:
    """Proportions (metres, before ``scale``) and pose of a test humanoid; it faces -Y, its left at +X."""

    spine: int = 3
    neck: int = 1
    thigh: float = 0.45
    shin: float = 0.42
    torso: float = 0.5
    head: float = 0.22
    upper_arm: float = 0.3
    forearm: float = 0.26
    hip_width: float = 0.1
    shoulder: float = 0.17
    arm_angle: float = 0.0  # degrees below horizontal: 0 is a T-pose, 45 an A-pose
    scale: float = 1.0
    roll: float = 0.0  # bone roll, radians, alternating sign, so rigs differ in their bones' axes
    fingers: bool = False
    hip_joints: bool = False
    root: bool = False
    toe: float = 0.06  # the toe bone's length
    ball: float = 0.0  # the ball's height: above 0 the toe slopes down to its tip on the floor
    slots: dict[str, list[str]] = field(default_factory=dict)  # filled by build: slot to bones


def build(name: str, naming: Naming, body: Body) -> bpy.types.Object:
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _ = bpy.ops.object.mode_set(mode='EDIT')
    k = body.scale
    edit = data.edit_bones
    count = 0

    def bone(slot: str, head: Vector, tail: Vector, parent: bpy.types.EditBone | None, index: int = 0
             ) -> bpy.types.EditBone:
        nonlocal count
        made = edit.new(naming(slot, index))
        made.head, made.tail = head * k, tail * k
        made.roll = body.roll * (1 if count % 2 else -1)
        count += 1
        made.parent = parent
        made.use_connect = False
        body.slots.setdefault(slot, []).append(made.name)
        return made

    ankle = 0.08
    hip_z = ankle + body.thigh + body.shin
    parent = bone("root", Vector((0, 0, 0)), Vector((0, 0.1, 0)), None) if body.root else None
    hips = bone("hips", Vector((0, 0, hip_z)), Vector((0, 0, hip_z + 0.1)), parent)
    z = hip_z + 0.1
    above = hips
    for i in range(body.spine):
        step = body.torso / body.spine
        above = bone("spine", Vector((0, 0, z)), Vector((0, 0.01, z + step)), above, i)
        z += step
    chest, chest_z = above, z
    for i in range(body.neck):
        step = 0.1 / body.neck
        above = bone("neck", Vector((0, 0, z)), Vector((0, 0, z + step)), above, i)
        z += step
    _ = bone("head", Vector((0, 0, z)), Vector((0, 0, z + body.head)), above)
    angle = math.radians(body.arm_angle)
    for side, sign in (("l", 1.0), ("r", -1.0)):
        out = Vector((sign * math.cos(angle), 0.0, -math.sin(angle)))
        shoulder_z = chest_z - 0.05
        clavicle = bone(f"clavicle_{side}", Vector((sign * 0.02, 0, shoulder_z)),
                        Vector((sign * body.shoulder, 0, shoulder_z)), chest)
        start = Vector((sign * body.shoulder, 0, shoulder_z))
        upper = bone(f"upperarm_{side}", start, start + out * body.upper_arm, clavicle)
        elbow = start + out * body.upper_arm
        fore = bone(f"forearm_{side}", elbow, elbow + out * body.forearm, upper)
        wrist = elbow + out * body.forearm
        hand = bone(f"hand_{side}", wrist, wrist + out * 0.08, fore)
        if body.fingers:
            for finger, offset in (("index", Vector((0, -0.02, 0))), ("thumb", Vector((0, -0.04, 0)))):
                joint, above = wrist + out * 0.08 + offset, hand
                for i in range(3):
                    above = bone(f"{finger}_{side}", joint, joint + out * 0.03, above, i)
                    joint = joint + out * 0.03
        hip = Vector((sign * body.hip_width, 0, hip_z))
        leg_parent = hips
        if body.hip_joints:
            leg_parent = bone(f"hipjoint_{side}", Vector((0, 0, hip_z)), hip, hips)
        knee = Vector((sign * body.hip_width, -0.01, ankle + body.shin))
        thigh = bone(f"thigh_{side}", hip, knee, leg_parent)
        calf = bone(f"calf_{side}", knee, Vector((sign * body.hip_width, 0, ankle)), thigh)
        heel = Vector((sign * body.hip_width, 0, ankle))
        ball = Vector((sign * body.hip_width, -0.12, body.ball))  # the sole on the floor
        foot = bone(f"foot_{side}", heel, ball, calf)
        tip = Vector((sign * body.hip_width, -0.12 - math.sqrt(max(body.toe**2 - body.ball**2, 0.0)), 0.0))
        _ = bone(f"toe_{side}", ball, tip, foot)
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    for pose_bone in obj.pose.bones:  # pyright: ignore[reportOptionalMemberAccess]
        pose_bone.rotation_mode = 'QUATERNION'
    return obj


def pose_bone(obj: bpy.types.Object, name: str) -> bpy.types.PoseBone:
    pose = obj.pose
    assert pose is not None
    return pose.bones[name]


def key_rotation(obj: bpy.types.Object, name: str, frame: int, turn: Quaternion) -> None:
    """Key bone ``name`` turned by ``turn`` (armature axes, about its head) from rest, relative to its parent."""
    bone = pose_bone(obj, name)
    rest = bone.bone.matrix_local.to_quaternion()
    bone.rotation_quaternion = rest.inverted() @ turn @ rest
    _ = bone.keyframe_insert("rotation_quaternion", frame=frame)


def key_location(obj: bpy.types.Object, name: str, frame: int, offset: Vector) -> None:
    """Key a parentless bone moved by ``offset`` (armature axes) from rest."""
    bone = pose_bone(obj, name)
    bone.location = bone.bone.matrix_local.to_quaternion().inverted() @ offset
    _ = bone.keyframe_insert("location", frame=frame)


def direction(obj: bpy.types.Object, name: str) -> Vector:
    """A posed bone's direction in armature space."""
    matrix = pose_bone(obj, name).matrix
    return (matrix.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()


def angle(a: Vector, b: Vector) -> float:
    return math.degrees(a.angle(b))


def armature_bones(obj: bpy.types.Object) -> bpy.types.ArmatureBones:
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    return data.bones


def leg_length(obj: bpy.types.Object, body: Body) -> float:
    bones = armature_bones(obj)
    total = 0.0
    for side in ("l", "r"):
        hip, knee, ankle = (bones[body.slots[f"{part}_{side}"][0]].head_local for part in ("thigh", "calf", "foot"))
        total += (knee - hip).length + (ankle - knee).length
    return total / 2.0


def key_walk(rig: bpy.types.Object, body: Body, *, start: int = 1, steps: int = 4, half: int = 12,
             stride: float = 20.0, stance_bend: float = 25.0, swing_bend: float = 60.0, slide: float = 0.0,
             turn: float = 0.0, origin: tuple[float, float] = (0.0, 0.0)) -> dict[str, list[tuple[int, int]]]:
    """
    Key a walk on a rig ``build`` made: ``steps`` steps of ``half`` frames, the legs taking turns
    to be planted (the ankle fixed, the foot flat; sliding ``slide`` metres forward over a step if
    given) and to swing (lifted by a knee bend), the hips carried by the planted leg. It faces -Y
    turned ``turn`` degrees about Z, starting from ``origin``.

    :return: Each foot bone's planted frames, inclusive (first, last) ranges.
    """
    bones = armature_bones(rig)
    hips = body.slots["hips"][0]
    leg = {side: tuple(body.slots[f"{part}_{side}"][0] for part in ("thigh", "calf", "foot")) for side in ("l", "r")}
    hips_rest = bones[hips].head_local
    hip_offset = {side: bones[leg[side][0]].head_local - hips_rest for side in ("l", "r")}
    thigh = {side: bones[leg[side][1]].head_local - bones[leg[side][0]].head_local for side in ("l", "r")}
    calf = {side: bones[leg[side][2]].head_local - bones[leg[side][1]].head_local for side in ("l", "r")}

    def pitch(degrees: float) -> Quaternion:
        """About +X: a positive angle swings a leg back (+Y)."""
        return Quaternion((1.0, 0.0, 0.0), math.radians(degrees))

    def reach(side: str, swing: float, bend: float) -> Vector:
        return pitch(swing) @ (thigh[side] + pitch(bend) @ calf[side])

    # A bent knee leans the leg back: swing about where it hangs straight down, so steps stay level.
    hanging = reach("l", 0.0, stance_bend)
    lean = math.degrees(math.atan2(hanging.y, -hanging.z))
    spin = Quaternion((0.0, 0.0, 1.0), math.radians(turn))
    shift = Vector((origin[0], origin[1], 0.0))
    planted = bones[leg["l"][2]].head_local.copy()
    contacts: dict[str, list[tuple[int, int]]] = {leg["l"][2]: [], leg["r"][2]: []}
    for k in range(steps):
        side, other = ("l", "r") if k % 2 == 0 else ("r", "l")
        first = start + k * half
        contacts[leg[side][2]].append((first, first + half))
        for j in range(half + 1 if k == steps - 1 else half):
            u = j / half
            frame = first + j
            standing, swinging = -stride + 2.0 * stride * u - lean, stride - 2.0 * stride * u - lean
            lifted = stance_bend + (swing_bend - stance_bend) * math.sin(math.pi * u)
            foot_at = planted + Vector((0.0, -slide * u, 0.0))
            hips_at = foot_at - reach(side, standing, stance_bend) - hip_offset[side]
            key_location(rig, hips, frame, spin @ hips_at + shift - hips_rest)
            key_rotation(rig, hips, frame, spin)
            for which, swing, bend in ((side, standing, stance_bend), (other, swinging, lifted)):
                key_rotation(rig, leg[which][0], frame, pitch(swing))
                key_rotation(rig, leg[which][1], frame, pitch(bend))
                key_rotation(rig, leg[which][2], frame, pitch(-(swing + bend)))  # the foot stays flat
        hips_end = planted + Vector((0.0, -slide, 0.0)) - reach(side, stride - lean, stance_bend) - hip_offset[side]
        planted = hips_end + hip_offset[other] + reach(other, -stride - lean, stance_bend)
    return contacts
