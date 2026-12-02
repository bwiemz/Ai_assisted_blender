# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# (tmp is set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""Characterisation and retargeting: ``agent.mocap`` across bone names, rest poses and proportions."""

import math
import tempfile
import unittest
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import bpy
from agent import mocap
from mathutils import Quaternion, Vector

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
        ball = Vector((sign * body.hip_width, -0.12, 0.0))  # the sole on the floor
        foot = bone(f"foot_{side}", heel, ball, calf)
        _ = bone(f"toe_{side}", ball, ball + Vector((0, -0.06, 0)), foot)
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


class RetargetTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def assert_slots(self, ch: mocap.Characterization, body: Body) -> None:
        for slot, bones in body.slots.items():
            if slot in ("root", "hipjoint_l", "hipjoint_r"):
                continue
            if slot in mocap.CHAIN_SLOTS:
                self.assertEqual(ch.chain(slot), tuple(bones), slot)
            elif slot.startswith(mocap.FINGERS):
                for joint, bone in enumerate(bones, 1):
                    self.assertEqual(ch.bone(f"{slot}_{joint}"), bone, f"{slot}_{joint}")
            else:
                self.assertEqual(ch.chain(slot), tuple(bones), slot)

    def test_name_patterns(self) -> None:
        rigs = {
            "UE": (ue, Body(spine=5, neck=2, root=True, fingers=True)),
            "Mixamo": (mixamo, Body(spine=3, fingers=True)),
            "CMU": (cmu, Body(spine=3, neck=2, hip_joints=True)),
            "VRM": (vrm, Body(spine=3, fingers=True)),
        }
        for name, (naming, body) in rigs.items():
            with self.subTest(rig=name):
                rig = build(name, naming, body)
                ch = mocap.characterize(rig)
                self.assertEqual(ch.method, "names")
                self.assert_slots(ch, body)
                self.assertEqual(set(mocap.REQUIRED_SLOTS) - set(ch.slots), set())
                self.assertEqual(ch.as_dict()["armature"], name)
        # Overrides win, and are checked.
        rig = bpy.data.objects["UE"]
        ch = mocap.characterize(rig, overrides={"head": "neck_02"})
        self.assertEqual(ch.bone("head"), "neck_02")
        with self.assertRaisesRegex(ValueError, "no bone"):
            _ = mocap.characterize(rig, overrides={"head": "nope"})
        with self.assertRaisesRegex(ValueError, "unknown slot"):
            _ = mocap.characterize(rig, overrides={"tail": "head"})

    def test_topology_fallback(self) -> None:
        counter = iter(range(1000))
        for hip_joints in (False, True):
            with self.subTest(hip_joints=hip_joints):
                body = Body(spine=4, neck=2, root=True, hip_joints=hip_joints, roll=0.4)
                rig = build(f"Bones{int(hip_joints)}", lambda _slot, _index: f"b{next(counter)}", body)
                ch = mocap.characterize(rig)
                self.assertEqual(ch.method, "topology")
                self.assert_slots(ch, body)
        # Neither names nor shape: the error names what is missing and how to supply it.
        data = bpy.data.armatures.new("Stick")
        stick = bpy.data.objects.new("Stick", data)
        bpy.context.scene.collection.objects.link(stick)
        bpy.context.view_layer.objects.active = stick
        _ = bpy.ops.object.mode_set(mode='EDIT')
        one = data.edit_bones.new("x")
        one.head, one.tail = (0, 0, 0), (0, 0, 1)
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        with self.assertRaisesRegex(ValueError, "hips.*overrides"):
            _ = mocap.characterize(stick)
        with self.assertRaises(TypeError):
            _ = mocap.characterize(bpy.data.objects.new("Empty", None))

    def test_retarget_arm_raise_across_rest_poses(self) -> None:
        source = build("Source", mixamo, Body(spine=3))
        target_body = Body(spine=5, neck=2, root=True, arm_angle=45.0, thigh=0.25, shin=0.25, torso=0.4,
                           head=0.45, upper_arm=0.2, forearm=0.18, hip_width=0.12, roll=0.6)
        target = build("Target", ue, target_body)
        target.scale = (0.6, 0.6, 0.6)
        target.rotation_euler = (0.0, 0.0, math.radians(90.0))
        left_arm, right_fore, spine_top = "mixamorig:LeftArm", "mixamorig:RightForeArm", "mixamorig:Spine2"
        for name in (left_arm, right_fore, spine_top):
            key_rotation(source, name, 1, Quaternion())
        key_rotation(source, left_arm, 11, Quaternion((0.0, 1.0, 0.0), math.radians(-90.0)))  # abducted: up
        key_rotation(source, right_fore, 11, Quaternion((0.0, 0.0, 1.0), math.radians(60.0)))  # bent forward
        key_rotation(source, spine_top, 11, Quaternion((1.0, 0.0, 0.0), math.radians(20.0)))  # leaning forward
        action = source.animation_data.action  # pyright: ignore[reportOptionalMemberAccess]
        assert action is not None

        made = mocap.retarget(source, target, action, foot_ik=False)
        self.assertEqual(target.animation_data.action, made)  # pyright: ignore[reportOptionalMemberAccess]
        self.assertEqual(made["agent_retarget"]["source"], "Source")
        self.assertEqual((made.frame_range.x, made.frame_range.y), (1.0, 11.0))
        world = target.matrix_world.to_3x3().normalized()
        pairs = [(left_arm, "upperarm_l"), (right_fore, "lowerarm_r"), ("mixamorig:LeftForeArm", "lowerarm_l"),
                 ("mixamorig:Head", "head"), ("mixamorig:RightUpLeg", "thigh_r")]
        for frame in (1, 6, 11):
            bpy.context.scene.frame_set(frame)
            for source_bone, target_bone in pairs:
                wanted, got = direction(source, source_bone), direction(target, target_bone)
                self.assertLess(angle(wanted, got), 5.0, f"frame {frame}: {source_bone} -> {target_bone}")
                # In world space the target turns with its object.
                world_got = (world @ (pose_bone(target, target_bone).matrix.to_3x3() @ Vector((0, 1, 0)))).normalized()
                self.assertLess(angle(world @ wanted, world_got), 5.0)
        bpy.context.scene.frame_set(1)
        self.assertLess(angle(direction(target, "upperarm_l"), Vector((1, 0, 0))), 5.0)  # an A-pose rig in a T-pose
        bpy.context.scene.frame_set(11)
        lean = Quaternion((1.0, 0.0, 0.0), math.radians(20.0))  # the raised arm hangs off the leaning chest
        self.assertLess(angle(direction(target, "upperarm_l"), lean @ Vector((0, 0, 1))), 5.0)
        # Five spine bones share the source's three: the top one leans as the source's top does.
        self.assertLess(angle(direction(target, "spine_05"), direction(source, spine_top)), 5.0)

    def test_foot_ik_plants_feet(self) -> None:
        source_body = Body()
        source = build("Source", mixamo, source_body)
        target_body = Body(spine=5, neck=2, root=True, thigh=0.22, shin=0.3, hip_width=0.14, head=0.4, roll=0.3)
        target = build("Target", ue, target_body)
        target.scale = (0.6, 0.6, 0.6)
        target.rotation_euler = (0.0, 0.0, math.radians(-30.0))
        target.location = (2.0, 1.0, 0.0)
        # A crouch and a step: the hips go forward and down, the legs bend.
        for frame, (forward, down, lift, bend) in {1: (0.0, 0.0, 0.0, 0.0), 6: (0.08, 0.06, 20.0, 35.0),
                                                   11: (0.15, 0.1, 30.0, 50.0)}.items():
            key_location(source, "mixamorig:Hips", frame, Vector((0.0, -forward, -down)))
            # (about +X, a negative angle swings a leg forward, to -Y)
            key_rotation(source, "mixamorig:LeftUpLeg", frame, Quaternion((1.0, 0.0, 0.0), math.radians(-lift)))
            key_rotation(source, "mixamorig:LeftLeg", frame, Quaternion((1.0, 0.0, 0.0), math.radians(bend)))
            key_rotation(source, "mixamorig:RightUpLeg", frame, Quaternion((1.0, 0.0, 0.0), math.radians(-lift / 2)))
        ratio = leg_length(target, target_body) / leg_length(source, source_body)
        bones_s, bones_t = armature_bones(source), armature_bones(target)

        def expected(frame: int, side: str) -> Vector:
            """Where the target's foot belongs, in world space: the source's foot moves, scaled."""
            bpy.context.scene.frame_set(frame)
            name_s = source_body.slots[f"foot_{side}"][0]
            moved = pose_bone(source, name_s).head - bones_s[name_s].head_local
            return target.matrix_world @ (bones_t[target_body.slots[f"foot_{side}"][0]].head_local + moved * ratio)

        def errors() -> list[float]:
            out: list[float] = []
            for frame in range(1, 12):
                for side in ("l", "r"):
                    goal = expected(frame, side)
                    foot = target.matrix_world @ pose_bone(target, target_body.slots[f"foot_{side}"][0]).head
                    out.append((foot - goal).length)
            return out

        fk = mocap.retarget(source, target, foot_ik=False)
        fk_errors = errors()
        self.assertGreater(max(fk_errors), 0.01)  # other proportions: copied rotations miss
        ik = mocap.retarget(source, target, foot_ik=True, name="Planted")
        self.assertEqual(ik.name, "Planted")
        self.assertNotEqual(fk.name, ik.name)
        self.assertLess(max(errors()), 0.01)
        # Knees still bend forward (the target's -Y), as the source's do.
        bpy.context.scene.frame_set(11)
        knee = pose_bone(target, "calf_l").head
        hip, ankle = pose_bone(target, "thigh_l").head, pose_bone(target, "foot_l").head
        self.assertLess((knee - (hip + ankle) / 2).y, -0.01)
        # The hips travel forward by the scaled step; in place they only go down.
        hips_rest = bones_t["pelvis"].head_local
        self.assertAlmostEqual((pose_bone(target, "pelvis").head - hips_rest).y, -0.15 * ratio, delta=1e-4)
        _ = mocap.retarget(source, target, root_motion="IN_PLACE")
        bpy.context.scene.frame_set(11)
        moved = pose_bone(target, "pelvis").head - hips_rest
        self.assertAlmostEqual(moved.y, 0.0, delta=1e-4)
        self.assertAlmostEqual(moved.z, -0.1 * ratio, delta=1e-4)
        _ = mocap.retarget(source, target, root_motion="NONE")
        bpy.context.scene.frame_set(11)
        self.assertLess((pose_bone(target, "pelvis").head - hips_rest).length, 1e-4)

    def test_bvh_import_and_retarget(self) -> None:
        # Y up, the character facing +Z with its left at +X; the rest skeleton has the hips at the
        # origin, the motion stands it on the floor.
        def joint(name: str, offset: tuple[float, float, float], children: str = "", end: tuple[float, float, float]
                  | None = None) -> str:
            tail = f"End Site\n{{\nOFFSET {end[0]} {end[1]} {end[2]}\n}}\n" if end is not None else ""
            return (f"JOINT {name}\n{{\nOFFSET {offset[0]} {offset[1]} {offset[2]}\n"
                    f"CHANNELS 3 Zrotation Xrotation Yrotation\n{children}{tail}}}\n")

        def leg(side: str, sign: float) -> str:
            prefix = "Left" if side == "L" else "Right"
            toe = joint(f"{prefix}ToeBase", (0, -0.08, 0.12), end=(0, 0, 0.06))
            foot = joint(f"{prefix}Foot", (0, -0.42, -0.01), toe)
            knee = joint(f"{prefix}Leg", (0, -0.45, 0.01), foot)
            upper = joint(f"{prefix}UpLeg", (sign * 0.1, 0, 0), knee)
            return joint(f"{side}HipJoint", (0, 0, 0), upper)

        def arm(side: str, sign: float) -> str:
            prefix = "Left" if side == "L" else "Right"
            hand = joint(f"{prefix}Hand", (sign * 0.26, 0, 0), end=(sign * 0.08, 0, 0))
            fore = joint(f"{prefix}ForeArm", (sign * 0.3, 0, 0), hand)
            upper = joint(f"{prefix}Arm", (sign * 0.15, 0, 0), fore)
            return joint(f"{prefix}Shoulder", (sign * 0.02, 0.12, 0), upper)

        head = joint("Head", (0, 0.1, 0), end=(0, 0.22, 0))
        spine1 = joint("Spine1", (0, 0.17, 0), joint("Neck", (0, 0.17, 0), head) + arm("L", 1) + arm("R", -1))
        back = joint("LowerBack", (0, 0.1, 0), joint("Spine", (0, 0.16, 0), spine1))
        # The joints as the file lists them, depth first: LeftArm's Zrotation is counted from it.
        order = ["Hips", "LHipJoint", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RHipJoint", "RightUpLeg",
                 "RightLeg", "RightFoot", "RightToeBase", "LowerBack", "Spine", "Spine1", "Neck", "Head",
                 "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "RightShoulder", "RightArm", "RightForeArm",
                 "RightHand"]
        rest = [0.0, 0.95, 0.0] + [0.0] * (3 + 3 * (len(order) - 1))
        raised = list(rest)
        raised[6 + 3 * (order.index("LeftArm") - 1)] = 90.0  # about the facing axis: the left arm up
        walked = list(raised)
        walked[2] = 0.3  # forward (+Z in the file)
        text = ("HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation "
                f"Yrotation\n{leg('L', 1)}{leg('R', -1)}{back}}}\nMOTION\nFrames: 3\nFrame Time: 0.0333333\n"
                + "\n".join(" ".join(f"{v:g}" for v in frame) for frame in (rest, raised, walked)) + "\n")
        path = Path(self.tmp.name, "walk.bvh")
        _ = path.write_text(text, encoding="ascii")
        self.assertEqual(len(order), 24)
        result = bpy.ops.import_anim.bvh(filepath=str(path))
        self.assertIn('FINISHED', result)
        source = bpy.context.object
        assert source is not None
        self.assertEqual(len(armature_bones(source)), 24)
        ch = mocap.characterize(source)
        self.assertEqual(ch.method, "names")
        self.assertEqual((ch.bone("thigh_l"), ch.bone("upperarm_l"), ch.bone("toe_r")),
                         ("LeftUpLeg", "LeftArm", "RightToeBase"))
        self.assertEqual(ch.chain("spine"), ("LowerBack", "Spine", "Spine1"))
        target_body = Body(spine=4, root=True, arm_angle=30.0)
        target = build("Target", ue, target_body)
        made = mocap.retarget(source, target)
        self.assertEqual((made.frame_range.x, made.frame_range.y), (1.0, 3.0))
        hips_rest = armature_bones(target)["pelvis"].head_local
        bpy.context.scene.frame_set(1)
        # Standing in the file is standing here: the hips stay at their rest height.
        self.assertLess((pose_bone(target, "pelvis").head - hips_rest).length, 0.01)
        self.assertLess(angle(direction(target, "upperarm_l"), Vector((1, 0, 0))), 5.0)
        bpy.context.scene.frame_set(2)
        self.assertLess(angle(direction(target, "upperarm_l"), Vector((0, 0, 1))), 5.0)  # raised
        bpy.context.scene.frame_set(3)
        moved = pose_bone(target, "pelvis").head - hips_rest
        self.assertLess(moved.y, -0.25)  # forward, about 0.3 scaled by the legs' ratio
        self.assertLess(abs(moved.z), 0.01)
        # And back onto the BVH rig: Euler (ZXY) bones, a rest skeleton below its floor.
        self.assertEqual(pose_bone(source, "LeftArm").rotation_mode, 'ZXY')
        back = mocap.retarget(target, source, made)
        self.assertEqual(source.animation_data.action, back)  # pyright: ignore[reportOptionalMemberAccess]
        for frame, pointing in ((1, Vector((1, 0, 0))), (2, Vector((0, 0, 1)))):
            bpy.context.scene.frame_set(frame)
            self.assertLess(angle(direction(source, "LeftArm"), pointing), 5.0)
            self.assertAlmostEqual(pose_bone(source, "Hips").head.z, 0.95, delta=0.01)  # standing on the floor

    def test_bad_input(self) -> None:
        source = build("Source", mixamo, Body())
        target = build("Target", ue, Body())
        with self.assertRaisesRegex(ValueError, "no action"):
            _ = mocap.retarget(source, target)
        key_rotation(source, "mixamorig:Head", 1, Quaternion())
        actions = len(bpy.data.actions)
        cases: list[dict[str, object]] = [{"root_motion": "FLY"}, {"frame_range": (5, 1)}, {"frame_range": (1,)}]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                _ = mocap.retarget(source, target, **kwargs)  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "same armature"):
            _ = mocap.retarget(source, source)
        with self.assertRaises(TypeError):
            _ = mocap.retarget(source, bpy.data.objects.new("Empty", None))
        with self.assertRaisesRegex(ValueError, "characterisation is of"):
            _ = mocap.retarget(source, target, target_map=mocap.characterize(source))
        self.assertEqual(len(bpy.data.actions), actions)  # nothing made by the failures
        # The source keeps its own action and slot.
        before = (source.animation_data.action, source.animation_data.action_slot)  # pyright: ignore[reportOptionalMemberAccess]
        _ = mocap.retarget(source, target)
        self.assertEqual((source.animation_data.action, source.animation_data.action_slot), before)  # pyright: ignore[reportOptionalMemberAccess]


if __name__ == "__main__":
    unittest.main()
