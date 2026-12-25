# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Body markers from a humanoid mesh, the UE5-mannequin rig builder and secondary chains."""

import itertools
import math
import unittest
from typing import Any, cast, override
from unittest import mock

import bmesh
import bpy
from agent import rig, sculpt, toon
from agent.retopo import anime_head
from agent.rig import markers
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

#: UE5 mannequin (Manny / Quinn) deform bones, written out independently of the builder's spec.
UE_DEFORM = (
    ["root", "pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head"]
    + [f"{b}_{s}" for s in ("l", "r") for b in (
        "clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "ball",
        "upperarm_twist_01", "upperarm_twist_02", "lowerarm_twist_01", "lowerarm_twist_02",
        "thigh_twist_01", "thigh_twist_02", "calf_twist_01", "calf_twist_02",
        "thumb_01", "thumb_02", "thumb_03",
        "index_metacarpal", "index_01", "index_02", "index_03",
        "middle_metacarpal", "middle_01", "middle_02", "middle_03",
        "ring_metacarpal", "ring_01", "ring_02", "ring_03",
        "pinky_metacarpal", "pinky_01", "pinky_02", "pinky_03")]
)

#: Twist bones: (segment bone, start joint marker, end joint marker).
TWIST_SEGMENTS = (("upperarm", "shoulder", "elbow"), ("lowerarm", "elbow", "wrist"),
                  ("thigh", "hip", "knee"), ("calf", "knee", "ankle"))


# ---------------------------------------------------------------------------------------------
# A synthetic humanoid: 1.7 m tall, facing -Y, arms held ``arm`` degrees from hanging down.

def truth(arm: float = 45.0, *, knee_forward: float = 0.0, elbow_back: float = 0.0) -> dict[str, Vector]:
    """The humanoid's joints (its shoulder joints sit above the chest's sides)."""
    t: dict[str, Vector] = {}
    for side, s in (("l", 1.0), ("r", -1.0)):
        d = Vector((s * math.sin(math.radians(arm)), 0.0, -math.cos(math.radians(arm))))
        shoulder = Vector((s * 0.16, 0.0, 1.38))
        t[f"shoulder_{side}"] = shoulder
        t[f"elbow_{side}"] = shoulder + 0.30 * d + Vector((0.0, elbow_back, 0.0))
        t[f"wrist_{side}"] = shoulder + 0.55 * d
        t[f"hand_tip_{side}"] = shoulder + 0.73 * d
        t[f"hip_{side}"] = Vector((s * 0.10, 0.0, 0.90))
        t[f"knee_{side}"] = Vector((s * 0.10, -knee_forward, 0.48))
        t[f"ankle_{side}"] = Vector((s * 0.10, 0.0, 0.08))
    t["neck"] = Vector((0.0, 0.0, 1.46))
    t["head_top"] = Vector((0.0, 0.0, 1.70))
    return t


def _cylinder(bm: bmesh.types.BMesh, a: Vector, b: Vector, radius: float) -> None:
    axis = b - a
    m = Matrix.Translation(((a + b) / 2.0).to_tuple()) @ axis.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=radius, radius2=radius, depth=axis.length,
                          matrix=m)


def _box(bm: bmesh.types.BMesh, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> None:
    low, high = Vector(lo), Vector(hi)
    size = high - low
    m = Matrix.Translation(((low + high) / 2.0).to_tuple()) @ Matrix.Diagonal((size.x, size.y, size.z, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)


def humanoid(name: str = "Body", arm: float = 45.0, *, legs_apart: bool = True, knees_together: bool = False,
             knee_forward: float = 0.0, elbow_back: float = 0.0) -> bpy.types.Object:
    """Overlapping primitives: boxes for the feet, pelvis, chest and hands, cylinders for the
    limbs and neck, a sphere for the head."""
    bm = bmesh.new()
    t = truth(arm, knee_forward=knee_forward, elbow_back=elbow_back)
    for side, s in (("l", 1.0), ("r", -1.0)):
        x = s * (0.10 if legs_apart else 0.06)
        knee = Vector((x, -knee_forward, 0.48))
        _box(bm, (x - 0.045, -0.20, 0.0), (x + 0.045, 0.05, 0.08))
        _cylinder(bm, Vector((x, 0.0, 0.07)), knee, 0.055)
        _cylinder(bm, knee, Vector((x, 0.0, 0.95)), 0.075)
        _cylinder(bm, t[f"shoulder_{side}"], t[f"elbow_{side}"], 0.045)
        _cylinder(bm, t[f"elbow_{side}"], t[f"wrist_{side}"], 0.038)
        hand = t[f"hand_tip_{side}"] - t[f"wrist_{side}"]
        m = (Matrix.Translation(((t[f"wrist_{side}"] + t[f"hand_tip_{side}"]) / 2.0).to_tuple())
             @ hand.to_track_quat('Z', 'Y').to_matrix().to_4x4()
             @ Matrix.Diagonal((0.025, 0.09, hand.length, 1.0)))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    if knees_together:
        _box(bm, (-0.12, -0.03, 0.42), (0.12, 0.03, 0.52))
    _box(bm, (-0.17, -0.11, 0.80), (0.17, 0.11, 1.05))
    _box(bm, (-0.16, -0.10, 1.05), (0.16, 0.10, 1.42))
    _cylinder(bm, Vector((0.0, 0.0, 1.40)), Vector((0.0, 0.0, 1.52)), 0.055)
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.11,
                              matrix=Matrix.Translation((0.0, 0.0, 1.59)))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def z_axis(bone: bpy.types.Bone) -> Vector:
    """The bone's Z axis in armature space (``Bone.z_axis`` is relative to its parent)."""
    return bone.matrix_local.to_3x3() @ Vector((0.0, 0.0, 1.0))


def parent_name(bone: bpy.types.Bone) -> str | None:
    return bone.parent.name if bone.parent is not None else None


def bone_twist(arm: bpy.types.Object, bone: str, reference: str) -> float:
    """Degrees ``bone`` has turned about its own Y axis relative to ``reference``, from rest."""
    pose = arm.pose
    assert pose is not None
    b, r = pose.bones[bone], pose.bones[reference]
    rest = r.bone.matrix_local.inverted() @ b.bone.matrix_local
    now = r.matrix.inverted() @ b.matrix
    delta = (rest.inverted() @ now).to_quaternion()
    swing_twist = delta.to_swing_twist('Y')
    return math.degrees(swing_twist[1])


class MarkersTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def assert_near(self, found: dict[str, Vector], expected: dict[str, Vector], tolerance: float) -> None:
        for name, point in expected.items():
            with self.subTest(marker=name):
                self.assertLess((found[name] - point).length, tolerance, f"{name}: {found[name]} vs {point}")

    def test_a_pose_markers(self) -> None:
        found = rig.markers_from_mesh(humanoid())
        self.assertEqual(set(found), set(rig.MARKERS))
        self.assert_near(found, truth(), 0.04)
        # The rest are where they belong.
        self.assertAlmostEqual(found["ground"].z, 0.0, delta=1e-6)
        for s, x in (("l", 1.0), ("r", -1.0)):
            self.assertGreater(x * found[f"ball_{s}"].x, 0.05)
            self.assertLess(found[f"toe_{s}"].y, found[f"ball_{s}"].y)
            self.assertLess(found[f"ball_{s}"].y, found[f"ankle_{s}"].y)
            self.assertLess(found[f"toe_{s}"].z, found[f"ankle_{s}"].z)
        self.assertLess(found["chin"].y, found["neck"].y)
        self.assertTrue(found["pelvis"].z < found["chest"].z < found["neck"].z < found["chin"].z)

    def test_arm_angles_from_low_a_pose_to_above_t_pose(self) -> None:
        for arm in (25.0, 35.0, 60.0, 90.0, 100.0):
            with self.subTest(arm=arm):
                self.assert_near(rig.markers_from_mesh(humanoid(f"Body{arm}", arm)), truth(arm), 0.025)

    def test_bent_knees_and_elbows(self) -> None:
        found = rig.markers_from_mesh(humanoid(knee_forward=0.06, elbow_back=0.06))
        self.assert_near(found, truth(knee_forward=0.06, elbow_back=0.06), 0.025)

    def test_single_surface_body(self) -> None:
        obj = humanoid()
        sculpt.remesh(obj, 0.01)
        self.assert_near(rig.markers_from_mesh(obj), truth(), 0.04)

    def test_flared_skirt_wider_than_the_shoulders(self) -> None:
        # A skirt flaring to 0.33 m from the middle at its hem: wider than the chest with the arms
        # joined, so the torso never widens past it where they join (a Meshy character's dress).
        obj = humanoid("Skirted")
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.create_cone(bm, cap_ends=False, segments=32, radius1=0.33, radius2=0.17, depth=0.3,
                              matrix=Matrix.Translation((0.0, 0.0, 0.85)))
        bm.to_mesh(mesh)
        bm.free()
        arms = {name: point for name, point in truth().items()
                if name.rsplit("_", 1)[0] in ("shoulder", "elbow", "wrist", "hand_tip")}
        self.assert_near(rig.markers_from_mesh(obj), arms, 0.04)

    def test_hair_beside_the_arms_is_refused(self) -> None:
        # Twin tails from the sides of the head to the waist, between the arms and the chest: the
        # arm search follows them up past the neck. That must be an error, not a rig.
        obj = humanoid("Tails")
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        for s in (1.0, -1.0):
            _cylinder(bm, Vector((s * 0.12, 0.02, 1.62)), Vector((s * 0.22, 0.02, 1.05)), 0.05)
        bm.to_mesh(mesh)
        bm.free()
        with self.assertRaisesRegex(ValueError, "hair"):
            _ = rig.markers_from_mesh(obj)

    def test_dressed_figures(self) -> None:
        """A long coat hides the crotch and the armpits; what it leaves free still tells where the arms and legs are."""
        body = humanoid()
        self.assertEqual(rig.guess_markers(body), {"markers": rig.markers_from_mesh(body), "guessed": {}})
        for arm in (30.0, 45.0, 75.0):
            limbs = {name: place for name, place in truth(arm).items() if name not in ("neck", "head_top")}
            obj = self.coated(arm)
            for seed in range(3):
                with self.subTest("The body is there inside the coat", arm=arm, seed=seed):
                    self.assert_near(rig.markers_from_mesh(obj, seed=seed), limbs, 0.08)
            # As a model made from a picture is: an outer skin, with nothing inside the coat.
            skin = obj.modifiers.new("Skin", 'REMESH')
            assert isinstance(skin, bpy.types.RemeshModifier)
            skin.mode, skin.voxel_size = 'VOXEL', 0.012
            for seed in range(3):
                with self.subTest("Nothing is inside the coat", arm=arm, seed=seed):
                    with self.assertRaises(ValueError):
                        _ = rig.markers_from_mesh(obj, seed=seed)
                    found = rig.guess_markers(obj, seed=seed)
                    self.assertIn("hips", found["guessed"])
                    self.assertEqual(set(found["markers"]), set(rig.MARKERS))
                    self.assert_near(found["markers"], limbs, 0.08)
            armature = rig.build_rig(rig.guess_markers(obj)["markers"], name="CoatedRig")
            assert isinstance(armature.data, bpy.types.Armature)
            self.assertLessEqual(set(UE_DEFORM), {bone.name for bone in armature.data.bones})
        # Arms that hang in the coat cannot be told from it.
        with self.assertRaisesRegex(ValueError, "no arm is seen"):
            _ = rig.guess_markers(self.pillar())

    @staticmethod
    def coated(arm: float) -> bpy.types.Object:
        """A figure in a coat from the armpits to below the knees, with a scarf, and a pauldron on one shoulder."""
        obj = humanoid("Coated", arm)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.27, radius2=0.18, depth=0.93,
                              matrix=Matrix.Translation((0.0, 0.0, 0.865)))
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.13, radius2=0.11, depth=0.09,
                              matrix=Matrix.Translation((0.0, 0.0, 1.45)))
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.1,
                                  matrix=Matrix.Translation((0.2, 0.0, 1.4)))
        bm.to_mesh(mesh)
        bm.free()
        return obj

    @staticmethod
    def pillar() -> bpy.types.Object:
        _ = bpy.ops.mesh.primitive_cylinder_add(radius=0.25, depth=1.7, location=(0.0, 0.0, 0.85))
        made = bpy.context.active_object
        assert made is not None
        return made

    def test_turned_scaled_object(self) -> None:
        obj = humanoid()
        m = Matrix.Translation((3.0, 1.0, 0.5)) @ Matrix.Rotation(math.pi / 2.0, 4, 'Z') @ Matrix.Scale(2.0, 4)
        obj.matrix_world = m
        found = rig.markers_from_mesh(obj, forward=(1.0, 0.0, 0.0))
        self.assert_near(found, {k: m @ v for k, v in truth().items()}, 2.0 * 0.04)
        # The character's left stays its left.
        self.assertGreater(found["shoulder_l"].y, found["shoulder_r"].y)

    def test_deterministic(self) -> None:
        obj = humanoid()
        a, b = rig.markers_from_mesh(obj, seed=3), rig.markers_from_mesh(obj, seed=3)
        self.assertEqual({k: v.to_tuple() for k, v in a.items()}, {k: v.to_tuple() for k, v in b.items()})

    def test_bad_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "legs"):
            rig.markers_from_mesh(humanoid("Together", legs_apart=False))
        with self.assertRaisesRegex(ValueError, "join below"):
            rig.markers_from_mesh(humanoid("Knees", knees_together=True))
        # Both causes are named: arms down, or a cape or coat hiding them (a dressed character).
        with self.assertRaisesRegex(ValueError, "armpits.*A- or T-pose.*cape.*body mesh alone"):
            rig.markers_from_mesh(humanoid("Down", 0.0))
        body = humanoid()
        with self.assertRaisesRegex(ValueError, "forward"):
            rig.markers_from_mesh(body, forward=(0.0, 0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "samples"):
            rig.markers_from_mesh(body, samples=10)
        empty = bpy.data.objects.new("Empty", None)
        with self.assertRaises(TypeError):
            rig.markers_from_mesh(empty)


class BuildRigTest(unittest.TestCase):
    markers: dict[str, Vector]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.markers = rig.markers_from_mesh(humanoid())

    def pose_bones(self, arm: bpy.types.Object) -> "bpy.types.bpy_prop_collection[bpy.types.PoseBone]":
        assert arm.pose is not None
        return arm.pose.bones

    def data(self, arm: bpy.types.Object) -> bpy.types.Armature:
        assert isinstance(arm.data, bpy.types.Armature)
        return arm.data

    def test_ue_skeleton(self) -> None:
        arm = rig.build_rig(self.markers)
        bones = self.data(arm).bones
        deform = {b.name for b in bones if b.use_deform}
        self.assertEqual(deform, set(UE_DEFORM))
        for name in UE_DEFORM:
            chain, bone = [], bones[name]
            while bone.parent is not None:
                chain.append(bone.name)
                bone = bone.parent
            self.assertEqual(bone.name, "root", f"{name} -> {chain}")
        # Collections, and the twist bones in theirs.
        collections = {c.name: {b.name for b in c.bones} for c in self.data(arm).collections_all}
        self.assertEqual(set(collections), {"Deform", "Twist", "Controls"})
        self.assertEqual(collections["Twist"], {n for n in UE_DEFORM if "twist" in n})
        self.assertEqual(collections["Controls"], {f"ctrl_{c}_{s}" for s in ("l", "r") for c in
                                                   ("ik_hand", "pole_elbow", "ik_foot", "pole_knee")})
        # Bones lie on the markers.
        m = arm.matrix_world
        for bone, at, marker in (("upperarm_l", "head", "shoulder_l"), ("lowerarm_l", "tail", "wrist_l"),
                                 ("thigh_r", "head", "hip_r"), ("calf_r", "tail", "ankle_r"),
                                 ("head", "tail", "head_top"), ("foot_l", "tail", "ball_l"),
                                 ("ball_l", "tail", "toe_l"), ("pelvis", "head", "pelvis"), ("root", "head", "ground")):
            point = m @ (bones[bone].head_local if at == "head" else bones[bone].tail_local)
            self.assertLess((point - self.markers[marker]).length, 1e-5, bone)
        # Fingers inside the hand's reach; spine and neck in order upwards.
        for s in ("l", "r"):
            wrist, tip = self.markers[f"wrist_{s}"], self.markers[f"hand_tip_{s}"]
            for name in UE_DEFORM:
                if name.endswith(f"_{s}") and name.split("_")[0] in ("thumb", "index", "middle", "ring", "pinky"):
                    self.assertLess((m @ bones[name].tail_local - wrist).length, 1.05 * (tip - wrist).length, name)
        heights = [bones[n].head_local.z for n in ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04",
                                                   "spine_05", "neck_01", "neck_02", "head")]
        self.assertEqual(heights, sorted(heights))

    def test_twist_bones_at_thirds(self) -> None:
        arm = rig.build_rig(self.markers)
        bones = self.data(arm).bones
        for s in ("l", "r"):
            for segment, _start, _end in TWIST_SEGMENTS:
                limb = bones[f"{segment}_{s}"]
                for k, f in ((1, 1.0 / 3.0), (2, 2.0 / 3.0)):
                    twist = bones[f"{segment}_twist_{k:02d}_{s}"]
                    expected = limb.head_local.lerp(limb.tail_local, f)
                    self.assertLess((twist.head_local - expected).length, 0.001, twist.name)
                    self.assertEqual(parent_name(twist), limb.name)
                    self.assertAlmostEqual(z_axis(twist).dot(z_axis(limb)), 1.0, places=5)

    def test_twist_follows_its_driver(self) -> None:
        arm = rig.build_rig(self.markers)
        pose = self.pose_bones(arm)
        # The hand twists (through its IK control) 60 degrees: the forearm's twist bones take
        # 1/3 and 2/3 of it.
        ctrl = pose["ctrl_ik_hand_l"]
        head = ctrl.bone.head_local
        axis = (ctrl.bone.tail_local - head).normalized()
        ctrl.matrix = (Matrix.Translation(head.to_tuple()) @ Matrix.Rotation(math.radians(60.0), 4, axis.to_tuple())
                       @ Matrix.Translation((-head).to_tuple()) @ ctrl.bone.matrix_local)
        bpy.context.view_layer.update()
        self.assertAlmostEqual(bone_twist(arm, "hand_l", "lowerarm_l"), 60.0, delta=0.5)
        self.assertAlmostEqual(bone_twist(arm, "lowerarm_twist_01_l", "lowerarm_l"), 20.0, delta=0.5)
        self.assertAlmostEqual(bone_twist(arm, "lowerarm_twist_02_l", "lowerarm_l"), 40.0, delta=0.5)
        # The thigh twists 60 degrees (no controls): its twist bones keep 1/3 and 2/3 of it from
        # the hip, so the one by the hip turns least.
        bare = rig.build_rig(self.markers, name="Bare", controls=False)
        thigh = self.pose_bones(bare)["thigh_l"]
        thigh.rotation_mode = 'XYZ'
        thigh.rotation_euler = (0.0, math.radians(60.0), 0.0)
        bpy.context.view_layer.update()
        self.assertAlmostEqual(bone_twist(bare, "thigh_twist_01_l", "pelvis"), 20.0, delta=0.5)
        self.assertAlmostEqual(bone_twist(bare, "thigh_twist_02_l", "pelvis"), 40.0, delta=0.5)

    def test_a_limb_held_out_does_not_twist(self) -> None:
        """A thigh sat on or an arm held out to the front swings by 90 degrees or more, and twists no more for it."""
        bare = rig.build_rig(self.markers, name="Bare", controls=False)
        pose = self.pose_bones(bare)
        for bone, twists in (("thigh_l", "thigh"), ("upperarm_l", "upperarm"), ("hand_l", "lowerarm")):
            limb = twists + "_l"
            pose[bone].rotation_mode = 'XYZ'
            for degrees in (60.0, 88.0, 90.0, 92.0, 130.0):
                for turn in ((degrees, 0.0, 0.0), (0.0, 0.0, degrees)):
                    pose[bone].rotation_euler = [math.radians(angle) for angle in turn]
                    bpy.context.view_layer.update()
                    for k in (1, 2):
                        with self.subTest(bone=bone, turn=turn, twist=k):
                            self.assertAlmostEqual(bone_twist(bare, f"{twists}_twist_{k:02d}_l", limb), 0.0, delta=0.5)
            pose[bone].rotation_euler = (0.0, 0.0, 0.0)

    def check_ik(self, arm: bpy.types.Object, scale: float) -> None:
        pose = self.pose_bones(arm)
        bpy.context.view_layer.update()
        # IK keeps the rest pose.
        for pb in pose:
            self.assertLess((pb.head - pb.bone.head_local).length * scale, 1e-3, pb.name)
            self.assertLess((pb.tail - pb.bone.tail_local).length * scale, 1e-3, pb.name)
        m = arm.matrix_world
        for control, end, joint, bend in (("ctrl_ik_hand_l", "hand_l", "lowerarm_l", 1.0),
                                          ("ctrl_ik_foot_r", "foot_r", "calf_r", -1.0)):
            ctrl = pose[control]
            # 10 cm up (world), within reach.
            move = m.inverted().to_3x3() @ Vector((0.0, 0.0, 0.1))
            ctrl.matrix = Matrix.Translation(move.to_tuple()) @ ctrl.bone.matrix_local
            bpy.context.view_layer.update()
            target = m @ ctrl.head
            self.assertAlmostEqual((target - m @ ctrl.bone.head_local).length, 0.1, places=5)
            self.assertLess((m @ pose[end].head - target).length, 0.01, control)
            # The elbow bends back, the knee forward (-Y), each by a visible amount.
            moved = m @ pose[joint].head - m @ pose[joint].bone.head_local
            self.assertGreater(bend * moved.y, 0.02, joint)
            ctrl.matrix_basis = Matrix.Identity(4)

    def test_ik_controls(self) -> None:
        self.check_ik(rig.build_rig(self.markers), 1.0)

    def test_rebuilt_in_a_scaled_parented_armature(self) -> None:
        parent = bpy.data.objects.new("Holder", None)
        bpy.context.collection.objects.link(parent)
        parent.matrix_world = Matrix.Translation((1.0, 2.0, 0.0)) @ Matrix.Rotation(0.3, 4, 'Z')
        first = rig.build_rig(self.markers, name="Rig", controls=False)
        first.parent = parent
        first.matrix_parent_inverse = Matrix.Identity(4)
        first.scale = (1.5, 1.5, 1.5)
        bpy.context.view_layer.update()
        old_data = first.data
        # A mesh deformed by the rig keeps its modifier.
        body = bpy.data.objects["Body"]
        modifier = body.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = first
        pose = self.pose_bones(first)
        pose["spine_02"].rotation_quaternion = (0.9, 0.1, 0.0, 0.0)
        pose["spine_02"].constraints.new('COPY_LOCATION')

        rebuilt = rig.build_rig(self.markers, name="Rig")
        self.assertIs(rebuilt, first)
        self.assertIsNot(rebuilt.data, old_data)
        self.assertNotIn("Rig.001", bpy.data.armatures)
        self.assertIs(rebuilt.parent, parent)
        self.assertIs(modifier.object, rebuilt)
        self.assertAlmostEqual(rebuilt.matrix_world.to_scale().x, 1.5, places=5)
        # Pose and old constraints are gone; bones still land on the world markers.
        pose = self.pose_bones(rebuilt)
        self.assertEqual(len(pose["spine_02"].constraints), 0)
        self.assertEqual(pose["spine_02"].matrix_basis, Matrix.Identity(4))
        bones = self.data(rebuilt).bones
        m = rebuilt.matrix_world
        self.assertLess((m @ bones["upperarm_l"].head_local - self.markers["shoulder_l"]).length, 1e-5)
        self.assertLess((m @ bones["calf_r"].tail_local - self.markers["ankle_r"]).length, 1e-5)
        self.check_ik(rebuilt, 1.5)

    def test_orient_like(self) -> None:
        reference = rig.build_rig(self.markers, name="Reference", controls=False)
        reference.matrix_world = Matrix.Rotation(0.4, 4, 'Z')  # object transforms do not matter
        data = self.data(reference)
        # Give some reference bones another roll convention, in edit mode.
        bpy.context.view_layer.objects.active = reference
        bpy.ops.object.mode_set(mode='EDIT')
        for name in ("upperarm_l", "thigh_r", "spine_03"):
            data.edit_bones[name].roll += math.radians(90.0)
        bpy.ops.object.mode_set(mode='OBJECT')
        arm = rig.build_rig(self.markers, name="Oriented", orient_like=reference)
        built, ref = self.data(arm).bones, data.bones
        for name in ("upperarm_l", "thigh_r", "spine_03", "calf_l"):
            with self.subTest(bone=name):
                self.assertGreater(z_axis(built[name]).dot(z_axis(ref[name])), 0.999)
        # Unchanged bones keep the default convention.
        plain = rig.build_rig(self.markers, name="Plain")
        self.assertGreater(z_axis(self.data(plain).bones["calf_l"]).dot(z_axis(built["calf_l"])), 0.999)
        self.assertLess(abs(z_axis(self.data(plain).bones["upperarm_l"]).dot(z_axis(built["upperarm_l"]))), 0.01)

    def test_restores_active_object_mode_and_selection(self) -> None:
        body = bpy.data.objects["Body"]
        other = bpy.data.objects.new("Other", None)
        bpy.context.collection.objects.link(other)
        bpy.context.view_layer.objects.active = body
        body.select_set(True)
        other.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        arm = rig.build_rig(self.markers)
        self.assertIs(bpy.context.view_layer.objects.active, body)
        self.assertEqual(body.mode, 'EDIT')
        self.assertEqual(arm.mode, 'OBJECT')
        self.assertTrue(other.select_get())
        self.assertFalse(arm.select_get())
        bpy.ops.object.mode_set(mode='OBJECT')

    def test_new_rig_goes_to_the_active_collection(self) -> None:
        rigs = bpy.data.collections.new("Rigs")
        bpy.context.scene.collection.children.link(rigs)
        bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection.children["Rigs"]
        arm = rig.build_rig(self.markers, name="Hero")
        self.assertEqual(arm.name, "Hero")
        self.assertEqual(list(arm.users_collection), [rigs])
        self.assertEqual(self.data(arm).name, "Hero")
        self.assertEqual(sorted(o.name for o in bpy.data.objects if o.type == 'ARMATURE'), ["Hero"])

    def test_derived_points_can_be_overridden(self) -> None:
        markers = dict(self.markers)
        markers["index_4_l"] = self.markers["hand_tip_l"] + Vector((0.0, -0.05, 0.0))
        arm = rig.build_rig(markers)
        tail = arm.matrix_world @ self.data(arm).bones["index_03_l"].tail_local
        self.assertLess((tail - markers["index_4_l"]).length, 1e-5)
        points = rig.builder.derived_points(self.markers)
        self.assertLess((points["middle_4_l"] - self.markers["hand_tip_l"]).length, 0.03)

    def test_bad_input(self) -> None:
        markers = dict(self.markers)
        del markers["knee_l"]
        with self.assertRaisesRegex(ValueError, "knee_l"):
            rig.build_rig(markers)
        bad = rig.RigSpec([rig.BoneSpec("root", None, "ground", "lerp(ground, nowhere, 0.5)", "UP")])
        with self.assertRaisesRegex(ValueError, "nowhere"):
            rig.build_rig(self.markers, bad)
        for expression in ("ground + pelvis", "__import__('os')", "lerp(ground, pelvis)", "0.5", "lerp(1, 2, 3)"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                rig.build_rig(self.markers, rig.RigSpec([rig.BoneSpec("root", None, "pelvis", expression, "UP")]))
        orphan = rig.RigSpec([rig.BoneSpec("root", None, "ground", "pelvis", "UP"),
                              rig.BoneSpec("a", "b", "pelvis", "neck", "UP"),
                              rig.BoneSpec("b", "root", "neck", "head_top", "UP")])
        with self.assertRaisesRegex(ValueError, "before"):
            rig.build_rig(self.markers, orphan)
        with self.assertRaisesRegex(ValueError, "roll"):
            rig.build_rig(self.markers, rig.RigSpec([rig.BoneSpec("root", None, "ground", "pelvis", "SIDEWAYS")]))
        with self.assertRaisesRegex(ValueError, "coincide"):
            rig.build_rig(self.markers, rig.RigSpec([rig.BoneSpec("root", None, "pelvis", "pelvis", "UP")]))
        self.assertNotIn("Armature", bpy.data.objects)
        self.assertEqual(len(bpy.data.armatures), 0)
        with self.assertRaisesRegex(ValueError, "MESH"):
            rig.build_rig(self.markers, name="Body")
        with self.assertRaises(TypeError):
            rig.build_rig(self.markers, orient_like=bpy.data.objects["Body"])

    def test_failure_leaves_an_existing_rig_alone(self) -> None:
        arm = rig.build_rig(self.markers, name="Rig")
        old = arm.data
        pose = self.pose_bones(arm)
        pose["spine_02"].rotation_quaternion = (0.9, 0.1, 0.0, 0.0)
        pose["spine_02"].constraints.new('COPY_LOCATION')
        constraints = {pb.name: [c.type for c in pb.constraints] for pb in pose}
        with (mock.patch.object(rig.builder, "_build_bones", side_effect=RuntimeError("interrupted")),
              self.assertRaisesRegex(RuntimeError, "interrupted")):
            rig.build_rig(self.markers, name="Rig")
        self.assertIs(arm.data, old)
        pose = self.pose_bones(arm)
        self.assertEqual({pb.name: [c.type for c in pb.constraints] for pb in pose}, constraints)
        self.assertAlmostEqual(pose["spine_02"].rotation_quaternion[1], 0.1, places=6)
        self.assertEqual(len(bpy.data.armatures), 1)
        self.assertEqual([o.name for o in bpy.data.objects if o.type == 'ARMATURE'], ["Rig"])

    def test_rebuilds_a_rig_outside_the_view_layer(self) -> None:
        arm = rig.build_rig(self.markers, name="Rig")
        hidden = bpy.data.collections.new("Hidden")
        bpy.context.scene.collection.children.link(hidden)
        hidden.objects.link(arm)
        for collection in list(arm.users_collection):
            if collection != hidden:
                collection.objects.unlink(arm)
        bpy.context.view_layer.layer_collection.children["Hidden"].exclude = True
        rebuilt = rig.build_rig(self.markers, name="Rig")
        self.assertIs(rebuilt, arm)
        self.assertEqual(list(arm.users_collection), [hidden])
        self.assertEqual(len(self.data(arm).bones), len(rig.HUMANOID_UE.bones) + 8)
        # Chains need Edit mode, so the armature must be in the view layer.
        with self.assertRaisesRegex(ValueError, "view layer"):
            rig.add_chain(arm, "hair", [Vector((0.0, 0.0, 1.6)), Vector((0.0, 0.1, 1.5))], "head")


class AddChainTest(unittest.TestCase):
    arm: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.arm = rig.build_rig(rig.markers_from_mesh(humanoid()), controls=False)
        self.arm.matrix_world = Matrix.Translation((0.5, 0.0, 0.0)) @ Matrix.Scale(2.0, 4)

    def test_chain_through_points(self) -> None:
        head = self.arm.matrix_world @ Vector((0.0, 0.08, 1.62))
        points = [head + Vector((0.0, 0.1 * i, -0.15 * i * i)) for i in range(4)]
        names = rig.add_chain(self.arm, "hair_back", points, "head", segments=5)
        self.assertEqual(names, [f"hair_back_{i:02d}" for i in range(1, 6)])
        assert isinstance(self.arm.data, bpy.types.Armature)
        bones = self.arm.data.bones
        m = self.arm.matrix_world
        self.assertLess((m @ bones["hair_back_01"].head_local - points[0]).length, 1e-5)
        self.assertLess((m @ bones["hair_back_05"].tail_local - points[-1]).length, 1e-5)
        lengths = [(m @ bones[n].tail_local - m @ bones[n].head_local).length for n in names]
        self.assertLess(max(lengths) - min(lengths), 0.02 * max(lengths))  # even along the polyline
        self.assertEqual(parent_name(bones["hair_back_01"]), "head")
        self.assertFalse(bones["hair_back_01"].use_connect)
        # The chain's Z axes start from its parent's.
        self.assertGreater(z_axis(bones["hair_back_01"]).dot(z_axis(bones["head"])), 0.8)
        for a, b in itertools.pairwise(names):
            self.assertTrue(bones[b].use_connect)
            self.assertEqual(parent_name(bones[b]), a)
            # No sudden roll along the chain.
            self.assertGreater(z_axis(bones[a]).dot(z_axis(bones[b])), 0.8)
        self.assertTrue(all(bones[n].use_deform for n in names))
        secondary = next(c for c in self.arm.data.collections_all if c.name == "Secondary")
        self.assertEqual({b.name for b in secondary.bones}, set(names))
        # One bone per segment without resampling.
        self.assertEqual(rig.add_chain(self.arm, "tail", points, "pelvis"), ["tail_01", "tail_02", "tail_03"])

    def test_bad_input(self) -> None:
        p = [Vector((0.0, 0.0, 1.6)), Vector((0.0, 0.1, 1.5))]
        with self.assertRaisesRegex(ValueError, "no bone"):
            rig.add_chain(self.arm, "x", p, "tentacle")
        with self.assertRaisesRegex(ValueError, "at least 2"):
            rig.add_chain(self.arm, "x", p[:1], "head")
        with self.assertRaisesRegex(ValueError, "coincide"):
            rig.add_chain(self.arm, "x", [p[0], p[0].copy()], "head")
        with self.assertRaisesRegex(ValueError, "segments"):
            rig.add_chain(self.arm, "x", p, "head", segments=0)
        rig.add_chain(self.arm, "x", p, "head")
        with self.assertRaisesRegex(ValueError, "x_01"):
            rig.add_chain(self.arm, "x", p, "head")
        with self.assertRaises(TypeError):
            rig.add_chain(bpy.data.objects["Body"], "x", p, "head")


class MarkerMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minor for marker sampling (the Phase B review)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_surface_samples_skip_the_toon_outline(self) -> None:
        """Marker samples lie on the mesh, not on the toon outline's shell around it."""
        head = anime_head(subdivisions=1)
        _ = toon.setup(head, outline_width=0.01)
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        co = [(head.matrix_world @ v.co)[:] for v in mesh.vertices]
        surface = BVHTree.FromPolygons(co, [list(cast(Any, p.vertices)) for p in mesh.polygons])
        samples = markers._surface_samples(head, 500, 0)  # pyright: ignore[reportPrivateUsage] (the sampler under test)
        far = max(float(surface.find_nearest(Vector(point))[3] or 0.0) for point in samples.tolist())
        self.assertLess(far, 1e-3)  # the shell lies 1 cm out; a bent quad split the other way, well under 1 mm


if __name__ == "__main__":
    unittest.main()
