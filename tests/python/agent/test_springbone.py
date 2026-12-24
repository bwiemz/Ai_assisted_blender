# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Secondary chains (from hair cards and curves), collision capsules, spring-bone export and the
preview simulation."""

import ast
import json
import math
import os
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import bpy
import numpy as np
from agent import export, rig, skin
from agent.rig import springbone
from bpy_extras import anim_utils
from mathutils import Matrix, Vector
from test_skin import TWO_BONES, armature, mesh_object, pose_bones

HAIR_CHAIN = ["hair_01", "hair_02", "hair_03", "hair_04"]


def strip_mesh(name: str, strips: list[tuple[float, float, float, float, int]]) -> bpy.types.Object:
    """A mesh of hanging ribbons ``(x, top z, length, width, rows)``, each its own island."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    for x, top, length, width, rows in strips:
        base = len(verts)
        for r in range(rows + 1):
            z = top - length * r / rows
            verts += [(x - width / 2, 0.0, z), (x + width / 2, 0.0, z)]
        faces += [(base + 2 * r, base + 2 * r + 1, base + 2 * r + 3, base + 2 * r + 2) for r in range(rows)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def group_weights(obj: bpy.types.Object) -> dict[int, dict[str, float]]:
    assert isinstance(obj.data, bpy.types.Mesh)
    names = {g.index: g.name for g in obj.vertex_groups}
    return {v.index: {names[e.group]: e.weight for e in v.groups if e.weight > 0.0} for v in obj.data.vertices}


def bone_world(arm: bpy.types.Object, name: str) -> tuple[Vector, Vector]:
    data = arm.data
    assert isinstance(data, bpy.types.Armature)
    bone = data.bones[name]
    return arm.matrix_world @ bone.head_local, arm.matrix_world @ bone.tail_local


def hair_rig() -> bpy.types.Object:
    """A root bone, a horizontal 4-bone hair chain from its tip along +X, a body bone 0.15 below
    the chain, all along it, and a shoulder bone across it."""
    return armature("Rig", [
        ("root", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("hair_01", "root", (0.0, 0.0, 1.0), (0.2, 0.0, 1.0)),
        ("hair_02", "hair_01", (0.2, 0.0, 1.0), (0.4, 0.0, 1.0)),
        ("hair_03", "hair_02", (0.4, 0.0, 1.0), (0.6, 0.0, 1.0)),
        ("hair_04", "hair_03", (0.6, 0.0, 1.0), (0.8, 0.0, 1.0)),
        ("body", None, (-0.1, 0.0, 0.85), (0.9, 0.0, 0.85)),
        ("shoulder", None, (0.25, -0.5, 0.85), (0.25, 0.5, 0.85)),
    ])


BODY_CAPSULE = rig.Capsule("body", 0.1, Vector((0.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)))
SHOULDER_CAPSULE = rig.Capsule("shoulder", 0.1, Vector((0.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)))


class StripTest(unittest.TestCase):
    arm: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.arm = armature("Rig", [("head", None, (0.0, 0.0, 1.4), (0.0, 0.0, 1.7))])

    def test_one_chain_per_island(self) -> None:
        # Two cards hanging from z = 1.5 to 1.0, and a quad too small to be a card.
        hair = strip_mesh("Hair", [(0.0, 1.5, 0.5, 0.01, 10), (0.3, 1.5, 0.5, 0.01, 10), (1.0, 1.0, 0.02, 0.02, 1)])
        hair.vertex_groups.new(name="head").add(list(range(44)), 1.0, 'REPLACE')  # As a body bind left it.
        chains = rig.chains_from_strips(self.arm, hair, "head", root_hint=Vector((0.0, 0.0, 1.6)))
        self.assertEqual(chains, [[f"hair_{c:02d}_{b:02d}" for b in range(1, 6)] for c in (1, 2)])
        for chain, x in zip(chains, (0.0, 0.3), strict=True):
            root, _tail = bone_world(self.arm, chain[0])
            _head, tip = bone_world(self.arm, chain[-1])
            self.assertLess((root - Vector((x, 0.0, 1.5))).length, 0.03)  # The end nearest the hint.
            self.assertLess((tip - Vector((x, 0.0, 1.0))).length, 0.05)
            for bone in chain:
                head, tail = bone_world(self.arm, bone)
                self.assertLess((tail - head).normalized().z, -0.95)
        weights = group_weights(hair)
        assert isinstance(hair.data, bpy.types.Mesh)
        for v in hair.data.vertices:
            w = weights[v.index]
            if v.index >= 44:
                self.assertEqual(w, {}, "the small island is left alone")
                continue
            self.assertNotIn("head", w)  # The card follows its chain alone.
            self.assertAlmostEqual(sum(w.values()), 1.0, places=5)
            chain = chains[v.index // 22]
            self.assertTrue(set(w) <= set(chain))
            if v.co.z > 1.49:
                self.assertAlmostEqual(w.get(chain[0], 0.0), 1.0, places=5)
            if v.co.z < 1.01:
                self.assertAlmostEqual(w.get(chain[-1], 0.0), 1.0, places=5)
        # Each bone carries the vertices around its middle.
        mesh = hair.data
        assert isinstance(mesh, bpy.types.Mesh)
        for chain_index, chain in enumerate(chains):
            for bone in chain:
                head, tail = bone_world(self.arm, bone)
                middle = (head.z + tail.z) / 2.0
                nearest = min(range(22 * chain_index, 22 * chain_index + 22),
                              key=lambda v: abs(mesh.vertices[v].co.z - middle))
                self.assertGreater(weights[nearest].get(bone, 0.0), 0.85, (bone, weights[nearest]))
        # Lower vertices hang from later bones.
        for chain_index in (0, 1):
            order = [max(weights[v], key=lambda b: weights[v][b]) for v in range(22 * chain_index, 22 * chain_index + 22, 2)]
            ranks = [chains[chain_index].index(b) for b in order]
            self.assertEqual(ranks, sorted(ranks))
        modifier = hair.modifiers[0]
        self.assertTrue(isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object == self.arm)
        self.assertEqual(hair.parent, self.arm)

    def test_bad_input(self) -> None:
        hair = strip_mesh("Hair", [(0.0, 1.5, 0.5, 0.04, 10)])
        with self.assertRaisesRegex(ValueError, "no bone 'nope'"):
            rig.chains_from_strips(self.arm, hair, "nope", root_hint=(0.0, 0.0, 1.6))
        with self.assertRaisesRegex(ValueError, "no island of at least 100"):
            rig.chains_from_strips(self.arm, hair, "head", root_hint=(0.0, 0.0, 1.6), island_min_verts=100)
        with self.assertRaises(TypeError):
            rig.chains_from_strips(self.arm, self.arm, "head", root_hint=(0.0, 0.0, 1.6))
        rig.chains_from_strips(self.arm, hair, "head", root_hint=(0.0, 0.0, 1.6), bones_per_chain=3)
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        count = len(data.bones)
        with self.assertRaisesRegex(ValueError, "already exist"):
            rig.chains_from_strips(self.arm, hair, "head", root_hint=(0.0, 0.0, 1.6), bones_per_chain=3)
        self.assertEqual(len(data.bones), count)


class CurvesTest(unittest.TestCase):
    arm: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.arm = armature("Rig", [("head", None, (0.0, 0.0, 1.7), (0.0, 0.0, 2.0))])

    def bezier(self) -> bpy.types.Object:
        """A straight Bezier from (0, 0, 2) down to (0, 0, 1) and a quarter circle of radius 0.5
        around (0, 0, 1.5) from (0, 0, 2) to (0.5, 0, 1.5), as an object at x = 0.5."""
        curve = bpy.data.curves.new("Bez", 'CURVE')
        curve.dimensions = '3D'
        spline = curve.splines.new('BEZIER')
        spline.bezier_points.add(1)
        top, bottom = spline.bezier_points
        top.co, top.handle_left, top.handle_right = (0.0, 0.0, 2.0), (0.0, 0.0, 7 / 3), (0.0, 0.0, 5 / 3)
        bottom.co, bottom.handle_left, bottom.handle_right = (0.0, 0.0, 1.0), (0.0, 0.0, 4 / 3), (0.0, 0.0, 2 / 3)
        arc = curve.splines.new('BEZIER')
        arc.bezier_points.add(1)
        start, end = arc.bezier_points
        k = 0.5 * 0.5523  # Handle length of a cubic quarter circle.
        start.co, start.handle_left, start.handle_right = (0.0, 0.0, 2.0), (-k, 0.0, 2.0), (k, 0.0, 2.0)
        end.co, end.handle_left, end.handle_right = (0.5, 0.0, 1.5), (0.5, 0.0, 1.5 + k), (0.5, 0.0, 1.5 - k)
        obj = bpy.data.objects.new("Bez", curve)
        bpy.context.collection.objects.link(obj)
        obj.location = (0.5, 0.0, 0.0)
        bpy.context.view_layer.update()
        return obj

    def hair(self) -> bpy.types.Object:
        curves = bpy.data.hair_curves.new("Hair")
        curves.add_curves([4])
        position = curves.attributes["position"]
        assert isinstance(position, bpy.types.FloatVectorAttribute)
        position.data.foreach_set("vector", [0.0, 0.0, 2.0, 0.0, 0.1, 1.8, 0.0, 0.2, 1.6, 0.0, 0.3, 1.4])
        obj = bpy.data.objects.new("Hair", curves)
        bpy.context.collection.objects.link(obj)
        obj.location = (0.0, 0.2, 0.0)
        bpy.context.view_layer.update()
        return obj

    def test_bezier_and_hair_curves(self) -> None:
        chains = rig.chains_from_curves(self.arm, [self.bezier(), self.hair()], "head", bones_per_chain=4,
                                        prefix="strand")
        self.assertEqual(chains, [[f"strand_{c:02d}_{b:02d}" for b in range(1, 5)] for c in (1, 2, 3)])
        for bone in chains[1]:  # Joints on the arc, not cutting its corner.
            for point in bone_world(self.arm, bone):
                self.assertAlmostEqual((point - Vector((0.5, 0.0, 1.5))).length, 0.5, delta=0.003)
        for k, bone in enumerate(chains[0]):  # Evenly along the line, in world space.
            head, tail = bone_world(self.arm, bone)
            np.testing.assert_allclose(head.to_tuple(), (0.5, 0.0, 2.0 - 0.25 * k), atol=1e-4)
            np.testing.assert_allclose(tail.to_tuple(), (0.5, 0.0, 1.75 - 0.25 * k), atol=1e-4)
        root, _tail = bone_world(self.arm, chains[2][0])
        _head, tip = bone_world(self.arm, chains[2][-1])
        np.testing.assert_allclose(root.to_tuple(), (0.0, 0.2, 2.0), atol=1e-5)
        np.testing.assert_allclose(tip.to_tuple(), (0.0, 0.5, 1.4), atol=1e-5)
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        parent = data.bones[chains[2][0]].parent
        self.assertEqual(parent.name if parent is not None else None, "head")

    def test_bad_input(self) -> None:
        curve = self.bezier()
        with self.assertRaisesRegex(ValueError, "no bone 'nope'"):
            rig.chains_from_curves(self.arm, [curve], "nope")
        with self.assertRaisesRegex(ValueError, "bones_per_chain"):
            rig.chains_from_curves(self.arm, [curve], "head", bones_per_chain=0)
        with self.assertRaises(TypeError):
            rig.chains_from_curves(self.arm, [self.arm], "head")
        dot = bpy.data.hair_curves.new("Dot")
        dot.add_curves([1])
        dot_obj = bpy.data.objects.new("Dot", dot)
        with self.assertRaisesRegex(ValueError, "two distinct points"):
            rig.chains_from_curves(self.arm, [curve, dot_obj], "head")
        with self.assertRaisesRegex(ValueError, "longer than 63 bytes"):
            rig.chains_from_curves(self.arm, [curve], "head", prefix="p" * 58)
        rig.chains_from_curves(self.arm, [curve], "head", prefix="p" * 57)  # 63 bytes: fits.
        rig.chains_from_curves(self.arm, [curve], "head")
        with self.assertRaisesRegex(ValueError, "already exist"):
            rig.chains_from_curves(self.arm, [curve], "head")


class CapsuleTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_fits_a_limb(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        arm = armature("Rig", TWO_BONES)
        skin.bind(body, arm)
        moved = Matrix.Translation((0.5, 1.0, 0.0)) @ Matrix.Rotation(0.4, 4, 'Z') @ Matrix.Scale(2.0, 4)
        for matrix in (None, moved):
            with self.subTest(moved=matrix is not None):
                if matrix is not None:  # Both moved: the same capsules in bone space.
                    arm.matrix_world = matrix  # The mesh is its child.
                    bpy.context.view_layer.update()
                capsules = rig.fit_capsules(body, arm)
                self.assertEqual([c.bone for c in capsules], ["lower", "upper"])
                for c in capsules:
                    self.assertAlmostEqual(c.radius, 0.2, delta=0.02)
                    for point in (c.head, c.tail):
                        self.assertAlmostEqual(point.x, 0.0, delta=1e-4)
                        self.assertAlmostEqual(point.z, 0.0, delta=1e-4)
                    # The part spans the bone; the ends are a radius in from it.
                    self.assertTrue(0.1 < c.head.y < 0.3 and 0.7 < c.tail.y < 0.9, (c.head, c.tail))
                stored = json.loads(arm["agent_colliders"])
                self.assertEqual([c["bone"] for c in stored], ["lower", "upper"])
                self.assertAlmostEqual(stored[0]["radius"], capsules[0].radius)
        # A refit drops the capsules of bones that have no part any more.
        body.vertex_groups.remove(body.vertex_groups["upper"])
        self.assertEqual([c.bone for c in rig.fit_capsules(body, arm)], ["lower"])
        self.assertEqual([c["bone"] for c in json.loads(arm["agent_colliders"])], ["lower"])
        rig.set_colliders(arm, [rig.Capsule("upper", 0.25, Vector(), Vector((0.0, 1.0, 0.0)))])
        # Fitting one bone again replaces only its capsule.
        rig.fit_capsules(body, arm, ["lower"], weight_threshold=0.9)
        stored = {c["bone"]: c["radius"] for c in json.loads(arm["agent_colliders"])}
        self.assertEqual(set(stored), {"lower", "upper"})
        self.assertEqual(stored["upper"], 0.25)

    def test_radius_percentile(self) -> None:
        """A part of two radii: the percentile picks between them."""
        arm = armature("Rig", TWO_BONES)
        body = mesh_object("Two", [(0.2, 0.0, 1.0, 9, False), (0.3, 0.0, 1.0, 9, False)])
        assert isinstance(body.data, bpy.types.Mesh)
        body.vertex_groups.new(name="lower").add(list(range(len(body.data.vertices))), 1.0, 'REPLACE')
        for percentile, radius in ((0.0, 0.2), (100.0, 0.3)):
            (capsule,) = rig.fit_capsules(body, arm, ["lower"], radius_percentile=percentile)
            self.assertAlmostEqual(capsule.radius, radius, delta=1e-4)

    def test_bad_input(self) -> None:
        arm = armature("Rig", TWO_BONES)
        free = mesh_object("Free", [(0.2, 0.0, 2.0, 9, True)])  # Not skinned.
        with self.assertRaisesRegex(ValueError, "fewer than 4"):
            rig.fit_capsules(free, arm, ["lower"])
        self.assertEqual(rig.fit_capsules(free, arm), [])  # Default bones without vertices are skipped.
        with self.assertRaisesRegex(ValueError, "no bones nope"):
            rig.fit_capsules(free, arm, ["nope"])
        with self.assertRaisesRegex(ValueError, "weight_threshold"):
            rig.fit_capsules(free, arm, weight_threshold=0.0)
        with self.assertRaisesRegex(ValueError, "radius_percentile"):
            rig.fit_capsules(free, arm, radius_percentile=101.0)
        with self.assertRaisesRegex(ValueError, "radius"):
            rig.set_colliders(arm, [rig.Capsule("lower", 0.0, Vector(), Vector())])
        with self.assertRaises(TypeError):
            rig.fit_capsules(arm, arm)


class SpringTest(unittest.TestCase):
    arm: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.arm = hair_rig()

    def test_set_spring(self) -> None:
        joints = rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings(stiffness=0.5, gravity_dir=(0.0, 0.0, -2.0)))
        self.assertEqual(joints, [*HAIR_CHAIN, "hair_04_tip"])
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        tip = data.bones["hair_04_tip"]
        self.assertEqual(tip.parent.name if tip.parent is not None else None, "hair_04")
        self.assertFalse(tip.use_deform)
        np.testing.assert_allclose(tip.head_local.to_tuple(), (0.8, 0.0, 1.0), atol=1e-6)
        np.testing.assert_allclose(tip.tail_local.to_tuple(), (0.9, 0.0, 1.0), atol=1e-6)
        (spring,) = json.loads(self.arm["agent_springs"])
        self.assertEqual((spring["name"], spring["joints"], spring["stiffness"]), ("hair_01", joints, 0.5))
        self.assertEqual(spring["gravity_dir"], [0.0, 0.0, -1.0])
        # A spring sharing bones replaces it; the tip is reused.
        count = len(data.bones)
        rig.set_spring(self.arm, ["hair_03", "hair_04"], rig.SpringSettings(), name="end")
        self.assertEqual([s["name"] for s in json.loads(self.arm["agent_springs"])], ["end"])
        self.assertEqual(len(data.bones), count)

    def test_bad_input(self) -> None:
        settings = rig.SpringSettings()
        with self.assertRaisesRegex(ValueError, "not a child of 'hair_01'"):
            rig.set_spring(self.arm, ["hair_01", "hair_03"], settings)
        with self.assertRaisesRegex(ValueError, "no bones"):
            rig.set_spring(self.arm, [], settings)
        with self.assertRaisesRegex(ValueError, "no bones nope"):
            rig.set_spring(self.arm, ["nope"], settings)
        for bad in (rig.SpringSettings(drag=1.5), rig.SpringSettings(stiffness=-1.0),
                    rig.SpringSettings(hit_radius=math.nan), rig.SpringSettings(gravity_dir=(0.0, 0.0, 0.0))):
            with self.assertRaises(ValueError, msg=str(bad)):
                rig.set_spring(self.arm, HAIR_CHAIN, bad)
        with self.assertRaises(TypeError):
            rig.set_spring(mesh_object("M", [(0.1, 0.0, 1.0, 3, True)]), HAIR_CHAIN, settings)
        same_start = armature("Same", [("a", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                                       ("b", "a", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))])
        with self.assertRaisesRegex(ValueError, "starts where 'a' does"):
            rig.set_spring(same_start, ["a", "b"], settings)
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        self.assertNotIn("hair_04_tip", data.bones)  # Nothing was made.
        self.assertIsNone(self.arm.get("agent_springs"))

    def test_stale_bones(self) -> None:
        """Renamed bones leave stale colliders and springs, which can be cleared."""
        rig.set_colliders(self.arm, [BODY_CAPSULE, SHOULDER_CAPSULE])
        rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings())
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        data.bones["body"].name = "torso"
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "body .*clear_colliders"):
                rig.export_springbones(self.arm, Path(folder) / "x.json")
            self.assertEqual(rig.clear_colliders(self.arm, ["body"]), 1)
            result = rig.export_springbones(self.arm, Path(folder) / "x.json")
        self.assertEqual([result["agent_nodes"][c["node"]] for c in result["colliders"]], ["shoulder"])
        data.bones["hair_02"].name = "strand"
        with self.assertRaisesRegex(ValueError, "hair_02 .*clear_springs"):
            rig.simulate_springs(self.arm)
        self.assertEqual(rig.clear_springs(self.arm, ["hair_01"]), 1)
        with self.assertRaisesRegex(ValueError, "no springs"):
            rig.simulate_springs(self.arm)
        rig.set_spring(self.arm, ["hair_01", "strand"], rig.SpringSettings())
        rig.set_spring(self.arm, ["hair_04"], rig.SpringSettings())
        self.assertEqual(rig.clear_springs(self.arm), 2)
        self.assertEqual(json.loads(self.arm["agent_springs"]), [])
        self.assertEqual(rig.clear_colliders(self.arm), 1)
        self.assertEqual(json.loads(self.arm["agent_colliders"]), [])

    def test_export_vrmc(self) -> None:
        sphere = rig.Capsule("root", 0.05, Vector((0.0, 0.5, 0.3)), Vector((0.0, 0.5, 0.3)))
        rig.set_colliders(self.arm, [BODY_CAPSULE, sphere])
        joints = rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings(gravity_power=0.5, gravity_dir=(0.0, 1.0, -1.0)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "spring.json"
            result = rig.export_springbones(self.arm, path)
            self.assertEqual(json.loads(path.read_text()), result)
        self.assertEqual(result["specVersion"], "1.0")
        nodes = result["agent_nodes"]
        self.assertEqual(len(nodes), len(set(nodes)))
        colliders = result["colliders"]
        self.assertEqual([nodes[c["node"]] for c in colliders], ["body", "root"])
        capsule, ball = colliders[0]["shape"]["capsule"], colliders[1]["shape"]["sphere"]
        # Bone space (x, y, z) in glTF's Y-up axes is (x, z, -y).
        np.testing.assert_allclose(capsule["offset"], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(capsule["tail"], [0.0, 0.0, -1.0])
        np.testing.assert_allclose(ball["offset"], [0.0, 0.3, -0.5])
        self.assertEqual((capsule["radius"], ball["radius"]), (0.1, 0.05))
        self.assertEqual(result["colliderGroups"], [{"name": "all", "colliders": [0, 1]}])
        (spring,) = result["springs"]
        self.assertEqual((spring["name"], spring["colliderGroups"]), ("hair_01", [0]))
        self.assertEqual([nodes[j["node"]] for j in spring["joints"]], joints)
        for joint in spring["joints"]:
            self.assertEqual(set(joint), {"node", "hitRadius", "stiffness", "gravityPower", "gravityDir", "dragForce"})
            self.assertTrue(all(isinstance(joint[k], float) for k in ("hitRadius", "stiffness", "gravityPower",
                                                                       "dragForce")))
            self.assertTrue(0 <= joint["node"] < len(nodes))
            # World (0, 1, -1) / sqrt 2 in glTF's Y-up axes (x, z, -y).
            np.testing.assert_allclose(joint["gravityDir"], [0.0, -math.sqrt(0.5), -math.sqrt(0.5)], atol=1e-12)
        self.assertTrue(all(0 <= c["node"] < len(nodes) for c in colliders))

    def test_export_ue(self) -> None:
        sphere = rig.Capsule("root", 0.05, Vector((0.0, 0.5, 0.3)), Vector((0.0, 0.5, 0.3)))
        rig.set_colliders(self.arm, [BODY_CAPSULE, sphere])
        rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings(gravity_dir=(0.0, 1.0, -1.0)))
        with tempfile.TemporaryDirectory() as folder:
            result = rig.export_springbones(self.arm, Path(folder) / "ue.json", format="AGENT_UE")
            with self.assertRaisesRegex(ValueError, "format"):
                rig.export_springbones(self.arm, Path(folder) / "x.json", format="FBX")
        body, ball = result["colliders"]
        np.testing.assert_allclose(body["head"], [-10.0, 0.0, 85.0], atol=1e-4)
        np.testing.assert_allclose(body["tail"], [90.0, 0.0, 85.0], atol=1e-4)
        self.assertAlmostEqual(body["radius"], 10.0)
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        point = data.bones["root"].matrix_local @ sphere.head  # Off the XZ plane: Y flips.
        self.assertGreater(abs(point.y), 0.1)
        np.testing.assert_allclose(ball["head"], [100.0 * point.x, -100.0 * point.y, 100.0 * point.z], atol=1e-4)
        (spring,) = result["springs"]
        self.assertEqual(spring["bones"], [*HAIR_CHAIN, "hair_04_tip"])
        np.testing.assert_allclose(spring["gravity_dir"], [0.0, -math.sqrt(0.5), -math.sqrt(0.5)])
        self.assertAlmostEqual(spring["hit_radius"], 2.0)

    def test_export_ue_follows_to_engine(self) -> None:
        """The AGENT_UE file converts through ``export.to_engine``, as every file for an engine does:
        with UE5's units changed, its places and lengths follow."""
        rig.set_colliders(self.arm, [BODY_CAPSULE])
        rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings(gravity_dir=(0.0, 1.0, -1.0)))
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(export.EXPORT_SETTINGS["UE5"], {"per_meter": 50.0}):
            result = rig.export_springbones(self.arm, Path(folder) / "ue.json", format="AGENT_UE")
        (body,) = result["colliders"]
        np.testing.assert_allclose(body["head"], [-5.0, 0.0, 42.5], atol=1e-4)
        self.assertAlmostEqual(body["radius"], 5.0)
        self.assertAlmostEqual(result["springs"][0]["hit_radius"], 1.0)
        np.testing.assert_allclose(result["springs"][0]["gravity_dir"], [0.0, -math.sqrt(0.5), -math.sqrt(0.5)])


def one_root_rig() -> bpy.types.Object:
    """``hair_rig`` with the body and shoulder bones under the root: one root, as engines want."""
    return armature("Rig", [
        ("root", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("hair_01", "root", (0.0, 0.0, 1.0), (0.2, 0.0, 1.0)),
        ("hair_02", "hair_01", (0.2, 0.0, 1.0), (0.4, 0.0, 1.0)),
        ("hair_03", "hair_02", (0.4, 0.0, 1.0), (0.6, 0.0, 1.0)),
        ("hair_04", "hair_03", (0.6, 0.0, 1.0), (0.8, 0.0, 1.0)),
        ("body", "root", (-0.1, 0.0, 0.85), (0.9, 0.0, 0.85)),
        ("shoulder", "root", (0.25, -0.5, 0.85), (0.25, 0.5, 0.85)),
    ])


def ribbons(arm: bpy.types.Object) -> bpy.types.Object:
    """A ribbon along the hair chain, each rung weighted to its bone, and one along the body bone."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    for z, rungs in ((1.0, 9), (0.85, 11)):
        base = len(verts)
        verts += [(-0.1 + 0.1 * i if z < 1.0 else 0.1 * i, y, z) for i in range(rungs) for y in (-0.02, 0.02)]
        faces += [(base + 2 * i, base + 2 * i + 1, base + 2 * i + 3, base + 2 * i + 2) for i in range(rungs - 1)]
    mesh = bpy.data.meshes.new("Hair")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Hair", mesh)
    bpy.context.collection.objects.link(obj)
    for k, bone in enumerate(HAIR_CHAIN):
        obj.vertex_groups.new(name=bone).add([4 * k + j for j in range(4)], 1.0, 'REPLACE')
    obj.vertex_groups.new(name="body").add(list(range(18, 40)), 1.0, 'REPLACE')
    obj.vertex_groups["hair_04"].add([16, 17], 1.0, 'REPLACE')
    modifier = obj.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = arm
    obj.parent = arm
    return obj


def glb_chunks(path: Path) -> tuple[dict[str, Any], bytes]:
    """A GLB file's JSON chunk, read, and the bytes after it (its binary chunk)."""
    raw = path.read_bytes()
    assert raw[:4] == b"glTF"
    version, length = struct.unpack_from("<II", raw, 4)
    assert (version, length) == (2, len(raw))
    size, kind = struct.unpack_from("<II", raw, 12)
    assert kind == 0x4E4F534A and size % 4 == 0  # "JSON", padded to 4 bytes
    return json.loads(raw[20:20 + size]), raw[20 + size:]


class EngineSpringTest(unittest.TestCase):
    """``export_asset(springs=True)`` and ``export_springbones(into_gltf=)``."""

    arm: bpy.types.Object
    mesh: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.arm = one_root_rig()
        self.mesh = ribbons(self.arm)
        rig.set_colliders(self.arm, [BODY_CAPSULE])
        _ = rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings(stiffness=0.5))

    def test_vrm_extension_in_glb(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            manifest = export.export_asset([self.mesh], target="GODOT", out_dir=folder, lods=False, springs=True)
            path = Path(folder) / manifest["springs"]
            self.assertEqual(manifest["springs"], next(f["path"] for f in manifest["files"] if f["role"] == "mesh"))
            doc, binary = glb_chunks(path)
            self.assertEqual(doc["extensionsUsed"].count("VRMC_springBone"), 1)
            extension = doc["extensions"]["VRMC_springBone"]
            self.assertEqual(extension["specVersion"], "1.0")
            self.assertNotIn("agent_nodes", extension)
            names = [node.get("name") for node in doc["nodes"]]
            (spring,) = extension["springs"]
            self.assertEqual([names[j["node"]] for j in spring["joints"]], [*HAIR_CHAIN, "hair_04_tip"])
            self.assertEqual([names[c["node"]] for c in extension["colliders"]], ["body"])
            # The tips deform in the file only.
            data = self.arm.data
            assert isinstance(data, bpy.types.Armature)
            self.assertFalse(data.bones["hair_04_tip"].use_deform)
            self.assertTrue(export.verify(manifest["manifest_path"])["ok"])
            # Patching again replaces the extension and keeps the binary chunk byte for byte.
            _ = rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings(stiffness=0.25))
            result = rig.export_springbones(self.arm, None, into_gltf=str(path))
            again, binary_again = glb_chunks(path)
            self.assertEqual(binary_again, binary)
            self.assertEqual(again["extensionsUsed"].count("VRMC_springBone"), 1)
            self.assertEqual(again["extensions"]["VRMC_springBone"], json.loads(json.dumps(result)))
            self.assertEqual(again["extensions"]["VRMC_springBone"]["springs"][0]["joints"][0]["stiffness"], 0.25)
            self.assertEqual({k: v for k, v in again.items() if k not in ("extensions", "extensionsUsed")},
                             {k: v for k, v in doc.items() if k not in ("extensions", "extensionsUsed")})

    def test_collider_bones_deform_in_the_export(self) -> None:
        # A capsule on a bone that deforms nothing: the bone is in the files all the same (UE5's
        # skeleton, Godot's nodes), and the scene's bone is left as it was.
        rig.set_colliders(self.arm, [BODY_CAPSULE, SHOULDER_CAPSULE])
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        data.bones["shoulder"].use_deform = False
        with tempfile.TemporaryDirectory() as folder:
            manifest = export.export_asset([self.mesh], target="UE5", out_dir=str(Path(folder) / "ue"), lods=False,
                                           springs=True)
            main = next(f for f in manifest["files"] if f["role"] == "mesh")
            self.assertEqual(main["bones"], {"count": 8, "roots": ["root"]})
            report = export.verify(manifest["manifest_path"])
            self.assertTrue(report["ok"], report["failed"])
            godot = export.export_asset([self.mesh], target="GODOT", out_dir=str(Path(folder) / "godot"), lods=False,
                                        springs=True)
            doc, _ = glb_chunks(Path(folder) / "godot" / godot["springs"])
            names = [node.get("name") for node in doc["nodes"]]
            extension = doc["extensions"]["VRMC_springBone"]
            self.assertEqual([names[c["node"]] for c in extension["colliders"]], ["body", "shoulder"])
        self.assertFalse(data.bones["shoulder"].use_deform)

    def test_springs_json_for_ue(self) -> None:
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as other:
            manifest = export.export_asset([self.mesh], target="UE5", out_dir=folder, lods=False, springs=True)
            self.assertEqual(manifest["springs"], f"{manifest['name']}.springs.json")
            written = json.loads((Path(folder) / manifest["springs"]).read_text())
            expected = rig.export_springbones(self.arm, Path(other) / "ue.json", format="AGENT_UE")
            self.assertEqual(written, json.loads(json.dumps(expected)))
            mesh_file = next(f for f in manifest["files"] if f["role"] == "mesh")
            self.assertEqual(mesh_file["bones"], {"count": 8, "roots": ["root"]})  # 7 bones and the tip
            self.assertTrue(export.verify(manifest["manifest_path"])["ok"])
            # Stiffness and gravity stay Blender's (metres per second): Unreal's node scales them.
            self.assertIn("x 100", written["conventions"]["rates"])
            self.assertEqual(written["springs"][0]["stiffness"], 0.5)

    def test_unreal_script_imports_springs(self) -> None:
        """The UE5 import script imports ``<name>.springs.json`` as ``DA_<name>_Springs`` with the
        BlenderAgentRuntime plugin's factory, or says the plugin is needed."""
        with tempfile.TemporaryDirectory() as folder:
            manifest = export.export_asset([self.mesh], target="UE5", out_dir=folder, lods=False, springs=True)
            text = (Path(folder) / manifest["script"]).read_text()
        tree = ast.parse(text)
        wanted = {"_path", "_import", "import_springs", "MANIFEST", "DESTINATION", "FOLDER"}
        kept: list[ast.stmt] = [node for node in tree.body
                                if (isinstance(node, ast.FunctionDef) and node.name in wanted)
                                or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted
                                                                         for t in node.targets))]
        self.assertEqual(len(kept), 6, "the script has no import_springs")
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        self.assertIn("import_springs()", ast.unparse(main))
        name = manifest["name"]

        class Task:
            values: dict[str, Any]

            def __init__(self) -> None:
                self.values = {}

            def set_editor_property(self, key: str, value: Any) -> None:
                self.values[key] = value

            def get_editor_property(self, key: str) -> Any:
                assert key == "imported_object_paths"
                return [f"{self.values['destination_path']}/{self.values['destination_name']}"]

        class Factory:
            pass

        def run(plugin: bool) -> tuple[Any, list[Task], list[str]]:
            tasks: list[Task] = []
            warnings: list[str] = []
            tools = mock.Mock()
            tools.import_asset_tasks.side_effect = tasks.extend
            unreal = mock.Mock(spec=["AssetImportTask", "AssetToolsHelpers", "load_asset", "log", "log_warning",
                                     *(["AgentSpringDataFactory"] if plugin else [])])
            unreal.AssetImportTask = Task
            unreal.AssetToolsHelpers.get_asset_tools.return_value = tools
            def load_asset(path: str) -> str:
                return "loaded " + path

            unreal.load_asset.side_effect = load_asset
            unreal.log_warning.side_effect = warnings.append
            if plugin:
                unreal.AgentSpringDataFactory = Factory
            scope: dict[str, Any] = {"unreal": unreal, "os": os, "__file__": str(Path(folder) / manifest["script"])}
            # The generated script's own code, run against a stand-in for Unreal's API.
            exec(compile(ast.Module(body=kept, type_ignores=[]), manifest["script"], "exec"), scope)  # noqa: S102
            return scope["import_springs"](), tasks, warnings

        made, tasks, warnings = run(plugin=True)
        self.assertEqual(made, f"loaded /Game/{name}/DA_{name}_Springs")
        (task,) = tasks
        self.assertEqual(task.values["filename"], str(Path(folder) / f"{name}.springs.json"))
        self.assertEqual(task.values["destination_name"], f"DA_{name}_Springs")
        self.assertIsInstance(task.values["factory"], Factory)
        self.assertEqual(warnings, [])
        made, tasks, warnings = run(plugin=False)
        self.assertIsNone(made)
        self.assertEqual(tasks, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("BlenderAgentRuntime", warnings[0])

    def test_export_bad_paths(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            manifest = export.export_asset([self.mesh], target="GODOT", out_dir=folder, lods=False, springs=True)
            path = Path(folder) / manifest["springs"]
            before = path.read_bytes()
            _ = rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings(stiffness=0.25))  # a patch would show
            with self.assertRaisesRegex(TypeError, "filepath must be a path"):
                _ = rig.export_springbones(self.arm, cast(Any, 123), into_gltf=str(path))
            self.assertEqual(path.read_bytes(), before)  # refused before the file was patched
            with self.assertRaisesRegex(TypeError, "into_gltf must be a path"):
                _ = rig.export_springbones(self.arm, None, into_gltf=cast(Any, ["a"]))
            with self.assertRaisesRegex(TypeError, "filepath must be a path"):
                _ = rig.export_springbones(self.arm, cast(Any, {"a": 1}))

    def test_springs_json_for_unity(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            manifest = export.export_asset([self.mesh], target="UNITY", out_dir=folder, lods=False, springs=True)
            written = json.loads((Path(folder) / manifest["springs"]).read_text())
        self.assertEqual(written["specVersion"], "1.0")
        nodes = written["agent_nodes"]
        self.assertEqual([nodes[j["node"]] for j in written["springs"][0]["joints"]], [*HAIR_CHAIN, "hair_04_tip"])

    def test_springs_bad_input(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(TypeError, "springs"):
                _ = export.export_asset([self.mesh], target="GODOT", out_dir=folder, springs=cast(Any, "yes"))
            self.assertEqual(rig.clear_springs(self.arm), 1)
            with self.assertRaisesRegex(ValueError, "springs: 'Rig' has no springs"):
                _ = export.export_asset([self.mesh], target="GODOT", out_dir=folder, lods=False, springs=True)
            self.assertEqual(list(Path(folder).iterdir()), [])  # refused before anything was written
            with self.assertRaisesRegex(ValueError, "VRMC_springBone"):
                _ = rig.export_springbones(self.arm, None, format="AGENT_UE", into_gltf=str(Path(folder) / "x.glb"))
            with self.assertRaisesRegex(TypeError, "filepath"):
                _ = rig.export_springbones(self.arm, None)


class SimulateTest(unittest.TestCase):
    arm: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.arm = hair_rig()

    def spring(self, **settings: Any) -> None:
        rig.set_spring(self.arm, HAIR_CHAIN, rig.SpringSettings(**settings))

    def test_drapes_over_a_collider(self) -> None:
        # The hair falls onto the shoulder, which lies across its path, and hangs over it.
        rig.set_colliders(self.arm, [SHOULDER_CAPSULE])
        self.spring(stiffness=0.2, gravity_power=1.0, hit_radius=0.02)
        result = rig.simulate_springs(self.arm, frames=120)
        self.assertLess(result["max_penetration"], 0.1 * 0.02)
        tip = result["tips"]["hair_01"]
        self.assertLess(tip[2], 1.0)  # Below the root.
        self.assertGreater(tip[0], 0.25)  # Beyond the shoulder.
        self.assertLess(abs(tip[1]), 1e-3)
        self.assertGreater(result["max_angle_from_rest"], 1.0)
        self.assertIsNone(result["action"])
        # Unchanged: no pose, no keys, the same frame.
        self.assertTrue(all(pb.matrix_basis == Matrix.Identity(4) for pb in pose_bones(self.arm)))
        self.assertIsNone(self.arm.animation_data)
        self.assertEqual(bpy.context.scene.frame_current, 1)
        # Baked, the pose puts the tip there.
        baked = rig.simulate_springs(self.arm, frames=120, bake=True)
        self.assertEqual(baked["tips"], result["tips"])
        bpy.context.scene.frame_set(120)
        tail = self.arm.matrix_world @ pose_bones(self.arm)["hair_04"].tail
        np.testing.assert_allclose(tail.to_tuple(), tip, atol=1e-3)
        bpy.context.scene.frame_set(1)
        self.arm.animation_data_clear()
        # Without the collider it hangs straight down.
        del self.arm["agent_colliders"]
        tip = rig.simulate_springs(self.arm, frames=120)["tips"]["hair_01"]
        self.assertLess(tip[0], 0.05)
        self.assertLess(tip[2], 0.3)

    def test_reports_penetration(self) -> None:
        """A sphere around the chain's root, wider than the first bone: its tail cannot leave."""
        rig.set_colliders(self.arm, [rig.Capsule("root", 0.3, Vector((0.0, 1.0, 0.0)), Vector((0.0, 1.0, 0.0)))])
        self.spring(hit_radius=0.02)
        result = rig.simulate_springs(self.arm, frames=10)
        self.assertAlmostEqual(result["max_penetration"], 0.3 + 0.02 - 0.2, delta=1e-6)

    def test_world_space_forces(self) -> None:
        """Upside down, the hair still falls down and drifts with the wind in world space."""
        self.arm.matrix_world = Matrix.Rotation(math.pi, 4, 'X')
        self.spring(stiffness=0.1, gravity_power=1.0)
        tip = rig.simulate_springs(self.arm, frames=120, wind=(0.0, 0.5, 0.0))["tips"]["hair_01"]
        self.assertLess(tip[2], -1.2)  # Below the root at world z = -1.
        self.assertGreater(tip[1], 0.05)

    def test_stiffness_holds_the_rest_direction(self) -> None:
        tips = {}
        for stiffness in (0.1, 4.0):
            self.spring(stiffness=stiffness, gravity_power=1.0)
            tips[stiffness] = rig.simulate_springs(self.arm, frames=120)["tips"]["hair_01"]
        self.assertGreater(tips[4.0][2], tips[0.1][2] + 0.1)  # Stiffer hair sags less.
        self.assertGreater(tips[4.0][0], tips[0.1][0] + 0.1)

    def test_rest_is_still(self) -> None:
        self.spring(stiffness=1.0, gravity_power=0.0)
        result = rig.simulate_springs(self.arm, frames=60)
        self.assertLess(result["max_angle_from_rest"], 1e-3)
        np.testing.assert_allclose(result["tips"]["hair_01"], [0.8, 0.0, 1.0], atol=1e-6)
        self.assertEqual(result["max_penetration"], 0.0)

    def test_follows_the_body_and_wind(self) -> None:
        self.spring(stiffness=1.0, drag=0.4, gravity_power=0.5)
        bones = pose_bones(self.arm)
        bones["hair_01"].rotation_mode = 'ZXY'  # Baked in each bone's own rotation mode.
        bones["hair_02"].rotation_mode = 'AXIS_ANGLE'
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        root = pose_bones(self.arm)["root"]
        root.location = (0.0, 0.0, 0.0)
        root.keyframe_insert("location", frame=1)
        root.location = data.bones["root"].matrix_local.to_3x3().inverted() @ Vector((0.0, 0.5, 0.0))
        root.keyframe_insert("location", frame=11)
        result = rig.simulate_springs(self.arm, frames=120, bake=True)
        self.assertGreater(result["max_angle_from_rest"], 5.0)  # The hair lags behind the body...
        self.assertAlmostEqual(result["tips"]["hair_01"][1], 0.5, delta=0.02)  # ...then settles on it.
        self.assertEqual(result["action"], "SpringBake")
        animation = self.arm.animation_data
        assert animation is not None and animation.action is not None
        self.assertEqual(animation.action.name, "SpringBake")
        # The baked pose puts the tip where the simulation had it, and the body still moves.
        for frame in (6, 15, 30, 120):
            simulated = rig.simulate_springs(self.arm, frames=frame)["tips"]["hair_01"]
            bpy.context.scene.frame_set(frame)
            self.assertAlmostEqual(pose_bones(self.arm)["root"].matrix.translation.y, 0.25 if frame == 6 else 0.5,
                                   delta=0.05)
            tail = self.arm.matrix_world @ pose_bones(self.arm)["hair_04"].tail
            np.testing.assert_allclose(tail.to_tuple(), simulated, atol=1e-3)
            bpy.context.scene.frame_set(1)
        # Wind blows the hair along.
        self.arm.animation_data_clear()
        windy = rig.simulate_springs(self.arm, frames=120, wind=(0.0, 0.0, 3.0))
        self.assertGreater(windy["tips"]["hair_01"][2], 1.05)

    def test_drag_damps_the_swing(self) -> None:
        root = pose_bones(self.arm)["root"]
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        root.keyframe_insert("location", frame=1)
        root.location = data.bones["root"].matrix_local.to_3x3().inverted() @ Vector((0.0, 0.5, 0.0))
        root.keyframe_insert("location", frame=6)
        swing = {}
        for drag in (0.05, 0.9):
            self.spring(stiffness=1.0, drag=drag)
            swing[drag] = rig.simulate_springs(self.arm, frames=48)["max_angle_from_rest"]
        self.assertGreater(swing[0.05], swing[0.9] + 5.0)

    def test_frame_rate(self) -> None:
        """Steps follow the body's time: at twice the scene's rate, a step samples the body
        half a frame on. A very stiff chain without inertia shows where the body was."""
        root = pose_bones(self.arm)["root"]
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        root.keyframe_insert("location", frame=1)
        root.location = data.bones["root"].matrix_local.to_3x3().inverted() @ Vector((0.0, 0.5, 0.0))
        root.keyframe_insert("location", frame=11)  # 0.05 a frame along world Y.
        animation = self.arm.animation_data
        assert animation is not None and animation.action is not None and animation.action_slot is not None
        body = anim_utils.action_get_channelbag_for_slot(animation.action, animation.action_slot)
        assert body is not None
        for curve in body.fcurves:
            for key in curve.keyframe_points:
                key.interpolation = 'LINEAR'
        self.spring(stiffness=1000.0, drag=1.0)
        self.assertEqual(bpy.context.scene.render.fps, 24)
        bpy.context.scene.frame_set(1, subframe=0.25)  # Steps start on the frame; this is put back.
        default = rig.simulate_springs(self.arm, frames=4)
        self.assertEqual(default, rig.simulate_springs(self.arm, frames=4, fps=24))
        self.assertAlmostEqual(default["tips"]["hair_01"][1], 0.15, delta=0.006)  # Frame 4 (a little lag).
        doubled = rig.simulate_springs(self.arm, frames=4, fps=48, bake=True)
        self.assertAlmostEqual(doubled["tips"]["hair_01"][1], 0.075, delta=0.006)  # Frame 2.5, not 2.
        animation = self.arm.animation_data
        assert animation is not None and animation.action is not None and animation.action_slot is not None
        bag = anim_utils.action_get_channelbag_for_slot(animation.action, animation.action_slot)
        assert bag is not None
        curve = bag.fcurves.find('pose.bones["hair_01"].rotation_quaternion', index=0)
        assert curve is not None
        self.assertEqual([k.co.x for k in curve.keyframe_points], [1.0, 1.5, 2.0, 2.5])
        self.assertEqual(bpy.context.scene.frame_current, 1)
        self.assertAlmostEqual(bpy.context.scene.frame_subframe, 0.25, places=6)

    def test_rebake(self) -> None:
        """A second bake replaces the first one's keys rather than mixing with them."""
        self.spring(stiffness=0.2, gravity_power=1.0)
        first = rig.simulate_springs(self.arm, frames=30, bake=True)
        self.spring(stiffness=2.0, gravity_power=1.0)
        second = rig.simulate_springs(self.arm, frames=10, bake=True)
        self.assertNotEqual(first["action"], second["action"])
        animation = self.arm.animation_data
        assert animation is not None and animation.action is not None and animation.action_slot is not None
        self.assertEqual(animation.action.name, second["action"])
        bag = anim_utils.action_get_channelbag_for_slot(animation.action, animation.action_slot)
        assert bag is not None
        curve = bag.fcurves.find('pose.bones["hair_01"].rotation_quaternion', index=0)
        assert curve is not None
        self.assertEqual(len(curve.keyframe_points), 10)
        bpy.context.scene.frame_set(10)
        tail = self.arm.matrix_world @ pose_bones(self.arm)["hair_04"].tail
        np.testing.assert_allclose(tail.to_tuple(), second["tips"]["hair_01"], atol=1e-3)

    def test_failed_bake_changes_nothing(self) -> None:
        self.spring(gravity_power=1.0)
        pose_bones(self.arm)["hair_02"].rotation_mode = 'XYZ'
        before = {pb.name: pb.matrix_basis.copy() for pb in pose_bones(self.arm)}
        actions = len(bpy.data.actions)
        calls = 0
        original = springbone._key_rotation  # pyright: ignore[reportPrivateUsage]

        def failing(*args: Any) -> None:
            nonlocal calls
            calls += 1
            original(*args)
            if calls == 2:  # The second joint: posed and partly keyed by now.
                raise RuntimeError("injected")

        with mock.patch.object(springbone, "_key_rotation", failing), self.assertRaisesRegex(RuntimeError, "injected"):
            rig.simulate_springs(self.arm, frames=5, bake=True)
        self.assertIsNone(self.arm.animation_data)
        self.assertEqual(len(bpy.data.actions), actions)
        self.assertEqual({pb.name: pb.matrix_basis for pb in pose_bones(self.arm)}, before)
        # With an action already: it stays the active one.
        pose_bones(self.arm)["root"].keyframe_insert("location", frame=1)
        animation = self.arm.animation_data
        assert animation is not None and animation.action is not None
        body_action = animation.action
        actions = len(bpy.data.actions)
        calls = 0
        with mock.patch.object(springbone, "_key_rotation", failing), self.assertRaises(RuntimeError):
            rig.simulate_springs(self.arm, frames=5, bake=True)
        self.assertEqual(animation.action, body_action)
        self.assertEqual(len(bpy.data.actions), actions)

    def test_bad_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "no springs"):
            rig.simulate_springs(self.arm)
        self.spring()
        with self.assertRaisesRegex(ValueError, "frames"):
            rig.simulate_springs(self.arm, frames=0)
        with self.assertRaisesRegex(ValueError, "fps"):
            rig.simulate_springs(self.arm, fps=0.0)
        # A joint moved onto the one before it since set_spring.
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        bpy.context.view_layer.objects.active = self.arm
        bpy.ops.object.mode_set(mode='EDIT')
        data.edit_bones["hair_03"].head = data.edit_bones["hair_02"].head
        bpy.ops.object.mode_set(mode='OBJECT')
        with self.assertRaisesRegex(ValueError, "'hair_03' starts where 'hair_02' does"):
            rig.simulate_springs(self.arm)
        with self.assertRaisesRegex(ValueError, "wind"):
            rig.simulate_springs(self.arm, wind=(1.0, 2.0))
        with self.assertRaises(TypeError):
            rig.simulate_springs(mesh_object("M", [(0.1, 0.0, 1.0, 3, True)]))


if __name__ == "__main__":
    unittest.main()
