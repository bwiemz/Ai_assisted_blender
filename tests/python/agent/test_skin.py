# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Geodesic voxel skinning, skin-weight checks and range-of-motion deformation checks."""

import math
import unittest
from collections.abc import Sequence
from typing import override

import _agent
import bmesh
import bpy
import numpy as np
from agent import _posing, rig, sculpt, skin
from mathutils import Euler, Matrix, Vector
from test_rig_builder import humanoid, truth

Point = tuple[float, float, float]


def tube(bm: bmesh.types.BMesh, radius: float, z0: float, z1: float, rings: int, *, caps: bool = True,
         segments: int = 24) -> list[bmesh.types.BMVert]:
    """A tube along Z with ``rings`` rings of vertices, closed with n-gons if ``caps``."""
    verts = [[bm.verts.new((radius * math.cos(2 * math.pi * k / segments),
                            radius * math.sin(2 * math.pi * k / segments),
                            z0 + (z1 - z0) * i / (rings - 1))) for k in range(segments)] for i in range(rings)]
    for i in range(rings - 1):
        for k in range(segments):
            bm.faces.new((verts[i][k], verts[i][(k + 1) % segments], verts[i + 1][(k + 1) % segments],
                          verts[i + 1][k]))
    if caps:
        bm.faces.new(list(reversed(verts[0])))
        bm.faces.new(verts[-1])
    return [v for ring in verts for v in ring]


def mesh_object(name: str, build: "list[tuple[float, float, float, int, bool]]") -> bpy.types.Object:
    """Tubes (radius, z0, z1, rings, caps) in one mesh."""
    bm = bmesh.new()
    for radius, z0, z1, rings, caps in build:
        tube(bm, radius, z0, z1, rings, caps=caps)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def armature(name: str, bones: Sequence[tuple[str, str | None, Point, Point]], *,
             matrix: Matrix | None = None, parent: bpy.types.Object | None = None) -> bpy.types.Object:
    """An armature of ``(name, parent, head, tail)`` bones, given in world space."""
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    if matrix is not None:
        obj.matrix_world = matrix
    bpy.context.view_layer.update()
    to_local = obj.matrix_world.inverted()
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    for bone, bone_parent, head, tail in bones:
        edit = data.edit_bones.new(bone)
        edit.head = to_local @ Vector(head)
        edit.tail = to_local @ Vector(tail)
        if bone_parent is not None:
            edit.parent = data.edit_bones[bone_parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    return obj


TWO_BONES: list[tuple[str, str | None, Point, Point]] = [
    ("lower", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("upper", "lower", (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)),
]


def weights(obj: bpy.types.Object, names: Sequence[str]) -> np.ndarray:
    assert isinstance(obj.data, bpy.types.Mesh)
    result = np.zeros((len(obj.data.vertices), len(names)))
    column = {g.index: names.index(g.name) for g in obj.vertex_groups if g.name in names}
    for v in obj.data.vertices:
        for element in v.groups:
            if element.group in column:
                result[v.index, column[element.group]] = element.weight
    return result


def vertex_count(obj: bpy.types.Object) -> int:
    assert isinstance(obj.data, bpy.types.Mesh)
    return len(obj.data.vertices)


def z_of(obj: bpy.types.Object) -> np.ndarray:
    """World-space heights of the vertices."""
    assert isinstance(obj.data, bpy.types.Mesh)
    return np.array([(obj.matrix_world @ v.co).z for v in obj.data.vertices])


def place(obj: bpy.types.Object, matrix: Matrix) -> None:
    """Give a mesh object ``matrix`` keeping its surface where it is in world space."""
    assert isinstance(obj.data, bpy.types.Mesh)
    obj.data.transform(matrix.inverted() @ obj.matrix_world)
    obj.matrix_world = matrix
    bpy.context.view_layer.update()


def pose_bones(obj: bpy.types.Object) -> "bpy.types.bpy_prop_collection[bpy.types.PoseBone]":
    assert obj.pose is not None
    return obj.pose.bones


class BindTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_tube_on_two_bones(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 65, True)])
        body.modifiers.new("Subdivision", 'SUBSURF')
        arm = armature("Rig", TWO_BONES)
        result = skin.bind(body, arm)
        self.assertEqual(result["bones"], ["lower", "upper"])
        self.assertEqual(result["twist_bones"], [])
        self.assertEqual(result["unreached_vertices"], 0)
        w = weights(body, ["lower", "upper"])
        z = z_of(body)
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-4)
        np.testing.assert_allclose(w[z < 0.01, 0], 1.0, atol=0.02)
        np.testing.assert_allclose(w[z > 1.99, 1], 1.0, atol=0.02)
        np.testing.assert_allclose(w[np.abs(z - 1.0) < 0.01, 0], 0.5, atol=0.15)
        # Along each of the tube's 24 lines (a ring's vertices are equally high, and stay in their order).
        lines = w[np.argsort(z.round(4), kind="stable"), 0].reshape(65, 24)
        self.assertLessEqual(float(np.diff(lines, axis=0).max()), 1e-4, "lower's weight falls along the tube")
        # Armature modifier first, mesh parented to the armature, world placement kept.
        self.assertIsInstance(body.modifiers[0], bpy.types.ArmatureModifier)
        self.assertEqual([m.type for m in body.modifiers], ['ARMATURE', 'SUBSURF'])
        self.assertIs(body.parent, arm)
        self.assertTrue(body.matrix_world == Matrix.Identity(4))
        # Binding again replaces the weights and keeps the one modifier.
        skin.bind(body, arm, falloff=8.0)
        self.assertEqual([m.type for m in body.modifiers], ['ARMATURE', 'SUBSURF'])
        np.testing.assert_allclose(weights(body, ["lower", "upper"]).sum(axis=1), 1.0, atol=1e-4)
        # Fewer influences: the dropped ones are cleared, not left from the last bind.
        skin.bind(body, arm, max_influences=1)
        w = weights(body, ["lower", "upper"])
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-4)
        self.assertTrue(np.all((w > 0.0).sum(axis=1) == 1))

    def test_tails_that_do_not_follow_the_bones(self) -> None:
        # As an FBX import without bone orientation has them: every tail one way (+Y), at the
        # bone's length. The limbs are read from the skeleton instead, so the weights (and the
        # twist bones found) are those of the same rig with its tails along its bones.
        # A root (the rig's mover, under the mesh) keeps its tail either way, and gets no weight.
        root: tuple[str, str | None, Point, Point] = ("root", None, (0.0, 0.0, -0.5), (0.0, 1.0, -0.5))
        rig: list[tuple[str, str | None, Point, Point]] = [
            ("lower", "root", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ("lower_twist", "lower", (0.0, 0.0, 0.5), (0.0, 0.0, 0.75)),
            ("upper", "lower", (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)),
            ("tip", "upper", (0.0, 0.0, 2.0), (0.0, 0.0, 2.5)),
        ]
        imported = [(n, p, h, (h[0], h[1] + math.dist(h, t), h[2])) for n, p, h, t in rig]
        results = []
        for name, bones in (("Along", rig), ("Imported", imported)):
            body = mesh_object(name, [(0.2, 0.0, 2.5, 41, True)])
            result = skin.bind(body, armature(name + "Rig", [root, *bones]))
            results.append((result, weights(body, ["root"] + [n for n, *_ in rig])))
        (along, w_along), (moved, w_moved) = results
        self.assertEqual(along["twist_bones"], ["lower_twist"])
        self.assertEqual(moved["twist_bones"], ["lower_twist"])
        self.assertEqual(moved["outside_bones"], ["root"])
        np.testing.assert_allclose(w_moved, w_along, atol=1e-5)

    def test_tails_that_follow_the_bones_are_kept(self) -> None:
        # A rig whose tails lead to its bones' children keeps every tail, a leaf's that points
        # elsewhere (a bone sticking out forward) too. So does a rig mixing both, branch by branch
        # (generated hair chains on an imported head).
        rig: list[tuple[str, str | None, Point, Point]] = [
            ("lower", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ("upper", "lower", (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)),
            ("front", "upper", (0.0, 0.0, 1.5), (0.0, -0.3, 1.5)),
            ("crown", "upper", (0.0, 0.0, 2.0), (0.0, 0.0, 2.2)),  # at the tail: it is kept, though...
            ("plume", "upper", (0.0, 1.5, 1.0), (0.0, 2.0, 1.0)),  # ...this one pulls the mean back
        ]
        imported: list[tuple[str, str | None, Point, Point]] = [
            ("head", "lower", (0.0, 0.0, 1.0), (0.0, 0.3, 1.0)),
            ("eye", "head", (0.0, -0.2, 1.3), (0.0, 0.0, 1.3)),
            ("strand_1", "head", (0.2, 0.0, 1.2), (0.2, 0.0, 0.9)),
            ("strand_2", "strand_1", (0.2, 0.0, 0.9), (0.2, 0.0, 0.6)),
        ]
        arm = armature("Rig", rig + imported)
        segments = skin._limb_segments(arm.data)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
        for name, _parent, head, tail in rig + imported[2:]:
            np.testing.assert_allclose(np.concatenate(segments[name]), head + tail, atol=1e-6, err_msg=name)
        # The imported head runs to its farthest child along their mean direction; its leaf (the
        # eye) its own length along the head.
        children = np.array([[0.0, -0.2, 0.3], [0.2, 0.0, 0.2]])
        direction = children.mean(axis=0) / np.linalg.norm(children.mean(axis=0))
        np.testing.assert_allclose(segments["head"][1], np.array([0.0, 0.0, 1.0]) + direction * (children @ direction).max(),
                                   atol=1e-6)
        np.testing.assert_allclose(segments["eye"][1], np.array([0.0, -0.2, 1.3]) + direction * 0.2, atol=1e-6)

    def test_a_hub_runs_toward_its_largest_branch(self) -> None:
        # Hips under a mover, children all round (spine up, thighs down and out): the children's
        # mean says nothing, so the hips run up the spine, the branch with the most bones (though
        # not the nearest child).
        rig: list[tuple[str, str | None, Point, Point]] = [
            ("root", None, (0.0, 0.0, 0.0), (0.0, 0.3, 0.0)),
            ("hips", "root", (0.0, 0.0, 1.0), (0.0, 0.3, 1.0)),
            ("spine", "hips", (0.0, 0.0, 1.3), (0.0, 0.3, 1.3)),
            ("chest", "spine", (0.0, 0.0, 1.6), (0.0, 0.3, 1.6)),
            ("thigh_l", "hips", (0.3, 0.0, 0.8), (0.3, 0.3, 0.8)),  # farther than the spine
            ("thigh_r", "hips", (-0.3, 0.0, 0.8), (-0.3, 0.3, 0.8)),
        ]
        segments = skin._limb_segments(armature("Rig", rig).data)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
        np.testing.assert_allclose(np.concatenate(segments["hips"]), [0.0, 0.0, 1.0, 0.0, 0.0, 1.3], atol=1e-6)
        np.testing.assert_allclose(np.concatenate(segments["root"]), [0.0, 0.0, 0.0, 0.0, 0.3, 0.0], atol=1e-6)

    def test_bones_parked_on_another_branch_are_left_out(self) -> None:
        # A game rig's IK target sits on the hand it tracks, in a tree of its own that does not
        # follow the arm: the mesh is not bound to it unless it is asked for. Bones sharing a
        # spot at the same depth (two strands from one point) are both bound.
        body = mesh_object("Tube", [(0.2, 0.0, 3.0, 49, True)])
        rig: list[tuple[str, str | None, Point, Point]] = [
            ("lower", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ("upper", "lower", (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)),
            ("hand", "upper", (0.0, 0.0, 2.0), (0.0, 0.0, 3.0)),
            ("socket", "hand", (0.0, 0.0, 2.0), (0.0, 0.1, 2.0)),  # on its parent's head: not a helper
            ("strand_a", "upper", (0.0, 0.0, 1.5), (0.15, 0.0, 1.5)),
            ("strand_b", "upper", (0.0, 0.0, 1.5), (-0.15, 0.0, 1.5)),
            ("ik_root", None, (1.0, 0.0, 0.0), (1.0, 0.1, 0.0)),
            ("ik_hand", "ik_root", (0.0, 0.0, 2.0001), (0.0, 0.1, 2.0)),  # on the hand, to rounding
        ]
        arm = armature("Rig", rig)
        result = skin.bind(body, arm, bones=["lower", "upper", "hand", "ik_hand"])
        self.assertEqual(result["helper_bones"], [])
        self.assertIn("ik_hand", result["bones"])
        self.assertGreater(float(weights(body, ["ik_hand"]).max()), 0.1)
        result = skin.bind(body, arm)  # its weights from the bind before are cleared too
        self.assertEqual(result["helper_bones"], ["ik_hand"])
        self.assertEqual(result["outside_bones"], ["ik_root"])
        self.assertNotIn("ik_hand", result["bones"])
        self.assertLessEqual({"hand", "lower", "socket", "strand_a", "strand_b", "upper"}, set(result["bones"]))
        self.assertEqual(float(weights(body, ["ik_hand"]).max()), 0.0)
        np.testing.assert_allclose(weights(body, result["bones"]).sum(axis=1), 1.0, atol=1e-4)

    def test_scaled_turned_parented_objects(self) -> None:
        plain = mesh_object("Plain", [(0.2, 0.0, 2.0, 33, True)])
        skin.bind(plain, armature("PlainRig", TWO_BONES))
        expected = weights(plain, ["lower", "upper"])

        holder = bpy.data.objects.new("Holder", None)
        bpy.context.collection.objects.link(holder)
        holder.matrix_world = Matrix.Translation((3.0, -1.0, 0.5)) @ Matrix.Rotation(0.7, 4, 'Z')
        arm_matrix = Matrix.Translation((0.5, 0.2, -0.3)) @ Matrix.Rotation(0.4, 4, 'X') @ Matrix.Scale(2.0, 4)
        arm = armature("Rig", TWO_BONES, matrix=arm_matrix, parent=holder)
        body = mesh_object("Body", [(0.2, 0.0, 2.0, 33, True)])
        body.parent = holder  # Parented elsewhere before binding.
        # A quarter turn keeps the voxel grid (aligned with the mesh's axes) on the same cells; other
        # angles voxelize the tube differently, changing weights by a few hundredths.
        mesh_matrix = Matrix.Translation((1.0, 0.0, 0.0)) @ Matrix.Rotation(math.pi / 2, 4, 'X') @ Matrix.Scale(0.5, 4)
        place(body, mesh_matrix)

        skin.bind(body, arm)
        np.testing.assert_allclose(weights(body, ["lower", "upper"]), expected, atol=0.02)
        bpy.context.view_layer.update()
        self.assertIs(body.parent, arm)
        for a, b in ((body.matrix_world.to_translation(), mesh_matrix.to_translation()),
                     (body.matrix_world.to_scale(), mesh_matrix.to_scale()),
                     (body.matrix_world.to_euler(), mesh_matrix.to_euler())):
            np.testing.assert_allclose(a[:], b[:], atol=1e-5)
        # In the rest pose the skinned mesh stays where it was.
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = body.evaluated_get(depsgraph).to_mesh()
        assert evaluated is not None and isinstance(body.data, bpy.types.Mesh)
        rest = np.zeros(len(body.data.vertices) * 3)
        posed = np.zeros(len(evaluated.vertices) * 3)
        body.data.vertices.foreach_get("co", rest)
        evaluated.vertices.foreach_get("co", posed)
        np.testing.assert_allclose(posed, rest, atol=1e-4)

    def twist_limb(self, *, counter: bool, moved: bool = False) -> tuple[bpy.types.Object, np.ndarray, np.ndarray]:
        """A limb with two twist bones, the objects moved (quarter turns, so the voxels stay the
        same) if ``moved``."""
        body = mesh_object("Arm", [(0.1, 0.0, 1.3, 66, True)])
        arm_matrix = None
        if moved:
            place(body, Matrix.Translation((0.3, -0.2, 0.4)) @ Matrix.Rotation(math.pi / 2, 4, 'Y')
                  @ Matrix.Scale(1.5, 4))
            arm_matrix = Matrix.Translation((-1.0, 0.5, 0.0)) @ Matrix.Rotation(math.pi / 2, 4, 'Z') @ Matrix.Scale(0.5, 4)
        arm = armature("Rig", [
            ("limb", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ("twist_01", "limb", (0.0, 0.0, 1.0 / 3.0), (0.0, 0.0, 0.5)),
            ("twist_02", "limb", (0.0, 0.0, 2.0 / 3.0), (0.0, 0.0, 0.8)),
            ("end", "limb", (0.0, 0.0, 1.0), (0.0, 0.0, 1.3)),
        ], matrix=arm_matrix)
        if counter:
            for name in ("twist_01", "twist_02"):
                constraint = pose_bones(arm)[name].constraints.new('COPY_ROTATION')
                assert isinstance(constraint, bpy.types.CopyRotationConstraint)
                constraint.target = arm
                constraint.subtarget = "limb"
        result = skin.bind(body, arm)
        self.assertEqual(result["bones"], ["limb", "end"])
        self.assertEqual(result["twist_bones"], ["twist_01", "twist_02"])
        return body, weights(body, ["limb", "twist_01", "twist_02", "end"]), z_of(body)

    def test_twist_bones_follow_the_bone_below(self) -> None:
        for moved in (False, True):
            with self.subTest(moved=moved):
                _body, w, z = self.twist_limb(counter=False, moved=moved)
                np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-4)
                start = z < 0.005
                np.testing.assert_allclose(w[start, 0], 1.0, atol=0.02)  # Untwisted at the limb's start.
                middle = np.abs(z - 0.5) < 0.01
                self.assertLess(float(w[middle, 0].max()), 0.01)
                np.testing.assert_allclose(w[middle, 1], w[middle, 2], atol=0.02)
                late = (z > 0.7) & (z < 0.8)
                self.assertGreater(float(w[late, 2].min()), 0.9 * float(w[late, :3].sum(axis=1).min()))

    def test_counter_twist_bones_lead_to_the_limb(self) -> None:
        _body, w, z = self.twist_limb(counter=True)
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-4)
        start = z < 0.3
        np.testing.assert_allclose(w[start, 1], 1.0, atol=0.02)  # The limb's twist cancelled.
        self.assertLess(float(w[start, 0].max()), 0.01)
        middle = np.abs(z - 0.5) < 0.01
        np.testing.assert_allclose(w[middle, 1], w[middle, 2], atol=0.02)
        self.assertGreater(float(w[(z > 0.85) & (z < 0.9), 0].min()), 0.3)

    def test_twist_share_off_binds_twist_bones_by_distance(self) -> None:
        body = mesh_object("Arm", [(0.1, 0.0, 1.0, 34, True)])
        arm = armature("Rig", [
            ("limb", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ("twist_01", "limb", (0.0, 0.0, 0.5), (0.0, 0.0, 0.7)),
        ])
        result = skin.bind(body, arm, twist_share=False)
        self.assertEqual(result["bones"], ["limb", "twist_01"])
        self.assertEqual(result["twist_bones"], [])
        # Both bones pass through the middle of the limb: shared there, not handed over.
        w, z = weights(body, ["limb", "twist_01"]), z_of(body)
        middle = np.abs(z - 0.6) < 0.02
        self.assertGreater(float(w[middle, 0].min()), 0.3)
        self.assertGreater(float(w[middle, 1].min()), 0.3)
        np.testing.assert_allclose(w[z < 0.01, 0], 1.0, atol=0.02)

    def test_listed_bone_outside_the_body_is_bound(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        arm = armature("Rig", [*TWO_BONES, ("prop", None, (0.6, 0.0, 0.0), (0.6, 0.0, 2.0))])
        default = skin.bind(body, arm)
        self.assertEqual(default["outside_bones"], ["prop"])
        self.assertNotIn("prop", body.vertex_groups)
        listed = skin.bind(body, arm, bones=["lower", "upper", "prop"])
        self.assertEqual(listed["outside_bones"], ["prop"])
        self.assertGreater(float(weights(body, ["prop"]).max()), 0.05)  # From its nearest voxels.

    def test_weights_hold_at_any_scale_and_falloff(self) -> None:
        for size in (0.01, 1.0, 500.0):
            with self.subTest(size=size):
                bm = bmesh.new()
                tube(bm, 0.2 * size, 0.0, 2.0 * size, 33)
                mesh = bpy.data.meshes.new("Tube")
                bm.to_mesh(mesh)
                bm.free()
                bones = np.array([0.0, 0.0, 0.0, 0.0, 0.0, size, 0.0, 0.0, size, 0.0, 0.0, 2.0 * size],
                                 dtype=np.float32)
                raw, _unreached, _outside, _sealed = _agent.voxel_bind(mesh, bones, falloff=40.0)
                w = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
                self.assertTrue(np.all(np.isfinite(w)))
                np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-4)

    def test_native_arguments(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 9, True)])
        assert isinstance(body.data, bpy.types.Mesh)
        bones = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        for falloff in (0.0, 64.0):
            with self.subTest(falloff=falloff), self.assertRaisesRegex(ValueError, "falloff"):
                _agent.voxel_bind(body.data, bones, falloff=falloff)
        with self.assertRaisesRegex(ValueError, "max_influences"):
            _agent.voxel_bind(body.data, bones, max_influences=0)
        with self.assertRaisesRegex(ValueError, "smooth_iterations"):
            _agent.voxel_bind(body.data, bones, smooth_iterations=-1)
        with self.assertRaisesRegex(ValueError, "resolution"):
            _agent.voxel_bind(body.data, bones, resolution=2000)
        with self.assertRaisesRegex(ValueError, "6 floats"):
            _agent.voxel_bind(body.data, np.zeros(7, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "finite"):
            _agent.voxel_bind(body.data, np.array([0.0, 0.0, 0.0, 0.0, 0.0, np.nan], dtype=np.float32))
        with self.assertRaises((TypeError, ValueError)):
            _agent.voxel_bind(body.data, np.zeros(6, dtype=np.float64))

    def test_separate_shell_falls_back_to_straight_distances(self) -> None:
        # A cape: a sheet beside the tube, not touching it, with no inside: no path through the
        # volume, so its vertices take straight-line distances.
        bm = bmesh.new()
        tube(bm, 0.2, 0.0, 2.0, 33)
        rows = [[bm.verts.new((0.4, -0.2 + 0.1 * i, 1.4 + 0.1 * j)) for i in range(5)] for j in range(5)]
        for j in range(4):
            for i in range(4):
                bm.faces.new((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))
        mesh = bpy.data.meshes.new("Caped")
        bm.to_mesh(mesh)
        bm.free()
        body = bpy.data.objects.new("Caped", mesh)
        bpy.context.collection.objects.link(body)
        arm = armature("Rig", TWO_BONES)
        result = skin.bind(body, arm)
        self.assertEqual(result["unreached_vertices"], 25)
        report = skin.check_weights(body, arm)
        self.assertEqual(report["zero_weight_verts"], 0)
        self.assertEqual(report["unnormalized_verts"], 0)
        w = weights(body, ["lower", "upper"])
        self.assertGreater(float(w[-25:, 1].min()), 0.5)  # The cape hangs by the upper bone.

    def test_a_sleeve_around_the_body_is_inside(self) -> None:
        # An open sleeve around the tube, not touching it: the winding count puts the gap between
        # them inside, so the sleeve is reached through the volume.
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True), (0.35, 1.4, 1.8, 9, False)])
        arm = armature("Rig", TWO_BONES)
        result = skin.bind(body, arm)
        self.assertEqual(result["unreached_vertices"], 0)
        self.assertGreater(result["sealed_share"], 0.0)
        w = weights(body, ["lower", "upper"])
        self.assertGreater(float(w[-9 * 24:, 1].min()), 0.5)  # The sleeve sits on the upper bone.

    def test_open_meshes_keep_their_inside(self) -> None:
        # The outside floods in through the open ends; the winding count closes them again, so the
        # open tube binds as the capped one does (the caps add no vertices).
        capped = mesh_object("Capped", [(0.2, 0.0, 2.0, 33, True)])
        opened = mesh_object("Open", [(0.2, 0.0, 2.0, 33, False)])
        closed = skin.bind(capped, armature("RigA", TWO_BONES))
        result = skin.bind(opened, armature("RigB", TWO_BONES))
        self.assertEqual(closed["sealed_share"], 0.0)
        self.assertEqual(result["outside_bones"], [])
        self.assertGreater(result["sealed_share"], 0.5)
        self.assertEqual(result["unreached_vertices"], 0)
        np.testing.assert_allclose(weights(opened, ["lower", "upper"]), weights(capped, ["lower", "upper"]), atol=0.05)

    def test_sealing_does_not_join_separate_parts(self) -> None:
        # Two open tubes side by side (legs): the gap between them stays outside, so neither bone
        # reaches the other tube through the volume.
        bm = bmesh.new()
        for x in (-0.25, 0.25):
            bmesh.ops.translate(bm, verts=tube(bm, 0.15, 0.0, 1.0, 17, caps=False), vec=(x, 0.0, 0.0))
        mesh = bpy.data.meshes.new("Legs")
        bm.to_mesh(mesh)
        bm.free()
        legs = bpy.data.objects.new("Legs", mesh)
        bpy.context.collection.objects.link(legs)
        arm = armature("Rig", [("leg_r", None, (-0.25, 0.0, 1.0), (-0.25, 0.0, 0.0)),
                               ("leg_l", None, (0.25, 0.0, 1.0), (0.25, 0.0, 0.0))])
        result = skin.bind(legs, arm)
        self.assertEqual(result["outside_bones"], [])
        w = weights(legs, ["leg_r", "leg_l"])
        x = np.array([(legs.matrix_world @ v.co).x for v in mesh.vertices])
        np.testing.assert_allclose(w[x < 0.0, 0], 1.0, atol=1e-4)
        np.testing.assert_allclose(w[x > 0.0, 1], 1.0, atol=1e-4)

    def test_an_open_channel_leaves_its_hollow_outside(self) -> None:
        # A gutter (a hood, an open boot) beside the body: open at the top and the ends. Across it
        # both ends see its walls, but from above nothing closes it, so its hollow is not volume:
        # three of the six winding counts say inside, one short of sealing it.
        bm = bmesh.new()
        tube(bm, 0.2, 0.0, 2.0, 33)
        profile = [(0.8, 0.4), (0.8, 0.2), (0.8, 0.0), (1.0, 0.0), (1.2, 0.0), (1.2, 0.2), (1.2, 0.4)]  # (x, z)
        ys = [-0.5 + 0.125 * j for j in range(9)]
        grid_verts = [[bm.verts.new((x, y, z)) for x, z in profile] for y in ys]
        for j in range(len(ys) - 1):
            for k in range(len(profile) - 1):  # faces outwards, away from the hollow
                bm.faces.new((grid_verts[j][k], grid_verts[j + 1][k], grid_verts[j + 1][k + 1], grid_verts[j][k + 1]))
        mesh = bpy.data.meshes.new("Gutter")
        bm.to_mesh(mesh)
        bm.free()
        body = bpy.data.objects.new("Gutter", mesh)
        bpy.context.collection.objects.link(body)
        arm = armature("Rig", [*TWO_BONES, ("prop", None, (1.0, -0.4, 0.15), (1.0, 0.4, 0.15))])
        self.assertEqual(skin.bind(body, arm)["outside_bones"], ["prop"])

    def test_humanoid_on_the_ue_rig(self) -> None:
        body = humanoid()
        sculpt.remesh(body, 0.015)
        arm = rig.build_rig(rig.markers_from_mesh(body))
        result = skin.bind(body, arm, max_influences=4)
        self.assertEqual(result["unreached_vertices"], 0)
        self.assertIn("upperarm_twist_01_l", result["twist_bones"])
        self.assertIn("calf_twist_02_r", result["twist_bones"])
        self.assertNotIn("ctrl_ik_hand_l", result["bones"])
        # The root lies on the ground between the feet; the box hands have no thumbs.
        self.assertEqual(result["outside_bones"][0], "root")
        self.assertTrue(all(b.startswith(("thumb_", "index_")) for b in result["outside_bones"][1:]))
        self.assertNotIn("root", body.vertex_groups)
        report = skin.check_weights(body, arm, max_influences=4)
        self.assertEqual(report["unnormalized_verts"], 0)
        self.assertEqual(report["over_influence_verts"], 0)
        self.assertEqual(report["zero_weight_verts"], 0)
        self.assertEqual(report["non_deform_groups"], [])
        # Forearm skin goes to the forearm (or its twist bones), not the chest or thigh.
        t = truth()
        assert isinstance(body.data, bpy.types.Mesh)
        forearm = [v.index for v in body.data.vertices
                   if (v.co - (t["elbow_l"] + t["wrist_l"]) / 2.0).length < 0.05]
        self.assertTrue(forearm)
        names = ["lowerarm_l", "lowerarm_twist_01_l", "lowerarm_twist_02_l"]
        self.assertGreater(float(weights(body, names)[forearm].sum(axis=1).min()), 0.9)

    def test_bad_input(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 9, True)])
        arm = armature("Rig", TWO_BONES)
        with self.assertRaises(TypeError):
            skin.bind(arm, arm)
        with self.assertRaises(TypeError):
            skin.bind(body, body)
        with self.assertRaisesRegex(ValueError, "no bones nope"):
            skin.bind(body, arm, bones=["lower", "nope"])
        with self.assertRaisesRegex(ValueError, "no bones to bind"):
            skin.bind(body, arm, bones=[])
        with self.assertRaisesRegex(ValueError, "resolution"):
            skin.bind(body, arm, resolution=2)
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.mode_set(mode='EDIT')
        with self.assertRaisesRegex(ValueError, "Edit mode"):
            skin.bind(body, arm)
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(len(body.vertex_groups), 0)
        self.assertEqual(len(body.modifiers), 0)


class PosingTest(unittest.TestCase):
    """``agent._posing.posing``: forward kinematics with the control layer cut, and state put back."""
    body: bpy.types.Object
    arm: bpy.types.Object
    constraints: dict[str, bpy.types.Constraint]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.body = mesh_object("Tube", [(0.2, 0.0, 2.0, 17, True)])
        self.arm = armature("Rig", [*TWO_BONES, ("twist", "lower", (0.0, 0.0, 0.5), (0.0, 0.0, 0.7)),
                                    ("ctrl", None, (1.0, 0.0, 0.0), (1.0, 0.0, 0.5))])
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        data.bones["ctrl"].use_deform = False
        skin.bind(self.body, self.arm)
        target = bpy.data.objects.new("Target", None)
        bpy.context.collection.objects.link(target)
        bones = pose_bones(self.arm)
        ik = bones["upper"].constraints.new('IK')
        assert isinstance(ik, bpy.types.KinematicConstraint)
        ik.target = target  # Another object: muted for being IK.
        follow = bones["lower"].constraints.new('COPY_ROTATION')
        assert isinstance(follow, bpy.types.CopyRotationConstraint)
        follow.target, follow.subtarget = self.arm, "ctrl"  # Follows a control: muted.
        twist = bones["twist"].constraints.new('COPY_ROTATION')
        assert isinstance(twist, bpy.types.CopyRotationConstraint)
        twist.target, twist.subtarget = self.arm, "upper"  # Follows a deform bone: kept.
        self.constraints = {"ik": ik, "follow": follow, "twist": twist}
        hidden = self.body.modifiers.new("Hidden", 'SUBSURF')
        assert hidden is not None
        hidden.show_viewport = False
        self.body.modifiers.new("Shown", 'SMOOTH')

    def assert_restored(self) -> None:
        self.assertFalse(any(c.mute for c in self.constraints.values()))
        self.assertFalse(self.body.modifiers["Hidden"].show_viewport)
        self.assertTrue(self.body.modifiers["Shown"].show_viewport)
        self.assertTrue(all(pb.matrix_basis == Matrix.Identity(4) for pb in pose_bones(self.arm)))

    def test_control_layer_cut(self) -> None:
        with _posing.posing(self.arm, self.body) as apply:
            apply({"upper": Matrix.Rotation(0.5, 3, 'X')})
            self.assertTrue(self.constraints["ik"].mute)
            self.assertTrue(self.constraints["follow"].mute)
            self.assertFalse(self.constraints["twist"].mute)
            self.assertFalse(self.body.modifiers["Shown"].show_viewport)
            apply({"twist": Matrix.Rotation(0.5, 3, 'Y')})
            self.assertTrue(self.constraints["twist"].mute)  # A posed bone's own constraints are off.
        self.assert_restored()

    def test_restored_after_an_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "midway"), _posing.posing(self.arm, self.body) as apply:
            apply({"upper": Matrix.Rotation(0.5, 3, 'X')})
            raise RuntimeError("midway")
        self.assert_restored()


class CheckWeightsTest(unittest.TestCase):
    body: bpy.types.Object
    arm: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.body = mesh_object("Tube", [(0.2, 0.0, 2.0, 17, True)])
        self.arm = armature("Rig", [*TWO_BONES, ("ctrl", None, (1.0, 0.0, 0.0), (1.0, 0.0, 0.5))])
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        data.bones["ctrl"].use_deform = False
        skin.bind(self.body, self.arm)

    def test_clean_bind(self) -> None:
        report = skin.check_weights(self.body, self.arm)
        self.assertEqual(report["unnormalized_verts"], 0)
        self.assertEqual(report["over_influence_verts"], 0)
        self.assertEqual(report["zero_weight_verts"], 0)
        self.assertEqual(report["non_deform_groups"], [])
        self.assertEqual(report["missing_groups"], [])
        self.assertLess(report["max_neighbor_jump"], 0.5)
        self.assertEqual(report["edges_jump_over_0_5"], 0)

    def test_problems_are_found(self) -> None:
        groups = self.body.vertex_groups
        groups["lower"].add([0], 0.3, 'REPLACE')
        groups["upper"].add([0], 0.3, 'REPLACE')
        groups["lower"].remove([1])
        groups["upper"].remove([1])
        extra = [groups.new(name=f"extra_{k}") for k in range(3)]
        for group in extra:
            group.add([2], 0.1, 'REPLACE')
        groups.new(name="ctrl").add([3], 0.5, 'REPLACE')
        report = skin.check_weights(self.body, self.arm, max_influences=2)
        self.assertEqual(report["unnormalized_verts"], 1)  # Extra groups are not bones: not counted.
        self.assertEqual(report["zero_weight_verts"], 1)
        self.assertEqual(report["non_deform_groups"], ["ctrl"])
        self.assertEqual(report["over_influence_verts"], 0)
        groups["upper"].remove(list(range(vertex_count(self.body))))
        report = skin.check_weights(self.body, self.arm, max_influences=1)
        self.assertEqual(report["missing_groups"], ["upper"])
        # Vertex 0 is now unnormalized at 0.3; vertex 1 has no weight; the others had some on "upper".
        self.assertEqual(report["over_influence_verts"], 0)

    def test_hard_seam(self) -> None:
        groups = self.body.vertex_groups
        z = z_of(self.body)
        for v, height in enumerate(z.tolist()):
            groups["lower"].add([v], 1.0 if height < 1.0 else 0.0, 'REPLACE')
            groups["upper"].add([v], 0.0 if height < 1.0 else 1.0, 'REPLACE')
        report = skin.check_weights(self.body, self.arm)
        self.assertAlmostEqual(report["max_neighbor_jump"], 1.0)
        self.assertGreaterEqual(report["edges_jump_over_0_5"], 24)
        self.assertEqual(report["over_influence_verts"], 0)

    def test_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            skin.check_weights(self.arm, self.arm)
        with self.assertRaises(TypeError):
            skin.check_weights(self.body, self.body)


# A small UE-named rig facing -Y, arms in an A pose: (name, parent, head, tail along the limb).
MINI_RIG: list[tuple[str, str | None, Point, Point]] = [
    ("pelvis", None, (0.0, 0.0, 1.0), (0.0, 0.0, 1.1)),
    ("spine_01", "pelvis", (0.0, 0.0, 1.1), (0.0, 0.0, 1.3)),
    ("thigh_l", "pelvis", (0.1, 0.0, 1.0), (0.1, 0.0, 0.55)),
    ("calf_l", "thigh_l", (0.1, 0.0, 0.55), (0.1, 0.0, 0.1)),
    ("foot_l", "calf_l", (0.1, 0.0, 0.1), (0.1, -0.12, 0.02)),
    ("ball_l", "foot_l", (0.1, -0.12, 0.02), (0.1, -0.18, 0.02)),
    ("upperarm_l", "spine_01", (0.2, 0.0, 1.3), (0.4, 0.0, 1.0)),
    ("lowerarm_l", "upperarm_l", (0.4, 0.0, 1.0), (0.55, 0.0, 0.78)),
    ("hand_l", "lowerarm_l", (0.55, 0.0, 0.78), (0.6, 0.0, 0.7)),
    ("index_01_l", "hand_l", (0.6, -0.03, 0.7), (0.63, -0.03, 0.64)),
    ("index_02_l", "index_01_l", (0.63, -0.03, 0.64), (0.65, -0.03, 0.6)),
    ("pinky_01_l", "hand_l", (0.6, 0.03, 0.7), (0.63, 0.03, 0.64)),
    ("upperarm_r", "spine_01", (-0.2, 0.0, 1.3), (-0.4, 0.0, 1.0)),
    ("lowerarm_r", "upperarm_r", (-0.4, 0.0, 1.0), (-0.55, 0.0, 0.78)),
    ("neck_01", "spine_01", (0.0, 0.0, 1.35), (0.0, 0.0, 1.45)),
    ("head", "neck_01", (0.0, 0.0, 1.45), (0.0, 0.0, 1.6)),
]

# Arms straight out and flat feet splayed outwards (the front is still -Y, between them).
T_POSE: list[tuple[str, str | None, Point, Point]] = [
    ("pelvis", None, (0.0, 0.0, 1.0), (0.0, 0.0, 1.1)),
    ("upperarm_l", "pelvis", (0.2, 0.0, 1.4), (0.5, 0.0, 1.4)),
    ("lowerarm_l", "upperarm_l", (0.5, 0.0, 1.4), (0.75, 0.0, 1.4)),
    ("upperarm_r", "pelvis", (-0.2, 0.0, 1.4), (-0.5, 0.0, 1.4)),
    ("lowerarm_r", "upperarm_r", (-0.5, 0.0, 1.4), (-0.75, 0.0, 1.4)),
    ("foot_l", "pelvis", (0.1, 0.0, 0.08), (0.14, -0.15, 0.08)),
    ("ball_l", "foot_l", (0.14, -0.15, 0.08), (0.16, -0.21, 0.08)),
    ("foot_r", "pelvis", (-0.1, 0.0, 0.08), (-0.14, -0.15, 0.08)),
    ("ball_r", "foot_r", (-0.14, -0.15, 0.08), (-0.16, -0.21, 0.08)),
]


class MotionTest(unittest.TestCase):
    """Anatomical motions move a limb the same way whatever its bones' local axes."""

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.along: bpy.types.Object = armature("Along", MINI_RIG)
        # As an FBX import often has them: every bone pointing +Y, whatever the limb does.
        self.imported: bpy.types.Object = armature("Imported", [(n, p, h, (h[0], h[1] + 0.1, h[2])) for n, p, h, _t in MINI_RIG])

    def posed(self, arm: bpy.types.Object, pose: dict[str, skin.BoneRotation], probe: str) -> tuple[Vector, list[Matrix]]:
        """How far ``probe``'s head moves (armature space) under ``pose``, and each posed bone's
        rotation from rest in armature space (the same on any rig, whatever its bones' axes)."""
        bones = pose_bones(arm)
        layer = bpy.context.view_layer
        assert layer is not None
        rest = bones[probe].matrix.translation.copy()
        for name, xyz in skin.resolve_pose(arm, pose).items():
            bones[name].matrix_basis = Euler([math.radians(a) for a in xyz], 'XYZ').to_matrix().to_4x4()
        layer.update()
        moved = bones[probe].matrix.translation - rest
        turns = [(bones[n].matrix @ bones[n].bone.matrix_local.inverted()).to_3x3() for n in sorted(pose)]
        for name in pose:
            bones[name].matrix_basis = Matrix.Identity(4)
        layer.update()
        return moved, turns

    def moved(self, arm: bpy.types.Object, pose: dict[str, skin.BoneRotation], probe: str) -> Vector:
        return self.posed(arm, pose, probe)[0]

    def test_rom_moves_limbs_where_their_names_say(self) -> None:
        palm = Vector((-0.85, 0.0, -0.53)).normalized()  # the left palm faces in and down
        expected: dict[str, tuple[str, Vector]] = {
            "arms_up": ("hand_l", Vector((0.0, 0.0, 1.0))),
            "arms_forward": ("hand_l", Vector((0.0, -1.0, 0.0))),
            "arms_down": ("hand_l", Vector((-1.0, 0.0, 0.0))),
            "elbow_bend_140": ("hand_l", Vector((0.0, -1.0, 1.0)).normalized()),  # 140 degrees: forward and up
            "knee_bend_140": ("ball_l", Vector((0.0, 1.0, 1.0)).normalized()),  # back and up
            "hip_flex_90": ("calf_l", Vector((0.0, -1.0, 0.0))),
            "hip_abduct_45": ("foot_l", Vector((1.0, 0.0, 0.0))),
            "spine_bend_30": ("upperarm_l", Vector((0.0, -1.0, 0.0))),
            "spine_twist_45": ("upperarm_l", Vector((0.0, 1.0, 0.0))),  # the left shoulder turns back
            "neck_tilt_30": ("head", Vector((1.0, 0.0, 0.0))),  # toward the character's left
            "finger_curl_90": ("index_02_l", palm),
        }
        for pose_name, (probe, direction) in expected.items():
            pose = {b: r for b, r in skin.ROM_HUMANOID[pose_name].items() if b in pose_bones(self.along)}
            (along, along_turns), (imported, imported_turns) = (self.posed(self.along, pose, probe),
                                                                 self.posed(self.imported, pose, probe))
            with self.subTest(pose_name):
                self.assertGreater(along.length, 0.01)
                self.assertGreater(along.normalized().dot(direction), 0.5, f"{pose_name}: {probe} moved {along}")
                np.testing.assert_allclose(np.array(imported), np.array(along), atol=1e-5)
                for a, b in zip(along_turns, imported_turns, strict=True):  # leaves too (lowerarm_r)
                    np.testing.assert_allclose(np.array(b), np.array(a), atol=1e-5)
        # The right arm rises too, and a foot's flex turns about the leg's hinge: toes up.
        self.assertGreater(self.moved(self.imported, {"upperarm_r": ("abduct", 90.0)}, "lowerarm_r").z, 0.1)
        self.assertGreater(self.moved(self.imported, {"foot_l": ("flex", 20.0)}, "ball_l").z, 0.01)

    def test_arms_straight_out_and_flat_feet(self) -> None:
        # Where "away from the midline" and "toward the front" give no axis, arms still rise and
        # toes still lift, in the foot's own upright plane (no roll).
        rig = armature("TPose", [(n, p, h, (h[0], h[1] + 0.1, h[2])) for n, p, h, _t in T_POSE])
        for side in ("_l", "_r"):
            with self.subTest(side):
                self.assertGreater(self.moved(rig, {"upperarm" + side: ("abduct", 90.0)}, "lowerarm" + side).z, 0.2)
        moved = self.moved(rig, {"foot_l": ("flex", 20.0)}, "ball_l")
        self.assertGreater(moved.z, 0.01)
        self.assertAlmostEqual(moved.dot(Vector((0.15, 0.04, 0.0)).normalized()), 0.0, places=6)  # foot x up

    def test_euler_entries_pass_through(self) -> None:
        self.assertEqual(skin.resolve_pose(self.imported, {"thigh_l": (10.0, 0.0, -5.0)}), {"thigh_l": (10.0, 0.0, -5.0)})
        for bad in ({"thigh_l": ("bend", 10.0)}, {"thigh_l": ("flex",)}, {"thigh_l": ("flex", "10")},
                    {"thigh_l": (1.0, 2.0)}, {"thigh_l": ("flex", math.nan)}, {"thigh_l": ("flex", True)},
                    {"shin_l": ("flex", 10.0)}):
            with self.subTest(bad), self.assertRaises(ValueError):
                _ = skin.resolve_pose(self.imported, bad)  # pyright: ignore[reportArgumentType]


class CheckDeformationTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_smooth_weights_stretch_less_than_rigid_ones(self) -> None:
        bend = {"bend": {"upper": (-90.0, 0.0, 0.0)}}
        smooth = mesh_object("Smooth", [(0.2, 0.0, 2.0, 65, True)])
        arm = armature("Rig", TWO_BONES)
        skin.bind(smooth, arm)
        rigid = mesh_object("Rigid", [(0.2, 0.0, 2.0, 65, True)])
        skin.bind(rigid, arm)
        for v, height in enumerate(z_of(rigid).tolist()):
            rigid.vertex_groups["lower"].add([v], 1.0 if height < 1.0 else 0.0, 'REPLACE')
            rigid.vertex_groups["upper"].add([v], 0.0 if height < 1.0 else 1.0, 'REPLACE')
        a = skin.check_deformation(smooth, arm, bend)["poses"]["bend"]
        b = skin.check_deformation(rigid, arm, bend)["poses"]["bend"]
        self.assertGreater(b["max_stretch"], 3.0)
        self.assertLess(a["max_stretch"], 0.5 * b["max_stretch"])
        self.assertGreater(b["overstretched_edges"], a["overstretched_edges"])
        # The worst vertices are at the bend.
        z = z_of(smooth)
        self.assertTrue(all(abs(z[v] - 1.0) < 0.35 for v in a["worst_verts"]))

    def test_state_is_restored(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        arm = armature("Rig", TWO_BONES)
        skin.bind(body, arm)
        body.modifiers.new("Subdivision", 'SUBSURF')
        bones = pose_bones(arm)
        bones["lower"].rotation_mode = 'XYZ'
        bones["lower"].rotation_euler = (0.1, 0.2, 0.3)
        bones["upper"].location = (0.0, 0.05, 0.0)
        bones["upper"].rotation_mode = 'AXIS_ANGLE'
        bones["upper"].rotation_axis_angle.foreach_set([0.5, 0.0, 1.0, 0.0])
        limit = bones["upper"].constraints.new('LIMIT_ROTATION')
        damped = bones["lower"].constraints.new('DAMPED_TRACK')
        damped.mute = True
        data = arm.data
        assert isinstance(data, bpy.types.Armature)
        data.pose_position = 'REST'
        before = {pb.name: pb.matrix_basis.copy() for pb in bones}

        # The last pose mutes the Limit Rotation constraint (on its posed bone).
        report = skin.check_deformation(body, arm, {"turn": {"lower": (0.0, 30.0, 0.0)},
                                                   "bend": {"upper": (45.0, 0.0, 0.0)}})
        self.assertEqual(list(report["poses"]), ["turn", "bend"])
        for pb in bones:
            self.assertTrue(pb.matrix_basis == before[pb.name], pb.name)
        self.assertEqual(bones["lower"].rotation_mode, 'XYZ')
        axis_angle = [0.0] * 4
        bones["upper"].rotation_axis_angle.foreach_get(axis_angle)
        self.assertEqual(axis_angle, [0.5, 0.0, 1.0, 0.0])
        self.assertFalse(limit.mute)
        self.assertTrue(damped.mute)
        self.assertEqual(data.pose_position, 'REST')
        self.assertTrue(all(m.show_viewport for m in body.modifiers))

    def test_error_attribute_and_pose_results(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        bm = bmesh.new()
        bm.from_mesh(body.data)  # pyright: ignore[reportArgumentType]
        bmesh.ops.translate(bm, verts=tube(bm, 0.15, 0.2, 0.6, 5), vec=(0.1, 0.0, 0.0))  # Crossing the tube.
        bm.to_mesh(body.data)  # pyright: ignore[reportArgumentType]
        bm.free()
        arm = armature("Rig", TWO_BONES)
        skin.bind(body, arm)
        poses = {"still": {"lower": (0.0, 0.0, 0.0)}, "bend": {"upper": (60.0, 0.0, 0.0)}}
        report = skin.check_deformation(body, arm, poses)
        self.assertEqual(list(report["poses"]), ["still", "bend"])
        still = report["poses"]["still"]
        self.assertAlmostEqual(still["max_stretch"], 1.0, places=5)
        self.assertAlmostEqual(still["min_stretch"], 1.0, places=5)
        self.assertGreater(still["self_intersection_pairs"], 0)
        self.assertEqual(still["new_intersections"], 0)
        self.assertEqual(report["worst_pose"], "bend")
        assert isinstance(body.data, bpy.types.Mesh)
        attribute = body.data.attributes[skin.ERROR_ATTRIBUTE]
        assert isinstance(attribute, bpy.types.FloatAttribute)
        self.assertEqual((attribute.domain, attribute.data_type), ('POINT', 'FLOAT'))
        values = np.zeros(len(body.data.vertices), dtype=np.float32)
        attribute.data.foreach_get("value", values)
        self.assertAlmostEqual(float(values.max()), report["max_error"], places=5)
        self.assertGreaterEqual(int((values >= values.max() - 1e-6).sum()), 2)  # Both ends of the worst edge.
        self.assertGreater(report["max_error"], 0.0)

    def test_rom_on_the_humanoid(self) -> None:
        body = humanoid()
        sculpt.remesh(body, 0.015)
        arm = rig.build_rig(rig.markers_from_mesh(body))
        skin.bind(body, arm)
        report = skin.check_deformation(body, arm)
        self.assertEqual(list(report["poses"]), list(skin.ROM_HUMANOID))
        assert isinstance(body.data, bpy.types.Mesh)
        co = [v.co.copy() for v in body.data.vertices]
        t = truth()
        # Each pose bends the body where it should.
        near = {"elbow_bend_140": ("elbow_l", "elbow_r"), "knee_bend_140": ("knee_l", "knee_r"),
                "wrist_bend_70": ("wrist_l", "wrist_r")}
        for pose_name, joints in near.items():
            worst = report["poses"][pose_name]["worst_verts"]
            distance = [min((co[v] - t[j]).length for j in joints) for v in worst]
            self.assertLess(max(distance), 0.15, pose_name)
        for pose_name, result in report["poses"].items():
            self.assertGreater(result["max_stretch"], 1.0 + 1e-4, pose_name)

    def test_bad_input(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 9, True)])
        arm = armature("Rig", TWO_BONES)
        with self.assertRaisesRegex(ValueError, "no Armature modifier"):
            skin.check_deformation(body, arm, {"a": {"lower": (1.0, 0.0, 0.0)}})
        skin.bind(body, arm)
        with self.assertRaisesRegex(ValueError, "pose 'a'.*no bones nope"):
            skin.check_deformation(body, arm, {"a": {"nope": (1.0, 0.0, 0.0)}})
        with self.assertRaisesRegex(ValueError, "stretch_limit"):
            skin.check_deformation(body, arm, {}, stretch_limit=0.9)
        with self.assertRaisesRegex(ValueError, "compress_limit"):
            skin.check_deformation(body, arm, {}, compress_limit=1.0)
        with self.assertRaises(TypeError):
            skin.check_deformation(arm, arm, {})
        assert isinstance(body.data, bpy.types.Mesh)
        self.assertNotIn(skin.ERROR_ATTRIBUTE, body.data.attributes)


if __name__ == "__main__":
    unittest.main()
