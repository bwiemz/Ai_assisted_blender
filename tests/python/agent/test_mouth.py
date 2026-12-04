# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""lipsync.mouth_interior: the bag behind the lips, its shape keys, the teeth and the tongue."""

import math
import unittest
from typing import Any, override

import bmesh
import bpy
import numpy as np
from agent import lipsync
from agent.retopo import anime_head
from agent.rig import add_arkit_shapes


def coordinates(obj: bpy.types.Object, block: Any = None) -> np.ndarray:
    """World positions of the object's vertices (of a shape key's, with ``block``)."""
    mesh: Any = obj.data
    points = block.data if block is not None else mesh.vertices
    co = np.zeros(len(points) * 3)
    points.foreach_get("co", co)
    co = co.reshape(-1, 3)
    matrix = np.array(obj.matrix_world)
    return co @ matrix[:3, :3].T + matrix[:3, 3]


def border(obj: bpy.types.Object) -> set[int]:
    """Vertices on edges with one face."""
    mesh: Any = obj.data
    corner_edges = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("edge_index", corner_edges)
    used = np.bincount(corner_edges, minlength=len(mesh.edges))
    pairs = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", pairs)
    return set(pairs.reshape(-1, 2)[used == 1].ravel().tolist())


def weights(obj: bpy.types.Object) -> dict[str, list[float]]:
    """Each vertex group's weights over all the object's vertices (0 where unassigned)."""
    mesh: Any = obj.data
    names = {g.index: g.name for g in obj.vertex_groups}
    out = {name: [0.0] * len(mesh.vertices) for name in names.values()}
    for v in mesh.vertices:
        for g in v.groups:
            out[names[g.group]][v.index] = g.weight
    return out


class MouthTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_bag_on_anime_head(self) -> None:
        head = anime_head()
        head.location = (0.3, -0.2, 1.4)
        head.scale = (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        mesh: Any = head.data
        before = len(mesh.vertices)
        lip_top = int(head["agent_landmarks"]["lip_top"])
        # The template's lips are an open slit already, so there is nothing to cut.
        self.assertIn(lip_top, border(head))
        result = lipsync.mouth_interior(head, teeth=False, tongue=False)
        self.assertEqual(set(result), {"bag", "teeth_upper", "teeth_lower", "tongue", "lip_loop", "weights"})
        self.assertEqual([result["teeth_upper"], result["teeth_lower"], result["tongue"], result["weights"]],
                         [None, None, None, None])
        loop = result["lip_loop"]
        self.assertIn(lip_top, loop)
        bag = result["bag"]
        self.assertEqual(bag, list(range(before, len(mesh.vertices))))

        co = coordinates(head)
        lips = co[loop]
        centre = lips.mean(axis=0)
        width = float(lips[:, 0].max() - lips[:, 0].min())
        depth = 0.6 * width  # world units: the head is scaled 2x
        # No open border left near the mouth (the eye holes are further than its width away).
        near = [v for v in border(head) if np.linalg.norm(co[v] - centre) < width]
        self.assertEqual(near, [])
        behind = (co[bag] - centre)[:, 1]  # the head faces -Y
        self.assertGreater(float(behind.min()), 0.0)
        self.assertLessEqual(float(behind.max()), depth + 1e-6)
        self.assertLess(float(np.abs((co[bag] - centre)[:, 0]).max()), 0.5 * width + 1e-6)

        bag_set = set(bag)
        middle = co[bag].mean(axis=0)
        faces = [p for p in mesh.polygons if bag_set.intersection(p.vertices)]
        self.assertGreater(len(faces), len(loop))
        matrix = np.array(head.matrix_world)[:3, :3]
        normals = [np.linalg.inv(matrix).T @ np.array(p.normal) for p in faces]
        inward = [float(n @ (middle - co[list(p.vertices)].mean(axis=0))) > 0.0
                  for n, p in zip(normals, faces, strict=True)]
        self.assertGreaterEqual(sum(inward) / len(inward), 0.95)

    def test_auto_loop_without_landmarks(self) -> None:
        head = anime_head()
        lip_top = int(head["agent_landmarks"]["lip_top"])
        del head["agent_landmarks"]
        result = lipsync.mouth_interior(head, teeth=False, tongue=False)
        self.assertIn(lip_top, result["lip_loop"])

    def test_shape_keys_follow(self) -> None:
        head = anime_head()
        add_arkit_shapes(head)
        result = lipsync.mouth_interior(head, teeth=False, tongue=False)
        keys: Any = head.data.shape_keys  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        basis = coordinates(head, keys.reference_key)
        jaw = coordinates(head, keys.key_blocks["jawOpen"])
        bag, loop = result["bag"], result["lip_loop"]
        level = float(basis[loop][:, 2].mean())
        move = jaw[bag] - basis[bag]
        upper = basis[bag][:, 2] > level + 1e-3
        lower = basis[bag][:, 2] < level - 1e-3
        self.assertTrue(upper.any() and lower.any())
        self.assertLess(float(np.linalg.norm(move[upper], axis=1).max()), 0.001)
        self.assertTrue((move[lower][:, 2] < 0.0).all(), move[lower][:, 2])
        lip_drop = float((jaw[loop] - basis[loop])[:, 2].min())
        self.assertLess(float(move[lower][:, 2].min()), 0.5 * lip_drop)
        # The head's own vertices keep every key as it was.
        for block in keys.key_blocks:
            moved = coordinates(head, block)[: bag[0]] - basis[: bag[0]]
            self.assertTrue(np.isfinite(moved).all())
        self.assertEqual(len(keys.key_blocks), 53)

    def test_shape_keys_unchanged_on_head(self) -> None:
        head = anime_head()
        add_arkit_shapes(head, only=["jawOpen", "mouthSmileLeft"])
        keys: Any = head.data.shape_keys  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        head.active_shape_key_index = 1
        saved = {b.name: coordinates(head, b) for b in keys.key_blocks}
        result = lipsync.mouth_interior(head, teeth=False, tongue=False)
        first = result["bag"][0]
        for name, co in saved.items():
            np.testing.assert_allclose(coordinates(head, keys.key_blocks[name])[:first], co, atol=1e-7,
                                       err_msg=name)
        np.testing.assert_allclose(coordinates(head)[:first], saved["Basis"], atol=1e-7)

    def rig(self) -> bpy.types.Object:
        data = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        _ = bpy.ops.object.mode_set(mode='EDIT')
        head = data.edit_bones.new("Head")
        head.head, head.tail = (0.0, 0.0, 0.04), (0.0, 0.0, 0.25)
        jaw = data.edit_bones.new("Jaw")
        jaw.head, jaw.tail, jaw.parent = (0.0, 0.03, 0.045), (0.0, -0.07, 0.005), head
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        return rig

    def test_teeth_and_tongue_weights(self) -> None:
        rig = self.rig()
        head = anime_head()
        result = lipsync.mouth_interior(head, armature=rig)
        self.assertEqual(result["weights"], {"head": "Head", "jaw": "Jaw"})
        loop = result["lip_loop"]
        co = coordinates(head)
        centre = co[loop].mean(axis=0)
        width = float(co[loop][:, 0].max() - co[loop][:, 0].min())
        for key, bone in (("teeth_upper", "Head"), ("teeth_lower", "Jaw"), ("tongue", "Jaw")):
            obj = bpy.data.objects[result[key]]
            with self.subTest(key):
                mesh: Any = obj.data
                self.assertEqual(weights(obj), {bone: [1.0] * len(mesh.vertices)})
                self.assertEqual([(m.type, m.object) for m in obj.modifiers], [('ARMATURE', rig)])
                self.assertIs(obj.parent, head)
                # Inside the mouth: behind the lips, within their width and the bag's depth.
                points = coordinates(obj) - centre
                self.assertGreater(float(points[:, 1].min()), 0.0)
                self.assertLess(float(points[:, 1].max()), 0.6 * width)
                self.assertLess(float(np.abs(points[:, 0]).max()), 0.5 * width)
                self.assertTrue(all(p.use_smooth for p in mesh.polygons))
        upper_z = coordinates(bpy.data.objects[result["teeth_upper"]])[:, 2].min()
        lower_z = coordinates(bpy.data.objects[result["teeth_lower"]])[:, 2].max()
        self.assertGreater(float(upper_z), float(lower_z))
        # The bag: each vertex's weights add to 1, the top deep in the head bone, the bottom the jaw's.
        groups = weights(head)
        bag = result["bag"]
        total = np.sum([groups[n] for n in groups], axis=0)[bag]
        np.testing.assert_allclose(total, 1.0, atol=1e-5)
        top, bottom = bag[int(np.argmax(co[bag][:, 2]))], bag[int(np.argmin(co[bag][:, 2]))]
        self.assertGreater(groups["Head"][top], 0.5)
        self.assertGreater(groups["Jaw"][bottom], 0.5)

    def test_no_opening_raises(self) -> None:
        mesh = bpy.data.meshes.new("Ball")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.1)
        bm.to_mesh(mesh)
        bm.free()
        ball = bpy.data.objects.new("Ball", mesh)
        bpy.context.scene.collection.objects.link(ball)
        objects, count = len(bpy.data.objects), len(mesh.vertices)
        with self.assertRaisesRegex(ValueError, "no mouth opening"):
            lipsync.mouth_interior(ball)
        self.assertEqual((len(bpy.data.objects), len(mesh.vertices), len(ball.vertex_groups)), (objects, count, 0))

    def test_bad_arguments_name_themselves(self) -> None:
        head = anime_head()
        rig = self.rig()
        empty = bpy.data.objects.new("Empty", None)
        count = len(head.data.vertices)  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        objects = len(bpy.data.objects)
        cases: list[tuple[type[Exception], str, dict[str, Any]]] = [
            (ValueError, "lip_loop", {"lip_loop": [0, 1, 2]}),
            (ValueError, "lip_loop", {"lip_loop": [0, 10**6, 2]}),
            (TypeError, "lip_loop", {"lip_loop": 7}),
            (ValueError, "depth", {"depth": 0.0}),
            (ValueError, "depth", {"depth": math.inf}),
            (ValueError, "depth", {"depth": 10**400}),  # an int past the float range
            (TypeError, "armature", {"armature": head}),
            (ValueError, "jaw_bone", {"armature": rig, "jaw_bone": "Nope"}),
            (ValueError, "head_bone", {"armature": rig, "head_bone": "Nope"}),
            (ValueError, "armature", {"jaw_bone": "Jaw"}),
        ]
        for error, name, options in cases:
            with self.subTest(name=name, options=repr(options)), self.assertRaisesRegex(error, name):
                lipsync.mouth_interior(head, **options)
        with self.assertRaisesRegex(TypeError, "head"):
            lipsync.mouth_interior(empty)
        self.assertEqual((len(head.data.vertices), len(bpy.data.objects)), (count, objects))  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        self.assertEqual([g.name for g in head.vertex_groups], [g.name for g in anime_head().vertex_groups])


if __name__ == "__main__":
    unittest.main()
