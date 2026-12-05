# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Automatic parts (``agent.parts.auto``) for meshes made elsewhere: by loose piece, material, bone,
colour, normal and curvature, cleaned up, mirrored and named."""

import time
import unittest
from typing import Any, override

import bmesh
import bpy
import numpy as np
from agent import parts
from mathutils import Matrix
from mocap_rigs import Body, build, ue


def linked(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    """A mesh object from ``bm`` (freed), in the scene."""
    mesh = bpy.data.meshes.new(name)
    try:
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def by_name(obj: bpy.types.Object) -> dict[str, dict[str, Any]]:
    return {part["name"]: part for part in parts.summary(obj)["parts"]}


def attribute_names(obj: bpy.types.Object) -> set[str]:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return {a.name for a in mesh.attributes}


class AutoPartsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_auto_by_connectivity_and_material(self) -> None:
        bm = bmesh.new()
        for x in (-3.0, 0.0, 3.0):
            _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, 0.5, 0.0)))
        for face in bm.faces:  # the third cube's top in a second material
            if face.calc_center_median().x > 2.0 and face.normal.z > 0.9:
                face.material_index = 1
        obj = linked("Cubes", bm)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.materials.append(bpy.data.materials.new("Paint"))
        mesh.materials.append(bpy.data.materials.new("Trim"))
        found = parts.auto(obj, by=("CONNECTIVITY", "MATERIAL"), min_faces=1, symmetry=False)
        self.assertEqual(found["method"], ["CONNECTIVITY", "MATERIAL"])
        self.assertEqual(len(found["parts"]), 4)
        named = by_name(obj)
        self.assertEqual(sorted(named), ["part_00", "part_01", "part_02", "part_03"])
        self.assertEqual(sum(p["faces"] for p in named.values()), 18)
        self.assertEqual(parts.summary(obj)["unassigned"], 0)
        # Largest first: the three cubes' 6, 6 and 5 faces, then the painted top's 1.
        self.assertEqual([named[f"part_0{k}"]["faces"] for k in range(4)], [6, 6, 5, 1])
        # names renames them after.
        _ = parts.auto(obj, by=("CONNECTIVITY",), min_faces=1, symmetry=False,
                       names={"part_00": "left_box", "part_01": "right_box"})
        self.assertLessEqual({"left_box", "right_box"}, set(by_name(obj)))

    def test_auto_small_pieces_merge(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0)
        for face in bm.faces:  # a speck of second material in the sphere: 2 faces
            face.material_index = 1 if face.index in (40, 41) else 0
        obj = linked("Ball", bm)
        found = parts.auto(obj, by=("MATERIAL",), min_faces=10, symmetry=False)
        self.assertEqual(len(found["parts"]), 1)  # the speck joined the sphere
        self.assertEqual(found["parts"][0]["faces"], 128)

    def test_auto_by_bone(self) -> None:
        body = Body()
        rig = build("Rig", ue, body)
        armature = rig.data
        assert isinstance(armature, bpy.types.Armature)
        world = rig.matrix_world
        bm = bmesh.new()
        weights: list[tuple[str, range]] = []
        for slot in ("head", "spine", "upperarm_l", "forearm_l", "upperarm_r", "forearm_r", "thigh_l", "thigh_r"):
            for bone_name in body.slots[slot]:
                bone = armature.bones[bone_name]
                middle = world @ ((bone.head_local + bone.tail_local) / 2.0)
                first = len(bm.verts)
                _ = bmesh.ops.create_cube(bm, size=0.08, matrix=Matrix.Translation(middle.to_tuple()))
                weights.append((bone_name, range(first, len(bm.verts))))
        obj = linked("Mannequin", bm)
        for bone_name, verts in weights:
            group = obj.vertex_groups.get(bone_name) or obj.vertex_groups.new(name=bone_name)
            group.add(list(verts), 1.0, 'REPLACE')
        modifier = obj.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = rig
        found = parts.auto(obj, by=("BONE",), min_faces=1, symmetry=False)
        self.assertEqual(found["method"], ["BONE"])
        named = by_name(obj)
        self.assertLessEqual({"head", "arm_L", "arm_R", "torso", "leg_L", "leg_R"}, set(named))
        self.assertGreater(float(np.mean(named["arm_L"]["bbox"], axis=0)[0]), 0.0)  # the character's left: +X
        # The default runs every source that applies: here the bones, not colour (there is none).
        found = parts.auto(obj, min_faces=1)
        self.assertIn("BONE", found["method"])
        self.assertNotIn("COLOR", found["method"])
        self.assertLessEqual({"head", "arm_L", "arm_R"}, set(by_name(obj)))

    def test_auto_symmetry(self) -> None:
        bm = bmesh.new()
        for x in (-1.0, 1.0):
            _ = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.4,
                                          matrix=Matrix.Translation((x, 0.0, 0.0)))
        # On the mirror plane x = 0, and off y = 0 so that x = 0 is the one plane.
        _ = bmesh.ops.create_cube(bm, size=0.5, matrix=Matrix.Translation((0.0, 0.3, 1.0)))
        obj = linked("Pair", bm)
        _ = parts.auto(obj, by=("CONNECTIVITY",), min_faces=1)
        named = by_name(obj)
        self.assertEqual(sorted(named), ["part_00_L", "part_00_R", "part_01"])
        self.assertGreater(float(np.mean(named["part_00_L"]["bbox"], axis=0)[0]), 0.0)
        _ = parts.auto(obj, by=("CONNECTIVITY",), min_faces=1, symmetry=False)
        self.assertEqual(sorted(by_name(obj)), ["part_00", "part_01", "part_02"])

    def test_auto_curvature(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=2.0)
        top = next(f for f in bm.faces if f.normal.z > 0.9)
        _ = bmesh.ops.inset_region(bm, faces=[top], thickness=0.4, depth=0.0)
        _ = bmesh.ops.translate(bm, vec=(0.0, 0.0, -1.0), verts=list(top.verts))  # a recess
        obj = linked("Recessed", bm)
        found = parts.auto(obj, by=("CURVATURE",), min_faces=1, symmetry=False)
        self.assertEqual(len(found["parts"]), 2)
        named = by_name(obj)
        floor = min(named.values(), key=lambda p: p["faces"])
        self.assertEqual(floor["faces"], 1)  # the recess's floor, cut off at its concave rim
        np.testing.assert_allclose(np.asarray(floor["bbox"])[:, 2], [0.0, 0.0], atol=1e-6)
        # A blunter crease angle keeps it whole.
        found = parts.auto(obj, by=("CURVATURE",), min_faces=1, symmetry=False, crease_angle=80.0)
        self.assertEqual(len(found["parts"]), 1)

    def test_auto_by_color(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=1.0)
        obj = linked("Painted", bm)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        colors = mesh.color_attributes.new("Col", 'BYTE_COLOR', 'CORNER')
        assert isinstance(colors, bpy.types.ByteColorAttribute)
        mesh.color_attributes.active_color = colors
        for poly in mesh.polygons:
            red = poly.center.x < 0.0
            for corner in poly.loop_indices:
                colors.data[corner].color_srgb = (0.9, 0.1, 0.1, 1.0) if red else (0.1, 0.1, 0.9, 1.0)
        sets = mesh.attributes.new(".sculpt_face_set", 'INT', 'FACE')
        assert isinstance(sets, bpy.types.IntAttribute)
        sets.data.foreach_set("value", [7] * len(mesh.polygons))
        before = attribute_names(obj)
        found = parts.auto(obj, by=("COLOR",), min_faces=1, symmetry=False)
        self.assertEqual(found["method"], ["COLOR"])
        self.assertEqual(len(found["parts"]), 2)
        self.assertEqual([p["faces"] for p in found["parts"]], [32, 32])
        # The segmentation's working attribute is gone, and the face sets are as they were.
        self.assertEqual(attribute_names(obj), before | {parts.PART_ATTRIBUTE})
        values = [0] * len(mesh.polygons)
        kept = mesh.attributes[".sculpt_face_set"]
        assert isinstance(kept, bpy.types.IntAttribute)
        kept.data.foreach_get("value", values)
        self.assertEqual(set(values), {7})

    def test_auto_default_skips_what_does_not_apply(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=1.0)
        obj = linked("Box", bm)
        before = attribute_names(obj)
        found = parts.auto(obj)
        self.assertEqual(found["method"], ["CONNECTIVITY", "MATERIAL", "CURVATURE"])
        self.assertEqual([p["name"] for p in found["parts"]], ["part_00"])
        self.assertEqual(attribute_names(obj), before | {parts.PART_ATTRIBUTE})

    def test_auto_absorbed_piece_keeps_the_larger_name(self) -> None:
        body = Body()
        rig = build("Rig", ue, body)
        spine, hand = body.slots["spine"][0], body.slots["hand_l"][0]
        n = 6
        verts = [(x * 0.1, 0.0, 1.0 + z * 0.1) for z in range(n + 1) for x in range(n + 1)]
        faces = [(z * (n + 1) + x, z * (n + 1) + x + 1, (z + 1) * (n + 1) + x + 1, (z + 1) * (n + 1) + x)
                 for z in range(n) for x in range(n)]
        # Two faces more off the right edge, last in face order: a fragment the hand weighs most on.
        edge = [z * (n + 1) + n for z in range(3)]
        outer = [len(verts) + k for k in range(3)]
        verts += [((n + 1) * 0.1, 0.0, 1.0 + z * 0.1) for z in range(3)]
        faces += [(edge[k], outer[k], outer[k + 1], edge[k + 1]) for k in range(2)]
        mesh = bpy.data.meshes.new("Torso")
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new("Torso", mesh)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(obj)
        obj.vertex_groups.new(name=spine).add(list(range((n + 1) ** 2)), 1.0, 'REPLACE')
        obj.vertex_groups.new(name=hand).add(edge + outer, 1.0, 'REPLACE')
        modifier = obj.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = rig
        found = parts.auto(obj, by=("BONE",), min_faces=1, symmetry=False)
        self.assertEqual(sorted(p["name"] for p in found["parts"]), ["hand_L", "torso"])
        found = parts.auto(obj, by=("BONE",), min_faces=10, symmetry=False)
        self.assertEqual([(p["name"], p["faces"]) for p in found["parts"]], [("torso", n * n + 2)])

    def test_auto_many_parts_is_fast(self) -> None:
        # 1,600 loose 10 x 10 patches (160,000 faces), mirrored across x = 0.
        side = 10
        grid = np.stack(np.meshgrid(np.arange(side + 1), np.arange(side + 1), indexing="xy"), axis=-1).reshape(-1, 2)
        quad = np.array([(z * (side + 1) + x, z * (side + 1) + x + 1, (z + 1) * (side + 1) + x + 1,
                          (z + 1) * (side + 1) + x) for z in range(side) for x in range(side)])
        verts: list[np.ndarray] = []
        faces: list[np.ndarray] = []
        for i in range(40):  # 20 columns each side, the nearest 2 m from the plane (past its 2 % reach)
            for j in range(40):
                origin = np.array(((1.0 if i >= 20 else -1.0) * (2.0 + 1.2 * (i % 20)) - 0.5, j * 1.2 + 0.37 * (j % 3)))
                points = grid * 0.1 + origin
                faces.append(quad + len(verts) * len(grid))
                bow = 3.0 * grid[:, 0] / side * (1.0 - grid[:, 0] / side)  # so the sheet's own plane mirrors nothing
                verts.append(np.column_stack((points[:, 0], bow, points[:, 1])))
        mesh = bpy.data.meshes.new("Patches")
        mesh.from_pydata(np.concatenate(verts).tolist(), [], np.concatenate(faces).tolist())
        obj = bpy.data.objects.new("Patches", mesh)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(obj)
        start = time.perf_counter()
        found = parts.auto(obj, by=("CONNECTIVITY",), min_faces=0)
        elapsed = time.perf_counter() - start
        self.assertEqual(len(found["parts"]), 1600)
        self.assertEqual(sum(1 for p in found["parts"] if p["name"].endswith("_L")), 800)
        self.assertLess(elapsed, 8.0)

    def test_auto_refuses_bad_input(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=1.0)
        obj = linked("Box", bm)
        with self.assertRaisesRegex(ValueError, "by"):
            _ = parts.auto(obj, by=("SHAPE",))
        with self.assertRaisesRegex(TypeError, "by"):
            _ = parts.auto(obj, by="CONNECTIVITY")
        with self.assertRaisesRegex(ValueError, "BONE"):
            _ = parts.auto(obj, by=("BONE",))  # no armature deforms it
        with self.assertRaisesRegex(ValueError, "names"):
            _ = parts.auto(obj, names={"part_00": "Bad Name"})
        with self.assertRaisesRegex(ValueError, "names"):
            _ = parts.auto(obj, names={"part_07": "lid"})  # no such part
        with self.assertRaisesRegex(ValueError, "min_faces"):
            _ = parts.auto(obj, min_faces=-1)
        with self.assertRaisesRegex(ValueError, "crease_angle"):
            _ = parts.auto(obj, crease_angle=200.0)
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = parts.auto("Box")  # pyright: ignore[reportArgumentType]
        self.assertFalse(parts.has_parts(obj))  # nothing changed


if __name__ == "__main__":
    _ = unittest.main()
