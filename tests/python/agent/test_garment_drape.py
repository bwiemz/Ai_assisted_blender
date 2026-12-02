# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Garment draping: ``agent.garment.arrange``, ``drape``, ``weld_seams`` and ``bind_to_avatar``."""

import dataclasses
import itertools
import math
import unittest
from typing import override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import garment
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

F64 = npt.NDArray[np.float64]

BODY_MATRIX = Matrix.LocRotScale((0.0, 0.0, 1.0), Euler((math.radians(10.0), 0.0, 0.0)), (1.2, 1.2, 1.2))
# A lathed torso (body-local metres; cross-sections are ellipses 0.8 as deep as wide): chest,
# a narrow waist, wide hips, then the thighs narrowing. Scaled 1.2 into the world, the waist's
# girth is about 0.58 m and the hips' about 0.89 m.
PROFILE = ((0.55, 0.0), (0.52, 0.07), (0.45, 0.115), (0.35, 0.11), (0.25, 0.085), (0.12, 0.11), (0.0, 0.13),
           (-0.12, 0.125), (-0.3, 0.11), (-0.5, 0.09), (-0.62, 0.0))
WAIST_Z = 0.25
SIDES = 48


def mannequin(name: str) -> bpy.types.Object:
    rings: list[list[int]] = []
    verts: list[tuple[float, float, float]] = []
    for z, r in PROFILE:
        if r == 0.0:
            rings.append([len(verts)])
            verts.append((0.0, 0.0, z))
            continue
        rings.append(list(range(len(verts), len(verts) + SIDES)))
        for k in range(SIDES):
            angle = 2.0 * math.pi * k / SIDES
            verts.append((r * math.cos(angle), 0.8 * r * math.sin(angle), z))
    faces: list[tuple[int, ...]] = []
    for upper, lower in itertools.pairwise(rings):
        for k in range(SIDES):
            k1 = (k + 1) % SIDES
            if len(upper) == 1:
                faces.append((upper[0], lower[k], lower[k1]))
            elif len(lower) == 1:
                faces.append((upper[k], lower[0], upper[k1]))
            else:
                faces.append((upper[k], lower[k], lower[k1], upper[k1]))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = BODY_MATRIX
    # Subdivide for a smooth surface, then apply, so the body's own vertices carry the weights.
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True, smooth=1.0)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def evaluated_world(obj: bpy.types.Object) -> F64:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
    finally:
        evaluated.to_mesh_clear()
    matrix = np.array(evaluated.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def surface_tree(obj: bpy.types.Object) -> BVHTree:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    return BVHTree.FromObject(obj, depsgraph)


def signed_distances(points: F64, obj: bpy.types.Object) -> F64:
    """Signed distance of world points to an object's evaluated surface (its normals' side +)."""
    tree = surface_tree(obj)
    inverse = obj.matrix_world.inverted()
    result = np.zeros(len(points))
    for k, p in enumerate(points):
        local = inverse @ Vector(p)
        location, normal, _, distance = tree.find_nearest(local)
        assert location is not None and normal is not None and distance is not None
        world = obj.matrix_world @ location
        world_normal = (obj.matrix_world.to_3x3().inverted().transposed() @ normal).normalized()
        result[k] = math.copysign((Vector(p) - world).length, (Vector(p) - world).dot(world_normal))
    return result


def pattern_y(obj: bpy.types.Object) -> F64:
    mesh = mesh_of(obj)
    attribute = mesh.attributes["pattern_co"]
    assert isinstance(attribute, bpy.types.Float2Attribute)
    co = np.zeros(len(mesh.vertices) * 2)
    attribute.data.foreach_get("vector", co)
    return co.reshape(-1, 2)[:, 1]


def body_axis() -> tuple[Vector, Vector, Vector]:
    """World bottom, waist and unit up of the test body."""
    bottom = BODY_MATRIX @ Vector((0.0, 0.0, PROFILE[-1][0]))
    waist = BODY_MATRIX @ Vector((0.0, 0.0, WAIST_Z))
    return bottom, waist, (waist - bottom).normalized()


def dressed(body: bpy.types.Object, name: str = "Skirt", *, waist: float = 0.58, hip: float = 0.88,
            length: float = 0.4, flare: float = 0.3, clearance: float = 0.03) -> bpy.types.Object:
    panels, seams = garment.skirt(waist=waist, hip=hip, length=length, flare=flare)
    skirt = garment.build_pattern(panels, seams, edge_length=0.02, name=name)
    bottom, top, _ = body_axis()
    for panel, side in (("front", 0.0), ("back", math.pi)):
        garment.arrange(skirt, panel, around=body, axis_from=bottom, axis_to=top, side=side,
                        clearance=clearance)
    return skirt


class DrapeTest(unittest.TestCase):
    body: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.body = mannequin("Body")

    def test_arrange_puts_panels_round_the_body(self) -> None:
        skirt = dressed(self.body)
        world = evaluated_world(skirt)
        self.assertTrue((signed_distances(world, self.body) > 0.02).all(), "every panel point starts outside")
        _, waist, up = body_axis()
        heights = (world - np.array(waist)) @ np.array(up)
        top = pattern_y(skirt) >= pattern_y(skirt).max() - 1e-6
        np.testing.assert_allclose(heights[top], 0.0, atol=1e-4)

    def test_skirt_drapes_on_body(self) -> None:
        skirt = dressed(self.body)
        report = garment.drape(skirt, self.body)
        self.assertLess(report["seam_gap_max"], 0.003)
        self.assertEqual(report["penetrations"], 0)
        self.assertLess(report["mean_edge_strain"], 0.05)
        world = evaluated_world(skirt)
        self.assertGreater(float(signed_distances(world, self.body).min()), 0.0)
        _, waist, up = body_axis()
        heights = (world - np.array(waist)) @ np.array(up)
        hem = pattern_y(skirt) < 1e-6
        self.assertLess(float(heights[hem].mean()), -0.25, "the hem hangs below the waist")
        self.assertLess(float(heights.max()), 0.05, "the waist did not ride up the body")

    def test_shrink_tightens(self) -> None:
        loose = dressed(self.body, "Loose")
        garment.drape(loose, self.body)
        tight = dressed(self.body, "Tight")
        shrunk = dataclasses.replace(garment.FABRICS["cotton"], shrink_weft=0.1)
        garment.drape(tight, self.body, fabric=shrunk)
        _, waist, up = body_axis()
        axis = np.array(up)

        def waistband(skirt: bpy.types.Object) -> tuple[float, float]:
            """Mean height of the waistband against the body's waist, and its mean radius."""
            offsets = evaluated_world(skirt) - np.array(waist)
            heights = offsets @ axis
            radii = np.linalg.norm(offsets - np.outer(heights, axis), axis=1)
            top = pattern_y(skirt) >= pattern_y(skirt).max() - 1e-6
            return float(heights[top].mean()), float(radii[top].mean())

        loose_height, loose_radius = waistband(loose)
        tight_height, tight_radius = waistband(tight)
        # A waistband the same girth as the waist slides down the hips; one cut 10% smaller grips
        # the narrow waist and holds higher, drawn in closer to the body.
        self.assertGreater(tight_height, loose_height + 0.02)
        self.assertLess(tight_radius, loose_radius - 0.002)

    def test_layers_do_not_interpenetrate(self) -> None:
        inner = dressed(self.body, "Inner")
        garment.drape(inner, self.body)
        outer = dressed(self.body, "Outer", waist=0.62, length=0.28, flare=0.6, clearance=0.06)
        report = garment.drape(outer, self.body, colliders=[inner], layer=1)
        self.assertEqual(report["penetrations"], 0)
        self.assertGreater(report["min_collider_distance"], 0.0)
        outside_inner = signed_distances(evaluated_world(outer), inner)
        self.assertGreater(float(np.percentile(outside_inner, 1)), 0.0)

    def test_weld_and_bind(self) -> None:
        rig = self._rig()
        skirt = dressed(self.body)
        garment.drape(skirt, self.body)
        merged = garment.weld_seams(skirt)
        self.assertGreater(merged, 20)
        self.assertIsNone(skirt.get("agent_seams"))
        self.assertEqual(self._pieces(skirt), 1)
        unbound = evaluated_world(skirt)
        used = garment.bind_to_avatar(skirt, self.body, rig)
        self.assertEqual(used["bones"], 2)
        self.assertEqual(used["vertices"], len(mesh_of(skirt).vertices))
        # Parented to the rig (exporters put it under the skeleton), where it was.
        self.assertIs(skirt.parent, rig)
        rest = evaluated_world(skirt)
        np.testing.assert_allclose(rest, unbound, atol=1e-5)
        before = signed_distances(rest, self.body)
        pose = rig.pose
        assert pose is not None
        bone = pose.bones["spine_02"]
        bone.rotation_mode = 'XYZ'
        bone.rotation_euler = (math.radians(20.0), 0.0, 0.0)
        bpy.context.view_layer.update()
        posed = evaluated_world(skirt)
        self.assertGreater(float(np.linalg.norm(posed - rest, axis=1).max()), 0.01, "the skirt follows the pose")
        after = signed_distances(posed, self.body)
        self.assertLess(float(np.abs(after - before).max()), 0.02, "and keeps its distance to the body")

    def test_bad_inputs(self) -> None:
        skirt = dressed(self.body)
        with self.assertRaisesRegex(ValueError, "closest: 'front'"):
            garment.arrange(skirt, "fornt", around=self.body, axis_from=(0, 0, 0), axis_to=(0, 0, 1))
        with self.assertRaisesRegex(ValueError, "same point"):
            garment.arrange(skirt, "front", around=self.body, axis_from=(0, 0, 1), axis_to=(0, 0, 1))
        with self.assertRaisesRegex(ValueError, "unknown fabric"):
            garment.drape(skirt, self.body, fabric="dennim")
        plain = bpy.data.objects.new("Plain", bpy.data.meshes.new("Plain"))
        with self.assertRaisesRegex(ValueError, "build_pattern"):
            garment.drape(plain, self.body)
        with self.assertRaisesRegex(ValueError, "gravity"):
            garment.drape(skirt, self.body, gravity=math.nan)

    def test_edited_pattern_refused(self) -> None:
        skirt = dressed(self.body)
        before = evaluated_world(skirt)
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh_of(skirt))
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.verts[0]], context='VERTS')
            bm.to_mesh(mesh_of(skirt))
        finally:
            bm.free()
        with self.assertRaisesRegex(ValueError, "vertices"):
            garment.drape(skirt, self.body)
        with self.assertRaisesRegex(ValueError, "vertices"):
            garment.weld_seams(skirt)
        self.assertEqual(len(evaluated_world(skirt)), len(before) - 1)

    def test_weld_twice_says_why(self) -> None:
        skirt = dressed(self.body)
        garment.weld_seams(skirt)
        with self.assertRaisesRegex(ValueError, "welded already"):
            garment.weld_seams(skirt)

    def test_arrange_humanoid_undoes_partial_work(self) -> None:
        data = bpy.data.armatures.new("Humanoid")
        rig = bpy.data.objects.new("Humanoid", data)
        bpy.context.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode='EDIT')
        for name, z0, z1 in (("pelvis", -0.1, 0.1), ("spine_02", 0.1, 0.3), ("neck_01", 0.45, 0.55)):
            bone = data.edit_bones.new(name)
            bone.head = BODY_MATRIX @ Vector((0.0, 0.0, z0))
            bone.tail = BODY_MATRIX @ Vector((0.0, 0.0, z1))
        bpy.ops.object.mode_set(mode='OBJECT')
        skirt = dressed(self.body)
        before = evaluated_world(skirt)
        with self.assertRaisesRegex(ValueError, "slot"):
            garment.arrange_humanoid(skirt, rig, self.body, {"front": "hips_front", "back": "hips_bak"})
        # The front panel arranges, then the back's leg slot needs bones this rig lacks.
        with self.assertRaisesRegex(ValueError, "thigh_l|foot_l|calf_l"):
            garment.arrange_humanoid(skirt, rig, self.body, {"front": "hips_front", "back": "leg_l_back"})
        np.testing.assert_allclose(evaluated_world(skirt), before, atol=1e-6)

    def _rig(self) -> bpy.types.Object:
        data = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", data)
        bpy.context.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode='EDIT')
        for name, z0, z1 in (("pelvis", -0.6, 0.1), ("spine_02", 0.1, 0.5)):
            bone = data.edit_bones.new(name)
            bone.head = BODY_MATRIX @ Vector((0.0, 0.0, z0))
            bone.tail = BODY_MATRIX @ Vector((0.0, 0.0, z1))
        data.edit_bones["spine_02"].parent = data.edit_bones["pelvis"]
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh = mesh_of(self.body)
        lower = self.body.vertex_groups.new(name="pelvis")
        upper = self.body.vertex_groups.new(name="spine_02")
        for v in mesh.vertices:
            t = min(max((v.co.z - 0.0) / 0.2, 0.0), 1.0)
            lower.add([v.index], 1.0 - t, 'REPLACE')
            upper.add([v.index], t, 'REPLACE')
        modifier = self.body.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = rig
        return rig

    @staticmethod
    def _pieces(obj: bpy.types.Object) -> int:
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh_of(obj))
            seen: set[int] = set()
            pieces = 0
            for start in bm.verts:
                if start.index in seen:
                    continue
                pieces += 1
                stack = [start]
                seen.add(start.index)
                while stack:
                    v = stack.pop()
                    for edge in v.link_edges:
                        other = edge.other_vert(v)
                        if other.index not in seen:
                            seen.add(other.index)
                            stack.append(other)
            return pieces
        finally:
            bm.free()


if __name__ == "__main__":
    unittest.main()
