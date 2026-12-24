# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest builds fixtures in setUp(), not __init__, so instance attributes set there are expected:
# pyright: reportUninitializedInstanceVariable=false

"""Mesh health report: topology classes, intersections, UV checks, edge cases, speed."""

import math
import time
import unittest
from collections.abc import Callable
from typing import override

import _agent
import bmesh
import bpy
from bmesh.types import BMesh
from mathutils import Matrix


def mesh_from_bmesh(name: str, build: Callable[[BMesh], None]) -> bpy.types.Mesh:
    bm = bmesh.new()
    build(bm)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def cube(bm: BMesh, offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    bmesh.ops.create_cube(bm, size=2.0, matrix=Matrix.Translation(offset))


class MeshHealthTopologyTest(unittest.TestCase):
    def test_cube(self) -> None:
        r = _agent.mesh_health(mesh_from_bmesh("cube", cube))
        self.assertEqual((r["verts"], r["faces"], r["quads"], r["tris"], r["ngons"]), (8, 6, 6, 0, 0))
        self.assertEqual(r["poles"], {"3": 8, "5": 0, "6+": 0})
        self.assertEqual(r["boundary_edges"], 0)
        self.assertEqual(r["non_manifold_edges"], 0)
        self.assertEqual(r["inconsistent_winding_edges"], 0)
        self.assertEqual(r["islands"], 1)
        self.assertEqual(r["self_intersections"]["pairs"], 0)
        self.assertIsNone(r["uv"])

    def test_overlapping_cubes_intersect(self) -> None:
        def build(bm: BMesh) -> None:
            cube(bm)
            cube(bm, (0.5, 0.3, 0.2))

        r = _agent.mesh_health(mesh_from_bmesh("two_cubes", build))
        self.assertGreater(r["self_intersections"]["pairs"], 0)
        self.assertEqual(r["islands"], 2)
        self.assertLessEqual(len(r["self_intersections"]["sample"]), r["self_intersections"]["pairs"])

    def test_grid_boundary_and_no_poles(self) -> None:
        def build(bm: BMesh) -> None:
            bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=1.0)

        r = _agent.mesh_health(mesh_from_bmesh("grid", build))
        self.assertEqual(r["faces"], 16)
        self.assertEqual(r["boundary_edges"], 16)
        self.assertEqual(r["poles"], {"3": 0, "5": 0, "6+": 0})

    def test_non_manifold_fan(self) -> None:
        def build(bm: BMesh) -> None:
            a = bm.verts.new((0, 0, 0))
            b = bm.verts.new((1, 0, 0))
            for p in ((0.5, 1, 0), (0.5, -1, 0), (0.5, 0, 1)):
                bm.faces.new((a, b, bm.verts.new(p)))

        r = _agent.mesh_health(mesh_from_bmesh("fan", build))
        self.assertGreaterEqual(r["non_manifold_edges"], 1)

    def test_flipped_face_breaks_winding(self) -> None:
        def build(bm: BMesh) -> None:
            cube(bm)
            bm.faces.ensure_lookup_table()
            bmesh.ops.reverse_faces(bm, faces=[bm.faces[0]])

        r = _agent.mesh_health(mesh_from_bmesh("flipped", build))
        self.assertEqual(r["inconsistent_winding_edges"], 4)

    def test_ngon(self) -> None:
        def build(bm: BMesh) -> None:
            bmesh.ops.create_circle(bm, cap_ends=True, segments=12, radius=1.0)

        r = _agent.mesh_health(mesh_from_bmesh("ngon", build))
        self.assertEqual(r["ngons"], 1)

    def test_empty_mesh(self) -> None:
        r = _agent.mesh_health(bpy.data.meshes.new("empty"))
        self.assertEqual((r["verts"], r["faces"], r["islands"]), (0, 0, 0))
        self.assertEqual(r["self_intersections"]["pairs"], 0)

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            # Deliberately the wrong type: the native module must reject it, not crash.
            _agent.mesh_health(bpy.data.objects)  # pyright: ignore[reportArgumentType]


class MeshHealthUVTest(unittest.TestCase):
    obj: bpy.types.Object
    mesh: bpy.types.Mesh

    @override
    def setUp(self) -> None:
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.active_object
        assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
        self.obj = obj
        self.mesh = obj.data

    @override
    def tearDown(self) -> None:
        bpy.data.objects.remove(self.obj)

    def test_default_cube_uvs(self) -> None:
        r = _agent.mesh_health(self.mesh, uv_map="UVMap", texture_size=1024)
        uv = r["uv"]
        self.assertEqual(uv["overlapping_faces"], 0)
        self.assertEqual(uv["flipped_faces"], 0)
        self.assertIsNotNone(uv["texel_density"])
        self.assertGreater(uv["texel_density"]["mean"], 0.0)

    def test_stacked_uvs_overlap(self) -> None:
        uvs = self.mesh.uv_layers["UVMap"].data
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        for face in self.mesh.polygons:
            for i, loop in enumerate(face.loop_indices):
                uvs[loop].uv = square[i]
        r = _agent.mesh_health(self.mesh, uv_map="UVMap")
        self.assertEqual(r["uv"]["overlapping_faces"], 6)

    def test_small_uv_triangles_near_one_only_touch(self) -> None:
        # A fan 3e-4 across at (0.98, 0.94): shrinking by 1e-4 moves a corner about 2e-8, under
        # half a float32 step there (3e-8), so a float test sees neighbours touch (Karst cliff).
        def fan(name: str, centre: tuple[float, float], radius: float, sides: int) -> bpy.types.Mesh:
            ring = [(centre[0] + radius * math.cos(2 * math.pi * i / sides),
                     centre[1] + radius * math.sin(2 * math.pi * i / sides)) for i in range(sides)]
            points = [centre, *ring]
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata([(u, v, 0.0) for u, v in points], [],
                             [(0, 1 + i, 1 + (i + 1) % sides) for i in range(sides)])
            layer = mesh.uv_layers.new(name="UVMap")
            assert layer is not None
            for loop in mesh.loops:
                layer.uv[loop.index].vector = points[loop.vertex_index]
            return mesh

        touching = fan("Fan", (0.98, 0.94), 3e-4, 8)
        self.assertEqual(_agent.mesh_health(touching, uv_map="UVMap")["uv"]["overlapping_faces"], 0)
        # Two such triangles that do overlap, by a third of their width, are still found.
        overlapping = bpy.data.meshes.new("Overlap")
        a, b = (0.98, 0.94), (0.98 + 1e-4, 0.94)
        size = 3e-4
        overlapping.from_pydata([(a[0], a[1], 0.0), (a[0] + size, a[1], 0.0), (a[0], a[1] + size, 0.0),
                                 (b[0], b[1], 1.0), (b[0] + size, b[1], 1.0), (b[0], b[1] + size, 1.0)],
                                [], [(0, 1, 2), (3, 4, 5)])
        layer = overlapping.uv_layers.new(name="UVMap")
        assert layer is not None
        for loop in overlapping.loops:
            co = overlapping.vertices[loop.vertex_index].co
            layer.uv[loop.index].vector = (co.x, co.y)
        self.assertEqual(_agent.mesh_health(overlapping, uv_map="UVMap")["uv"]["overlapping_faces"], 2)

    def test_missing_uv_map(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            _agent.mesh_health(self.mesh, uv_map="Nope")
        self.assertIn("Nope", str(ctx.exception))

    def test_report_wrapper_world_density(self) -> None:
        import agent

        base = agent.health.report(self.obj, texture_size=1024)["uv"]["texel_density"]["mean"]
        self.obj.scale = (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        scaled = agent.health.report(self.obj, texture_size=1024)
        self.assertAlmostEqual(scaled["uv"]["texel_density"]["mean"], base / 2.0, places=3)
        self.assertEqual(scaled["object"], self.obj.name)

    def test_density_under_uneven_scale(self) -> None:
        """The same as ``uv.texel_density`` measures, on a box whose faces are islands of their own."""
        import agent

        bpy.ops.mesh.primitive_cube_add()
        box = bpy.context.active_object
        assert box is not None and isinstance(box.data, bpy.types.Mesh)
        layer = box.data.uv_layers.active
        assert layer is not None
        for face in box.data.polygons:
            for k, loop in enumerate(face.loop_indices):
                layer.uv[loop].vector = (face.index / 8 + (k in (1, 2)) / 10, (k in (2, 3)) / 10)
        box.scale, box.rotation_euler = (1.0, 2.0, 5.0), (0.3, 0.7, 1.1)
        bpy.context.view_layer.update()
        found = agent.health.report(box, texture_size=1024)["uv"]
        expected = agent.uv.texel_density(box, 1024)
        self.assertEqual(found["islands"], 6)
        for key in ("min", "max", "mean", "stdev"):
            self.assertAlmostEqual(found["texel_density"][key], expected[key], places=2)
        self.assertGreater(found["area_distortion"]["max"], 1.0)

    def test_report_leaves_out_toon_outline(self) -> None:
        """toon.setup's outline shell is a render effect, not the mesh: it doubled the faces and
        made false self-intersections (Phase B review Ib)."""
        import agent

        plain = agent.health.report(self.obj)
        _ = agent.toon.setup(self.obj, base_color=(0.5, 0.5, 0.5, 1.0), outline_width=0.01)
        toon = agent.health.report(self.obj)
        for key in ("verts", "faces", "islands", "non_manifold_edges", "inconsistent_winding_edges"):
            self.assertEqual(toon[key], plain[key], key)
        self.assertEqual(toon["self_intersections"]["pairs"], 0)
        self.assertEqual(toon["uv"]["overlapping_faces"], plain["uv"]["overlapping_faces"])
        modifier = agent.toon.outline_modifier(self.obj)
        assert modifier is not None
        self.assertTrue(modifier.show_viewport, "the outline is shown again")


class MeshHealthSpeedTest(unittest.TestCase):
    def test_two_million_triangles(self) -> None:
        def build(bm: BMesh) -> None:
            bmesh.ops.create_grid(bm, x_segments=1000, y_segments=1000, size=1.0)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])

        mesh = mesh_from_bmesh("big", build)
        self.assertGreaterEqual(len(mesh.polygons), 1_990_000)
        start = time.perf_counter()
        r = _agent.mesh_health(mesh)
        elapsed = time.perf_counter() - start
        self.assertEqual(r["self_intersections"]["pairs"], 0)
        self.assertLess(elapsed, 5.0, f"{elapsed:.2f} s")

