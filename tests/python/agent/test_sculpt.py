# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest builds fixtures in setUp(), not __init__, so instance attributes set there are expected:
# pyright: reportUninitializedInstanceVariable=false

"""Headless sculpt strokes, sculpt layers (shape keys), stroke helpers."""

import itertools
import math
import time
import unittest
from typing import override

import agent
import bpy
import mathutils
import numpy as np
import numpy.typing as npt

Positions = npt.NDArray[np.float64]


def active_mesh_object() -> tuple[bpy.types.Object, bpy.types.Mesh]:
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    return obj, obj.data


def add_sphere() -> tuple[bpy.types.Object, bpy.types.Mesh]:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0)
    return active_mesh_object()


def positions(mesh: bpy.types.Mesh) -> Positions:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def evaluated_positions(obj: bpy.types.Object) -> Positions:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    depsgraph.update()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        return positions(mesh)
    finally:
        evaluated.to_mesh_clear()


def key_positions(key: bpy.types.ShapeKey) -> Positions:
    co = np.zeros(len(key.data) * 3, dtype=np.float64)
    key.data.foreach_get("co", co)
    return co.reshape(-1, 3)


class SculptStrokeTest(unittest.TestCase):
    obj: bpy.types.Object
    mesh: bpy.types.Mesh

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.obj, self.mesh = add_sphere()

    def pole(self) -> int:
        return int(np.argmax(positions(self.mesh)[:, 2]))

    def test_draw_moves_the_pole_outward_and_nothing_far_away(self) -> None:
        before = positions(self.mesh)
        pole = self.pole()
        result = agent.sculpt.stroke(self.obj, "DRAW", [(-0.1, 0.0, 1.0), (0.1, 0.0, 1.0)], 0.3)
        after = positions(self.mesh)
        self.assertGreaterEqual(result["dabs"], 3)
        self.assertGreater(result["verts_moved"], 0)
        self.assertGreater(after[pole, 2], before[pole, 2])
        lower = before[:, 2] < 0.0
        self.assertTrue(np.array_equal(after[lower], before[lower]))

    def test_invert_moves_inward(self) -> None:
        pole = self.pole()
        before = positions(self.mesh)[pole, 2]
        _ = agent.sculpt.stroke(self.obj, "DRAW", [(0.0, 0.0, 1.0)], 0.3, invert=True)
        self.assertLess(positions(self.mesh)[pole, 2], before)

    def test_smooth_reduces_noise(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=40, y_subdivisions=40, size=2.0)
        obj, mesh = active_mesh_object()
        co = positions(mesh)
        co[:, 2] = np.random.default_rng(7).uniform(-0.02, 0.02, len(co))
        mesh.vertices.foreach_set("co", co.ravel())
        mesh.update()
        centre = np.linalg.norm(co[:, :2], axis=1) < 0.25

        def noise() -> float:
            z = positions(mesh)[centre, 2]
            return float(np.mean(np.abs(z - z.mean())))

        before = noise()
        _ = agent.sculpt.stroke(obj, "SMOOTH", [(-0.3, 0.0, 0.0), (0.3, 0.0, 0.0)], 0.5, strength=1.0)
        self.assertLess(noise(), before * 0.6)

    def test_grab_lifts_the_pole(self) -> None:
        pole = self.pole()
        before = positions(self.mesh)[pole, 2]
        _ = agent.sculpt.stroke(self.obj, "GRAB", [(0.0, 0.0, 1.0), (0.0, 0.0, 1.5)], 0.3, strength=1.0)
        self.assertAlmostEqual(positions(self.mesh)[pole, 2] - before, 0.5, delta=0.05)

    def test_grab_on_the_mirror_plane_moves_once(self) -> None:
        pole = self.pole()
        before = positions(self.mesh)[pole]
        _ = agent.sculpt.stroke(self.obj, "GRAB", [(0.0, 0.0, 1.0), (0.0, 0.0, 1.5)], 0.3,
                                strength=1.0, symmetry="X")
        after = positions(self.mesh)[pole]
        self.assertAlmostEqual(after[2] - before[2], 0.5, delta=0.05)
        self.assertAlmostEqual(after[0], before[0], delta=1e-5)

    def test_tiny_radius_on_a_long_stroke_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            _ = agent.sculpt.stroke(self.obj, "DRAW", [(0.0, 0.0, 1.0), (1e30, 0.0, 1.0)], 1e-20)

    def test_symmetry_x_mirrors_the_displacement(self) -> None:
        before = positions(self.mesh)
        point = (0.5, 0.0, math.sqrt(0.75))
        _ = agent.sculpt.stroke(self.obj, "DRAW", [point], 0.25, symmetry="X")
        moved = positions(self.mesh) - before
        tree = mathutils.kdtree.KDTree(len(before))
        for i, co in enumerate(before):
            tree.insert(co, i)
        tree.balance()
        checked = 0
        for i in np.nonzero(np.abs(moved).sum(axis=1) > 1e-6)[0]:
            x, y, z = before[i]
            _co, j, dist = tree.find((-x, y, z))
            assert dist is not None and j is not None
            self.assertLess(dist, 1e-5)
            mirrored = moved[j] * np.array([-1.0, 1.0, 1.0])
            self.assertTrue(np.allclose(moved[i], mirrored, atol=1e-5), (i, j))
            checked += 1
        self.assertGreater(checked, 10)
        self.assertTrue(np.any(moved[before[:, 0] < -0.3] != 0.0), "the mirrored side moved")

    def test_mask_protects_vertices(self) -> None:
        before = positions(self.mesh)
        _ = agent.sculpt.stroke(self.obj, "MASK", [(0.0, 0.0, 1.0)], 0.5, strength=1.0,
                                falloff="CONSTANT")
        mask = self.mesh.attributes.get(".sculpt_mask")
        self.assertIsNotNone(mask)
        result = agent.sculpt.stroke(self.obj, "DRAW", [(0.0, 0.0, 1.0)], 0.3)
        self.assertEqual(result["verts_moved"], 0)
        self.assertTrue(np.array_equal(positions(self.mesh), before))

    def test_world_space_on_a_rotated_scaled_object(self) -> None:
        self.obj.rotation_euler = (0.0, 0.0, math.radians(90.0))
        self.obj.scale = (2.0, 1.0, 1.0)
        bpy.context.view_layer.update()
        matrix = self.obj.matrix_world.copy()
        local = positions(self.mesh)
        world = np.array([matrix @ mathutils.Vector(co) for co in local])
        # A vertex on the equator; after the rotation its local +X axis points along world +Y.
        target = int(np.argmin(np.linalg.norm(local - np.array([1.0, 0.0, 0.0]), axis=1)))
        _ = agent.sculpt.stroke(self.obj, "DRAW", [tuple(world[target])], 0.15)
        after = np.array([matrix @ mathutils.Vector(co) for co in positions(self.mesh)])
        moved = np.linalg.norm(after - world, axis=1)
        self.assertEqual(int(np.argmax(moved)), target)

    def test_unknown_brush_names_the_valid_ones(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            _ = agent.sculpt.stroke(self.obj, "DRAWW", [(0.0, 0.0, 1.0)], 0.3)
        self.assertIn("DRAW", str(ctx.exception))

    def test_mesh_without_faces_is_refused(self) -> None:
        mesh = bpy.data.meshes.new("points")
        mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], [(0, 1)], [])
        obj = bpy.data.objects.new("points", mesh)
        bpy.context.scene.collection.objects.link(obj)
        with self.assertRaises(ValueError) as ctx:
            _ = agent.sculpt.stroke(obj, "DRAW", [(0.0, 0.0, 0.0)], 0.3)
        self.assertIn("faces", str(ctx.exception))


class SculptLayerTest(unittest.TestCase):
    obj: bpy.types.Object
    mesh: bpy.types.Mesh

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0)
        self.obj, self.mesh = active_mesh_object()

    def test_layer_creates_basis_and_a_relative_key(self) -> None:
        key = agent.sculpt.layer(self.obj, "Bulge")
        keys = self.mesh.shape_keys
        assert keys is not None
        self.assertEqual([k.name for k in keys.key_blocks], ["Basis", "Bulge"])
        self.assertEqual(key.relative_key.name, "Basis")
        self.assertEqual(key.value, 1.0)
        self.assertEqual(agent.sculpt.layer(self.obj, "Bulge").name, "Bulge")

    def test_stroke_on_a_layer_keeps_the_basis(self) -> None:
        basis_before = positions(self.mesh)
        key = agent.sculpt.layer(self.obj, "Bulge")
        result = agent.sculpt.stroke(self.obj, "DRAW", [(0.0, 0.0, 1.0)], 0.3, layer_key="Bulge")
        self.assertEqual(result["target"], "Bulge")
        keys = self.mesh.shape_keys
        assert keys is not None
        basis = keys.key_blocks["Basis"]
        self.assertTrue(np.array_equal(key_positions(basis), basis_before))
        self.assertTrue(np.array_equal(positions(self.mesh), basis_before))
        self.assertFalse(np.array_equal(key_positions(key), basis_before))
        self.assertFalse(np.allclose(evaluated_positions(self.obj), basis_before))
        key.value = 0.0
        self.assertTrue(np.allclose(evaluated_positions(self.obj), basis_before, atol=1e-6))

    def test_existing_keys_without_layer_key_change_the_evaluated_mesh(self) -> None:
        before = positions(self.mesh)
        _ = self.obj.shape_key_add(name="Basis", from_mix=False)
        self.obj.active_shape_key_index = 0
        result = agent.sculpt.stroke(self.obj, "DRAW", [(0.0, 0.0, 1.0)], 0.3)
        self.assertEqual(result["target"], "Basis")
        evaluated = evaluated_positions(self.obj)
        self.assertFalse(np.allclose(evaluated, before))
        # The basis key and the mesh positions stay in sync.
        self.assertTrue(np.allclose(positions(self.mesh), evaluated, atol=1e-6))

    def test_basis_edit_carries_dependent_keys_along(self) -> None:
        _ = self.obj.shape_key_add(name="Basis", from_mix=False)
        smile = self.obj.shape_key_add(name="Smile", from_mix=False)
        offset_before = key_positions(smile) - positions(self.mesh)
        self.obj.active_shape_key_index = 0
        _ = agent.sculpt.stroke(self.obj, "DRAW", [(0.0, 0.0, 1.0)], 0.3)
        offset_after = key_positions(smile) - positions(self.mesh)
        self.assertTrue(np.allclose(offset_after, offset_before, atol=1e-6))

    def test_unknown_layer_key(self) -> None:
        _ = agent.sculpt.layer(self.obj, "Bulge")
        with self.assertRaises(ValueError) as ctx:
            _ = agent.sculpt.stroke(self.obj, "DRAW", [(0.0, 0.0, 1.0)], 0.3, layer_key="Bulg")
        self.assertIn("Bulge", str(ctx.exception))


class SculptHelperTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_curve_points_are_even_and_in_world_space(self) -> None:
        bpy.ops.curve.primitive_bezier_curve_add(location=(0.0, 0.0, 2.0))
        curve = bpy.context.active_object
        assert curve is not None
        points = agent.sculpt.curve_points(curve, resolution=16)
        self.assertEqual(len(points), 16)
        self.assertTrue(all(abs(p.z - 2.0) < 1e-5 for p in points))
        gaps = [(b - a).length for a, b in itertools.pairwise(points)]
        self.assertLess(max(gaps) / min(gaps), 1.1)

    def test_curve_points_of_a_closed_curve_close(self) -> None:
        bpy.ops.curve.primitive_bezier_circle_add(radius=1.0)
        circle = bpy.context.active_object
        assert circle is not None
        points = agent.sculpt.curve_points(circle, resolution=33)
        self.assertLess((points[0] - points[-1]).length, 1e-5)
        gaps = [(b - a).length for a, b in itertools.pairwise(points)]
        self.assertLess(max(gaps) / min(gaps), 1.1)
        self.assertAlmostEqual(sum(gaps), 2 * math.pi, delta=0.02)

    def test_remesh(self) -> None:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0)
        obj, mesh = active_mesh_object()
        before = len(mesh.vertices)
        agent.sculpt.remesh(obj, 0.05)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertNotEqual(len(mesh.vertices), before)
        report = agent.health.report(obj, check_uv=False, self_intersections=False)
        self.assertEqual(report["boundary_edges"], 0)


class SculptPerformanceTest(unittest.TestCase):
    def test_half_million_vertices_fifty_dabs(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=707, y_subdivisions=707, size=2.0)
        obj, mesh = active_mesh_object()
        self.assertGreater(len(mesh.vertices), 490_000)
        start = time.perf_counter()
        result = agent.sculpt.stroke(obj, "DRAW", [(-0.49, 0.0, 0.0), (0.49, 0.0, 0.0)], 0.1)
        elapsed = time.perf_counter() - start
        self.assertEqual(result["dabs"], 50)
        self.assertLess(elapsed, 2.0)
