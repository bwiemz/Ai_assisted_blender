# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportUninitializedInstanceVariable=false

"""The native nearest-point lookup (``agent._nearest``) against ``mathutils``' BVH tree."""

import math
import unittest
from typing import cast, override

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from agent._nearest import Surface, barycentric
from mathutils.bvhtree import BVHTree


def bumpy() -> bpy.types.Mesh:
    """A sphere of quads and triangles with uneven vertices."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16)
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    mesh = obj.data
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co += np.random.default_rng(1).normal(size=len(co)).astype(np.float32) * 0.03
    mesh.vertices.foreach_set("co", co)
    mesh.update()
    return mesh


class NearestTest(unittest.TestCase):
    surface: Surface
    tree: BVHTree
    points: npt.NDArray[np.float64]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.surface = Surface.of(bumpy())
        self.tree = BVHTree.FromPolygons(self.surface.positions.tolist(), self.surface.triangles.tolist(),
                                         all_triangles=True)
        self.points = np.random.default_rng(2).normal(size=(2000, 3))

    def test_same_as_mathutils(self) -> None:
        hits = self.surface.nearest(self.points)
        for k, point in enumerate(self.points.tolist()):
            location, _normal, index, distance = self.tree.find_nearest(point)
            assert location is not None and index is not None and distance is not None
            self.assertEqual(int(hits.triangle[k]), index)
            self.assertEqual(hits.location[k].tolist(), list(location[:]))
            self.assertAlmostEqual(float(hits.distance[k]), distance, places=6)

    def test_reach(self) -> None:
        every, near = self.surface.nearest(self.points), self.surface.nearest(self.points, reach=0.25)
        within = every.distance < 0.25
        self.assertTrue(within.any() and not within.all())
        np.testing.assert_array_equal(near.triangle, np.where(within, every.triangle, -1))
        np.testing.assert_array_equal(near.location[~within], self.points[~within].astype(np.float32))
        self.assertTrue(np.isinf(near.distance[~within]).all())

    def test_ways(self) -> None:
        points = self.points[:200]
        ways = np.random.default_rng(3).normal(size=points.shape)
        hits = self.surface.nearest(points, ways=ways)
        for k, (point, way) in enumerate(zip(points.tolist(), ways.tolist(), strict=True)):
            facing = [distance for _location, normal, _index, distance in self.tree.find_nearest_range(point, 10.0)
                      if normal.dot(way) >= 0.0]
            self.assertAlmostEqual(float(hits.distance[k]), min(facing), places=5)

    def test_rays(self) -> None:
        ways = np.random.default_rng(4).normal(size=self.points.shape)
        for reach in (math.inf, 0.8):
            triangles, distances = self.surface.cast(self.points, ways, reach=reach)
            self.assertTrue((triangles >= 0).any() and (triangles < 0).any())
            for k, (point, way) in enumerate(zip(self.points.tolist(), ways.tolist(), strict=True)):
                _location, _normal, index, distance = self.tree.ray_cast(point, way, min(reach, 1.0e6))
                self.assertEqual(int(triangles[k]), -1 if index is None else index)
                self.assertAlmostEqual(float(distances[k]), math.inf if distance is None else distance, places=5)

    def test_weights_and_faces(self) -> None:
        hits = self.surface.nearest(self.points)
        corners, weights = self.surface.weights(hits)
        np.testing.assert_allclose(weights.sum(axis=1), 1.0)
        self.assertGreaterEqual(float(weights.min()), 0.0)
        there = np.einsum("ik,ikj->ij", weights, self.surface.positions[corners])
        np.testing.assert_allclose(there, hits.location, atol=1e-6)
        mesh = bpy.data.meshes[0]
        for triangle, face in zip(hits.triangle[:50].tolist(), self.surface.faces[hits.triangle[:50]].tolist(), strict=True):
            self.assertLessEqual(set(self.surface.triangles[triangle].tolist()), set(cast(list[int], list(mesh.polygons[face].vertices))))

    def test_flat_triangle(self) -> None:
        line = np.array([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]])
        np.testing.assert_array_equal(barycentric(np.array([[0.5, 0.0, 0.0]]), *line), [[1.0, 0.0, 0.0]])

    def test_refusals(self) -> None:
        good, tri = np.zeros(9, dtype=np.float32), np.array([0, 1, 2], dtype=np.int32)
        for positions, tris in ((good, np.array([0, 1, 3], dtype=np.int32)), (good, np.zeros(0, dtype=np.int32)),
                                (good[:8], tri), (np.full(9, math.nan, dtype=np.float32), tri)):
            with self.assertRaises(ValueError):
                _ = _agent.surface_tree(positions, tris)
        tree = _agent.surface_tree(good, tri)
        for points in (np.zeros(2, dtype=np.float32), np.full(3, math.inf, dtype=np.float32)):
            with self.assertRaises(ValueError):
                _ = _agent.surface_nearest(tree, points)
        with self.assertRaises(ValueError):
            _ = _agent.surface_nearest(tree, good, ways=good[:3])
        with self.assertRaises(ValueError):
            _ = _agent.surface_nearest(tree, good, reach=-1.0)
        with self.assertRaisesRegex(ValueError, "ray 1"):
            _ = _agent.surface_cast(tree, np.zeros(6, dtype=np.float32), np.array([1, 0, 0, 0, 0, 0], dtype=np.float32))
        with self.assertRaises(ValueError):
            _ = _agent.surface_cast(tree, good, good[:3])
        for ask in (lambda: _agent.surface_nearest(object(), good), lambda: _agent.surface_cast(object(), good, good)):
            with self.assertRaises(TypeError):
                _ = ask()


if __name__ == "__main__":
    unittest.main()
