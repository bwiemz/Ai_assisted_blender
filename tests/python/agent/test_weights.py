# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportUninitializedInstanceVariable=false

"""Vertex weights read and written as arrays (``agent._weights``) against Blender's own API."""

import unittest
from typing import override

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from agent import _weights


def slow(obj: bpy.types.Object) -> npt.NDArray[np.float64]:
    """Every weight, vertices by groups, NaN where a vertex is not in a group: one at a time."""
    assert isinstance(obj.data, bpy.types.Mesh)
    out = np.full((len(obj.data.vertices), len(obj.vertex_groups)), np.nan)
    for vertex in obj.data.vertices:
        for element in vertex.groups:
            out[vertex.index, element.group] = element.weight
    return out


class WeightsTest(unittest.TestCase):
    obj: bpy.types.Object
    mesh: bpy.types.Mesh

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=9)
        obj = bpy.context.active_object
        assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
        self.obj, self.mesh = obj, obj.data
        rng = np.random.default_rng(4)
        for name in ("arm", "face", "hand", "leg"):
            group = obj.vertex_groups.new(name=name)
            for vertex in np.flatnonzero(rng.random(len(self.mesh.vertices)) < 0.5).tolist():
                group.add([vertex], float(rng.random()), 'REPLACE')

    def test_read(self) -> None:
        expected = slow(self.obj)
        verts, groups, weights = _weights.sparse(self.mesh)
        self.assertEqual(len(verts), int((~np.isnan(expected)).sum()))
        np.testing.assert_array_equal(expected[verts, groups], weights)
        self.assertTrue((np.diff(verts) >= 0).all())
        for index in range(4):
            np.testing.assert_array_equal(_weights.of_group(self.mesh, index), np.nan_to_num(expected[:, index]))
        both = _weights.matrix(self.mesh, {0: 1, 2: 1, 3: 0}, 3)
        np.testing.assert_allclose(both, np.column_stack((np.nan_to_num(expected[:, 3]),
                                                          np.nansum(expected[:, [0, 2]], axis=1),
                                                          np.zeros(len(expected)))))

    def test_no_weights(self) -> None:
        mesh = bpy.data.meshes.new("bare")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        self.assertEqual([len(a) for a in _weights.sparse(mesh)], [0, 0, 0])
        np.testing.assert_array_equal(_weights.of_group(mesh, 3), np.zeros(3))
        empty = bpy.data.meshes.new("empty")
        self.assertEqual(_weights.matrix(empty, {0: 0}, 2).shape, (0, 2))

    def test_assign(self) -> None:
        before = slow(self.obj)
        rows = np.array([5, 2, 40], dtype=np.int64)
        new = np.array([[0.25, 0.0], [0.0, 1.0], [0.5, 0.5]])
        _weights.assign(self.obj, [self.obj.vertex_groups["hand"], self.obj.vertex_groups["arm"]], new, rows)
        after = slow(self.obj)
        expected = before.copy()
        expected[rows, 2] = [0.25, np.nan, 0.5]
        expected[rows, 0] = [np.nan, 1.0, 0.5]
        np.testing.assert_array_equal(after, expected)  # the other vertices and groups as they were
        # Through the API, too: nothing is there twice or left over.
        self.obj.vertex_groups["hand"].remove([5])
        self.assertTrue(np.isnan(slow(self.obj)[5, 2]))

    def test_assign_every_vertex_of_a_bare_mesh(self) -> None:
        mesh = bpy.data.meshes.new("bare")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new("bare", mesh)
        group = obj.vertex_groups.new(name="all")
        _weights.assign(obj, [group], np.array([[0.5], [0.0], [1.0]]))
        np.testing.assert_array_equal(slow(obj)[:, 0], [0.5, np.nan, 1.0])

    def test_shared_data_is_copied(self) -> None:
        copy = self.mesh.copy()
        assert copy is not None
        before = slow(self.obj)
        _weights.assign(self.obj, [self.obj.vertex_groups["face"]], np.ones((len(self.mesh.vertices), 1)))
        self.assertTrue((_weights.of_group(self.mesh, 1) == 1.0).all())
        np.testing.assert_array_equal(_weights.of_group(copy, 1), np.nan_to_num(before[:, 1]))

    def test_refusals(self) -> None:
        count = len(self.mesh.vertices)
        one, full = np.array([0], dtype=np.int32), np.ones(count, dtype=np.float32)
        for groups, weights, vertices in ((np.array([-1], dtype=np.int32), full, None), (one, full[1:], None),
                                          (np.array([0, 0], dtype=np.int32), np.ones(2 * count, dtype=np.float32), None),
                                          (one, np.full(count, np.nan, dtype=np.float32), None),
                                          (one, full[:1], np.array([count], dtype=np.int32)),
                                          (one, full[:2], np.array([1, 1], dtype=np.int32))):
            with self.assertRaises(ValueError):
                _agent.vertex_weights_assign(self.mesh, groups, weights, vertices=vertices)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            with self.assertRaisesRegex(ValueError, "edit mode"):
                _agent.vertex_weights_assign(self.mesh, one, full)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')


if __name__ == "__main__":
    unittest.main()
