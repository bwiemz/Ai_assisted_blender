# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# ./blender.bin --background --python tests/python/bl_pyapi_foreach_mesh.py -- --verbose
"""
`foreach_get` and `foreach_set` of mesh elements and shape keys, which go through whole arrays,
against the same properties one element at a time.
"""

import array
import unittest

import bpy
import numpy as np

# Collection, property, number of values for each item (none: as many as it has).
READ = (
    ("vertices", "co", 3),
    ("vertices", "normal", 3),
    ("vertices", "select", 1),
    ("vertices", "hide", 1),
    ("edges", "vertices", 2),
    ("edges", "use_seam", 1),
    ("edges", "use_edge_sharp", 1),
    ("edges", "select", 1),
    ("edges", "hide", 1),
    ("loops", "vertex_index", 1),
    ("loops", "edge_index", 1),
    ("loops", "normal", 3),
    ("polygons", "loop_start", 1),
    ("polygons", "loop_total", 1),
    ("polygons", "vertices", None),
    ("polygons", "material_index", 1),
    ("polygons", "use_smooth", 1),
    ("polygons", "select", 1),
    ("polygons", "hide", 1),
    ("polygons", "normal", 3),
    ("polygons", "center", 3),
    ("polygons", "area", 1),
    ("loop_triangles", "loops", 3),
    ("loop_triangles", "polygon_index", 1),
    ("loop_triangles", "vertices", 3),
    ("loop_triangles", "area", 1),
)
WRITE = (
    ("vertices", "co", 3),
    ("vertices", "select", 1),
    ("edges", "use_seam", 1),
    ("edges", "use_edge_sharp", 1),
    ("edges", "select", 1),
    ("polygons", "material_index", 1),
    ("polygons", "use_smooth", 1),
    ("polygons", "select", 1),
)
INTEGERS = {"vertices", "vertex_index", "edge_index", "loop_start", "loop_total", "loops",
            "polygon_index", "material_index"}
BOOLEANS = {"select", "hide", "use_seam", "use_edge_sharp", "use_smooth"}


def types_for(name):
    if name in BOOLEANS:
        return np.bool_, np.int32, np.int64, np.uint8, np.float32, np.float64
    if name in INTEGERS:
        return np.int32, np.int64, np.uint32, np.float32, np.float64
    return np.float32, np.float64


def new_mesh(*, plain=False):
    """A grid with an n-gon and a triangle, so that faces have all sizes, and mixed settings."""
    size = 6
    points = [(x, y, 0.3 * ((x * y) % 3)) for y in range(size) for x in range(size)]
    faces = [
        (x + y * size, x + 1 + y * size, x + 1 + (y + 1) * size, x + (y + 1) * size)
        for y in range(size - 1) for x in range(size - 1) if (x, y) not in {(0, 0), (1, 0), (4, 4)}
    ]
    faces += [(0, 1, 2, 8, 7, 6), (28, 29, 35)]
    mesh = bpy.data.meshes.new("Mesh")
    mesh.from_pydata(points, [], faces)
    if not plain:
        for i, vertex in enumerate(mesh.vertices):
            vertex.select, vertex.hide = i % 3 == 0, i % 5 == 0
        for i, edge in enumerate(mesh.edges):
            edge.use_seam, edge.use_edge_sharp = i % 4 == 0, i % 7 == 0
            edge.select, edge.hide = i % 2 == 0, i % 9 == 0
        for i, face in enumerate(mesh.polygons):
            face.material_index, face.use_smooth = i % 4, i % 3 != 0
            face.select, face.hide = i % 2 == 0, i % 6 == 0
    mesh.calc_loop_triangles()
    return mesh


def one_by_one(collection, name):
    values = []
    for item in collection:
        value = getattr(item, name)
        values.extend(value if hasattr(value, "__len__") else (value,))
    return np.array(values)


class TestForeachMesh(unittest.TestCase):

    def tearDown(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_get(self):
        for plain in (False, True):  # Without the attributes, which then have their default.
            mesh = new_mesh(plain=plain)
            for elements, name, _size in READ:
                collection = getattr(mesh, elements)
                expected = one_by_one(collection, name)
                for dtype in types_for(name):
                    with self.subTest(elements=elements, name=name, dtype=dtype, plain=plain):
                        found = np.full(len(expected), 7, dtype)
                        collection.foreach_get(name, found)
                        np.testing.assert_array_equal(found, expected.astype(dtype))
                with self.subTest(elements=elements, name=name, sequence=True, plain=plain):
                    listed = [0] * len(expected)
                    collection.foreach_get(name, listed)
                    np.testing.assert_array_equal(listed, expected)
                    doubles = array.array("d", listed)
                    collection.foreach_get(name, doubles)
                    np.testing.assert_array_equal(doubles, expected)

    def test_set(self):
        rng = np.random.default_rng(0)
        for plain in (False, True):
            for elements, name, size in WRITE:
                for dtype in types_for(name):
                    with self.subTest(elements=elements, name=name, dtype=dtype, plain=plain):
                        by_array, by_item = new_mesh(plain=plain), new_mesh(plain=plain)
                        items = getattr(by_item, elements)
                        shape = len(items) * size
                        if name in BOOLEANS:
                            values = rng.integers(0, 2, shape).astype(dtype)
                        elif name in INTEGERS:
                            values = rng.integers(0, 9, shape).astype(dtype)
                        else:
                            values = rng.normal(0.0, 1.0, shape).astype(dtype)
                        if name in INTEGERS | BOOLEANS and np.issubdtype(dtype, np.floating):
                            with self.assertRaises(TypeError):
                                getattr(by_array, elements).foreach_set(name, values)
                            continue
                        getattr(by_array, elements).foreach_set(name, values)
                        kind = bool if name in BOOLEANS else int if name in INTEGERS else float
                        for item, value in zip(items, values.reshape(-1, size)):
                            setattr(item, name, [kind(v) for v in value] if size > 1 else kind(value[0]))
                        self.assertEqual(sorted(a.name for a in by_array.attributes),
                                         sorted(a.name for a in by_item.attributes))
                        for checked, checked_name, _size in READ:
                            np.testing.assert_array_equal(
                                one_by_one(getattr(by_array, checked), checked_name),
                                one_by_one(getattr(by_item, checked), checked_name),
                                err_msg="{:s}.{:s}".format(checked, checked_name))

    def test_normals_follow_positions(self):
        mesh = new_mesh()
        normals = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("normal", normals)
        positions = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", positions)
        turned = positions.reshape(-1, 3)[:, (2, 0, 1)]
        mesh.vertices.foreach_set("co", turned.ravel())
        found = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("normal", found)
        np.testing.assert_allclose(
            found.reshape(-1, 3), normals.reshape(-1, 3)[:, (2, 0, 1)], atol=1e-6)

    def test_negative_material(self):
        mesh = new_mesh()
        mesh.polygons.foreach_set("material_index", np.full(len(mesh.polygons), -3))
        self.assertEqual({face.material_index for face in mesh.polygons}, {0})

    def test_wrong_length(self):
        mesh = new_mesh()
        before = one_by_one(mesh.vertices, "co")
        for dtype in (np.float32, np.float64):
            with self.assertRaises((RuntimeError, TypeError)):
                mesh.vertices.foreach_get("co", np.zeros(len(before) - 1, dtype))
        np.testing.assert_array_equal(one_by_one(mesh.vertices, "co"), before)

    def test_out_of_range(self):
        mesh = new_mesh()
        values = np.zeros(len(mesh.polygons), np.int64)
        values[1] = 2 ** 40
        with self.assertRaises((OverflowError, TypeError)):
            mesh.polygons.foreach_set("material_index", values)

    def test_unknown_property(self):
        mesh = new_mesh()
        with self.assertRaises(AttributeError):
            mesh.vertices.foreach_get("nothing", np.zeros(3))
        mesh = bpy.data.meshes.new("Empty")
        mesh.vertices.foreach_get("co", np.zeros(0))

    def test_copies_stay_as_they_are(self):
        mesh = new_mesh()
        other = mesh.copy()
        before = one_by_one(mesh.vertices, "co")
        other.vertices.foreach_set("co", np.arange(len(before), dtype=np.float32))
        other.edges.foreach_set("use_seam", np.ones(len(other.edges), np.bool_))
        np.testing.assert_array_equal(one_by_one(mesh.vertices, "co"), before)
        self.assertFalse(all(edge.use_seam for edge in mesh.edges))

    def test_shape_keys_and_uvs(self):
        mesh = new_mesh()
        ob = bpy.data.objects.new("Object", mesh)
        ob.shape_key_add(name="Basis")
        key = ob.shape_key_add(name="Key")
        uvs = mesh.uv_layers.new(name="UVMap")
        rng = np.random.default_rng(1)
        for collection, name, size in ((key.data, "co", 3), (key.points, "co", 3),
                                       (uvs.data, "uv", 2), (uvs.uv, "vector", 2)):
            for dtype in (np.float32, np.float64):
                with self.subTest(name=name, dtype=dtype):
                    values = rng.normal(0.0, 1.0, len(collection) * size).astype(dtype)
                    collection.foreach_set(name, values)
                    expected = one_by_one(collection, name)
                    np.testing.assert_array_equal(expected, values.astype(np.float32))
                    found = np.empty(len(values), dtype)
                    collection.foreach_get(name, found)
                    np.testing.assert_array_equal(found, expected)

    def test_curve_shape_key(self):
        curve = bpy.data.curves.new("Curve", "CURVE")
        curve.splines.new("BEZIER").bezier_points.add(2)
        curve.splines.new("POLY").points.add(3)
        ob = bpy.data.objects.new("Object", curve)
        ob.shape_key_add(name="Basis")
        key = ob.shape_key_add(name="Key")
        for i, point in enumerate(key.data):
            point.co = (i, 2.0 * i, -i)
        found = np.empty(len(key.data) * 3)
        key.data.foreach_get("co", found)
        np.testing.assert_array_equal(found, one_by_one(key.data, "co"))


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
