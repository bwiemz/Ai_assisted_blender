# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# ./blender.bin --background --python tests/python/bl_pyapi_mesh_from_object.py -- --verbose
"""
`BlendDataMeshes.new_from_object` and `Object.to_mesh` with all data layers preserved: they take the
mesh the object was already evaluated to where that has them all.
"""

import unittest

import bpy
import numpy as np


def values(mesh):
    """Every attribute's values, the weights, and the corners' normals."""
    found = {}
    for attribute in mesh.attributes:
        name, size = {
            "FLOAT": ("value", 1), "INT": ("value", 1), "BOOLEAN": ("value", 1), "FLOAT2": ("vector", 2),
            "FLOAT_VECTOR": ("vector", 3), "BYTE_COLOR": ("color", 4), "FLOAT_COLOR": ("color", 4),
            "INT32_2D": ("value", 2), "INT16_2D": ("value", 2),
        }[attribute.data_type]
        array = np.zeros(len(attribute.data) * size)
        attribute.data.foreach_get(name, array)
        found[attribute.name] = array
    found["weights"] = np.array([(i, g.group, g.weight) for i, v in enumerate(mesh.vertices) for g in v.groups])
    normals = np.zeros(len(mesh.loops) * 3)
    mesh.corner_normals.foreach_get("vector", normals)
    found["normals"] = normals
    return found


class TestMeshFromObject(unittest.TestCase):

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_monkey_add()
        self.ob = bpy.context.object
        mesh = self.ob.data
        mesh.attributes.new("mine", "FLOAT", "POINT").data.foreach_set(
            "value", np.arange(len(mesh.vertices), dtype=np.float32))
        mesh.color_attributes.new("Color", "BYTE_COLOR", "CORNER")
        self.ob.vertex_groups.new(name="Group").add(range(0, 300, 2), 0.4, 'REPLACE')

    def copies(self):
        """The evaluated mesh copied as it is, and with all layers."""
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = self.ob.evaluated_get(depsgraph)
        return [bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=keep, depsgraph=depsgraph)
                for keep in (False, True)]

    def assertSame(self, a, b):
        a, b = values(a), values(b)
        self.assertEqual(sorted(a), sorted(b))
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)

    def test_modifiers(self):
        for kinds in ((), ('SUBSURF',), ('DECIMATE',), ('MIRROR', 'SOLIDIFY'), ('SIMPLE_DEFORM',)):
            with self.subTest(kinds=kinds):
                self.ob.modifiers.clear()
                for kind in kinds:
                    self.ob.modifiers.new(kind, kind)
                if kinds == ('DECIMATE',):
                    self.ob.modifiers[0].ratio = 0.4
                plain, full = self.copies()
                self.assertSame(plain, full)
                self.assertIn("mine", full.attributes)
                self.assertIn("Color", full.attributes)
                self.assertTrue(any(vertex.groups for vertex in full.vertices))

    def test_after_a_change(self):
        """Never what the modifiers made before a change."""
        modifier = self.ob.modifiers.new("Subdivision", 'SUBSURF')
        modifier.levels = 1
        _plain, before = self.copies()
        modifier.levels = 2
        _plain, after = self.copies()
        self.assertGreater(len(after.vertices), 3 * len(before.vertices))
        self.ob.data.vertices[0].co.x += 5.0
        self.ob.data.update()
        _plain, moved = self.copies()
        self.assertGreater(max(v.co.x for v in moved.vertices), max(v.co.x for v in after.vertices) + 1.0)

    def test_copy_is_its_own(self):
        """Changing the copy leaves the evaluated mesh alone."""
        self.ob.modifiers.new("Subdivision", 'SUBSURF')
        _plain, full = self.copies()
        full.vertices.foreach_set("co", np.zeros(len(full.vertices) * 3, np.float32))
        evaluated = self.ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        self.assertGreater(max(abs(v.co.x) for v in evaluated.vertices), 0.5)

    def test_shape_keys(self):
        """The mix of the keys, which only deforming modifiers keep in the evaluated mesh."""
        self.ob.shape_key_add(name="Basis")
        key = self.ob.shape_key_add(name="Key")
        key.points[0].co.x += 4.0
        key.value = 0.5
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = self.ob.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        self.assertAlmostEqual(mesh.vertices[0].co.x, self.ob.data.vertices[0].co.x + 2.0, places=5)
        self.assertIsNotNone(mesh.shape_keys)
        evaluated.to_mesh_clear()
        self.ob.modifiers.new("Subdivision", 'SUBSURF')
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = self.ob.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        self.assertGreater(len(mesh.vertices), len(self.ob.data.vertices))
        self.assertIsNone(mesh.shape_keys)
        evaluated.to_mesh_clear()

    def test_edit_mode(self):
        """In Edit Mode, the mesh as it was before entering it."""
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.subdivide()
        _plain, full = self.copies()
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertLess(len(full.vertices), len(self.ob.data.vertices))

    def test_object_material(self):
        slot = self.ob.data.materials.append(bpy.data.materials.new("Mesh")) or self.ob.material_slots[0]
        slot.link = 'OBJECT'
        slot.material = bpy.data.materials.new("Object")
        _plain, full = self.copies()
        self.assertEqual([material.name for material in full.materials], ["Object"])


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
