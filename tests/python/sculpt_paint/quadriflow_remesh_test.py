# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later
"""
blender -b --factory-startup --python tests/python/sculpt_paint/quadriflow_remesh_test.py -- --verbose
"""

__all__ = (
    "main",
)

import math
import unittest

import bmesh
import bpy
from mathutils import Matrix, Vector, kdtree

# The source is a unit sphere, so a loop around one of its great circles is this long.
GREAT_CIRCLE = 2.0 * math.pi
TARGET_FACES = 1500


def add_sphere_with_seam_loops(normals):
    """
    An icosphere cut by the planes through its center with the given normals, the cuts marked as
    seams. The icosphere's edges follow no plane, so a remesh only finds these loops by following
    the seams.
    """
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0)
    for normal in normals:
        bmesh.ops.bisect_plane(
            bm,
            geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
            plane_co=(0.0, 0.0, 0.0),
            plane_no=normal,
            dist=1e-6,
        )
        for edge in bm.edges:
            if all(abs(vert.co.dot(normal)) < 1e-5 for vert in edge.verts):
                edge.seam = True
    # Bisecting leaves triangles and quads; QuadriFlow only needs a manifold surface.
    mesh = bpy.data.meshes.new("Sphere")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Sphere", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


def length_along_plane(mesh, normal):
    """The total length of the edges lying in the plane through the origin with this normal."""
    tolerance = 0.02
    length = 0.0
    for edge in mesh.edges:
        a, b = (mesh.vertices[i].co for i in edge.vertices)
        if abs(a.dot(normal)) < tolerance and abs(b.dot(normal)) < tolerance:
            length += (b - a).length
    return length


def tilted(degrees, axis):
    return (Matrix.Rotation(math.radians(degrees), 3, axis) @ Vector((0.0, 0.0, 1.0))).normalized()


class QuadriFlowSeamGuidesTest(unittest.TestCase):

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def remesh(self, obj, **kwargs):
        result = bpy.ops.object.quadriflow_remesh(target_faces=TARGET_FACES, seed=0, **kwargs)
        self.assertEqual(result, {'FINISHED'})
        mesh = obj.data
        self.assertTrue(all(len(face.vertices) == 4 for face in mesh.polygons))
        return mesh

    def test_edge_loop_follows_seams(self):
        normal = tilted(25.0, 'X')
        obj = add_sphere_with_seam_loops([normal])
        mesh = self.remesh(obj, use_mesh_symmetry=False, use_seam_guides=True)
        self.assertGreater(length_along_plane(mesh, normal), 0.8 * GREAT_CIRCLE)

    def test_seams_are_ignored_by_default(self):
        normal = tilted(25.0, 'X')
        obj = add_sphere_with_seam_loops([normal])
        mesh = self.remesh(obj, use_mesh_symmetry=False)
        self.assertLess(length_along_plane(mesh, normal), 0.5 * GREAT_CIRCLE)

    def test_crossing_seams(self):
        normals = [tilted(25.0, 'X'), tilted(80.0, 'Y')]
        obj = add_sphere_with_seam_loops(normals)
        mesh = self.remesh(obj, use_mesh_symmetry=False, use_seam_guides=True)
        for normal in normals:
            self.assertGreater(length_along_plane(mesh, normal), 0.8 * GREAT_CIRCLE)

    def test_seams_with_mesh_symmetry(self):
        # Tilted around X, the loop is symmetric in X, so it survives the bisect and mirror.
        normal = tilted(25.0, 'X')
        obj = add_sphere_with_seam_loops([normal])
        obj.data.use_mirror_x = True
        mesh = self.remesh(obj, use_mesh_symmetry=True, use_seam_guides=True)
        self.assertGreater(length_along_plane(mesh, normal), 0.8 * GREAT_CIRCLE)
        # The result is mirrored: every vertex has a counterpart on the other side.
        tree = kdtree.KDTree(len(mesh.vertices))
        for vert in mesh.vertices:
            tree.insert(vert.co, vert.index)
        tree.balance()
        for vert in mesh.vertices:
            _co, _index, distance = tree.find(Vector((-vert.co.x, vert.co.y, vert.co.z)))
            self.assertLess(distance, 1e-4)


def main():
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()


if __name__ == "__main__":
    main()
