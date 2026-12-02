# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest builds fixtures in setUp(), not __init__, so instance attributes set there are expected:
# pyright: reportUninitializedInstanceVariable=false

"""CPU raster views and multi-view contact sheets."""

import math
import os
import struct
import tempfile
import unittest
from typing import Any, override

import _agent
import agent
import bpy
import mathutils
import numpy as np

BACKGROUND = np.array([46, 46, 46, 255], dtype=np.uint8)


def add_cube(**kwargs: Any) -> tuple[bpy.types.Object, bpy.types.Mesh]:
    """Add a cube with ``primitive_cube_add`` and return the new object and its mesh."""
    bpy.ops.mesh.primitive_cube_add(**kwargs)
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    return obj, obj.data


class SnapshotTest(unittest.TestCase):
    cube: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.cube, _mesh = add_cube()

    def test_clay_front(self) -> None:
        px = agent.snapshot.view_pixels([self.cube], "front", "CLAY", size=64)
        self.assertEqual(px.shape, (64, 64, 4))
        self.assertFalse(np.array_equal(px[32, 32], BACKGROUND))
        self.assertTrue(np.array_equal(px[0, 0], BACKGROUND))

    def test_normal_front(self) -> None:
        px = agent.snapshot.view_pixels([self.cube], "front", "NORMAL", size=64)
        r, g, b = (int(v) for v in px[32, 32, :3])
        self.assertLessEqual(abs(r - 128), 3)
        self.assertLessEqual(g, 3)
        self.assertLessEqual(abs(b - 128), 3)

    def test_wire(self) -> None:
        plain = agent.snapshot.view_pixels([self.cube], "three_quarter", "CLAY", size=64)
        wired = agent.snapshot.view_pixels(
            [self.cube], "three_quarter", "CLAY", size=64, wire=True)
        darker = wired[:, :, :3].astype(int).sum(axis=2) < plain[:, :, :3].astype(int).sum(axis=2) - 30
        self.assertGreater(int(darker.sum()), 10)
        # Lines are blended, not opaque: shading stays visible underneath.
        self.assertFalse(np.any(np.all(wired[:, :, :3] == 0, axis=2)))

    def test_islands_differ_between_objects(self) -> None:
        other, _mesh = add_cube(location=(3.0, 0.0, 0.0))
        px = agent.snapshot.view_pixels([self.cube, other], "front", "ISLANDS", size=64)
        # Both cubes are island 0 of their own mesh; they must still get different colours.
        a = px[32, 12, :3].astype(int)
        b = px[32, 51, :3].astype(int)
        self.assertGreater(int(np.abs(a - b).max()), 40)

    def test_float_attribute_ramp(self) -> None:
        mesh = self.cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        attr = mesh.attributes.new("side", 'FLOAT', 'POINT')
        assert isinstance(attr, bpy.types.FloatAttribute)
        attr.data.foreach_set("value", [1.0 if v.co.x > 0 else 0.0 for v in mesh.vertices])
        # A subdivided cube so the ramp has room to vary across the front face.
        mod = self.cube.modifiers.new("sub", 'SUBSURF')
        assert isinstance(mod, bpy.types.SubsurfModifier)
        mod.levels = 3
        px = agent.snapshot.view_pixels([self.cube], "front", "ATTRIBUTE", size=64, attribute="side")
        # Subdivision shrinks the cube to about +-0.83, so sample well inside the silhouette.
        left, right = px[32, 22, :3].astype(int), px[32, 42, :3].astype(int)
        self.assertGreater(left[2], left[0])    # -X side: bluish
        self.assertGreater(right[0], right[2])  # +X side: reddish

    def test_view_matrices_frame_a_box_as_view_pixels_frames_objects(self) -> None:
        self.cube.location = (2.0, 0.5, -1.0)
        self.cube.scale = (1.0, 2.0, 0.5)
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.update()
        mesh = self.cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        lo, hi = (1.0, -1.5, -1.5), (3.0, 2.5, -0.5)  # the moved, scaled cube's world box
        for view in ("front", "top", "three_quarter"):
            expected = agent.snapshot.view_pixels([self.cube], view, "CLAY", size=48)
            view_matrix, projection = agent.snapshot.view_matrices(lo, hi, view)
            object_to_view = view_matrix @ self.cube.matrix_world
            drawn = np.frombuffer(_agent.raster_view(mesh, projection @ object_to_view, 48, 48, "CLAY",
                                                     view_matrix=object_to_view) or b"", dtype=np.uint8)
            np.testing.assert_array_equal(drawn.reshape(48, 48, 4), expected, err_msg=view)
        with self.assertRaises(ValueError):
            _ = agent.snapshot.view_matrices(lo, hi, "sideways")

    def test_wire_unbroken_on_a_slanted_surface(self) -> None:
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2.0, rotation=(1.2, 0.0, 0.0))
        plane = bpy.context.active_object
        assert plane is not None and isinstance(plane.data, bpy.types.Mesh)
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.update()
        size = 96
        view_matrix, projection = agent.snapshot.view_matrices((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), "front")
        object_to_view = view_matrix @ plane.matrix_world
        drawn = np.frombuffer(_agent.raster_view(plane.data, projection @ object_to_view, size, size, "CLAY",
                                                 view_matrix=object_to_view, wire=True, wire_color=(1, 0, 0, 1))
                              or b"", dtype=np.uint8).reshape(size, size, 4)
        rows = np.flatnonzero(np.any(drawn[..., :3] != BACKGROUND[:3], axis=(1, 2)))
        self.assertGreater(len(rows), 20)
        red = np.all(drawn[..., :3] == (255, 0, 0), axis=2)
        # The grid line at x = 0 runs up the middle of the picture, receding steeply.
        middle = red[rows[0]:rows[-1] + 1, size // 2 - 1:size // 2 + 2].any(axis=1)
        self.assertGreaterEqual(float(middle.mean()), 0.95)

    def test_hidden_wire_stays_hidden_at_a_silhouette(self) -> None:
        def quad(name: str, half: float, z: float) -> bpy.types.Mesh:
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata([(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)], [],
                             [(0, 1, 2, 3)])
            return mesh

        size = 64
        identity = mathutils.Matrix.Identity(4)  # object space is clip space here
        color = np.zeros((size, size, 4), dtype=np.uint8)
        depth = np.full(size * size, np.inf, dtype=np.float32)
        # A near quad over pixels 16-47, and behind it one whose edges run half a pixel inside its
        # silhouette: in its outermost pixels, next to the empty background.
        _ = _agent.raster_view(quad("near", 0.5, -0.5), identity, size, size, "CLAY", color_buffer=color,
                               depth_buffer=depth)
        _ = _agent.raster_view(quad("far", 0.5 - 1.0 / size, 0.5), identity, size, size, "CLAY", wire=True,
                               wire_color=(1.0, 0.0, 0.0, 1.0), color_buffer=color, depth_buffer=depth)
        red = np.all(color[..., :3] == (255, 0, 0), axis=2)
        self.assertEqual(int(red.sum()), 0)

    def test_missing_attribute(self) -> None:
        with self.assertRaises(ValueError):
            agent.snapshot.view_pixels([self.cube], "front", "ATTRIBUTE", size=16, attribute="nope")

    def test_frames_an_object_moved_just_before(self) -> None:
        # The view is framed from the evaluated scene: an object moved since the last
        # evaluation is framed where it now is, the same as it is drawn.
        other, _ = add_cube()
        other.location.x = 6.0
        px = agent.snapshot.view_pixels([self.cube, other], "front", "CLAY", size=64)
        drawn = np.flatnonzero(np.any(px[:, :, :3] != BACKGROUND[:3], axis=2).any(axis=0))
        # Framed on x in [-1, 7], the cubes cover columns ~3-18 and ~46-61; framed on the stale
        # bounds (x in [-1, 1]) the first would fill columns ~14-50 and the second be cut off.
        self.assertLess(int(drawn.min()), 8, "the cube at x = 0 sits at the left")
        self.assertGreater(int(drawn.max()), 56, "the moved cube sits at the right, inside the frame")

    def test_occlusion_between_objects(self) -> None:
        near, near_mesh = add_cube(location=(0.0, -3.0, 0.0), scale=(0.3, 0.3, 0.3))
        cube_mesh = self.cube.data
        assert isinstance(cube_mesh, bpy.types.Mesh)
        for mesh, rgba in ((cube_mesh, (1.0, 0.0, 0.0, 1.0)), (near_mesh, (0.0, 1.0, 0.0, 1.0))):
            col = mesh.color_attributes.new("col", 'FLOAT_COLOR', 'POINT')
            assert isinstance(col, bpy.types.FloatColorAttribute)
            col.data.foreach_set("color", list(rgba) * len(mesh.vertices))
        for order in ([self.cube, near], [near, self.cube]):
            px = agent.snapshot.view_pixels(order, "front", "ATTRIBUTE", size=64, attribute="col")
            centre, side = px[32, 32, :3].astype(int), px[32, 22, :3].astype(int)
            self.assertGreater(centre[1], centre[0], "near (green) cube must hide the big one")
            self.assertGreater(side[0], side[1], "big (red) cube visible beside the near one")

    def test_multiview_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sheet.png")
            result = agent.snapshot.multiview(
                [self.cube], views=("front", "right", "top"), modes=("CLAY", "NORMAL"),
                size=64, filepath=path)
            self.assertEqual((result["width"], result["height"]), (192, 128))
            self.assertTrue(os.path.exists(path))
            with open(path, "rb") as f:
                header = f.read(24)
            self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", header[16:24]), (192, 128))  # IHDR width, height
            self.assertEqual(result["cells"][0], ["front", "CLAY"])
            self.assertEqual(result["cells"][3], ["front", "NORMAL"])


def perspective_through_floor() -> list[float]:
    """
    Clip matrix (row-major) for a 90 degree camera at (0, 0, 1) looking along +Y over a floor at
    z = 0: the floor runs from far in front of the camera to far behind it.
    """
    near, far = 0.1, 100.0
    projection = mathutils.Matrix((
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far)),
        (0.0, 0.0, -1.0, 0.0),
    ))
    camera = mathutils.Matrix.Translation((0.0, 0.0, 1.0)) @ mathutils.Matrix.Rotation(
        math.radians(90.0), 4, 'X')
    clip = projection @ camera.inverted()
    return [v for row in clip for v in row]


class RasterEdgeCaseTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_triangles_crossing_the_camera_plane_are_clipped(self) -> None:
        bpy.ops.mesh.primitive_plane_add(size=100.0)
        obj = bpy.context.active_object
        assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
        # Both triangles of the floor have a corner behind the camera.
        data = _agent.raster_view(obj.data, perspective_through_floor(), 64, 64, "CLAY", wire=True)
        assert data is not None
        px = np.frombuffer(data, dtype=np.uint8).reshape(64, 64, 4)
        self.assertFalse(np.array_equal(px[4, 32], BACKGROUND), "floor below the horizon is drawn")
        self.assertTrue(np.array_equal(px[60, 32], BACKGROUND), "nothing above the horizon")

    def test_attribute_without_float_conversion(self) -> None:
        _cube, mesh = add_cube()
        _ = mesh.attributes.new("xform", 'FLOAT4X4', 'FACE')
        with self.assertRaises(ValueError):
            _ = _agent.raster_view(mesh, [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0],
                                   16, 16, "ATTRIBUTE", attribute="xform")

    def test_foreign_byte_order_buffer_is_refused(self) -> None:
        _cube, mesh = add_cube()
        depth = np.full(16 * 16, np.inf, dtype=">f4")
        with self.assertRaises(TypeError):
            _ = _agent.raster_view(mesh, [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0],
                                   16, 16, "CLAY", depth_buffer=depth)
