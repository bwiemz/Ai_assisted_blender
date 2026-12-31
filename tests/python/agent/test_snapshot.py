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
from typing import Any, cast, override

import _agent
import agent
import bpy
import mathutils
import numpy as np
from test_skin import TWO_BONES, armature, mesh_object, pose_bones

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

    def test_a_ground_from_behind_the_eye_to_the_horizon(self) -> None:
        """Its triangles are cut off at the near plane, and yet each pixel has its place on them."""
        size, eye = 160, np.array((13.0, -40.0, 34.0))
        half = 15000.0
        mesh = bpy.data.meshes.new("Ground")
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)], [], [(0, 1, 2, 3)])
        # Along +Y and a little down, with depths of -near / distance.
        down = np.radians(4.0)
        turn = np.array([(1.0, 0.0, 0.0), (0.0, np.sin(down), np.cos(down)), (0.0, -np.cos(down), np.sin(down))])
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = turn, -turn @ eye
        clip = np.zeros((4, 4))
        clip[0, 0], clip[1, 1], clip[2, 3], clip[3, 2] = 3.0, 3.0, -0.001, -1.0
        weights, triangle = np.zeros((size, size, 2), dtype=np.float32), np.full((size, size), -1, dtype=np.int32)
        depth = np.full((size, size), np.inf, dtype=np.float32)
        _agent.raster_view(mesh, (clip @ view).ravel().tolist(), size, size, "BUFFERS", bary_buffer=weights, tri_buffer=triangle, depth_buffer=depth)
        rows, columns = np.nonzero(triangle >= 0)
        self.assertGreater(len(rows), size * size // 3)
        corners = np.array([[vertex for vertex in tri.vertices] for tri in mesh.loop_triangles])[triangle[rows, columns]]
        points = np.array([vertex.co[:] for vertex in mesh.vertices])[corners]
        b = weights[rows, columns].astype(np.float64)
        places = np.einsum("nk,nkj->nj", np.column_stack([1.0 - b.sum(axis=1), b]), points)
        across, up = (2.0 * (columns + 0.5) / size - 1.0) / 3.0, (2.0 * (rows + 0.5) / size - 1.0) / 3.0
        ways = np.column_stack([across, up, -np.ones(len(rows))]) @ turn
        true = eye - ways * (eye[2] / ways[:, 2])[:, None]
        far = np.linalg.norm(true - eye, axis=1)
        self.assertGreater(float(far.max()), 3000.0)
        self.assertLess(float((np.linalg.norm(places - true, axis=1) / far).max()), 1e-3)
        distance = (places - eye) @ -turn[2]
        np.testing.assert_allclose(depth[rows, columns] * distance, -0.001, rtol=1e-3)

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

    def test_buffers_mode_fills_the_same_buffers(self) -> None:
        """'BUFFERS' draws straight into the caller's buffers: what 'DEPTH' copies there, over several meshes."""
        _ = bpy.ops.mesh.primitive_monkey_add()
        dense = bpy.context.object
        assert dense is not None
        subdivision = cast(bpy.types.SubsurfModifier, dense.modifiers.new("Subdivision", 'SUBSURF'))
        subdivision.levels = 4  # many triangles between the pixels
        _ = bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1.2, location=(0.5, 0.0, 0.0))
        sparse = bpy.context.object
        assert sparse is not None
        size = 96
        depsgraph = bpy.context.evaluated_depsgraph_get()
        found: list[list[bytes]] = []
        for mode in ("DEPTH", "BUFFERS"):
            depth = np.full(size * size, np.inf, np.float32)
            tri, ids = np.full((2, size * size), -1, np.int32)
            bary = np.zeros(size * size * 2, np.float32)
            for index, obj in enumerate((dense, sparse)):
                matrix = [0.5, 0, 0, obj.location.x / 2, 0, 0.1, 0.5, 0, 0, 0.3, 0.05, 0, 0, 0, 0, 1.0]
                mesh = cast(bpy.types.Mesh, obj.evaluated_get(depsgraph).data)
                made = _agent.raster_view(mesh, matrix, size, size, mode, depth_buffer=depth,
                                          tri_buffer=tri, bary_buffer=bary, object_buffer=ids, id_seed=index)
                self.assertEqual(made is None, mode == "BUFFERS")
            self.assertEqual(set(ids.tolist()), {-1, 0, 1})
            found.append([each.tobytes() for each in (depth, tri, bary, ids)])
        self.assertEqual(found[0], found[1])
        refused: tuple[dict[str, Any], ...] = ({"wire": True}, {"color_buffer": np.zeros(size * size * 4, np.uint8)})
        for given in refused:
            with self.assertRaisesRegex(ValueError, "BUFFERS"):
                _ = _agent.raster_view(cast(bpy.types.Mesh, sparse.data), [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0],
                                       size, size, "BUFFERS", **given)


def flat(matrix: mathutils.Matrix) -> list[float]:
    """A 4x4 matrix as 16 floats, row-major."""
    return [v for row in matrix for v in row]


class GBufferTest(unittest.TestCase):
    """The visibility buffer: which triangle, where on it, and which object, per pixel."""

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_gbuffer_plane(self) -> None:
        # Rotated as an object (not applied), so the world matrix is in play.
        bpy.ops.mesh.primitive_plane_add(size=1.0, rotation=(math.radians(90.0), 0.0, 0.0))
        plane = bpy.context.active_object
        assert plane is not None and isinstance(plane.data, bpy.types.Mesh)
        gb = agent.snapshot.gbuffer([plane], "front", size=64)
        for name in ("tri", "object", "depth"):
            self.assertEqual(getattr(gb, name).shape, (64, 64), name)
        self.assertEqual(gb.bary.shape, (64, 64, 2))
        self.assertEqual(gb.names, [plane.name])

        clay = agent.snapshot.view_pixels([plane], "front", "CLAY", size=64)
        drawn = np.any(clay != BACKGROUND, axis=2)
        self.assertGreater(int(drawn.sum()), 1000)
        np.testing.assert_array_equal(gb.tri >= 0, drawn)
        np.testing.assert_array_equal(gb.mask(0), drawn)
        np.testing.assert_array_equal(gb.object[drawn], 0)
        self.assertTrue(np.all(gb.object[~drawn] == -1))

        uvs = np.empty(len(plane.data.loops) * 2, dtype=np.float32)
        plane.data.uv_layers["UVMap"].uv.foreach_get("vector", uvs)
        uv = gb.corner_values(0, uvs.reshape(-1, 2))
        self.assertEqual(uv.shape, (64, 64, 2))
        self.assertTrue(np.all(np.isnan(uv[~drawn])))
        # Pixel centres back to world x (the view looks along +Y, so screen right is +X).
        to_world = np.array((gb.projection @ gb.view_matrix).inverted())
        rows, cols = np.nonzero(drawn)
        ndc = np.stack([(cols + 0.5) / 32.0 - 1.0, (rows + 0.5) / 32.0 - 1.0,
                        np.zeros(len(cols)), np.ones(len(cols))])
        world_x = (to_world @ ndc)[0]
        np.testing.assert_allclose(uv[rows, cols, 0], world_x + 0.5, atol=1.0 / 64.0)

        world = gb.world_positions()
        self.assertEqual(world.shape, (64, 64, 3))
        self.assertTrue(np.all(np.isnan(world[~drawn])))
        np.testing.assert_allclose(world[drawn][:, 1], 0.0, atol=1e-5)
        self.assertLessEqual(float(np.abs(world[drawn][:, [0, 2]]).max()), 0.5 + 1e-5)

        # One face: its value is the same on every covered pixel.
        faces = gb.face_values(0, np.array([7.0]))
        np.testing.assert_array_equal(faces[drawn], 7.0)
        points = gb.point_values(0, np.arange(4, dtype=np.float64))
        self.assertTrue(np.all((points[drawn] >= 0.0) & (points[drawn] <= 3.0)))

    def test_gbuffer_clip_planes(self) -> None:
        """clip sets the near and far planes in radii from the camera (twice the radius from the
        centre): by default (0.5, 3.5) a plane 1.8 radii toward the camera is clipped; with
        (0, 4) it is drawn. A bad clip is refused naming it."""
        bpy.ops.mesh.primitive_plane_add(size=0.4, location=(0.0, -0.9, 0.0), rotation=(math.radians(90.0), 0.0, 0.0))
        near = bpy.context.active_object
        assert near is not None
        bounds = ((0.0, 0.0, 0.0), 0.5)
        self.assertEqual(int((agent.snapshot.gbuffer([near], "front", size=64, bounds=bounds).tri >= 0).sum()), 0)
        wide = agent.snapshot.gbuffer([near], "front", size=64, bounds=bounds, clip=(0.0, 4.0))
        self.assertGreater(int((wide.tri >= 0).sum()), 100)
        for bad, error in (((1.0, 0.5), ValueError), ((-0.1, 2.0), ValueError), ((0.0,), TypeError),
                           ("near", TypeError), ((0.0, float("nan")), ValueError)):
            with self.subTest(clip=bad), self.assertRaisesRegex(error, "clip"):
                _ = agent.snapshot.gbuffer([near], "front", size=64, bounds=bounds, clip=bad)  # pyright: ignore[reportArgumentType]

    def test_gbuffer_two_objects(self) -> None:
        far, _mesh = add_cube(size=2.0)
        near, _mesh = add_cube(size=1.0, location=(0.5, -2.0, 0.0))  # nearer the front camera at -Y
        gb = agent.snapshot.gbuffer([far, near], "front", size=64)
        self.assertEqual(gb.names, [far.name, near.name])
        both = gb.object >= 0
        self.assertTrue(np.any(gb.object == 0) and np.any(gb.object == 1))
        # Where the small near cube is drawn, nothing of the far cube shows through.
        near_only = agent.snapshot.gbuffer([near], "front", size=64)
        self.assertGreater(int(near_only.mask(0).sum()), 50)
        self.assertGreater(int(gb.mask(1).sum()), 50)
        self.assertTrue(np.all(gb.object[gb.mask(1)] == 1))
        self.assertTrue(np.all(both[gb.mask(1)]))

        depth = np.full(64 * 64, np.inf, dtype=np.float32)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for index, obj in enumerate((far, near)):
            obj_eval = obj.evaluated_get(depsgraph)
            mesh = obj_eval.to_mesh()
            assert mesh is not None
            try:
                to_view = gb.view_matrix @ obj_eval.matrix_world
                _ = _agent.raster_view(mesh, flat(gb.projection @ to_view), 64, 64, "DEPTH",
                                       view_matrix=flat(to_view), depth_buffer=depth, id_seed=index)
            finally:
                obj_eval.to_mesh_clear()
        np.testing.assert_array_equal(gb.depth.ravel(), depth)

    def test_colour_unchanged_with_buffers(self) -> None:
        cube, mesh = add_cube()
        cube.rotation_euler = (0.3, 0.2, 0.5)
        view, projection = agent.snapshot.view_matrices((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0), "three_quarter")
        to_view = view @ cube.matrix_world
        args = (mesh, flat(projection @ to_view), 48, 48, "CLAY")
        plain = _agent.raster_view(*args, view_matrix=flat(to_view), wire=True)
        tri = np.full(48 * 48, -1, dtype=np.int32)
        bary = np.zeros(48 * 48 * 2, dtype=np.float32)
        ids = np.full(48 * 48, -1, dtype=np.int32)
        buffered = _agent.raster_view(*args, view_matrix=flat(to_view), wire=True,
                                      tri_buffer=tri, bary_buffer=bary, object_buffer=ids, id_seed=3)
        self.assertEqual(plain, buffered)
        self.assertTrue(np.all(ids[tri >= 0] == 3) and np.all(ids[tri < 0] == -1))
        self.assertGreater(int((tri >= 0).sum()), 100)
        self.assertLess(int(tri.max()), len(mesh.loop_triangles))
        weights = bary.reshape(-1, 2)[tri >= 0]
        self.assertTrue(np.all(weights >= -1e-5) and np.all(weights.sum(axis=1) <= 1.0 + 1e-5))
        with self.assertRaises((TypeError, ValueError)):
            _ = _agent.raster_view(*args, tri_buffer=np.full(10, -1, dtype=np.int32))
        with self.assertRaises((TypeError, ValueError)):
            _ = _agent.raster_view(*args, bary_buffer=np.zeros(48 * 48, dtype=np.float32))

    def test_skip_attribute(self) -> None:
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=2.0)
        grid = bpy.context.active_object
        assert grid is not None and isinstance(grid.data, bpy.types.Mesh)
        mesh = grid.data
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        hidden = mesh.attributes.new("hide_me", 'BOOLEAN', 'POINT')
        assert isinstance(hidden, bpy.types.BoolAttribute)
        hidden.data.foreach_set("value", co.reshape(-1, 3)[:, 0] > 0.01)
        view, projection = agent.snapshot.view_matrices((-1.0, -1.0, 0.0), (1.0, 1.0, 0.0), "top")
        args = (mesh, flat(projection @ view), 64, 64, "CLAY")

        def covered(**kwargs: object) -> np.ndarray:
            data = _agent.raster_view(*args, view_matrix=flat(view), wire=True, **kwargs)  # pyright: ignore[reportArgumentType]
            assert data is not None
            return np.any(np.frombuffer(data, dtype=np.uint8).reshape(64, 64, 4) != BACKGROUND, axis=2)

        everything, skipped = covered(), covered(skip_attribute="hide_me")
        self.assertTrue(everything[:, 40:].any())
        self.assertFalse(skipped[:, 36:].any(), "no triangle or edge touching a skipped point")
        # The grid spans pixels 10.5 to 53.5; the skipped column of faces starts near x = -0.14.
        self.assertTrue(skipped[12:52, 12:26].all(), "the rest is drawn")
        np.testing.assert_array_equal(covered(skip_attribute="no_such_attribute"), everything)

    def test_gbuffer_attributes(self) -> None:
        bpy.ops.mesh.primitive_plane_add(size=2.0)
        plane = bpy.context.active_object
        assert plane is not None and isinstance(plane.data, bpy.types.Mesh)
        mesh = plane.data
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        height = mesh.attributes.new("height", 'FLOAT', 'POINT')
        assert isinstance(height, bpy.types.FloatAttribute)
        height.data.foreach_set("value", co.reshape(-1, 3)[:, 0])
        tag = mesh.attributes.new("tag", 'INT', 'FACE')
        assert isinstance(tag, bpy.types.IntAttribute)
        tag.data.foreach_set("value", [5])
        gb = agent.snapshot.gbuffer([plane], "top", size=32, attributes=("height", "tag", "missing"))
        drawn = gb.mask(0)
        world = gb.world_positions()
        values = gb.attribute(0, "height")
        assert values is not None
        np.testing.assert_allclose(values[drawn], world[drawn][:, 0], atol=1e-5)
        faces = gb.attribute(0, "tag")
        assert faces is not None
        np.testing.assert_array_equal(faces[drawn], 5.0)
        self.assertIsNone(gb.attribute(0, "missing"))
        # Attributes not asked for are not kept.
        self.assertIsNone(agent.snapshot.gbuffer([plane], "top", size=32).attribute(0, "height"))


def ico(subdivisions: int, radius: float, z: float = 0.0) -> bpy.types.Object:
    """An icosphere (Blender's subdivisions: 2 gives 80 faces, each step four times as many)."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdivisions, radius=radius, location=(0.0, 0.0, z))
    obj = bpy.context.active_object
    assert obj is not None
    return obj


def darkened(wired: np.ndarray, plain: np.ndarray) -> np.ndarray:
    """Pixels the wire darkened."""
    return wired[:, :, :3].astype(int).sum(axis=2) < plain[:, :, :3].astype(int).sum(axis=2) - 30


class WireDensityTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_dense_head_wire_not_black(self) -> None:
        # A 0.12 m head of 20,480 faces on a 1.8 m body: 30,720 edges, fewer than the 102,400
        # pixels of a 320 px cell, but each well under a pixel long in the frame.
        body, _mesh = add_cube(location=(0.0, 0.0, 0.9))
        body.scale = (0.2, 0.12, 0.9)
        head = ico(6, 0.06, z=1.9)
        assert isinstance(head.data, bpy.types.Mesh)
        self.assertEqual(len(head.data.polygons), 20_480)
        bpy.context.view_layer.update()

        # The head's disc in the view (rows bottom first), from the same framing.
        corners = [obj.matrix_world @ mathutils.Vector(c) for obj in (body, head) for c in obj.bound_box]
        lo = [min(c[i] for c in corners) for i in range(3)]
        hi = [max(c[i] for c in corners) for i in range(3)]
        view, projection = agent.snapshot.view_matrices(lo, hi, "front")
        clip = projection @ view @ mathutils.Vector((0.0, 0.0, 1.9, 1.0))
        cx, cy, r = (clip.x + 1.0) * 160.0, (clip.y + 1.0) * 160.0, 0.06 * projection[0][0] * 160.0
        rows, columns = np.mgrid[0:320, 0:320]
        on_head = (columns + 0.5 - cx) ** 2 + (rows + 0.5 - cy) ** 2 < (0.85 * r) ** 2
        self.assertGreater(int(on_head.sum()), 50)

        # view_pixels: the head is shaded, its wire not drawn; the body's long edges still are.
        plain = agent.snapshot.view_pixels([body, head], "front", "CLAY", size=320)
        wired = agent.snapshot.view_pixels([body, head], "front", "CLAY", size=320, wire=True)
        self.assertLess(float(darkened(wired, plain)[on_head].mean()), 0.02)
        self.assertGreater(int(darkened(wired, plain).sum()), 100)

        with tempfile.TemporaryDirectory() as folder:
            info = agent.snapshot.multiview([body, head], views=("front",), size=320,
                                            filepath=os.path.join(folder, "s.png"))
        notes = info["wire_notes"]
        self.assertEqual(list(notes), [head.name])
        self.assertEqual(notes[head.name]["views_skipped"], ["front"])
        self.assertLess(notes[head.name]["median_edge_px"], agent.snapshot.WIRE_MIN_EDGE_PX)
        self.assertEqual(info["wire_skipped"], [head.name])

    def test_coarse_sphere_keeps_its_wire(self) -> None:
        sphere = ico(4, 1.0)
        assert isinstance(sphere.data, bpy.types.Mesh)
        self.assertEqual(len(sphere.data.polygons), 1_280)
        with tempfile.TemporaryDirectory() as folder:
            info = agent.snapshot.multiview([sphere], views=("front",), size=320,
                                            filepath=os.path.join(folder, "s.png"))
        self.assertEqual((info["wire_notes"], info["wire_skipped"]), ({}, []))
        plain = agent.snapshot.view_pixels([sphere], "front", "CLAY", size=320)
        wired = agent.snapshot.view_pixels([sphere], "front", "CLAY", size=320, wire=True)
        self.assertGreater(int(darkened(wired, plain).sum()), 1000)


class QaSheetTest(unittest.TestCase):
    folder: str

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = self.enterContext(tempfile.TemporaryDirectory())

    def read(self, path: str) -> np.ndarray:
        return agent.image.read(path, origin="TOP")

    def test_sheet_labels_and_restores_pose(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        rig = armature("Rig", TWO_BONES)
        agent.skin.bind(body, rig)
        body.shape_key_add(name="Basis")
        bulge = body.shape_key_add(name="Bulge")
        bulge.value = 0.3
        bulge_value = bulge.value  # 0.3 as a float32
        bones = pose_bones(rig)
        bones["upper"].rotation_mode = 'XYZ'
        bones["upper"].rotation_euler = (0.1, 0.2, 0.3)
        bones["lower"].location = (0.0, 0.05, 0.0)
        before = {pb.name: (pb.location.copy(), pb.rotation_euler.copy(), pb.rotation_quaternion.copy())
                  for pb in bones}
        frame = bpy.context.scene.frame_current
        info = agent.snapshot.sheet([
            {"objects": [body.name], "armature": rig.name, "pose": {"upper": (90.0, 0.0, 0.0)}, "label": "bent",
             "shape_keys": {"Bulge": 1.0}, "frame": frame + 5},
            {"objects": [body], "armature": rig, "pose": {"upper": (-90.0, 0.0, 0.0)}, "view": "right"},
        ], size=128, title="Two poses", filepath=os.path.join(self.folder, "sheet.png"))
        self.assertEqual(info["width"], 2 * 128)
        self.assertGreater(info["height"], 128)
        self.assertLess(info["height"], 2 * 128)
        self.assertEqual(info["panels"], ["bent", "right CLAY"])
        pixels = self.read(info["filepath"])
        self.assertEqual(pixels.shape[:2], (info["height"], info["width"]))
        after = {pb.name: (pb.location.copy(), pb.rotation_euler.copy(), pb.rotation_quaternion.copy())
                 for pb in bones}
        self.assertEqual(after, before)
        self.assertEqual(bulge.value, bulge_value)
        self.assertEqual(bpy.context.scene.frame_current, frame)
        # The two poses differ, so the cells differ.
        title = info["height"] - 128
        left, right = pixels[title:, :128], pixels[title:, 128:]
        self.assertFalse(np.allclose(left, right))

    def test_sheet_rejects_bad_panels(self) -> None:
        cube, _mesh = add_cube()
        for panels, words in (([], "panel"), ([{"view": "front"}], "objects"),
                              ([{"objects": [cube.name], "pose": "arms_up"}], "armature"),
                              ([{"objects": [cube.name], "shape_keys": {"Smile": 1.0}}], "Smile"),
                              ([{"objects": [cube.name], "viwe": "front"}], "view")):
            with self.subTest(panels=panels), self.assertRaises((TypeError, ValueError)) as caught:
                _ = agent.snapshot.sheet(panels, filepath=os.path.join(self.folder, "x.png"))
            self.assertIn(words, str(caught.exception))

    def test_sheet_image_panel(self) -> None:
        # A picture from elsewhere (an engine's screenshot) beside a rendered panel, fitted whole.
        cube, _mesh = add_cube()
        picture = np.zeros((20, 40, 4), dtype=np.float32)  # 2:1, top row first
        picture[:, :20] = (1.0, 0.0, 0.0, 1.0)
        picture[:, 20:] = (0.0, 0.0, 1.0, 1.0)
        shot = os.path.join(self.folder, "shot.png")
        _ = agent.image.write(shot, picture, origin="TOP")
        images = len(bpy.data.images)
        info = agent.snapshot.sheet([{"objects": [cube.name], "label": "blender"}, {"image": shot, "label": "unreal"}],
                                    columns=2, size=64, filepath=os.path.join(self.folder, "sheet.png"))
        self.assertEqual(info["panels"], ["blender", "unreal"])
        self.assertEqual(len(bpy.data.images), images)
        pixels = self.read(info["filepath"])
        self.assertEqual(pixels.shape[:2], (64, 128))
        cell = pixels[:, 64:]
        # 40 x 20 fitted in 64: 64 x 32, rows 16 to 47; the background above and below.
        np.testing.assert_allclose(cell[32, 8, :3], (1.0, 0.0, 0.0), atol=0.02)
        np.testing.assert_allclose(cell[32, 56, :3], (0.0, 0.0, 1.0), atol=0.02)
        np.testing.assert_allclose(cell[58, 32, :3], BACKGROUND[:3] / 255.0, atol=0.02)
        self.assertEqual(agent.snapshot.sheet([{"image": shot}], size=32,
                                              filepath=os.path.join(self.folder, "named.png"))["panels"], ["shot.png"])
        for panels, words in (([{"image": shot, "view": "front"}], "view"),
                              ([{"image": shot, "objects": [cube.name]}], "image"),
                              ([{"image": 3}], "image"),
                              ([{"image": os.path.join(self.folder, "missing.png")}], "missing.png")):
            with self.subTest(panels=panels), self.assertRaises((TypeError, ValueError)) as caught:
                _ = agent.snapshot.sheet(panels, size=32, filepath=os.path.join(self.folder, "x.png"))
            self.assertIn(words, str(caught.exception))

    def test_bad_view_or_mode_names_its_panel(self) -> None:
        cube, _mesh = add_cube()
        path = os.path.join(self.folder, "x.png")
        for panels, words in (([{"objects": [cube.name]}, {"objects": [cube.name], "view": "frnt"}],
                               ("panel 1", "'front'")),
                              ([{"objects": [cube.name], "mode": "clay"}], ("panel 0", "'CLAY'")),
                              ([{"objects": [cube.name], "view": 3}], ("panel 0", "view"))):
            with self.subTest(panels=panels), self.assertRaises((TypeError, ValueError)) as caught:
                _ = agent.snapshot.sheet(panels, size=32, filepath=path)
            for word in words:
                self.assertIn(word, str(caught.exception))
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 9, True)])
        rig = armature("Rig", TWO_BONES)
        for call in (lambda: agent.snapshot.compare(cube, cube, views="front", size=32, filepath=path),
                     lambda: agent.snapshot.poses(body, rig, {"rest": {}}, views="front", size=32, filepath=path)):
            with self.assertRaises(TypeError) as caught:
                _ = call()
            self.assertIn("views", str(caught.exception))
            self.assertNotIn("'f'", str(caught.exception))

    def test_negative_fractional_frame(self) -> None:
        cube, _mesh = add_cube()
        frame = bpy.context.scene.frame_current
        path = os.path.join(self.folder, "f.png")
        seen: list[float] = []

        def record(scene: bpy.types.Scene, *_args: object) -> None:
            seen.append(round(scene.frame_current + scene.frame_subframe, 3))

        bpy.app.handlers.frame_change_post.append(record)
        try:
            info = agent.snapshot.sheet([{"objects": [cube.name], "frame": -1.5}], size=32, filepath=path)
        finally:
            bpy.app.handlers.frame_change_post.remove(record)
        self.assertEqual(info["panels"], ["front CLAY"])
        self.assertEqual(seen[0], -1.5)  # The time drawn (Blender keeps it as frame -1, subframe -0.5)
        self.assertEqual(bpy.context.scene.frame_current, frame)
        with self.assertRaises(ValueError) as caught:
            _ = agent.snapshot.sheet([{"objects": [cube.name], "frame": math.nan}], size=32, filepath=path)
        self.assertIn("panel 0: frame", str(caught.exception))

    def test_expressions_lists_keys(self) -> None:
        head = agent.retopo.anime_head()
        names = ["jawOpen", "eyeBlinkLeft", "mouthSmileLeft", "browInnerUp"]
        added = agent.rig.add_arkit_shapes(head, only=names)
        self.assertEqual(sorted(added), sorted(names))
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        key = mesh.shape_keys
        assert key is not None
        values = [block.value for block in key.key_blocks]
        info = agent.snapshot.expressions(head, size=96, filepath=os.path.join(self.folder, "faces.png"))
        self.assertEqual(sorted(info["panels"]), sorted(names))
        self.assertEqual(info["omitted"], [])
        self.assertEqual([block.value for block in key.key_blocks], values)
        some = agent.snapshot.expressions(head, {"jawOpen": 0.5}, size=96,
                                          filepath=os.path.join(self.folder, "jaw.png"))
        self.assertEqual(some["panels"], ["jawOpen 0.5"])

    def test_poses_default_rom(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 17, True)])
        rig = armature("Rig", TWO_BONES)
        agent.skin.bind(body, rig)
        info = agent.snapshot.poses(body, rig, {"bend": {"upper": (60.0, 0.0, 0.0)}, "rest": {}},
                                    views=("front", "right"), size=64, filepath=os.path.join(self.folder, "p.png"))
        self.assertEqual(info["panels"], ["bend front", "bend right", "rest front", "rest right"])
        self.assertEqual((info["width"], info["height"] > 2 * 64), (2 * 64, True))
        with self.assertRaises(ValueError) as caught:
            _ = agent.snapshot.poses(body, rig, size=64, filepath=os.path.join(self.folder, "rom.png"))
        self.assertIn("upperarm_l", str(caught.exception))  # ROM_HUMANOID needs a humanoid rig

    def test_compare_layout(self) -> None:
        before, _mesh = add_cube()
        after, _mesh = add_cube(location=(0.0, 0.0, 0.0))
        after.scale = (1.5, 1.0, 1.0)
        info = agent.snapshot.compare(before, after, size=64, filepath=os.path.join(self.folder, "c.png"))
        self.assertEqual(info["panels"], ["before front", "before right", "after front", "after right"])
        self.assertEqual((info["width"], info["height"]), (2 * 64, 2 * 64))
        pixels = self.read(info["filepath"])
        # Framed together: the wider "after" cube covers more of its front cell than "before" does.
        covered = np.any(np.abs(pixels[..., :3] - BACKGROUND[:3] / 255.0) > 0.02, axis=2)
        self.assertGreater(int(covered[64:, :64].sum()), int(covered[:64, :64].sum()) + 100)
