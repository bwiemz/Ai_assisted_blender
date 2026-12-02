# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Mesh-map ray baking: ``_agent.bake_mesh_maps`` and ``agent.texture.bake_mesh_maps``."""

import math
import tempfile
import time
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import override

import _agent
import agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Matrix

Pixels = npt.NDArray[np.float32]

SIZE = 65  # odd, so a texel centre falls on u = v = 0.5


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def active() -> bpy.types.Object:
    obj = bpy.context.active_object
    assert obj is not None
    return obj


def image_size(image: bpy.types.Image) -> tuple[int, int]:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return int(size[0]), int(size[1])


def pixels(image: bpy.types.Image) -> Pixels:
    width, height = image_size(image)
    values = np.zeros(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(height, width, 4)


def at(image: bpy.types.Image | Pixels, u: float, v: float) -> Pixels:
    """RGB of the texel whose square holds UV (u, v)."""
    values = pixels(image) if isinstance(image, bpy.types.Image) else image
    height, width = values.shape[:2]
    return values[min(int(v * height), height - 1), min(int(u * width), width - 1), :3]


def plane() -> bpy.types.Object:
    """A 2 x 2 plane in XY whose UVs map x, y in -1..1 to u, v in 0..1."""
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    return active()


def bump(radius: float = 0.5, cuts: int = 128) -> bpy.types.Object:
    """A 2 x 2 grid raised into a smooth hemisphere of ``radius`` at the origin."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=2.0)
    obj = active()
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[:, 2] = np.sqrt(np.maximum(radius ** 2 - co[:, 0] ** 2 - co[:, 1] ** 2, 0.0))
    mesh.vertices.foreach_set("co", co.reshape(-1))
    mesh.update()
    mesh.shade_smooth()
    obj.name = "High"
    return obj


def cube(name: str = "Cube", *, cuts: int = 0, scale: Sequence[float] = (1.0, 1.0, 1.0)) -> bpy.types.Object:
    """
    A 2 x 2 cube with Blender's default UV cross, its faces split ``cuts`` times; ``scale`` goes
    into the mesh (keep it positive: a negative one turns the mesh inside out).
    """
    bpy.ops.mesh.primitive_cube_add(size=2.0, scale=tuple(scale))
    obj = active()
    obj.name = name
    if cuts:
        bm = bmesh.new()
        bm.from_mesh(mesh_of(obj))
        _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
        bm.to_mesh(mesh_of(obj))
        bm.free()
    return obj


def face_uv(obj: bpy.types.Object, face: int, weights: Sequence[float]) -> tuple[float, float]:
    """The UV of the point with these weights on the face's corners."""
    mesh = mesh_of(obj)
    uvs = mesh.uv_layers["UVMap"].uv
    loops = list(mesh.polygons[face].loop_indices)
    u = sum(w * uvs[i].vector[0] for w, i in zip(weights, loops, strict=True))
    v = sum(w * uvs[i].vector[1] for w, i in zip(weights, loops, strict=True))
    return u, v


def face_along(obj: bpy.types.Object, axis: int, sign: float) -> int:
    """Index of the face whose centre is farthest along ``sign`` x the axis."""
    mesh = mesh_of(obj)
    return max(range(len(mesh.polygons)), key=lambda f: sign * mesh.polygons[f].center[axis])


def open_box() -> bpy.types.Object:
    """A cube without its top face, normals flipped to face its inside."""
    obj = cube("Box")
    bm = bmesh.new()
    bm.from_mesh(mesh_of(obj))
    top = max(bm.faces, key=lambda f: f.calc_center_median().z)
    bmesh.ops.delete(bm, geom=[top], context='FACES_ONLY')
    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.to_mesh(mesh_of(obj))
    bm.free()
    return obj


def tangents(mesh: bpy.types.Mesh) -> npt.NDArray[np.float32]:
    mesh.calc_tangents(uvmap="UVMap")
    count = len(mesh.loops)
    tangent = np.zeros(count * 3, dtype=np.float32)
    sign = np.zeros(count, dtype=np.float32)
    mesh.loops.foreach_get("tangent", tangent)
    mesh.loops.foreach_get("bitangent_sign", sign)
    return np.hstack((tangent.reshape(-1, 3), sign[:, None])).astype(np.float32)


class NativeTest(unittest.TestCase):
    """The core function's contract: layout, coverage and argument checks."""

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def bake(self, obj: bpy.types.Object, maps: Sequence[str], **kwargs: object) -> dict[str, Pixels]:
        raw = _agent.bake_mesh_maps(mesh_of(obj), "UVMap", SIZE, SIZE, maps, low_matrix=obj.matrix_world,
                                    **kwargs)  # pyright: ignore[reportArgumentType]
        return {k: np.frombuffer(v, dtype=np.float32).reshape(SIZE, SIZE, 4) for k, v in raw.items()}

    def test_layout_coverage_and_padding(self) -> None:
        obj = plane()
        mesh = mesh_of(obj)
        uvs = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].uv.foreach_get("vector", uvs)
        mesh.uv_layers["UVMap"].uv.foreach_set("vector", uvs * 0.5)  # the lower-left quarter
        maps = self.bake(obj, ["POSITION", "AO"], padding=3)
        self.assertEqual(set(maps), {"POSITION", "AO"})
        alpha = maps["POSITION"][..., 3]
        np.testing.assert_array_equal(alpha, maps["AO"][..., 3])
        self.assertTrue(alpha[:32, :32].all())
        self.assertFalse(alpha[:, 33:].any())
        # Padding copies RGB three texels out; alpha stays 0 there.
        np.testing.assert_allclose(maps["POSITION"][10, 34, :3], maps["POSITION"][10, 32, :3])
        self.assertTrue((maps["POSITION"][10, 37:, :3] == 0.0).all())
        # Position runs along x with u (bottom row first).
        self.assertLess(maps["POSITION"][10, 2, 0], 0.1)
        self.assertGreater(maps["POSITION"][10, 30, 0], 0.9)
        self.assertLess(maps["POSITION"][2, 10, 1], 0.1)
        self.assertEqual(maps["POSITION"][10, 10, 2], 0.5)  # the plane is flat in z

    def test_same_seed_same_noise(self) -> None:
        obj = open_box()
        first = self.bake(obj, ["AO"], samples=8, seed=3)["AO"]
        np.testing.assert_array_equal(first, self.bake(obj, ["AO"], samples=8, seed=3)["AO"])
        self.assertFalse(np.array_equal(first, self.bake(obj, ["AO"], samples=8, seed=4)["AO"]))

    def test_bad_input(self) -> None:
        obj = plane()
        mesh = mesh_of(obj)
        m = obj.matrix_world
        bake = _agent.bake_mesh_maps
        for maps in ([], ["AO", "AO"], ["SHADOW"]):
            with self.assertRaises(ValueError):
                _ = bake(mesh, "UVMap", 8, 8, maps, low_matrix=m)
        with self.assertRaises(TypeError):
            _ = bake(mesh, "UVMap", 8, 8, [1], low_matrix=m)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):  # low_matrix is required
            _ = bake(mesh, "UVMap", 8, 8, ["AO"])  # pyright: ignore[reportCallIssue]
        for kwargs in ({"samples": 0}, {"samples": 4097}, {"cage_extrusion": -1.0}, {"max_distance": math.inf},
                       {"ao_distance": math.nan}, {"padding": -1}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = bake(mesh, "UVMap", 8, 8, ["AO"], low_matrix=m, **kwargs)  # pyright: ignore[reportArgumentType]
        for width, height in ((0, 8), (8, -1), (1 << 15, 1 << 14)):
            with self.assertRaises(ValueError):
                _ = bake(mesh, "UVMap", width, height, ["AO"], low_matrix=m)
        with self.assertRaises(ValueError):  # 4 GiB of maps
            _ = bake(mesh, "UVMap", 16384, 16384, ["AO", "POSITION", "HEIGHT", "CURVATURE", "THICKNESS"],
                     low_matrix=m)
        with self.assertRaises(ValueError):
            _ = bake(mesh, "Nope", 8, 8, ["AO"], low_matrix=m)
        with self.assertRaises(ValueError):
            _ = bake(mesh, "UVMap", 8, 8, ["AO"], low_matrix=Matrix.Diagonal((1.0, 0.0, 1.0, 1.0)))
        for value in (math.nan, math.inf):
            broken = Matrix.Identity(4)
            broken[0][3] = value
            with self.assertRaises(ValueError):
                _ = bake(mesh, "UVMap", 8, 8, ["AO"], low_matrix=broken)
        with self.assertRaises(ValueError):  # tangent normals need tangents
            _ = bake(mesh, "UVMap", 8, 8, ["TANGENT_NORMAL"], low_matrix=m)
        with self.assertRaises(ValueError):  # 4 per corner
            _ = bake(mesh, "UVMap", 8, 8, ["TANGENT_NORMAL"], low_matrix=m,
                     tangents=np.zeros(len(mesh.loops) * 3, dtype=np.float32))
        with self.assertRaises(ValueError):
            _ = bake(bpy.data.meshes.new("Empty"), "UVMap", 8, 8, ["AO"], low_matrix=m)
        with self.assertRaises(TypeError):
            _ = bake(obj, "UVMap", 8, 8, ["AO"], low_matrix=m)  # pyright: ignore[reportArgumentType]


class NormalMapTest(unittest.TestCase):
    high: bpy.types.Object
    low: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.high = bump()
        self.low = plane()

    def test_tangent_normals_of_a_hemisphere(self) -> None:
        maps = agent.texture.bake_mesh_maps(self.low, high_obj=self.high, size=SIZE,
                                            maps=("TANGENT_NORMAL", "WORLD_NORMAL", "HEIGHT", "POSITION"))
        normal = maps["TANGENT_NORMAL"]
        np.testing.assert_allclose(at(normal, 0.5, 0.5), (0.5, 0.5, 1.0), atol=0.03)
        np.testing.assert_allclose(at(normal, 0.1, 0.1), (0.5, 0.5, 1.0), atol=0.01)  # flat ground
        # On the flank at x = +0.3 the normal is (0.6, 0, 0.8): +X is red, +Y green (OpenGL).
        np.testing.assert_allclose(at(normal, 0.65, 0.5), (0.8, 0.5, 0.9), atol=0.03)
        np.testing.assert_allclose(at(normal, 0.35, 0.5), (0.2, 0.5, 0.9), atol=0.03)
        np.testing.assert_allclose(at(normal, 0.5, 0.65), (0.5, 0.8, 0.9), atol=0.03)
        np.testing.assert_allclose(at(maps["WORLD_NORMAL"], 0.65, 0.5), (0.8, 0.5, 0.9), atol=0.03)
        # Height: 0.5 on the low surface, 1.0 at the largest height (the top, 0.5 up).
        height = maps["HEIGHT"]
        self.assertAlmostEqual(height["agent_mesh_map"]["range"], 0.5, delta=0.01)
        self.assertAlmostEqual(float(at(height, 0.5, 0.5)[0]), 1.0, delta=0.01)
        self.assertAlmostEqual(float(at(height, 0.1, 0.1)[0]), 0.5, delta=0.01)
        # Position: within the high mesh's bounds, z from 0 to the top.
        position = maps["POSITION"]
        np.testing.assert_allclose(at(position, 0.5, 0.5), (0.5, 0.5, 1.0), atol=0.02)
        bounds = np.array(position["agent_mesh_map"]["bounds"])
        np.testing.assert_allclose(bounds, [[-1.0, -1.0, 0.0], [1.0, 1.0, 0.5]], atol=1e-3)
        for image in maps.values():
            self.assertEqual(image["agent_mesh_map"]["coverage"], 1.0)
            np.testing.assert_array_equal(pixels(image)[..., 3], 1.0)

    def test_world_normals_turn_with_the_objects_and_tangent_normals_do_not(self) -> None:
        turn = Matrix.Rotation(math.radians(90.0), 4, 'X')  # +Z to -Y
        for obj in (self.low, self.high):
            obj.matrix_world = Matrix.Translation((0.0, 0.0, 3.0)) @ turn
        maps = agent.texture.bake_mesh_maps(self.low, high_obj=self.high, size=SIZE,
                                            maps=("TANGENT_NORMAL", "WORLD_NORMAL"))
        np.testing.assert_allclose(at(maps["TANGENT_NORMAL"], 0.65, 0.5), (0.8, 0.5, 0.9), atol=0.03)
        np.testing.assert_allclose(at(maps["WORLD_NORMAL"], 0.5, 0.5), (0.5, 0.0, 0.5), atol=0.03)
        np.testing.assert_allclose(at(maps["WORLD_NORMAL"], 0.65, 0.5), (0.8, 0.1, 0.5), atol=0.03)
        # Rays along the turned normals graze vertices; none may slip between triangles.
        self.assertEqual(maps["TANGENT_NORMAL"]["agent_mesh_map"]["coverage"], 1.0)

    def test_scaled_objects(self) -> None:
        for obj in (self.low, self.high):
            obj.scale = (2.0, 1.0, 1.0)
        maps = agent.texture.bake_mesh_maps(self.low, high_obj=self.high, size=SIZE,
                                            maps=("TANGENT_NORMAL", "WORLD_NORMAL"))
        # The flank normal (0.6, 0, 0.8) stretched along x leans less: (0.3, 0, 0.8) normalized.
        np.testing.assert_allclose(at(maps["WORLD_NORMAL"], 0.65, 0.5), (0.676, 0.5, 0.968), atol=0.03)
        # In the low object's own space the detail is unchanged.
        np.testing.assert_allclose(at(maps["TANGENT_NORMAL"], 0.65, 0.5), (0.8, 0.5, 0.9), atol=0.03)

    def test_mirrored_uvs(self) -> None:
        mesh = mesh_of(self.low)
        uvs = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].uv.foreach_get("vector", uvs)
        uvs = uvs.reshape(-1, 2)
        uvs[:, 0] = 1.0 - uvs[:, 0]  # u now runs along -x: the bitangent sign turns negative
        mesh.uv_layers["UVMap"].uv.foreach_set("vector", uvs.reshape(-1))
        normal = agent.texture.bake_mesh_maps(self.low, high_obj=self.high, size=SIZE,
                                              maps=("TANGENT_NORMAL",))["TANGENT_NORMAL"]
        # x = +0.3 is now at u = 0.35, and the tangent points along -x; +y is still green.
        np.testing.assert_allclose(at(normal, 0.35, 0.5), (0.2, 0.5, 0.9), atol=0.03)
        np.testing.assert_allclose(at(normal, 0.5, 0.65), (0.5, 0.8, 0.9), atol=0.03)

    def test_matches_cycles_tangent_normal_bake(self) -> None:
        scene = bpy.context.scene
        assert scene is not None
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 1
        target = bpy.data.images.new("cycles", SIZE, SIZE, float_buffer=True, is_data=True)
        material = bpy.data.materials.new("Bake")
        tree = material.node_tree
        assert tree is not None
        node = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(node, bpy.types.ShaderNodeTexImage)
        node.image = target
        tree.nodes.active = node
        mesh_of(self.low).materials.append(material)
        self.high.select_set(True)
        self.low.select_set(True)
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.objects.active = self.low
        _ = bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT', use_selected_to_active=True,
                                cage_extrusion=0.6, max_ray_distance=0.0, margin=0, uv_layer="UVMap")
        ours = agent.texture.bake_mesh_maps(self.low, high_obj=self.high, size=SIZE, maps=("TANGENT_NORMAL",),
                                            cage_extrusion=0.6, max_distance=0.0)["TANGENT_NORMAL"]
        diff = np.abs(pixels(target)[..., :3] - pixels(ours)[..., :3])
        self.assertLess(float(diff.mean()), 0.005)
        self.assertLess(float(np.percentile(diff, 99)), 0.03)

    def test_a_tight_cage_misses_what_rises_above_it(self) -> None:
        tight = agent.texture.bake_mesh_maps(self.low, high_obj=self.high, size=SIZE, maps=("HEIGHT",),
                                             cage_extrusion=0.05, max_distance=0.1, name="Tight")["HEIGHT"]
        coverage = tight["agent_mesh_map"]["coverage"]
        self.assertLess(coverage, 0.9)  # the dome (0.2 of the square) is lost
        self.assertGreater(coverage, 0.7)
        auto = agent.texture.bake_mesh_maps(self.low, high_obj=self.high, size=SIZE, maps=("HEIGHT",))["HEIGHT"]
        info = auto["agent_mesh_map"]
        self.assertAlmostEqual(info["cage_extrusion"], 1.25 * 0.5, delta=0.01)
        self.assertAlmostEqual(info["max_distance"], 2.0 * info["cage_extrusion"])
        self.assertEqual(info["coverage"], 1.0)

    def test_max_distance_limits_rays_from_the_cage(self) -> None:
        floor = plane()
        floor.location.z = -0.5
        near = agent.texture.bake_mesh_maps(self.low, high_obj=floor, size=SIZE, maps=("HEIGHT",),
                                            cage_extrusion=0.05, max_distance=0.1, name="Near")["HEIGHT"]
        self.assertEqual(near["agent_mesh_map"]["coverage"], 0.0)
        far = agent.texture.bake_mesh_maps(self.low, high_obj=floor, size=SIZE, maps=("HEIGHT",),
                                           cage_extrusion=0.05, max_distance=0.0, name="Far")["HEIGHT"]
        self.assertEqual(far["agent_mesh_map"]["coverage"], 1.0)
        self.assertAlmostEqual(far["agent_mesh_map"]["range"], 0.5, places=5)
        self.assertAlmostEqual(float(at(far, 0.5, 0.5)[0]), 0.0, places=5)  # 0.5 below

    def test_high_mesh_modifiers_count(self) -> None:
        low = cube("Low")
        high = cube("Round")
        modifier = high.modifiers.new("Subdivision", 'SUBSURF')
        assert isinstance(modifier, bpy.types.SubsurfModifier)
        modifier.levels = 3
        height = agent.texture.bake_mesh_maps(low, high_obj=high, size=SIZE, maps=("HEIGHT",))["HEIGHT"]
        top = face_along(low, 2, 1.0)
        # The rounded cube sits inside the low one, lowest at the corners.
        centre = float(at(height, *face_uv(low, top, (0.25, 0.25, 0.25, 0.25)))[0])
        corner = float(at(height, *face_uv(low, top, (0.85, 0.05, 0.05, 0.05)))[0])
        self.assertLess(centre, 0.45)
        self.assertLess(corner, centre)

    def test_ngons_get_tangents(self) -> None:
        bpy.ops.mesh.primitive_circle_add(vertices=12, radius=1.0, fill_type='NGON')
        disc = active()
        mesh = mesh_of(disc)
        layer = mesh.uv_layers.new(name="UVMap")
        assert layer is not None
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corner_verts)
        layer.uv.foreach_set("vector", (co.reshape(-1, 3)[corner_verts, :2] * 0.5 + 0.5).reshape(-1))
        meshes = len(bpy.data.meshes)
        normal = agent.texture.bake_mesh_maps(disc, size=SIZE, maps=("TANGENT_NORMAL",))["TANGENT_NORMAL"]
        np.testing.assert_allclose(at(normal, 0.5, 0.5), (0.5, 0.5, 1.0), atol=1e-3)
        self.assertEqual(len(bpy.data.meshes), meshes)  # the triangulated copy is gone


class OcclusionTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_open_box(self) -> None:
        box = open_box()
        maps = agent.texture.bake_mesh_maps(box, size=128, samples=256, maps=("AO", "CURVATURE"))
        floor = face_along(box, 2, -1.0)
        centre = face_uv(box, floor, (0.25, 0.25, 0.25, 0.25))
        corner = face_uv(box, floor, (0.85, 0.05, 0.05, 0.05))
        ao_centre = float(at(maps["AO"], *centre)[0])
        ao_corner = float(at(maps["AO"], *corner)[0])
        self.assertLess(ao_corner, ao_centre - 0.05)
        # Cosine-weighted, the floor's centre sees the 2 x 2 opening 2 above it with view factor
        # (4 / pi) * A / sqrt(1 + A^2) * atan(A / sqrt(1 + A^2)), A = 0.5.
        a = 0.5 / math.sqrt(1.25)
        self.assertAlmostEqual(ao_centre, 4.0 / math.pi * a * math.atan(a), delta=0.02)
        # Seen from inside, the box's edges are creases.
        self.assertLess(float(at(maps["CURVATURE"], *corner)[0]), 0.45)

    def test_nothing_in_the_way(self) -> None:
        box = cube()
        maps = agent.texture.bake_mesh_maps(box, size=64, samples=64, maps=("AO",))
        image = pixels(maps["AO"])
        covered = image[..., 0] > 0.0
        self.assertGreater(float(covered.mean()), 0.3)
        np.testing.assert_array_equal(image[covered, 0], 1.0)  # no ray hits the face it left

    def test_smooth_normals_do_not_shade_a_convex_mesh(self) -> None:
        # Around a smooth normal half a facet away from the face's own, some cosine samples point
        # into the mesh; they are mirrored back out of the face's plane.
        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=4, radius=1.0)
        ball = active()
        mesh_of(ball).shade_smooth()
        image = pixels(agent.texture.bake_mesh_maps(ball, size=64, samples=64, maps=("AO",))["AO"])
        covered = image[..., 0] > 0.0
        self.assertGreater(float(covered.mean()), 0.5)
        np.testing.assert_array_equal(image[covered, 0], 1.0)

    def test_thickness(self) -> None:
        slab = cube("Slab", scale=(1.0, 1.0, 0.05))
        block = cube("Block")
        block.location.x = 5.0
        values: dict[str, float] = {}
        for obj in (slab, block):
            image = agent.texture.bake_mesh_maps(obj, size=SIZE, maps=("THICKNESS",), ao_distance=1.0)["THICKNESS"]
            values[obj.name] = float(at(image, *face_uv(obj, face_along(obj, 2, 1.0), (0.25,) * 4))[0])
        self.assertLess(values["Slab"], 0.3)
        self.assertGreater(values["Block"], 0.9)


class CurvatureTest(unittest.TestCase):
    def test_cube_edges(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        low = cube("Low")
        high = cube("High", cuts=7)
        # Coincident surfaces at an odd angle: the cage must clear the float noise between them.
        place = Matrix.LocRotScale((31.7, -42.2, 18.9), Euler((2.1, 4.4, 0.9)).to_quaternion(), (2.3, 2.3, 2.3))
        for obj in (low, high):
            obj.matrix_world = place
        maps = agent.texture.bake_mesh_maps(low, high_obj=high, size=128, maps=("CURVATURE", "HEIGHT"))
        self.assertLess(maps["HEIGHT"]["agent_mesh_map"]["range"], 1e-4)
        layout = agent.texture.bake_mesh_maps(low, size=128, maps=("POSITION",))["POSITION"]
        self.assertEqual(maps["HEIGHT"]["agent_mesh_map"]["coverage"], layout["agent_mesh_map"]["coverage"])
        curvature = maps["CURVATURE"]
        top = face_along(low, 2, 1.0)
        self.assertAlmostEqual(float(at(curvature, *face_uv(low, top, (0.25,) * 4))[0]), 0.5, delta=0.02)
        edge = face_uv(low, top, (0.48, 0.48, 0.02, 0.02))
        self.assertGreater(float(at(curvature, *edge)[0]), 0.55)


    def test_mirrored_objects_keep_edges_convex(self) -> None:
        # A negative scale turns the faces' winding inside out; convex must stay convex.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        low = cube("Low")
        high = cube("High", cuts=7)
        for obj in (low, high):
            obj.scale.x = -1.0  # on the object: the operator's scale would go into the mesh
        curvature = agent.texture.bake_mesh_maps(low, high_obj=high, size=128, maps=("CURVATURE",))["CURVATURE"]
        top = face_along(low, 2, 1.0)
        self.assertAlmostEqual(float(at(curvature, *face_uv(low, top, (0.25,) * 4))[0]), 0.5, delta=0.02)
        self.assertGreater(float(at(curvature, *face_uv(low, top, (0.48, 0.48, 0.02, 0.02)))[0]), 0.55)

    def test_edges_of_three_faces_do_not_count(self) -> None:
        # Two coplanar quads with a fin standing on the edge between them: the fin's edge is
        # neither convex nor concave, and every other edge is open, so all of it reads flat.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = bpy.data.meshes.new("Fin")
        verts = [(0, -1, 0), (0, 1, 0), (1, -1, 0), (1, 1, 0), (-1, -1, 0), (-1, 1, 0), (0, -1, 1), (0, 1, 1)]
        mesh.from_pydata(verts, [], [(0, 2, 3, 1), (0, 1, 7, 6), (0, 1, 5, 4)])
        layer = mesh.uv_layers.new(name="UVMap")
        assert layer is not None
        thirds = [((k / 3, 0.0), ((k + 1) / 3, 0.0), ((k + 1) / 3, 1.0), (k / 3, 1.0)) for k in range(3)]
        layer.uv.foreach_set("vector", [c for face in thirds for uv in face for c in uv])
        fin = bpy.data.objects.new("Fin", mesh)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(fin)
        image = pixels(agent.texture.bake_mesh_maps(fin, size=48, maps=("CURVATURE",))["CURVATURE"])
        np.testing.assert_allclose(image[..., 0], 0.5, atol=1e-6)


class OutputTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_16_bit_pngs_and_reuse(self) -> None:
        box = open_box()
        memory = agent.texture.bake_mesh_maps(box, size=32, samples=16, maps=("AO", "WORLD_NORMAL"), name="Mem")
        with tempfile.TemporaryDirectory() as folder:
            files = agent.texture.bake_mesh_maps(box, size=32, samples=16, maps=("AO", "WORLD_NORMAL"),
                                                 out_dir=str(Path(folder) / "maps"))
            for map_name, color_type in (("AO", 0), ("WORLD_NORMAL", 2)):
                path = Path(folder) / "maps" / f"Box_{map_name.lower()}.png"
                header = path.read_bytes()[:26]
                self.assertEqual((header[24], header[25]), (16, color_type))
                image = files[map_name]
                self.assertEqual(image.source, 'FILE')
                self.assertEqual(Path(image.filepath), path)
                self.assertFalse(image.is_dirty)  # loaded from the file, nothing unsaved
                levels = pixels(image) * 65535.0
                np.testing.assert_allclose(levels, np.rint(levels), atol=1e-3)
                # Rounded to the nearest of the 65536 levels.
                np.testing.assert_allclose(pixels(image), pixels(memory[map_name]), atol=0.51 / 65535.0)
            # A name that is a path stays a file name inside out_dir.
            sneaky = agent.texture.bake_mesh_maps(box, size=8, samples=4, maps=("AO",), name="../up/x.y",
                                                  out_dir=str(Path(folder) / "maps"))["AO"]
            self.assertEqual(Path(sneaky.filepath), Path(folder) / "maps" / "___up_x_y_ao.png")
            self.assertEqual(sorted(f.name for f in Path(folder).iterdir()), ["maps"])
            bpy.data.images.remove(sneaky)
        again = agent.texture.bake_mesh_maps(box, size=16, maps=("AO",))["AO"]
        self.assertEqual(again, files["AO"])
        self.assertEqual(again.source, 'GENERATED')
        self.assertEqual(image_size(again), (16, 16))
        self.assertEqual(sorted(i.name for i in bpy.data.images), ["Box_ao", "Box_world_normal", "Mem_ao",
                                                                   "Mem_world_normal"])

    def test_bad_input(self) -> None:
        low = plane()
        bake = agent.texture.bake_mesh_maps
        with self.assertRaises(TypeError):
            _ = bake(bpy.data.objects.new("Empty", None))
        with self.assertRaises(TypeError):
            _ = bake(low, high_obj=bpy.data.objects.new("Empty", None))
        with self.assertRaises(TypeError):
            _ = bake(low, maps="AO")
        for kwargs in ({"maps": ()}, {"maps": ("AO", "AO")}, {"maps": ("SHADOW",)}, {"size": 0},
                       {"size": 16385}, {"samples": 0}, {"cage_extrusion": -0.1}, {"cage_extrusion": "BIG"},
                       {"max_distance": math.nan}, {"ao_distance": -1.0}, {"padding": -1},
                       {"uv_map": "Nope"}, {"high_obj": low}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                # Deliberately ill-typed arguments: the bad values are the point.
                _ = bake(low, **{"size": 8, **kwargs})  # pyright: ignore[reportArgumentType]
        empty = bpy.data.objects.new("NoFaces", bpy.data.meshes.new("NoFaces"))
        with self.assertRaises(ValueError):
            _ = bake(empty, size=8)
        with self.assertRaises(ValueError):
            _ = bake(low, high_obj=empty, size=8)
        mesh_of(low).uv_layers.remove(mesh_of(low).uv_layers["UVMap"])
        with self.assertRaises(ValueError):
            _ = bake(low, size=8)
        self.assertEqual(len(bpy.data.images), 0)
        self.assertEqual(sorted(m.name for m in bpy.data.meshes), ["NoFaces", "Plane"])


class SpeedTest(unittest.TestCase):
    def test_a_million_texels_of_a_hundred_thousand_triangles(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=200, radius=1.0)
        high = active()
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0)
        low = active()
        mesh = mesh_of(high)
        corners = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", corners)
        triangles = int((corners - 2).sum())
        self.assertGreater(triangles, 100_000)
        start = time.perf_counter()
        maps = agent.texture.bake_mesh_maps(low, high_obj=high, size=1024, samples=32)
        elapsed = time.perf_counter() - start
        print(f"mesh maps: 1024^2, 32 samples, {triangles} triangles: {elapsed:.2f} s")
        self.assertLess(elapsed, 20.0)
        self.assertGreater(maps["AO"]["agent_mesh_map"]["coverage"], 0.9)


if __name__ == "__main__":
    unittest.main()
