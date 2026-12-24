# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Mesh decals: ``agent.decals``' textures, decals projected onto meshes, and decals scattered by rules."""

import hashlib
import math
import tempfile
import time
import unittest
from pathlib import Path
from typing import override
from unittest import mock

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import decals, image
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def block(name: str, low: tuple[float, float, float], high: tuple[float, float, float]) -> bpy.types.Object:
    bm = bmesh.new()
    centre = [(a + b) / 2.0 for a, b in zip(low, high, strict=True)]
    size = [b - a for a, b in zip(low, high, strict=True)]
    _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(centre) @ Matrix.Diagonal((*size, 1.0)))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def world_co(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def uvs(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    layer = mesh.uv_layers.active
    assert layer is not None
    values = np.zeros(len(mesh.loops) * 2)
    layer.data.foreach_get("uv", values)
    return values.reshape(-1, 2)


def surface(obj: bpy.types.Object) -> BVHTree:
    mesh = mesh_of(obj)
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return BVHTree.FromPolygons(world_co(obj).tolist(), tris.reshape(-1, 3).tolist(), all_triangles=True)


def mesh_hash(obj: bpy.types.Object) -> str:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    faces = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", faces)
    return hashlib.sha256(co.tobytes() + faces.tobytes() + np.array(obj.matrix_world).tobytes()).hexdigest()


def frame(normal: Floats, angle: float = 0.0) -> tuple[Floats, Floats, Floats]:
    """Decal space as the module documents it: v is world up laid into the plane (+Y for floors)."""
    n = normal / np.linalg.norm(normal)
    up = np.array([0.0, 1.0, 0.0]) if abs(n[2]) > 0.999 else np.array([0.0, 0.0, 1.0])
    v = up - n * float(up @ n)
    v /= np.linalg.norm(v)
    u = np.cross(v, n)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return u * c + v * s, v * c - u * s, n


class TextureTest(unittest.TestCase):
    def test_textures(self) -> None:
        for kind in decals.DECAL_KINDS:
            with self.subTest(kind=kind):
                pixels = decals.textures(kind, 64, seed=1)
                self.assertEqual((pixels.shape, pixels.dtype), ((64, 64, 4), np.float32))
                self.assertTrue(((pixels >= 0.0) & (pixels <= 1.0)).all())
                alpha = pixels[..., 3]
                self.assertGreater(float((alpha < 0.1).mean()), 0.02)  # see-through somewhere
                self.assertGreater(float((alpha > 0.5).mean()), 0.02)  # and there somewhere
                np.testing.assert_array_equal(pixels, decals.textures(kind, 64, seed=1))
                self.assertFalse(np.array_equal(pixels, decals.textures(kind, 64, seed=2)))
        with self.assertRaisesRegex(ValueError, "kind"):
            _ = decals.textures("SOOT")
        with self.assertRaisesRegex(ValueError, "size"):
            _ = decals.textures("GRIME", 2)


class ProjectTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def check(self, decal: bpy.types.Object, target: bpy.types.Object, location: Floats, normal: Floats,
              size: tuple[float, float], offset: float) -> Floats:
        """The decal's vertices in decal space, after the checks every decal passes."""
        co = world_co(decal)
        u, v, n = frame(normal)
        local = np.c_[(co - location) @ u, (co - location) @ v, (co - location) @ n]
        self.assertTrue((np.abs(local[:, 0]) <= size[0] / 2 + 1e-5).all())  # inside the box across
        self.assertTrue((np.abs(local[:, 1]) <= size[1] / 2 + 1e-5).all())
        tree = surface(target)
        for point in co:
            _near, _normal, _index, distance = tree.find_nearest(Vector(point.tolist()))
            assert distance is not None
            self.assertGreaterEqual(distance, offset - 1e-5)  # off the surface: no z-fighting
            self.assertLess(distance, 3.0 * offset)  # but on it
        return local

    def test_decal_on_corner(self) -> None:
        target = block("Wall", (-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
        before = mesh_hash(target)
        materials, images = len(bpy.data.materials), len(bpy.data.images)
        location, normal = np.array([0.0, -1.0, 2.0]), np.array([0.0, -1.0, 1.0]) / math.sqrt(2.0)
        pixels = decals.textures("GRIME", 32)
        decal = decals.project(target, location.tolist(), normal.tolist(), size=(0.8, 0.8), image=pixels,
                               cell=(4, 4, 1, 2), offset=0.002)
        local = self.check(decal, target, location, normal, (0.8, 0.8), 0.002)
        co = world_co(decal)
        self.assertTrue((co[:, 2] > 2.0).any() and (co[:, 1] < -1.0).any())  # it wraps onto both faces
        self.assertTrue((np.abs(co[:, 0]) <= 0.4 + 1e-5).all())  # the side faces (90 deg off) are left out
        self.assertGreater(float(local[:, 0].max() - local[:, 0].min()), 0.79)  # fills the box across
        uv = uvs(decal)
        self.assertTrue(((uv[:, 0] >= 0.25 - 1e-6) & (uv[:, 0] <= 0.5 + 1e-6)).all())  # column 1 of 4
        self.assertTrue(((uv[:, 1] >= 0.25 - 1e-6) & (uv[:, 1] <= 0.5 + 1e-6)).all())  # row 2 of 4, row 0 the top
        self.assertEqual(mesh_hash(target), before)  # the target is not changed
        self.assertEqual((len(bpy.data.materials), len(bpy.data.images)), (materials + 1, images + 1))
        material = mesh_of(decal).materials[0]
        assert material is not None and material.node_tree is not None
        self.assertTrue(any(node.bl_idname == "ShaderNodeTexImage" for node in material.node_tree.nodes))
        # Facing too far from the decal's normal: the top (90 deg off) is inside the box but left out.
        flat = decals.project(target, (0.0, -1.0, 1.9), (0.0, -1.0, 0.0), size=(0.8, 0.8), max_angle=80.0)
        np.testing.assert_allclose(world_co(flat)[:, 1], -1.002, atol=1e-6)
        self.assertEqual(flat.name, "Wall_decal.001")  # the Blender way

    def test_decal_on_rotated_target(self) -> None:
        target = block("Crate", (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
        target.scale = (2.0, 1.0, 1.5)
        target.rotation_euler = (math.radians(20.0), 0.0, math.radians(35.0))
        target.location = (4.0, -2.0, 1.0)
        bpy.context.view_layer.update()
        world = np.array(target.matrix_world)
        location = world[:3, :3] @ np.array([0.5, 0.1, 0.0]) + world[:3, 3]  # on the local +X face
        normal = np.linalg.inv(world[:3, :3]).T @ np.array([1.0, 0.0, 0.0])
        normal /= np.linalg.norm(normal)
        decal = decals.project(target, location.tolist(), normal.tolist(), size=(0.6, 0.4), angle=0.0)
        local = self.check(decal, target, location, normal, (0.6, 0.4), 0.002)
        np.testing.assert_allclose(local[:, 2], 0.002, atol=1e-5)  # all on the one face, offset along it
        uv = uvs(decal)
        np.testing.assert_allclose((uv.min(axis=0), uv.max(axis=0)), ((0.0, 0.0), (1.0, 1.0)), atol=1e-5)

    def test_failed_decal_leaves_nothing(self) -> None:
        target = block("Wall", (-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
        empty = bpy.data.objects.new("Empty", None)
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.images))
        with self.assertRaisesRegex(ValueError, "no faces"):
            _ = decals.project(target, (0.0, -5.0, 1.0), (0.0, -1.0, 0.0), image=decals.textures("CRACK", 16))
        with self.assertRaisesRegex(ValueError, "normal"):
            _ = decals.project(target, (0.0, -1.0, 1.0), (0.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "cell"):
            _ = decals.project(target, (0.0, -1.0, 1.0), (0.0, -1.0, 0.0), cell=(2, 2, 2, 0))
        with self.assertRaisesRegex(TypeError, "target"):
            _ = decals.project(empty, (0.0, -1.0, 1.0), (0.0, -1.0, 0.0))
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials),
                          len(bpy.data.images)), counts)

    def test_failed_decal_keeps_an_image_it_found(self) -> None:
        target = block("Wall", (-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "grime.png")
            source = bpy.data.images.new("source", 8, 8)
            source.filepath_raw = path
            source.file_format = 'PNG'
            source.save()
            bpy.data.images.remove(source)
            existing = bpy.data.images.load(path)
            name = existing.name
            # A failure after the picture is found (mocked: nothing in the scene makes the mesh fail).
            with mock.patch.object(decals, "_build", side_effect=RuntimeError("no mesh")):
                with self.assertRaisesRegex(RuntimeError, "no mesh"):
                    _ = decals.project(target, (0.0, -1.0, 1.0), (0.0, -1.0, 0.0), image=path)
                self.assertIn(name, bpy.data.images)  # the image was there before: it stays
                bpy.data.images.remove(existing)
                with self.assertRaisesRegex(RuntimeError, "no mesh"):
                    _ = decals.project(target, (0.0, -1.0, 1.0), (0.0, -1.0, 0.0), image=path)
                self.assertEqual(len(bpy.data.images), 0)  # one it loaded goes


class ScatterTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def atlas(self) -> tuple[npt.NDArray[np.float32], dict[str, tuple[int, int]]]:
        cells = {kind.lower(): decals.textures(kind, 32, seed=k) for k, kind in enumerate(decals.DECAL_KINDS)}
        return image.atlas(cells, columns=3, cell_size=32, origin="BOTTOM")

    def test_scatter_base(self) -> None:
        building = block("Building", (-5.0, -3.0, 0.0), (5.0, 3.0, 8.0))
        rules = [{"kind": "grime", "count": 8, "where": "BASE", "size": [0.6, 1.0]},
                 {"kind": "crack", "count": 4, "where": "EDGES", "size": [0.4, 0.6]}]
        made = decals.scatter(building, self.atlas(), rules=rules, seed=3)
        self.assertEqual(len(made), 12)
        base = [obj for obj in made if obj["agent_decal"]["kind"] == "grime"]
        self.assertEqual(len(base), 8)
        for obj in base:
            centre = np.array(obj["agent_decal"]["location"])
            self.assertLess(float(centre[2]), 0.5)  # within 0.5 m of the ground (the building's foot)
            self.assertAlmostEqual(abs(float(np.array(obj["agent_decal"]["normal"])[2])), 0.0, places=6)  # on walls
        materials = {mesh_of(obj).materials[0] for obj in made}
        self.assertEqual(len(materials), 1)  # one atlas material for all
        first = [tuple(obj["agent_decal"]["location"]) for obj in made]
        for obj in made:
            bpy.data.objects.remove(obj)
        again = [tuple(obj["agent_decal"]["location"]) for obj in decals.scatter(building, self.atlas(), rules=rules,
                                                                                 seed=3)]
        self.assertEqual(again, first)  # the same seed, the same decals

    def test_scatter_errors(self) -> None:
        building = block("Building", (-5.0, -3.0, 0.0), (5.0, 3.0, 8.0))
        before = (len(bpy.data.objects), len(bpy.data.materials), len(bpy.data.images))
        with self.assertRaisesRegex(ValueError, r"rules\[0\]\.kind"):
            _ = decals.scatter(building, self.atlas(), rules=[{"kind": "moss", "count": 2, "where": "BASE"}])
        with self.assertRaisesRegex(ValueError, r"rules\[1\]\.where"):
            _ = decals.scatter(building, self.atlas(), rules=[{"kind": "grime", "count": 2, "where": "BASE"},
                                                              {"kind": "grime", "count": 2, "where": "ROOF"}])
        self.assertEqual((len(bpy.data.objects), len(bpy.data.materials), len(bpy.data.images)), before)

    def test_scatter_count_limit(self) -> None:
        building = block("Building", (-5.0, -3.0, 0.0), (5.0, 3.0, 8.0))
        before = (len(bpy.data.objects), len(bpy.data.materials), len(bpy.data.images))
        with self.assertRaisesRegex(ValueError, "rules: 12000 decals"):
            _ = decals.scatter(building, self.atlas(), rules=[{"kind": "grime", "count": 6000, "where": "WALLS"}] * 2)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.materials), len(bpy.data.images)), before)

    def ground(self) -> bpy.types.Object:
        """A 10 m square of 20,000 triangles."""
        bm = bmesh.new()
        _ = bmesh.ops.create_grid(bm, x_segments=100, y_segments=100, size=5.0)
        mesh = bpy.data.meshes.new("Ground")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new("Ground", mesh)
        bpy.context.collection.objects.link(obj)
        return obj

    def test_scatter_size_limit(self) -> None:
        ground = self.ground()
        before = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.images))
        start = time.perf_counter()
        with self.assertRaisesRegex(ValueError, r"rules\[1\]\.size"):  # 120 decals each over the whole ground
            _ = decals.scatter(ground, self.atlas(), rules=[{"kind": "puddle", "count": 5, "where": "GROUND"},
                                                            {"kind": "puddle", "count": 120, "where": "GROUND",
                                                             "size": [100.0, 100.0]}])
        self.assertLess(time.perf_counter() - start, 2.0)  # refused before the work, not after it
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.images)),
                         before)

    def test_scatter_dense_patch_limit(self) -> None:
        ground = self.ground()
        bm = bmesh.new()
        bm.from_mesh(mesh_of(ground))
        wall = [bm.verts.new(co) for co in ((-1e3, 50.0, 0.0), (1e3, 50.0, 0.0), (0.0, 50.0, 1e3))]  # one vast wall
        _ = bm.faces.new(wall)
        bm.to_mesh(mesh_of(ground))
        bm.free()
        before = (len(bpy.data.objects), len(bpy.data.meshes))
        with mock.patch.object(decals, "_MOST_NEAR", 2000), self.assertRaisesRegex(ValueError, "triangles"):
            _ = decals.scatter(ground, self.atlas(), rules=[{"kind": "puddle", "count": 40, "where": "GROUND"}])
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes)), before)  # the mean triangle's huge: counted as met

    def test_scatter_reuses_its_atlas(self) -> None:
        ground = self.ground()
        images, materials = len(bpy.data.images), len(bpy.data.materials)
        rule = [{"kind": "puddle", "count": 2, "where": "GROUND"}]
        first = decals.scatter(ground, self.atlas(), rules=rule, seed=1)
        second = decals.scatter(ground, self.atlas(), rules=rule, seed=2)  # the same sheet again
        self.assertEqual((len(bpy.data.images), len(bpy.data.materials)), (images + 1, materials + 1))
        self.assertEqual(mesh_of(first[0]).materials[0], mesh_of(second[0]).materials[0])
        sheet, layout = self.atlas()
        _ = decals.scatter(ground, (sheet * 0.5, layout), rules=rule)  # another sheet: another image
        self.assertEqual(len(bpy.data.images), images + 2)

    def test_scatter_scale(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 4.0)) @ Matrix.Diagonal((10.0, 6.0, 8.0, 1.0)))
        _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=130, use_grid_fill=True)
        mesh = bpy.data.meshes.new("Dense")
        bm.to_mesh(mesh)
        bm.free()
        dense = bpy.data.objects.new("Dense", mesh)
        bpy.context.collection.objects.link(dense)  # about 200,000 triangles
        start = time.perf_counter()
        _ = decals.project(dense, (0.0, -3.0, 4.0), (0.0, -1.0, 0.0), size=(0.2, 0.2))
        one = time.perf_counter() - start
        start = time.perf_counter()
        made = decals.scatter(dense, self.atlas(), seed=1,
                              rules=[{"kind": "grime", "count": 60, "where": "WALLS", "size": [0.15, 0.25]}])
        many = time.perf_counter() - start
        print(f"one decal in {one:.3f} s, 60 scattered in {many:.3f} s")
        self.assertEqual(len(made), 60)
        self.assertLess(many / one, 15.0)  # the target is read once for the call, not once a decal


class DecalMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for decals (G36)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def atlas(self) -> tuple[npt.NDArray[np.float32], dict[str, tuple[int, int]]]:
        cells = {kind.lower(): decals.textures(kind, 32, seed=k) for k, kind in enumerate(decals.DECAL_KINDS)}
        return image.atlas(cells, columns=3, cell_size=32, origin="BOTTOM")

    def test_scatter_passes_other_errors_on(self) -> None:
        """Only a decal that finds no faces is tried elsewhere: any other ValueError is raised."""
        building = block("Building", (-5.0, -3.0, 0.0), (5.0, 3.0, 8.0))
        with mock.patch.object(decals, "_project", side_effect=ValueError("broken")), \
                self.assertRaisesRegex(ValueError, "broken"):
            _ = decals.scatter(building, self.atlas(), rules=[{"kind": "grime", "count": 2, "where": "WALLS"}])

    def test_scatter_landing_nothing_leaves_nothing(self) -> None:
        """When no decal lands, the atlas image and material the call made are taken away."""
        building = block("Building", (-5.0, -3.0, 0.0), (5.0, 3.0, 8.0))
        before = (len(bpy.data.objects), len(bpy.data.materials), len(bpy.data.images))
        missed = getattr(decals, "_NoSurface", ValueError)
        with mock.patch.object(decals, "_project", side_effect=missed("no faces")):
            made = decals.scatter(building, self.atlas(), rules=[{"kind": "grime", "count": 2, "where": "WALLS"}])
        self.assertEqual(made, [])
        self.assertEqual((len(bpy.data.objects), len(bpy.data.materials), len(bpy.data.images)), before)
