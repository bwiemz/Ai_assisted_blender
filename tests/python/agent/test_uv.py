# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""UV islands, texel density, straightening, packing and distortion (``agent.uv``)."""

import math
import time
import unittest
from collections.abc import Callable, Sequence
from typing import Any, override
from unittest import mock

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import uv
from mathutils import Matrix

Floats = npt.NDArray[np.float64]
Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


def mesh_object(name: str, verts: Sequence[Vec3], faces: Sequence[Sequence[int]],
                uvs: Sequence[Sequence[Vec2]]) -> bpy.types.Object:
    """An object whose face ``f`` has the corner UVs ``uvs[f]`` (in its vertex order)."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(list(verts), [], [list(face) for face in faces])
    layer = mesh.uv_layers.new(name="UVMap")
    assert layer is not None
    layer.uv.foreach_set("vector", np.array([c for face in uvs for c in face], dtype=np.float32).ravel())
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


def grid(xs: Sequence[float], ys: Sequence[float], uv_at: Callable[[int, int], Vec2],
         z_at: Callable[[int, int], float] = lambda _i, _j: 0.0) -> tuple[list[Vec3], list[list[int]], list[list[Vec2]]]:
    """A quad grid through (xs[i], ys[j], z_at(i, j)), counter-clockwise from +Z, with UVs uv_at(i, j)."""
    nx = len(xs)
    verts = [(xs[i], ys[j], z_at(i, j)) for j in range(len(ys)) for i in range(nx)]
    faces: list[list[int]] = []
    uvs: list[list[Vec2]] = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            cells = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            faces.append([b * nx + a for a, b in cells])
            uvs.append([uv_at(a, b) for a, b in cells])
    return verts, faces, uvs


def merge(*parts: tuple[list[Vec3], list[list[int]], list[list[Vec2]]]) -> tuple[list[Vec3], list[list[int]], list[list[Vec2]]]:
    verts: list[Vec3] = []
    faces: list[list[int]] = []
    uvs: list[list[Vec2]] = []
    for part_verts, part_faces, part_uvs in parts:
        faces += [[v + len(verts) for v in face] for face in part_faces]
        verts += part_verts
        uvs += part_uvs
    return verts, faces, uvs


def read_uvs(obj: bpy.types.Object) -> Floats:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    values = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers["UVMap"].uv.foreach_get("vector", values)
    return values.reshape(-1, 2).astype(np.float64)


def write_uvs(obj: bpy.types.Object, values: Floats) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    mesh.uv_layers["UVMap"].uv.foreach_set("vector", values.astype(np.float32).ravel())


def signed_area(points: Floats) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


class UVTestCase(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def update(self) -> None:
        layer = bpy.context.view_layer
        assert layer is not None
        layer.update()


class IslandsTest(UVTestCase):
    def two_islands(self) -> bpy.types.Object:
        """Island 0: 2 x 2 m at 0.25 UV/m; island 1: 1 x 1 m at 0.5 UV/m."""
        big = grid((0.0, 1.0, 2.0), (0.0, 1.0, 2.0), lambda i, j: (0.25 * i, 0.25 * j))
        small = grid((5.0, 6.0), (0.0, 1.0), lambda i, j: (0.6 + 0.5 * i, 0.5 * j))
        return mesh_object("Two", *merge(big, small))

    def test_islands_and_density(self) -> None:
        obj = self.two_islands()
        obj.scale = (2.0, 2.0, 2.0)  # world space: 4 x 4 m and 2 x 2 m
        self.update()
        found = uv.islands(obj)
        self.assertEqual([island.index for island in found], [0, 1])
        self.assertEqual(found[0].faces.tolist(), [0, 1, 2, 3])
        self.assertEqual(found[1].faces.tolist(), [4])
        self.assertAlmostEqual(found[0].uv_area, 0.25, places=6)
        self.assertAlmostEqual(found[0].area_3d, 16.0, places=5)
        np.testing.assert_allclose(found[1].bbox, (0.6, 0.0, 1.1, 0.5), atol=1e-6)
        density = uv.texel_density(obj, 1024)
        np.testing.assert_allclose([d for _i, d in density["islands"]], [128.0, 256.0], rtol=1e-5)
        self.assertAlmostEqual(density["mean"], (128.0 * 16 + 256.0 * 4) / 20, places=3)
        self.assertAlmostEqual(density["stdev"], math.sqrt((16 * 25.6**2 + 4 * 102.4**2) / 20), places=3)
        self.assertEqual((density["min"], density["max"]), (density["islands"][0][1], density["islands"][1][1]))

    def test_set_texel_density(self) -> None:
        obj = self.two_islands()
        result = uv.set_texel_density(obj, 512.0, 2048)
        self.assertEqual(result, {"scaled": [0, 1], "skipped": []})
        found = uv.islands(obj)
        np.testing.assert_allclose([d for _i, d in uv.texel_density(obj, 2048)["islands"]], [512.0, 512.0], rtol=1e-5)
        np.testing.assert_allclose(found[1].bbox, (0.85 - 0.125, 0.25 - 0.125, 0.85 + 0.125, 0.25 + 0.125),
                                   atol=1e-6)  # about its centre
        # Only the islands asked for, each once.
        self.assertEqual(uv.set_texel_density(obj, 256.0, 2048, islands=[1, 1])["scaled"], [1])
        np.testing.assert_allclose([d for _i, d in uv.texel_density(obj, 2048)["islands"]], [512.0, 256.0], rtol=1e-5)

    def test_smart_projected_cube(self) -> None:
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.active_object
        assert obj is not None
        obj.scale = (1.0, 2.0, 0.5)
        self.update()
        _ = bpy.ops.object.mode_set(mode="EDIT")
        with self.assertRaisesRegex(ValueError, "Edit Mode"):
            _ = uv.islands(obj)
        _ = bpy.ops.mesh.select_all(action="SELECT")
        _ = bpy.ops.uv.smart_project()
        _ = bpy.ops.object.mode_set(mode="OBJECT")
        _ = uv.set_texel_density(obj, 512.0, 2048)
        values = [d for _i, d in uv.texel_density(obj, 2048)["islands"]]
        self.assertGreater(len(values), 1)
        np.testing.assert_allclose(values, 512.0, rtol=0.01)

    def test_native_islands(self) -> None:
        # Faces 0 and 2 share an edge with matching UVs; face 1 is cut from both; face 3 is apart.
        verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0),
                 (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (2.0, 1.0, 0.0), (3.0, 1.0, 0.0),
                 (5.0, 0.0, 0.0), (6.0, 0.0, 0.0), (6.0, 1.0, 0.0)]
        faces = [(0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (8, 9, 10)]
        uvs = [[(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)],
               [(0.5, 0.5), (0.6, 0.5), (0.6, 0.6), (0.5, 0.6)],
               [(0.1, 0.0), (0.2, 0.0), (0.2, 0.1), (0.1, 0.1)],
               [(0.8, 0.8), (0.9, 0.8), (0.9, 0.9)]]
        obj = mesh_object("Four", verts, faces, uvs)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        ids = np.frombuffer(_agent.uv_islands(mesh, "UVMap"), dtype=np.int32)
        self.assertEqual(ids.tolist(), [0, 1, 0, 2])  # numbered by first face
        self.assertEqual(uv.overlaps(obj)["islands"], 3)
        with self.assertRaises(ValueError):
            _ = _agent.uv_islands(mesh, "Missing")

    def test_bad_input(self) -> None:
        obj = self.two_islands()
        empty = bpy.data.objects.new("Empty", None)
        with self.assertRaises(TypeError):
            _ = uv.islands(empty)
        with self.assertRaises(ValueError):
            _ = uv.islands(obj, "Missing")
        bad: list[Callable[[], object]] = [
            lambda: uv.texel_density(obj, 0),
            lambda: uv.texel_density(obj, True),
            lambda: uv.set_texel_density(obj, 0.0, 1024),
            lambda: uv.set_texel_density(obj, math.nan, 1024),
            lambda: uv.set_texel_density(obj, 512.0, 1024, islands=[2]),
            lambda: uv.set_texel_density(obj, 512.0, 1024, islands=[True]),
            lambda: uv.straighten(obj, islands=[-1]),
            lambda: uv.distortion(obj, worst=-1),
            lambda: uv.pack([obj], margin_px=-1),
        ]
        before = read_uvs(obj)
        for call in bad:
            with self.assertRaises(ValueError):
                _ = call()
        with self.assertRaises(TypeError):
            _ = uv.set_texel_density(obj, 512.0, 1024, islands="0")  # pyright: ignore[reportArgumentType]
        np.testing.assert_array_equal(read_uvs(obj), before)
        no_uvs = bpy.data.meshes.new("NoUVs")
        holder = bpy.data.objects.new("NoUVs", no_uvs)
        with self.assertRaisesRegex(ValueError, "no UV map"):
            _ = uv.islands(holder)


# Column x positions and row y positions of the strip; it folds up after column 2.
XS = (0.0, 0.5, 1.5, 2.0, 3.0)
YS = (0.0, 1.0, 1.5)


def fold(i: int, _j: int) -> float:
    return 0.0 if i <= 2 else (XS[i] - XS[2]) * math.tan(math.radians(40.0))


class StaleMatrixTest(UVTestCase):
    def test_scale_set_in_the_same_script_counts(self) -> None:
        obj = mesh_object("Quad", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [[0, 1, 2, 3]],
                          [[(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)]])
        before = uv.texel_density(obj, 1024)["median"]
        obj.scale = (2.0, 2.0, 2.0)  # No view_layer.update(): matrix_world is still the old one.
        self.assertAlmostEqual(uv.texel_density(obj, 1024)["median"], before / 2.0, places=6)


class ScaleTest(UVTestCase):
    def test_many_islands(self) -> None:
        # 12000 one-quad islands: work per island must not grow with the mesh (each call took 4 to
        # 16 s here when every island scanned every corner).
        rng = np.random.default_rng(1)
        count, side = 12000, 110
        sizes = rng.uniform(0.3, 1.0, (count, 2))
        offsets = rng.uniform(0.0, 0.9, (count, 2))
        verts: list[Vec3] = []
        faces: list[list[int]] = []
        uvs: list[list[Vec2]] = []
        for k, ((w, h), (u, v)) in enumerate(zip(sizes.tolist(), offsets.tolist(), strict=True)):
            x, y, base = (k % side) * 2.0, (k // side) * 2.0, len(verts)
            verts += [(x, y, 0.0), (x + w, y, 0.0), (x + w, y + h, 0.0), (x, y + h, 0.0)]
            faces.append([base, base + 1, base + 2, base + 3])
            uvs.append([(u, v), (u + w * 0.1, v), (u + w * 0.1, v + h * 0.1), (u, v + h * 0.1)])
        obj = mesh_object("Many", verts, faces, uvs)
        limits: dict[str, tuple[Callable[[], object], float]] = {
            "set_texel_density": (lambda: uv.set_texel_density(obj, 512.0, 2048), 1.0),
            "straighten": (lambda: uv.straighten(obj), 5.0),
            "pack": (lambda: uv.pack([obj], margin_px=2), 8.0),
        }
        for name, (call, limit) in limits.items():
            start = time.perf_counter()
            _ = call()
            self.assertLess(time.perf_counter() - start, limit, name)
        self.assertEqual(uv.overlaps(obj)["overlapping_faces"], 0)


class StraightenTest(UVTestCase):
    def strip(self, layout: Callable[[float, float], Vec2], extra: bool = False) -> bpy.types.Object:
        """The folded strip with UVs ``layout(x, y)`` plus jitter, and optionally a triangle and a
        three-quad pole as islands 1 and 2."""
        rng = np.random.default_rng(5)
        jitter = rng.normal(0.0, 0.004, (len(XS), len(YS), 2))

        def uv_at(i: int, j: int) -> Vec2:
            u, v = layout(XS[i] * 0.1, YS[j] * 0.1)
            return u + float(jitter[i, j, 0]), v + float(jitter[i, j, 1])

        parts = [grid(XS, YS, uv_at, fold)]
        if extra:
            triangle = ([(10.0, 0.0, 0.0), (11.0, 0.0, 0.0), (10.0, 1.0, 0.0)], [[0, 1, 2]],
                        [[(0.8, 0.8), (0.9, 0.8), (0.8, 0.9)]])
            ring = [(20.0 + math.cos(k * math.pi / 3), math.sin(k * math.pi / 3), 0.0) for k in range(6)]
            pole_verts = [(20.0, 0.0, 0.0), *ring]
            pole_faces = [[0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6, 1]]
            pole_uvs = [[(0.7 + 0.02 * pole_verts[v][0] - 0.4, 0.7 + 0.02 * pole_verts[v][1]) for v in f] for f in pole_faces]
            parts += [triangle, (pole_verts, pole_faces, pole_uvs)]
        return mesh_object("Strip", *merge(*parts))

    def columns_and_rows(self, obj: bpy.types.Object) -> tuple[Floats, Floats]:
        """Each strip vertex's straightened UV, as [column][row] -> (u, v)."""
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        values = read_uvs(obj)
        result = np.zeros((len(XS), len(YS), 2))
        for corner, loop in enumerate(mesh.loops):
            if loop.vertex_index < len(XS) * len(YS):
                result[loop.vertex_index % len(XS), loop.vertex_index // len(XS)] = values[corner]
        return result[..., 0], result[..., 1]

    def expected_steps(self) -> tuple[Floats, Floats]:
        widths = np.array([math.dist((XS[i], fold(i, 0)), (XS[i + 1], fold(i + 1, 0))) for i in range(len(XS) - 1)])
        return widths, np.diff(YS)

    def test_straightens_a_folded_strip(self) -> None:
        obj = self.strip(lambda x, y: (0.2 + x, 0.3 + y), extra=True)
        before = uv.islands(obj)[0]
        result = uv.straighten(obj)
        self.assertEqual(result["straightened"], [0])
        self.assertEqual([index for index, _why in result["skipped"]], [1, 2])
        self.assertIn("quads", result["skipped"][0][1])
        self.assertIn("pole", result["skipped"][1][1])
        u, v = self.columns_and_rows(obj)
        np.testing.assert_allclose(u - u[:, :1], 0.0, atol=1e-6)  # columns share u
        np.testing.assert_allclose(v - v[:1, :], 0.0, atol=1e-6)  # rows share v
        widths, heights = self.expected_steps()
        scale = np.diff(u[:, 0])[0] / widths[0]
        np.testing.assert_allclose(np.diff(u[:, 0]), widths * scale, rtol=1e-5)  # world lengths
        np.testing.assert_allclose(np.diff(v[0, :]), heights * scale, rtol=1e-5)
        after = uv.islands(obj)[0]
        self.assertAlmostEqual(after.uv_area, before.uv_area, places=6)  # density kept
        np.testing.assert_allclose(np.add(after.bbox[:2], after.bbox[2:]), np.add(before.bbox[:2], before.bbox[2:]),
                                   atol=1e-6)  # centred where it was

    def test_faces_starting_at_any_corner(self) -> None:
        # Imported meshes start their faces' corner lists anywhere; the area that keeps the density
        # must still sum each face's own corners (a chain through all of them happens to agree
        # when every face starts at the same corner).
        verts, faces, uvs = grid([0.0, 1.0, 2.5, 3.0], [0.0, 0.5, 2.0], lambda i, j: (0.1 + 0.1 * i, 0.2 + 0.15 * j))
        turned = [(face[f % 4:] + face[:f % 4], corner_uvs[f % 4:] + corner_uvs[:f % 4])
                  for f, (face, corner_uvs) in enumerate(zip(faces, uvs, strict=True))]
        obj = mesh_object("Turned", verts, [face for face, _uvs in turned], [corner_uvs for _face, corner_uvs in turned])
        before = uv.islands(obj)[0]
        self.assertEqual(uv.straighten(obj)["straightened"], [0])
        self.assertAlmostEqual(uv.islands(obj)[0].uv_area, before.uv_area, places=6)

    def test_keeps_the_layout_s_orientation(self) -> None:
        layouts: dict[str, tuple[Callable[[float, float], Vec2], tuple[int, int]]] = {
            # (the UV axis that changes from column to column, the one that changes from row to
            # row): 1 is u, 2 is v, negative where it decreases.
            "turned": (lambda x, y: (0.5 - y, 0.1 + x), (2, -1)),
            "mirrored": (lambda x, y: (0.2 + x, 0.6 - y), (1, -2)),
        }
        for name, (layout, (column_axis, row_axis)) in layouts.items():
            with self.subTest(name):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                obj = self.strip(layout)
                sign_before = math.copysign(1.0, signed_area(read_uvs(obj)[:4]))
                self.assertEqual(uv.straighten(obj)["straightened"], [0])
                u, v = self.columns_and_rows(obj)
                along_columns = (u, v)[abs(column_axis) - 1]  # changes from column to column
                along_rows = (u, v)[abs(row_axis) - 1]
                np.testing.assert_allclose(along_columns - along_columns[:, :1], 0.0, atol=1e-6)
                np.testing.assert_allclose(along_rows - along_rows[:1, :], 0.0, atol=1e-6)
                self.assertTrue(np.all(np.sign(np.diff(along_columns[:, 0])) == math.copysign(1, column_axis)))
                self.assertTrue(np.all(np.sign(np.diff(along_rows[0, :])) == math.copysign(1, row_axis)))
                self.assertEqual(math.copysign(1.0, signed_area(read_uvs(obj)[:4])), sign_before)

    def test_islands_cut_by_a_seam_straighten_apart(self) -> None:
        # One folded strip in 3D, cut in UV between columns 2 and 3: two islands, both straightened.
        rng = np.random.default_rng(9)
        jitter = rng.normal(0.0, 0.004, (len(XS), len(YS), 2))
        verts, faces, uvs = grid(XS, YS, lambda i, j: (0.2 + 0.1 * XS[i] + float(jitter[i, j, 0]),
                                                       0.3 + 0.1 * YS[j] + float(jitter[i, j, 1])), fold)
        columns = len(XS) - 1
        uvs = [[(u + 0.1, v) for u, v in face] if f % columns >= 2 else face for f, face in enumerate(uvs)]
        obj = mesh_object("Seam", verts, faces, uvs)
        self.assertEqual(len(uv.islands(obj)), 2)
        self.assertEqual(uv.straighten(obj)["straightened"], [0, 1])
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        values = read_uvs(obj)
        by_column: dict[tuple[int, int], list[float]] = {}  # (island side, column) -> u
        for corner, loop in enumerate(mesh.loops):
            i = loop.vertex_index % len(XS)
            side = int(corner // 4 % columns >= 2)
            by_column.setdefault((side, i), []).append(float(values[corner, 0]))
        for column, us in by_column.items():
            self.assertLess(max(us) - min(us), 1e-6, column)

    def test_slit_islands_are_skipped(self) -> None:
        # 3 x 3 quads; the edge between faces 0 and 1 is cut at its boundary end, so vertex (1, 0)
        # has two UVs, while the faces stay joined through the row above.
        verts, faces, uvs = grid((0.0, 1.0, 2.0, 3.0), (0.0, 1.0, 2.0, 3.0), lambda i, j: (0.1 * i, 0.1 * j))
        uvs[0][1] = (uvs[0][1][0] - 0.03, uvs[0][1][1])
        obj = mesh_object("Slit", verts, faces, uvs)
        self.assertEqual(len(uv.islands(obj)), 1)
        result = uv.straighten(obj)
        self.assertEqual(result["straightened"], [])
        self.assertIn("slit", result["skipped"][0][1])


class PackTest(UVTestCase):
    def scattered(self) -> tuple[list[bpy.types.Object], Floats]:
        """20 rectangles (12 on one mesh, 8 on another) of random size, turned and overlapping in
        UV, plus a linked duplicate of the first; and their world sizes."""
        rng = np.random.default_rng(7)
        sizes = rng.uniform(0.2, 1.5, (20, 2))
        objects: list[bpy.types.Object] = []
        for name, chosen in (("A", range(12)), ("B", range(12, 20))):
            verts: list[Vec3] = []
            faces: list[list[int]] = []
            uvs: list[list[Vec2]] = []
            for k in chosen:
                w, h = sizes[k]
                base = len(verts)
                verts += [(3.0 * k, 0.0, 0.0), (3.0 * k + w, 0.0, 0.0), (3.0 * k + w, h, 0.0), (3.0 * k, h, 0.0)]
                faces.append([base, base + 1, base + 2, base + 3])
                angle = rng.uniform(0.0, math.tau)
                c, s = math.cos(angle), math.sin(angle)
                offset = rng.uniform(0.2, 0.6, 2)
                corners = np.array([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]) * 0.2
                uvs.append([(float(x * c - y * s + offset[0]), float(x * s + y * c + offset[1])) for x, y in corners])
            objects.append(mesh_object(name, verts, faces, uvs))
        duplicate = bpy.data.objects.new("A.dup", objects[0].data)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(duplicate)
        return [*objects, duplicate], sizes

    def boxes(self, objects: Sequence[bpy.types.Object]) -> Floats:
        """Each face's UV bounding box (u0, v0, u1, v1): one face per island here."""
        result: list[Floats] = []
        for obj in objects:
            values = read_uvs(obj).reshape(-1, 4, 2)
            result.extend(np.concatenate((face.min(axis=0), face.max(axis=0))) for face in values)
        return np.array(result)

    def assert_separated(self, boxes: Floats, gap: float) -> None:
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                apart = max(boxes[b, 0] - boxes[a, 2], boxes[a, 0] - boxes[b, 2],
                            boxes[b, 1] - boxes[a, 3], boxes[a, 1] - boxes[b, 3])
                self.assertGreaterEqual(apart, gap * (1.0 - 1e-4), f"islands {a} and {b}")

    def test_packs_without_overlap(self) -> None:
        objects, _sizes = self.scattered()
        before = np.array([abs(signed_area(face)) for obj in objects[:2] for face in read_uvs(obj).reshape(-1, 4, 2)])
        result = uv.pack(objects, texture_size=1024, margin_px=4)
        self.assertEqual(result["islands"], 20)  # the duplicate's mesh is packed once
        self.assertGreater(result["utilization"], 0.78)  # 0.81 tallest first; 0.76 in input order
        boxes = self.boxes(objects[:2])
        self.assertGreaterEqual(float(boxes[:, :2].min()), 2 / 1024 * (1.0 - 1e-4))  # half a margin to the edge
        self.assertLessEqual(float(boxes[:, 2:].max()), 1.0 - 2 / 1024 * (1.0 - 1e-4))
        self.assert_separated(boxes, 4 / 1024)
        after = np.array([abs(signed_area(face)) for obj in objects[:2] for face in read_uvs(obj).reshape(-1, 4, 2)])
        np.testing.assert_allclose(after / before, result["scale"] ** 2, rtol=1e-4)  # relative sizes kept
        self.assertAlmostEqual(result["utilization"], float(after.sum()), places=5)
        for obj in objects[:2]:
            self.assertEqual(uv.overlaps(obj)["overlapping_faces"], 0)
        # Each rectangle lies flat: its long side along u.
        np.testing.assert_array_less(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0] + 1e-6)

    def test_options(self) -> None:
        objects, sizes = self.scattered()
        first = read_uvs(objects[0])
        _ = uv.pack(objects, rotate=False)
        moved = read_uvs(objects[0])
        # Not turned: each island's edges only scaled.
        edges_before = (first.reshape(-1, 4, 2)[:, 1] - first.reshape(-1, 4, 2)[:, 0])
        edges_after = (moved.reshape(-1, 4, 2)[:, 1] - moved.reshape(-1, 4, 2)[:, 0])
        ratio = np.linalg.norm(edges_after, axis=1) / np.linalg.norm(edges_before, axis=1)
        np.testing.assert_allclose(edges_after, edges_before * ratio[:, None], atol=1e-6)
        # One density for all, whatever each had.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        objects, sizes = self.scattered()
        a = read_uvs(objects[0]).reshape(-1, 4, 2)
        a[0] = (a[0] - a[0].mean(axis=0)) * 3.0 + a[0].mean(axis=0)  # island 0 three times as dense
        write_uvs(objects[0], a.reshape(-1, 2))
        _ = uv.pack(objects, keep_density=False, margin_px=0)
        densities = [abs(signed_area(face)) / (w * h) for obj in objects[:2]
                     for face, (w, h) in zip(read_uvs(obj).reshape(-1, 4, 2), sizes[:12] if obj.name == "A" else sizes[12:],
                                             strict=True)]
        np.testing.assert_allclose(densities, densities[0], rtol=1e-4)

    def test_cannot_fit(self) -> None:
        objects, _sizes = self.scattered()
        before = read_uvs(objects[0])
        with self.assertRaisesRegex(ValueError, "do not fit"):
            _ = uv.pack(objects, texture_size=64, margin_px=16)
        np.testing.assert_array_equal(read_uvs(objects[0]), before)  # nothing written
        with self.assertRaises(ValueError):
            _ = uv.pack([])


class DistortionTest(UVTestCase):
    def test_a_true_grid_has_none(self) -> None:
        obj = mesh_object("Grid", *grid((0.0, 0.5, 1.0, 2.0), (0.0, 1.0, 1.25), lambda i, j: (0.0, 0.0)))
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        positions = np.array([mesh.vertices[loop.vertex_index].co[:2] for loop in mesh.loops])
        write_uvs(obj, positions * 0.3 + 0.1)
        report = uv.distortion(obj)
        for key in ("area", "angle"):
            self.assertAlmostEqual(report[key]["mean"], 0.0, places=5)
            self.assertAlmostEqual(report[key]["max"], 0.0, places=4)
        self.assertEqual(report["worst_faces"], [])

    def test_stretch_and_shear(self) -> None:
        square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        verts = [(x + 2.0 * k, y, 0.0) for k in range(3) for x, y in square]
        faces = [[4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3] for k in range(3)]
        s = 0.25
        uvs = [[(s * x, s * y) for x, y in square],
               [(0.3 + s * (x + y), s * y) for x, y in square],  # sheared 45 degrees: same area
               [(0.6 + 2.0 * s * x, s * y) for x, y in square]]  # twice as wide
        report = uv.distortion(mesh_object("Three", verts, faces, uvs), worst=2)
        # Mean ratio 4/3 s^2: faces at s^2 are 3/4 of it, the wide one 3/2.
        expected = [abs(math.log2(0.75)), abs(math.log2(0.75)), abs(math.log2(1.5))]
        self.assertAlmostEqual(report["area"]["mean"], sum(expected) / 3, places=5)
        self.assertAlmostEqual(report["area"]["max"], expected[2], places=5)
        self.assertAlmostEqual(report["angle"]["max"], 45.0, places=3)
        self.assertAlmostEqual(report["angle"]["mean"], 15.0, places=3)
        self.assertEqual([entry["face"] for entry in report["worst_faces"]], [1, 2])
        self.assertAlmostEqual(report["worst_faces"][0]["angle"], 45.0, places=3)


def segment_distances(points: Floats, starts: Floats, ends: Floats) -> Floats:
    """Each point's distance (rows) to each segment (columns)."""
    along = ends - starts
    length = np.maximum((along * along).sum(axis=1), 1e-30)
    t = np.clip(((points[:, None] - starts[None]) * along[None]).sum(axis=2) / length[None], 0.0, 1.0)
    return np.linalg.norm(points[:, None] - (starts[None] + t[..., None] * along[None]), axis=2)


class LightmapTest(UVTestCase):
    def blocks(self) -> bpy.types.Object:
        """Boxes of 1, 2 and 1 m whose "UVMap" islands lie on one another (each box unwrapped alike,
        as kit pieces are), then a "Detail" map, the one that renders."""
        bm = bmesh.new()
        _ = bm.loops.layers.uv.new("UVMap")
        for size, x in ((1.0, 0.0), (2.0, 3.0), (1.0, 6.0)):
            _ = bmesh.ops.create_cube(bm, size=size, matrix=Matrix.Translation((x, 0.0, 0.0)), calc_uvs=True)
        mesh = bpy.data.meshes.new("Blocks")
        bm.to_mesh(mesh)
        bm.free()
        detail = mesh.uv_layers.new(name="Detail")
        assert detail is not None
        detail.uv.foreach_set("vector", (self.values(mesh, "UVMap") * 3.0 + 0.1).astype(np.float32).ravel())
        mesh.uv_layers.active_index = 0
        detail.active_render = True
        obj = bpy.data.objects.new("Blocks", mesh)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(obj)
        return obj

    @staticmethod
    def values(mesh: bpy.types.Mesh, name: str) -> Floats:
        values = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
        mesh.uv_layers[name].uv.foreach_get("vector", values)
        return values.reshape(-1, 2).astype(np.float64)

    def smallest_gap(self, obj: bpy.types.Object, name: str) -> float:
        """The least UV distance between edges of different islands (every corner's edge, by brute force)."""
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        points = self.values(mesh, name)
        island_of = np.zeros(len(points), dtype=np.int64)
        for island in uv.islands(obj, name):
            island_of[island.corners] = island.index
        following = np.arange(len(points)) + 1
        for polygon in mesh.polygons:
            following[polygon.loop_start + polygon.loop_total - 1] = polygon.loop_start
        ends = points[following]
        apart = island_of[:, None] != island_of[None, :]
        to_edges = segment_distances(points, points, ends)  # a corner to every edge
        both = np.minimum(to_edges, to_edges.T)  # either edge's corner to the other edge
        return float(both[apart].min())

    def test_lightmap_uv(self) -> None:
        obj = self.blocks()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertGreater(uv.overlaps(obj, "UVMap")["overlapping_faces"], 0)  # the boxes share UV space
        before = {name: self.values(mesh, name) for name in ("UVMap", "Detail")}
        result = uv.lightmap(obj)
        self.assertEqual(result["uv_map"], "Lightmap")
        self.assertEqual(mesh.uv_layers.keys(), ["UVMap", "Lightmap", "Detail"])  # second, where engines look
        for name, values in before.items():
            np.testing.assert_array_equal(self.values(mesh, name), values)
        active = mesh.uv_layers.active
        assert active is not None
        self.assertEqual(active.name, "UVMap")
        self.assertEqual([layer.name for layer in mesh.uv_layers if layer.active_render], ["Detail"])
        report = uv.overlaps(obj, "Lightmap")
        self.assertEqual((report["overlapping_faces"], report["out_of_bounds_faces"], report["flipped_faces"]),
                         (0, 0, 0))
        found = uv.islands(obj, "Lightmap")
        self.assertEqual(result["islands"], len(found))
        self.assertEqual(len(found), len(uv.islands(obj, "UVMap")))
        density = [island.uv_area / island.area_3d for island in found]
        np.testing.assert_allclose(density, density[0], rtol=1e-3)  # each island at its world size
        self.assertAlmostEqual(result["utilization"], sum(island.uv_area for island in found), places=5)
        gap = self.smallest_gap(obj, "Lightmap") * 64
        self.assertGreaterEqual(gap, 2.0 * (1.0 - 1e-3))  # padding texels at the resolution
        self.assertAlmostEqual(result["min_gap_texels"], gap, places=3)
        self.assertEqual(mesh["agent_lightmap"].to_dict(), {"uv_map": "Lightmap", "resolution": 64})
        # Again, finer: the map is replaced in its place.
        again = uv.lightmap(obj, resolution=128, padding=4)
        self.assertEqual(mesh.uv_layers.keys(), ["UVMap", "Lightmap", "Detail"])
        self.assertGreaterEqual(self.smallest_gap(obj, "Lightmap") * 128, 4.0 * (1.0 - 1e-3))
        self.assertGreaterEqual(again["min_gap_texels"], 4.0 * (1.0 - 1e-3))
        self.assertEqual(mesh["agent_lightmap"].to_dict(), {"uv_map": "Lightmap", "resolution": 128})
        np.testing.assert_array_equal(self.values(mesh, "Detail"), before["Detail"])

    def test_lightmap_of_one_map(self) -> None:
        stacked = merge(grid((0.0, 1.0), (0.0, 1.0), lambda i, j: (0.5 * i, 0.5 * j)),
                        grid((2.0, 4.0), (0.0, 1.0), lambda i, j: (0.5 * i, 0.5 * j)))
        obj = mesh_object("Lone", *stacked)
        result = uv.lightmap(obj, uv_map="LM", resolution=32, padding=1)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(mesh.uv_layers.keys(), ["UVMap", "LM"])
        self.assertEqual(result["islands"], 2)
        self.assertEqual(uv.overlaps(obj, "LM")["overlapping_faces"], 0)
        self.assertGreaterEqual(result["min_gap_texels"], 1.0 * (1.0 - 1e-3))
        found = uv.islands(obj, "LM")
        self.assertAlmostEqual(found[1].uv_area / found[0].uv_area, 2.0, places=3)  # 2 m against 1 m

    def test_lightmap_gap_search(self) -> None:
        """The least gap between islands is the one a brute force finds, for scattered islands of
        every size with jagged borders; and long islands side by side, whose every border edge a
        plain search would measure against the other's every edge, take little time."""
        rng = np.random.default_rng(11)
        load = uv._load  # pyright: ignore[reportPrivateUsage] (the search is measured on its own)
        gap_of = uv._smallest_gap  # pyright: ignore[reportPrivateUsage]
        for case in range(6):
            with self.subTest(case=case):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                verts: list[Vec3] = []
                faces: list[list[int]] = []
                uvs: list[list[Vec2]] = []
                boxes: list[Floats] = []
                while len(boxes) < 8:
                    cols, rows = int(rng.integers(1, 12)), int(rng.integers(1, 6))
                    width, height = float(rng.uniform(0.02, 0.3)), float(rng.uniform(0.02, 0.3))
                    corner = rng.uniform(0.0, 0.7, 2)
                    jitter = rng.uniform(-0.3, 0.3, (cols + 1, rows + 1, 2)) * (width / cols, height / rows)
                    at = np.array([[corner + (i * width / cols, j * height / rows) + jitter[i, j]
                                    for j in range(rows + 1)] for i in range(cols + 1)])
                    box = np.array((at[..., 0].min(), at[..., 1].min(), at[..., 0].max(), at[..., 1].max()))
                    if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in boxes):
                        continue
                    boxes.append(box)
                    height3d = float(len(boxes))  # each island apart in 3D too
                    v, f, u = grid([float(i) for i in range(cols + 1)], [float(j) for j in range(rows + 1)],
                                   lambda i, j, at=at: (float(at[i, j, 0]), float(at[i, j, 1])),
                                   lambda _i, _j, z=height3d: z)
                    faces += [[k + len(verts) for k in face] for face in f]
                    verts += v
                    uvs += u
                obj = mesh_object("Scatter", verts, faces, uvs)
                found = gap_of(load(obj, "UVMap"))
                assert found is not None
                self.assertAlmostEqual(found, self.smallest_gap(obj, "UVMap"), delta=1e-7)
        # Two 1 x 0.01 strips 0.002 apart, 8000 quads each.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        verts, faces, uvs = [], [], []
        quads = 8000
        for k, low in enumerate((0.0, 0.012)):
            v, f, u = grid([i / quads for i in range(quads + 1)], [2.0 * k, 2.0 * k + 1.0],
                           lambda i, j, low=low: (i / quads, low + 0.01 * j))
            faces += [[n + len(verts) for n in face] for face in f]
            verts += v
            uvs += u
        data = load(mesh_object("Strips", verts, faces, uvs), "UVMap")
        began = time.perf_counter()
        found = gap_of(data)
        took = time.perf_counter() - began
        assert found is not None
        self.assertAlmostEqual(found, 0.002, delta=1e-6)
        self.assertLess(took, 2.0)

    def test_lightmap_bad_input(self) -> None:
        obj = self.blocks()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        names, kept = mesh.uv_layers.keys(), {n: self.values(mesh, n) for n in ("UVMap", "Detail")}
        cases: list[tuple[dict[str, Any], str]] = [
            ({"resolution": 0}, "resolution"), ({"resolution": True}, "resolution"),
            ({"resolution": 2.5}, "resolution"), ({"padding": -1}, "padding"), ({"padding": "2"}, "padding"),
            ({"uv_map": ""}, "uv_map"), ({"uv_map": 3}, "uv_map"), ({"source": "Nope"}, "Nope"),
            ({"source": 7}, "source"), ({"uv_map": "UVMap"}, "UVMap"),
            ({"uv_map": "Detail"}, "Detail"),  # not a lightmap of its own: kept
            ({"resolution": 4, "padding": 4}, "fit"),
        ]
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = uv.lightmap(obj, **options)
            self.assertEqual(mesh.uv_layers.keys(), names)
            for name, values in kept.items():
                np.testing.assert_array_equal(self.values(mesh, name), values)
            self.assertIsNone(mesh.get("agent_lightmap"))
        empty = bpy.data.objects.new("Empty", None)
        with self.assertRaises(TypeError):
            _ = uv.lightmap(empty)
        bare = bpy.data.objects.new("Bare", bpy.data.meshes.new("Bare"))
        bare_mesh = bare.data
        assert isinstance(bare_mesh, bpy.types.Mesh)
        bare_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0)], [], [(0, 1, 2)])
        with self.assertRaisesRegex(ValueError, "no UV map"):
            _ = uv.lightmap(bare)

    def test_lightmap_failure_after_packing_keeps_uv_maps(self) -> None:
        """A failure after the pack (the gap or overlap report, or the record) leaves the UV maps
        and the record as they were."""
        obj = self.blocks()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        before = {layer.name: self.values(mesh, layer.name) for layer in mesh.uv_layers}
        with mock.patch.object(uv, "overlaps", side_effect=RuntimeError("report")), \
                self.assertRaisesRegex(RuntimeError, "report"):
            _ = uv.lightmap(obj)
        self.assertEqual(mesh.uv_layers.keys(), list(before))
        for name, values in before.items():
            np.testing.assert_array_equal(self.values(mesh, name), values)
        self.assertIsNone(mesh.get("agent_lightmap"))

    def test_lightmap_restore_failure_keeps_the_cause(self) -> None:
        """When putting the UV maps back fails too, the error raised is the one that stopped the
        lightmap, with a note naming the failed restore."""
        obj = self.blocks()
        real = uv._set_uv_maps  # pyright: ignore[reportPrivateUsage] (the restore, made to fail)
        calls: list[int] = []

        def flaky(*args: Any, **kwargs: Any) -> None:
            calls.append(1)
            if len(calls) > 1:
                raise OSError("restore")
            real(*args, **kwargs)

        with mock.patch.object(uv, "_set_uv_maps", side_effect=flaky), \
                mock.patch.object(uv, "pack", side_effect=RuntimeError("pack")), \
                self.assertRaisesRegex(RuntimeError, "pack") as caught:
            _ = uv.lightmap(obj)
        notes: list[str] = getattr(caught.exception, "__notes__", [])
        self.assertTrue(any("restore" in note for note in notes), notes)



class PackHelpersTest(unittest.TestCase):
    """``_agent.uv_skyline`` and ``_agent.uv_upright``, which ``uv.pack`` stands on."""

    @staticmethod
    def skyline(sizes: list[tuple[float, float]], order: list[int]) -> np.ndarray | None:
        found = _agent.uv_skyline(np.array(sizes, np.float64), np.array(order, np.int32))
        return None if found is None else np.frombuffer(found, np.float64).reshape(-1, 2)

    def test_skyline_places_lowest_then_leftmost(self) -> None:
        placed = self.skyline([(0.5, 0.5), (0.5, 0.25), (0.5, 0.25), (1.0, 0.25)], [0, 1, 2, 3])
        assert placed is not None
        self.assertEqual(placed.tolist(), [[0.0, 0.0], [0.5, 0.0], [0.5, 0.25], [0.0, 0.5]])
        self.assertIsNone(self.skyline([(0.6, 0.6), (0.6, 0.6)], [0, 1]))
        self.assertIsNone(self.skyline([(1.1, 0.1)], [0]))
        self.assertEqual(len(_agent.uv_skyline(np.zeros((0, 2)), np.zeros(0, np.int32)) or b""), 0)

    def test_skyline_never_overlaps(self) -> None:
        rng = np.random.default_rng(5)
        for _trial in range(40):
            sizes = rng.uniform(0.0, 0.16, (int(rng.integers(1, 60)), 2))
            sizes[rng.random(len(sizes)) < 0.1, 0] = 0.0  # no width at all
            placed = self.skyline(sizes.tolist(), np.argsort(-sizes[:, 1]).tolist())
            if placed is None:
                continue
            self.assertGreaterEqual(placed.min(), 0.0)
            self.assertLessEqual((placed + sizes).max(), 1.0 + 1e-9)
            low, high = placed[:, None], (placed + sizes)[:, None]
            shared = np.minimum(high, high.swapaxes(0, 1)) - np.maximum(low, low.swapaxes(0, 1))
            shared[np.arange(len(sizes)), np.arange(len(sizes))] = 0.0
            self.assertFalse((shared > 1e-9).all(axis=2).any())

    def test_skyline_refuses_a_bad_order(self) -> None:
        for order in ([0, 0], [0, 2], [-1, 0]):
            with self.assertRaises(ValueError):
                _ = self.skyline([(0.1, 0.1), (0.1, 0.1)], order)
        with self.assertRaises(ValueError):
            _ = self.skyline([(0.1, 0.1)], [0, 1])

    def test_upright_turns_rectangles_level(self) -> None:
        rng = np.random.default_rng(6)
        groups: list[np.ndarray] = []
        for _k in range(50):
            inside = rng.uniform(-1.0, 1.0, (20, 2))
            corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
            t = rng.uniform(0.0, 6.0)
            turn = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
            groups.append(np.concatenate((inside, corners)) * (rng.uniform(2.0, 3.0), 1.0) @ turn)
        groups += [np.zeros((3, 2)), np.array([[0.0, 0.0], [1.0, 1.0]]), np.full((4, 2), np.nan)]
        offsets = np.cumsum([0, *map(len, groups)]).astype(np.int32)
        angles = np.frombuffer(_agent.uv_upright(np.concatenate(groups), offsets), np.float64)
        for points, angle in zip(groups[:50], angles[:50].tolist(), strict=True):
            c, s = math.cos(angle), math.sin(angle)
            extent = np.ptp(points @ np.array([[c, s], [-s, c]]), axis=0)
            self.assertGreaterEqual(extent[0], 4.0 - 1e-9)  # lying flat
            self.assertAlmostEqual(extent[1], 2.0, places=9)
        self.assertEqual(angles[50:].tolist(), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
