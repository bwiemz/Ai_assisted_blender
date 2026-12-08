# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Stylized nature: painted leaf atlases (``agent.foliage.textures``), faceted rocks
(``agent.rocks``), terraces and flow maps (``agent.terrain``) and rivers (``agent.water``)."""

import math
import os
import shutil
import tempfile
import time
import unittest
from itertools import pairwise
from pathlib import Path
from typing import Any, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import health, rocks, terrain, water
from agent.foliage import textures
from agent.image import read as read_pixels

Floats = npt.NDArray[np.float64]


def planar_regions(mesh: bpy.types.Mesh, degrees: float = 3.0, least: float = 0.01) -> int:
    """How many regions of edge-joined faces whose normals agree within ``degrees`` cover at
    least ``least`` of the surface each."""
    count = len(mesh.polygons)
    normals = np.zeros(count * 3)
    mesh.polygons.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3)
    areas = np.zeros(count)
    mesh.polygons.foreach_get("area", areas)
    neighbours: list[list[int]] = [[] for _ in range(count)]
    by_edge: dict[tuple[int, int], list[int]] = {}
    for polygon in mesh.polygons:
        for key in polygon.edge_keys:
            by_edge.setdefault((int(key[0]), int(key[1])), []).append(polygon.index)
    for faces in by_edge.values():
        for a in faces:
            neighbours[a].extend(b for b in faces if b != a)
    limit = math.cos(math.radians(degrees))
    region = np.full(count, -1)
    totals: list[float] = []
    for start in range(count):
        if region[start] >= 0:
            continue
        region[start] = len(totals)
        stack, area = [start], 0.0
        while stack:
            face = stack.pop()
            area += float(areas[face])
            for other in neighbours[face]:
                if region[other] < 0 and float(normals[other] @ normals[start]) >= limit:
                    region[other] = len(totals)
                    stack.append(other)
        totals.append(area)
    whole = float(areas.sum())
    return sum(1 for area in totals if area >= least * whole)


def vertices(obj: bpy.types.Object) -> Floats:
    """A mesh object's vertex coordinates, one row each."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    coordinates = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", coordinates)
    return coordinates.reshape(-1, 3)


def ramp() -> terrain.Heightfield:
    """129 x 129 samples 1 m apart rising 0.25 m a column, west to east."""
    return terrain.Heightfield(np.tile(np.arange(129, dtype=np.float32) * 0.25, (129, 1)), 1.0)


def valley() -> terrain.Heightfield:
    """161 x 161 samples 1 m apart: a V-shaped valley winding south, its floor falling 8 cm a metre."""
    rows, columns = np.mgrid[0:161, 0:161].astype(np.float64)
    x, y = columns - 80.0, rows - 80.0
    floor = 15.0 * np.sin(2.0 * math.pi * (y + 80.0) / 160.0)
    return terrain.Heightfield((0.08 * (y + 80.0) + 0.4 * np.abs(x - floor)).astype(np.float32), 1.0)


def segment_distance(points: Floats, line: Floats) -> Floats:
    """Each point's distance to the polyline ``line`` (rows of x, y)."""
    best = np.full(len(points), np.inf)
    for a, b in pairwise(line):
        along = b - a
        t = np.clip(((points - a) @ along) / max(float(along @ along), 1e-30), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(points - (a + t[:, None] * along), axis=1))
    return best


class NatureTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_nature_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_leaf_atlas(self) -> None:
        for kind in textures.ATLAS_KINDS:
            with self.subTest(kind=kind):
                atlas = textures.leaf_atlas(kind, cells=(2, 2), size=256, seed=3)
                self.assertEqual((atlas.shape, atlas.dtype), ((256, 256, 4), np.dtype(np.float32)))
                self.assertTrue(np.all((atlas >= 0.0) & (atlas <= 1.0)))
                cells: list[np.ndarray] = []
                for row in range(2):
                    for column in range(2):
                        cell = atlas[row * 128:(row + 1) * 128, column * 128:(column + 1) * 128]
                        cells.append(cell)
                        covered = cell[..., 3] > 0.5
                        self.assertTrue(0.3 <= float(covered.mean()) <= 0.8, (row, column, float(covered.mean())))
                        # Clear at the cell's edges (the cards' UVs keep 2 % of a cell in), so
                        # neighbouring cells never bleed into one another.
                        for edge in (cell[:2], cell[-2:], cell[:, :2], cell[:, -2:]):
                            self.assertLess(float(edge[..., 3].max()), 0.5)
                        # Fitted inside that margin, not cut by it (a cut leaf shows a straight
                        # edge on the card): the ring just inside it is clear but for the stalk.
                        stalk = np.r_[0:54, 74:128]
                        for ring in (cell[-5:-3], cell[:, 3:5], cell[:, -5:-3], cell[3:5, stalk]):
                            self.assertLess(float(ring[..., 3].max()), 0.5, (row, column))
                        # Green rises from the stalk (the cell's bottom) to the tip.
                        low, high = cell[:43], cell[85:]
                        greens = [float(part[..., 1][part[..., 3] > 0.5].mean()) for part in (low, high)]
                        self.assertGreater(greens[1], greens[0] + 0.05)
                        # The stalk meets the cell's bottom near its middle.
                        bottom = np.flatnonzero(cell[3:8, :, 3].max(axis=0) > 0.5)
                        self.assertGreater(len(bottom), 0)
                        self.assertLess(abs(float(bottom.mean()) - 63.5), 20.0)
                # Blossoms are pale flowers over the leaves; leaves stay within the gradient.
                lit = (atlas[..., :3] @ np.array([0.2126, 0.7152, 0.0722]))[atlas[..., 3] > 0.5]
                tip_light = float(np.array([0.55, 0.75, 0.3]) @ np.array([0.2126, 0.7152, 0.0722]))
                if kind == "BLOSSOM":
                    self.assertGreater(float(np.percentile(lit, 99)), tip_light + 0.1)
                else:
                    self.assertLess(float(np.percentile(lit, 99)), tip_light + 0.05)
                self.assertFalse(np.array_equal(cells[0], cells[1]))
                np.testing.assert_array_equal(atlas, textures.leaf_atlas(kind, cells=(2, 2), size=256, seed=3))
                self.assertFalse(np.array_equal(atlas, textures.leaf_atlas(kind, cells=(2, 2), size=256, seed=4)))
        path = self.folder / "leaves.png"
        atlas = textures.leaf_atlas("MAPLE", cells=(4, 2), size=128, base=(0.5, 0.2, 0.1), tip=(0.9, 0.6, 0.1),
                                    filepath=str(path))
        np.testing.assert_allclose(read_pixels(str(path), origin="BOTTOM"), atlas, atol=1.0 / 255.0 + 1e-6)
        cases: list[tuple[dict[str, Any], str]] = [
            ({"kind": "OAK"}, "kind"), ({"kind": 3}, "kind"), ({"cells": (0, 2)}, "cells"), ({"cells": "2x2"}, "cells"),
            ({"cells": (2, 2, 2)}, "cells"), ({"size": 8}, "size"), ({"size": 64.5}, "size"),
            ({"base": (1.0, 2.0, 0.0)}, "base"), ({"tip": (0.5, 0.5)}, "tip"), ({"seed": -1}, "seed"),
            ({"filepath": ""}, "filepath"), ({"cells": (16, 2), "size": 64}, "cells"),
        ]
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                given: dict[str, Any] = {"size": 64, **options}
                _ = textures.leaf_atlas(**given)

    def test_rock_facets(self) -> None:
        for kind, size in (("BOULDER", (1.0, 1.0, 0.8)), ("CLIFF", (2.0, 1.5, 4.0)), ("SLAB", (2.0, 1.4, 0.4))):
            with self.subTest(kind=kind):
                made = rocks.rock(kind, size=size, facets=24, seed=5, name=kind.title())
                mesh = made.data
                assert isinstance(mesh, bpy.types.Mesh)
                self.assertTrue(17 <= planar_regions(mesh) <= 31, planar_regions(mesh))
                report = health.report(made)
                self.assertEqual((report["boundary_edges"], report["non_manifold_edges"]), (0, 0))
                np.testing.assert_allclose(made.dimensions[:], size, rtol=1e-5)
                coordinates = vertices(made)
                np.testing.assert_allclose(coordinates[:, 2].min(), 0.0, atol=1e-6)  # standing on its origin
                self.assertIsNotNone(mesh.uv_layers.active)
                self.assertTrue(mesh.has_custom_normals)
                self.assertIn(made.name, bpy.context.scene.objects)
                again = rocks.rock(kind, size=size, facets=24, seed=5, name=kind.title())
                self.assertEqual(again.name, f"{kind.title()}.001")
                np.testing.assert_array_equal(coordinates, vertices(again))
                other = vertices(rocks.rock(kind, size=size, facets=24, seed=6))
                self.assertNotEqual(len(other), 0)
                self.assertFalse(np.array_equal(coordinates[:4], other[:4]))
        before = sorted(o.name for o in bpy.data.objects)
        cases: list[tuple[dict[str, Any], str]] = [
            ({"kind": "PEBBLE"}, "kind"), ({"size": (1.0, 0.0, 1.0)}, "size"), ({"size": (1.0, 1.0)}, "size"),
            ({"facets": 2}, "facets"), ({"facets": 8.5}, "facets"), ({"chisel": 1.5}, "chisel"),
            ({"chisel": "deep"}, "chisel"), ({"seed": -2}, "seed"), ({"name": ""}, "name"),
        ]
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = rocks.rock(**options)
            self.assertEqual(sorted(o.name for o in bpy.data.objects), before)

    def test_terrace_steps(self) -> None:
        field = ramp()
        stepped = terrain.terrace(field, steps=8, sharpness=0.7)
        self.assertIsInstance(stepped, terrain.Heightfield)
        self.assertEqual((stepped.data.shape, stepped.cell_size), (field.data.shape, field.cell_size))
        counts, _edges = np.histogram(stepped.data, bins=8 * 16, range=field.height_range)
        peaks = [i for i in range(len(counts)) if counts[i] >= 0.25 * counts.max()
                 and counts[i] > (counts[i - 1] if i else -1) and counts[i] >= (counts[i + 1] if i + 1 < len(counts) else -1)]
        self.assertEqual(len(peaks), 8)
        # The same range, the same order (higher stays higher), and flat treads between steep risers.
        self.assertAlmostEqual(stepped.height_range[0], field.height_range[0], places=5)
        self.assertAlmostEqual(stepped.height_range[1], field.height_range[1], places=4)
        order = np.argsort(field.data[0], kind="stable")
        self.assertTrue(np.all(np.diff(stepped.data[0][order]) >= -1e-5))
        np.testing.assert_allclose(terrain.terrace(field, steps=8, sharpness=0.0).data, field.data, atol=1e-4)
        cases: list[tuple[dict[str, Any], str]] = [
            ({"steps": 0}, "steps"), ({"steps": 2.5}, "steps"), ({"sharpness": 1.0}, "sharpness"),
            ({"sharpness": -0.1}, "sharpness"),
        ]
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = terrain.terrace(field, **options)
        with self.assertRaisesRegex(TypeError, "hf"):
            _ = terrain.terrace(np.zeros((4, 4)))  # pyright: ignore[reportArgumentType]

    def test_flow_downhill(self) -> None:
        field = terrain.generate(128, cell_size=2.0, kind="HILLS", seed=4)
        eroded, maps = terrain.erode(field, seed=4)
        for name, hf, given in (("plain", field, None), ("eroded", eroded, maps)):
            with self.subTest(field=name):
                flow = terrain.flow_map(hf, given)
                self.assertEqual((flow.shape, flow.dtype), ((128, 128, 2), np.dtype(np.float32)))
                lengths = np.linalg.norm(flow, axis=2)
                self.assertGreater(float((np.abs(lengths - 1.0) < 1e-3).mean()), 0.99)
                river = terrain.masks(hf)["flow"] >= 0.6
                self.assertGreater(int(river.sum()), 50)
                grad_y, grad_x = np.gradient(hf.data.astype(np.float64), hf.cell_size)
                downhill = -(flow[..., 0] * grad_x + flow[..., 1] * grad_y)
                self.assertGreater(float((downhill[river] > 0.0).mean()), 0.95)
        with self.assertRaisesRegex(ValueError, "flow"):
            _ = terrain.flow_map(field, {"flow": np.zeros((4, 4), dtype=np.float32)})
        with self.assertRaisesRegex(TypeError, "hf"):
            _ = terrain.flow_map("field")  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(TypeError, "eroded_maps"):
            _ = terrain.flow_map(field, [1, 2])  # pyright: ignore[reportArgumentType]
        # A flow that is not numbers (as an MCP caller might send) is refused by name.
        for flow in ("abc", [[1.0], [1.0, 2.0]], {"a": 1}):
            with self.subTest(flow=flow), self.assertRaisesRegex((TypeError, ValueError), r"eroded_maps\['flow'\]"):
                _ = terrain.flow_map(field, {"flow": flow})  # pyright: ignore[reportArgumentType]

    def test_river_on_plateaus(self) -> None:
        # Every cell of a flat tread is a pit: tracing stays linear in the cells (513 x 513 with
        # exact plateaus took ~7 s when each pit rescanned the field).
        rows, columns = np.mgrid[0:513, 0:513].astype(np.float64)
        x, y = columns - 256.0, rows - 256.0
        floor = 51.3 * np.sin(2.0 * math.pi * (y + 256.0) / 512.0)
        heights = np.floor((0.08 * (y + 256.0) + 0.4 * np.abs(x - floor)) / 2.0) * 2.0
        field = terrain.Heightfield(heights.astype(np.float32), 1.0)
        start = time.perf_counter()
        try:
            _ = water.river(field, out_dir=str(self.folder))
        except ValueError as error:
            self.assertIn("no river", str(error))
        self.assertLess(time.perf_counter() - start, 2.0)

    def test_leaf_atlas_any_cell_shape(self) -> None:
        # The cards stretch a cell over a quad of the leaf's own shape, whatever the cell's: every
        # cell holds the cluster across its own width and height, about half covered.
        for cells in ((16, 1), (1, 8), (4, 1)):
            atlas = textures.leaf_atlas("ROUND", cells=cells, size=256, seed=2)
            width, height = 256 // cells[0], 256 // cells[1]
            for cell in range(cells[0] * cells[1]):
                column, row = cell % cells[0], cell // cells[0]
                alpha = atlas[row * height:(row + 1) * height, column * width:(column + 1) * width, 3]
                with self.subTest(cells=cells, cell=cell):
                    self.assertTrue(0.3 <= float((alpha > 0.5).mean()) <= 0.8, float((alpha > 0.5).mean()))
                    # The stalk meets the cell's bottom near its middle (under a pixel wide in a
                    # 16-pixel cell, so it shows as partial cover).
                    bottom = np.flatnonzero(alpha[: max(2, height // 32)].max(axis=0) > 0.1)
                    self.assertGreater(len(bottom), 0)
                    self.assertLess(abs(float(bottom.mean()) - (width - 1) / 2.0), 0.16 * width)
        square = textures.leaf_atlas("ROUND", cells=(2, 2), size=256, seed=2)[:128, :128]
        wide = textures.leaf_atlas("ROUND", cells=(1, 2), size=256, seed=2)[:128]  # the same cluster, 2x as wide
        np.testing.assert_allclose(0.5 * (wide[:, ::2, 3] + wide[:, 1::2, 3]), square[..., 3], atol=0.3)

    def test_shore_mask(self) -> None:
        field = valley()
        river, files = water.river(field, threshold=0.6, width=6.0, depth=0.5, out_dir=str(self.folder))
        self.assertEqual(river.name, "River")
        self.assertEqual(sorted(files), ["flow", "shore"])
        mesh = river.data
        assert isinstance(mesh, bpy.types.Mesh)
        # A strip: pairs of vertices across the river, v along the flow, facing up.
        co = np.array([v.co for v in mesh.vertices]).reshape(-1, 2, 3)
        course = co.mean(axis=1)
        np.testing.assert_allclose(np.linalg.norm(co[:, 0, :2] - co[:, 1, :2], axis=1), 6.0, rtol=1e-4)
        self.assertGreater(len(course), 20)
        self.assertGreater(float(course[0, 1]), float(course[-1, 1]))  # from the north end of the valley south
        self.assertTrue(np.all(np.diff(course[:, 2]) <= 1e-6))  # water never runs uphill
        self.assertTrue(all(p.normal.z > 0.99 for p in mesh.polygons))
        layer = mesh.uv_layers.active
        assert layer is not None
        uv = np.zeros(len(mesh.loops) * 2)
        layer.uv.foreach_get("vector", uv)
        verts = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", verts)
        v_of = np.zeros(len(mesh.vertices))
        v_of[verts] = uv.reshape(-1, 2)[:, 1]
        self.assertTrue(np.all(np.diff(v_of.reshape(-1, 2).mean(axis=1)) > 0.0))
        # The surface lies depth above the valley's floor (its lowest ground across, at that y).
        floor_at = 0.08 * (course[:, 1] + 80.0)
        self.assertLess(float(np.median(np.abs(course[:, 2] - 0.5 - floor_at))), 0.15)
        # The shore mask: 0 on the centre line, 1 at the banks, a texel per height sample.
        shore = read_pixels(files["shore"], origin="BOTTOM")
        self.assertEqual(shore.shape[:2], (161, 161))
        rows, columns = np.mgrid[0:161, 0:161]
        points = np.column_stack(((columns - 80.0).ravel(), (rows - 80.0).ravel()))
        distance = segment_distance(points, course[:, :2])
        value = shore[..., 0].ravel()
        # Texels within 0.12 m (0.04 of the half width): clear of the PNG's 8-bit rounding.
        centre, bank = distance < 0.12, np.abs(distance - 3.0) < 0.12
        self.assertGreater(int(centre.sum()), 10)
        self.assertGreater(int(bank.sum()), 20)
        self.assertLess(float(value[centre].max()), 0.05)
        self.assertGreater(float(value[bank].min()), 0.95)
        # The flow map: downstream in the river (R and G hold x and y, 0.5 for none).
        flow = read_pixels(files["flow"], origin="BOTTOM")[..., :2].reshape(-1, 2) * 2.0 - 1.0
        grad_y, grad_x = np.gradient(field.data.astype(np.float64), 1.0)
        downhill = -(flow[:, 0] * grad_x.ravel() + flow[:, 1] * grad_y.ravel())
        self.assertGreater(float((downhill[distance < 3.0] > 0.0).mean()), 0.95)
        record = river["agent_river"].to_dict()
        self.assertEqual((record["width"], record["depth"]), (6.0, 0.5))
        self.assertEqual(Path(record["shore"]).name, "River_shore.png")
        # Nothing to follow: refused, nothing made.
        flat = terrain.Heightfield(np.zeros((32, 32), dtype=np.float32), 1.0)
        before = sorted(o.name for o in bpy.data.objects)
        cases: list[tuple[Any, dict[str, Any], str]] = [
            (flat, {}, "river"), ("field", {}, "hf"), (field, {"threshold": 1.5}, "threshold"),
            (field, {"width": 0.0}, "width"), (field, {"depth": -1.0}, "depth"), (field, {"name": ""}, "name"),
            (field, {"out_dir": ""}, "out_dir"),
        ]
        for hf, options, message in cases:
            with self.subTest(options=options, message=message), self.assertRaisesRegex((TypeError, ValueError), message):
                given: dict[str, Any] = {"out_dir": str(self.folder / "bad"), **options}
                _ = water.river(hf, **given)
            self.assertEqual(sorted(o.name for o in bpy.data.objects), before)
            self.assertFalse((self.folder / "bad").exists())


class NatureMinorsTest(unittest.TestCase):
    """Gap list 5's deferred river and rock minors (G42)."""

    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_nature_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_river_failed_move_keeps_both_old_textures(self) -> None:
        # The second texture's move fails (and shutil.move's copy after a failed rename): the
        # first, already moved in, is taken out again.
        (self.folder / "River_flow.png").write_bytes(b"old flow")
        (self.folder / "River_shore.png").write_bytes(b"old shore")
        arrivals = 0

        def failing(move: Any) -> Any:
            def moved(source: Any, target: Any, *args: Any, **kwargs: Any) -> Any:
                nonlocal arrivals
                if Path(target).parent == self.folder and Path(source).parent.name.startswith(".agent_river_"):
                    arrivals += 1
                    if arrivals >= 2:
                        raise OSError("no space left on the disk")
                return move(source, target, *args, **kwargs)
            return moved

        before = sorted(o.name for o in bpy.data.objects)
        with mock.patch("os.replace", failing(os.replace)), mock.patch("os.rename", failing(os.rename)), \
                mock.patch("shutil.copyfile", failing(shutil.copyfile)), self.assertRaisesRegex(OSError, "no space"):
            _ = water.river(valley(), threshold=0.6, width=6.0, depth=0.5, out_dir=str(self.folder))
        self.assertGreaterEqual(arrivals, 2)
        self.assertEqual((self.folder / "River_flow.png").read_bytes(), b"old flow")
        self.assertEqual((self.folder / "River_shore.png").read_bytes(), b"old shore")
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["River_flow.png", "River_shore.png"])
        self.assertEqual(sorted(o.name for o in bpy.data.objects), before)

    def test_rock_size_bounded(self) -> None:
        before = sorted(o.name for o in bpy.data.objects)
        for size in ((1.0, 1.0, 1e30), (10_000.5, 1.0, 1.0)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "size"):
                _ = rocks.rock(size=size)
            self.assertEqual(sorted(o.name for o in bpy.data.objects), before)
        made = rocks.rock("SLAB", size=(10_000.0, 2.0, 2.0))  # 10 km is the most
        np.testing.assert_allclose(made.dimensions[:], (10_000.0, 2.0, 2.0), rtol=1e-5)

    def test_rock_failed_mesh_leaves_no_mesh(self) -> None:
        class Failing:
            """A BMesh whose to_mesh fails."""

            bm: bmesh.types.BMesh

            def __init__(self, bm: bmesh.types.BMesh) -> None:
                self.bm = bm

            def __getattr__(self, name: str) -> Any:
                return getattr(self.bm, name)

            def to_mesh(self, mesh: bpy.types.Mesh) -> None:
                raise RuntimeError(f"to_mesh failed for {mesh.name}")

        shape = rocks._shape  # pyright: ignore[reportPrivateUsage] (wrapped to fail)
        meshes, objects = sorted(m.name for m in bpy.data.meshes), sorted(o.name for o in bpy.data.objects)
        def failing(*args: Any) -> Failing:
            return Failing(shape(*args))

        with mock.patch.object(rocks, "_shape", failing), \
                self.assertRaisesRegex(RuntimeError, "to_mesh failed"):
            _ = rocks.rock()
        self.assertEqual(sorted(m.name for m in bpy.data.meshes), meshes)
        self.assertEqual(sorted(o.name for o in bpy.data.objects), objects)


if __name__ == "__main__":
    unittest.main()
