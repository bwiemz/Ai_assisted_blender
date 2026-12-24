# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Garment details: ``agent.garment.details`` pleated skirts, frills, ruffles, bows, belts, buttons and lace."""

import math
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, override

import agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent.garment import details
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from test_hair import image_values, reloaded_pixels

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def world_co(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def face_sizes(obj: bpy.types.Object) -> npt.NDArray[np.int32]:
    mesh = mesh_of(obj)
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    return sizes


def face_ints(obj: bpy.types.Object, name: str) -> npt.NDArray[np.int32]:
    found = next((a for a in mesh_of(obj).attributes if a.name == name), None)
    assert isinstance(found, bpy.types.IntAttribute) and found.domain == 'FACE', name
    values = np.zeros(len(found.data), dtype=np.int32)
    found.data.foreach_get("value", values)
    return values


def ring(co: Floats, z: float) -> Floats:
    """The vertices at height ``z``, in order round the Z axis."""
    at = co[np.isclose(co[:, 2], z, atol=1e-6)]
    return at[np.argsort(np.arctan2(at[:, 1], at[:, 0]))]


def to_polyline(points: Floats, polyline: Floats) -> Floats:
    """Each point's distance to the closed polyline."""
    a, b = polyline, np.roll(polyline, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("pnc,nc->pn", points[:, None] - a[None], ab) / np.einsum("nc,nc->n", ab, ab), 0.0, 1.0)
    nearest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None] - nearest, axis=2).min(axis=1)


def counts() -> tuple[int, int]:
    return len(bpy.data.objects), len(bpy.data.meshes)


class PleatedSkirtTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_pleated_skirt(self) -> None:
        skirt = details.pleated_skirt(pleats=16, depth=0.025, kind="KNIFE")
        self.assertEqual(skirt.name, "PleatedSkirt")
        co = world_co(skirt)
        self.assertTrue((face_sizes(skirt) == 4).all(), "all quads")
        levels = np.unique(np.round(co[:, 2], 6))
        self.assertEqual(len(levels), 13)  # rows + 1 rings, waist at 0, hem at -length
        self.assertAlmostEqual(float(levels.max()), 0.0, places=6)
        self.assertAlmostEqual(float(levels.min()), -0.45, places=6)

        # A knife pleat's cross-section: 2 vertices a pleat, their radii alternating by the depth.
        section = ring(co, float(levels[8]))
        self.assertEqual(len(section), 16 * 2)
        radius = np.hypot(section[:, 0], section[:, 1])
        steps = np.diff(np.append(radius, radius[0]))
        np.testing.assert_allclose(np.abs(steps), 0.025, atol=0.001)
        self.assertTrue((np.sign(steps) != np.sign(np.roll(steps, 1))).all(), "in and out by turns")

        # The waist: its outer folds on a circle of circumference waist.
        top = ring(co, 0.0)
        self.assertAlmostEqual(2.0 * math.pi * float(np.hypot(top[:, 0], top[:, 1]).max()), 0.68, delta=0.0068)

        # One straight UV strip a pleat, each true to the surface (area distortion per island).
        pleat = face_ints(skirt, "pleat_index")
        self.assertEqual(sorted(set(pleat.tolist())), list(range(16)))
        mesh = mesh_of(skirt)
        uv = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].uv.foreach_get("vector", uv)
        uv = uv.reshape(-1, 2)
        corner_face = np.repeat(np.arange(len(mesh.polygons)), face_sizes(skirt))
        boxes = [(uv[pleat[corner_face] == k].min(axis=0), uv[pleat[corner_face] == k].max(axis=0)) for k in range(16)]
        for a in range(16):
            for b in range(a + 1, 16):
                apart = (boxes[a][1] <= boxes[b][0] + 1e-6) | (boxes[b][1] <= boxes[a][0] + 1e-6)
                self.assertTrue(apart.any(), f"pleat strips {a} and {b} overlap")
        self.assertGreater(float(np.prod(uv.max(axis=0) - uv.min(axis=0))), 0.5, "the strips fill the square")
        self.assertGreaterEqual(float(uv.min()), 0.0)
        self.assertLessEqual(float(uv.max()), 1.0)
        for k in range(16):
            copy = skirt.copy()
            assert copy is not None
            copy.data = mesh.copy()
            bpy.context.collection.objects.link(copy)
            bm = bmesh.new()
            bm.from_mesh(mesh_of(copy))
            layer = bm.faces.layers.int["pleat_index"]
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[layer] != k], context='FACES')
            bm.to_mesh(mesh_of(copy))
            bm.free()
            self.assertLess(agent.uv.distortion(copy)["area"]["mean"], 0.05, f"pleat {k}")
            data = mesh_of(copy)
            bpy.data.objects.remove(copy)
            bpy.data.meshes.remove(data)

        # The waist vertex group holds the top ring; a second skirt gets a name of its own.
        group = skirt.vertex_groups["waist"]
        weights = {v.index: g.weight for v in mesh.vertices for g in v.groups if g.group == group.index}
        self.assertEqual(sorted(weights), sorted(np.nonzero(np.isclose(co[:, 2], 0.0, atol=1e-6))[0].tolist()))
        self.assertTrue(all(w == 1.0 for w in weights.values()))
        self.assertEqual(details.pleated_skirt().name, "PleatedSkirt.001")

    def test_box_pleats_and_shape(self) -> None:
        skirt = details.pleated_skirt(waist=0.7, hip=0.95, length=0.5, pleats=10, depth=0.02, kind="BOX",
                                      segments_per_pleat=4, flare=0.3)
        co = world_co(skirt)
        levels = np.unique(np.round(co[:, 2], 6))
        section = ring(co, float(levels[0]))  # the hem's ring is the lowest
        self.assertEqual(len(section), 10 * 4)
        radius = np.hypot(section[:, 0], section[:, 1])
        self.assertAlmostEqual(float(np.ptp(radius)), 0.02, places=6)  # two radii: out and in by the depth
        # Flaring: the hem's outer circle is (1 + flare) times the hip's.
        self.assertAlmostEqual(float(radius.max()), 1.3 * 0.95 / (2.0 * math.pi), places=4)
        for kwargs, name in (({"kind": "ACCORDION"}, "kind"), ({"kind": "BOX", "segments_per_pleat": 2},
                                                               "segments_per_pleat"),
                             ({"pleats": 1}, "pleats"), ({"depth": -0.01}, "depth"), ({"depth": 0.2}, "depth"),
                             ({"waist": 0.0}, "waist"), ({"length": math.nan}, "length"), ({"name": ""}, "name")):
            with self.assertRaisesRegex(ValueError, name, msg=str(kwargs)):
                _ = details.pleated_skirt(**kwargs)  # pyright: ignore[reportArgumentType]


class FrillTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_frill_waves(self) -> None:
        frill = details.frill([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], width=0.04, amplitude=0.012)
        co = world_co(frill)
        along = len(co) // 4  # rows + 1 lines of vertices, the inner edge first
        inner, outer = co[:along], co[-along:]
        np.testing.assert_allclose(inner[:, 1:], 0.0, atol=1e-7)  # sewn straight along the path
        np.testing.assert_allclose(outer[:, 2], -0.04, atol=1e-7)  # hanging down by the width
        sway = outer[np.argsort(outer[:, 0]), 1]
        self.assertLessEqual(float(np.abs(sway).max()), 0.012 + 1e-7)
        turns = np.count_nonzero(np.diff(np.sign(np.diff(sway))) != 0)
        self.assertEqual(turns, 2 * round(1.0 * 1.6 / 0.04))  # the default waves: length x gather / width
        self.assertTrue((face_sizes(frill) == 4).all())

        # Five waves: ten turns; straight UVs, the inner edge one row.
        five = details.frill([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], waves=5)
        co5 = world_co(five)
        outer5 = co5[-(len(co5) // 4):]
        sway5 = outer5[np.argsort(outer5[:, 0]), 1]
        self.assertEqual(np.count_nonzero(np.diff(np.sign(np.diff(sway5))) != 0), 10)
        mesh = mesh_of(five)
        uv = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].uv.foreach_get("vector", uv)
        corners = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corners)
        uv = uv.reshape(-1, 2)
        on_inner = corners < len(co5) // 4
        self.assertAlmostEqual(float(np.ptp(uv[on_inner, 1])), 0.0, places=6)
        np.testing.assert_allclose(uv[on_inner, 0], co5[corners[on_inner], 0], atol=1e-5)  # u along, true length
        group = five.vertex_groups["sewn"]
        sewn = sorted(v.index for v in mesh.vertices for g in v.groups if g.group == group.index and g.weight == 1.0)
        self.assertEqual(sewn, list(range(len(co5) // 4)), "the sewn edge pins the frill")

    def test_frill_errors(self) -> None:
        for args, kwargs, name in ((([(0.0, 0.0, 0.0)],), {}, "path"), (([(0, 0, 0), (1, 0, 0)],), {"width": 0.0}, "width"),
                                   (([(0, 0, 0), (1, 0, 0)],), {"waves": 0}, "waves"),
                                   (([(0, 0, 0), (1, 0, 0)],), {"amplitude": -1.0}, "amplitude"),
                                   (([(0, 0, 0), (1, 0, 0)],), {"gather": 0.5}, "gather")):
            with self.assertRaisesRegex(ValueError, name, msg=str(kwargs)):
                _ = details.frill(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _ = details.frill(bpy.data.objects.new("Empty", None))

    def test_frill_awkward_paths(self) -> None:
        # A path vertical to within float noise hangs toward the front (-Y), as an exactly vertical one does.
        for top in ((0.0, 0.0, 1.0), (1e-7, 0.0, 1.0), (0.0, 3e-8, 1.0)):
            frill = details.frill([(0.0, 0.0, 0.0), top], width=0.05, amplitude=0.0)
            co = world_co(frill)
            sewn = len(members(frill, "sewn"))
            hang = (co[-sewn:] - co[:sewn]).mean(axis=0)
            np.testing.assert_allclose(hang, (0.0, -0.05, 0.0), atol=1e-4, err_msg=str(top))

        # A mesh path's repeated point is skipped, not divided by; a path of one repeated point is refused.
        mesh = bpy.data.meshes.new("Chain")
        mesh.from_pydata([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.0, 0.0)],
                         [(0, 1), (1, 2), (2, 3)], [])
        chain = bpy.data.objects.new("Chain", mesh)
        bpy.context.collection.objects.link(chain)
        co = world_co(details.frill(chain, width=0.03))
        self.assertTrue(np.isfinite(co).all(), "no NaN vertices")
        self.assertAlmostEqual(float(np.ptp(co[:, 0])), 0.2, delta=0.002)
        dot_mesh = bpy.data.meshes.new("Dot")
        dot_mesh.from_pydata([(0.3, 0.0, 0.0)] * 3, [(0, 1), (1, 2)], [])
        dot = bpy.data.objects.new("Dot", dot_mesh)
        bpy.context.collection.objects.link(dot)
        before = counts()
        with self.assertRaisesRegex(ValueError, "path"):
            _ = details.frill(dot)
        self.assertEqual(counts(), before)

    def test_size_cap(self) -> None:
        # Each argument is in range, but together they would make millions of vertices: refused up front.
        before = counts()
        with self.assertRaisesRegex(ValueError, "vertices"):
            _ = details.frill([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], waves=50_000, rows=3)
        with self.assertRaisesRegex(ValueError, "width") as caught:
            _ = details.lace([(0.0, 0.0, 0.0), (300.0, 0.0, 0.0)], width=0.001)
        self.assertNotIn("waves", str(caught.exception), "lace has no waves argument to give")
        self.assertEqual(counts(), before)
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.15, depth=1.0, location=(0.0, 0.0, 1.0))
        body = bpy.context.active_object
        assert body is not None
        before = counts()
        with self.assertRaisesRegex(ValueError, "width"):
            _ = details.belt(body, height=1.0, width=6e-6, thickness=1e-6, buckle=None)
        self.assertEqual(counts(), before)

    def test_ruffle_on_skirt_hem(self) -> None:
        skirt = details.pleated_skirt()
        co = world_co(skirt)
        levels = np.unique(np.round(co[:, 2], 6))
        for boundary, level in (("HEM", float(levels.min())), ("TOP", float(levels.max()))):
            ruffle = details.ruffle_on_edge(skirt, boundary=boundary, width=0.04)
            frill_co = world_co(ruffle)
            inner = frill_co[:len(frill_co) // 4]
            distance = to_polyline(inner, ring(co, level))
            self.assertLess(float(distance.max()), 0.0015, boundary)
            self.assertGreater(float(distance.min()), 0.0005, f"{boundary}: 1 mm off the garment")
            # It hangs away from the garment: below the hem, above the waist.
            outer = frill_co[-(len(frill_co) // 4):]
            if boundary == "HEM":
                self.assertLess(float(outer[:, 2].max()), level)
            else:
                self.assertGreater(float(outer[:, 2].min()), level)
        with self.assertRaisesRegex(ValueError, "boundary"):
            _ = details.ruffle_on_edge(skirt, boundary="SIDE")
        with self.assertRaisesRegex(TypeError, "colour"):
            _ = details.ruffle_on_edge(skirt, colour=1)
        bpy.ops.mesh.primitive_uv_sphere_add()
        closed = bpy.context.active_object
        assert closed is not None
        with self.assertRaisesRegex(ValueError, "boundary"):
            _ = details.ruffle_on_edge(closed)

    def test_failed_detail_leaves_nothing(self) -> None:
        skirt = details.pleated_skirt()
        before = counts()
        calls: list[Callable[[], Any]] = [
            lambda: details.pleated_skirt(rows=0),
            lambda: details.frill([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], rows=0),
            lambda: details.ruffle_on_edge(skirt, rows=0),
        ]
        for call in calls:
            with self.assertRaisesRegex(ValueError, "rows"):
                _ = call()
        self.assertEqual(counts(), before)


def members(obj: bpy.types.Object, group_name: str) -> npt.NDArray[np.int64]:
    """The vertices in ``group_name`` at full weight."""
    group = obj.vertex_groups[group_name]
    return np.array(sorted(v.index for v in mesh_of(obj).vertices for g in v.groups
                           if g.group == group.index and g.weight == 1.0), dtype=np.int64)


def nearest(points: Floats, others: Floats) -> Floats:
    """Each point's distance to the nearest of ``others``."""
    return np.array([float(np.linalg.norm(others - p, axis=1).min()) for p in points])


def bow_frame(normal: Sequence[float], up: Sequence[float]) -> tuple[Floats, Floats, Floats]:
    """The bow's right, up and normal, as ``details.bow`` takes its normal and up."""
    n = np.array(normal, dtype=np.float64)
    n /= np.linalg.norm(n)
    u = np.array(up, dtype=np.float64)
    u -= (u @ n) * n
    u /= np.linalg.norm(u)
    return np.cross(u, n), u, n


class OutfitDetailTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_belt_on_toon_body(self) -> None:
        """toon.setup's outline shell lies outside the body: the belt fits the body (Phase B review Ib)."""
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.15, depth=1.0, location=(0.0, 0.0, 1.0))
        body = bpy.context.active_object
        assert body is not None
        plain = world_co(details.belt(body, height=1.0, width=0.04, thickness=0.004, offset=0.003))
        _ = agent.toon.setup(body, base_color=(0.5, 0.5, 0.5, 1.0), outline_width=0.01)
        toon = world_co(details.belt(body, height=1.0, width=0.04, thickness=0.004, offset=0.003))
        self.assertEqual(toon.shape, plain.shape)
        np.testing.assert_allclose(toon, plain, atol=1e-6)

    def test_belt_around_body(self) -> None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.15, depth=1.0, location=(0.0, 0.0, 1.0))
        body = bpy.context.active_object
        assert body is not None
        before = counts()
        belt = details.belt(body, height=1.0, width=0.04, thickness=0.004, offset=0.003)
        self.assertEqual(belt.name, "Belt")
        self.assertEqual(counts(), (before[0] + 1, before[1] + 1), "one new object and mesh, nothing left over")
        co = world_co(belt)
        strap, buckle = members(belt, "strap"), members(belt, "buckle")
        self.assertEqual(len(set(strap.tolist()) & set(buckle.tolist())), 0)
        self.assertEqual(len(strap) + len(buckle), len(co))
        radius = np.hypot(co[strap, 0], co[strap, 1])
        inner = radius < 0.155
        self.assertEqual(2 * int(inner.sum()), len(strap), "the strap's inner face holds half its vertices")
        np.testing.assert_allclose(radius[inner], 0.15 + 0.003, atol=0.001)
        np.testing.assert_allclose(radius[~inner], 0.15 + 0.003 + 0.004, atol=0.001)
        np.testing.assert_allclose(co[strap, 2], 1.0, atol=0.02 + 1e-6)
        centre = co[buckle].mean(axis=0)
        self.assertLess(float(centre[1]), float(co[strap, 1].min()), "the buckle sits in front, furthest along -Y")
        self.assertAlmostEqual(float(centre[0]), 0.0, delta=0.001)
        self.assertAlmostEqual(float(centre[2]), 1.0, delta=0.001)
        self.assertEqual(len(belt.modifiers), 0, "the buckle's chamfer is applied")

        # A round buckle facing +X; no buckle at all.
        round_belt = details.belt(body, height=0.8, buckle="ROUND", forward=(1.0, 0.0, 0.0))
        rco = world_co(round_belt)
        rcentre = rco[members(round_belt, "buckle")].mean(axis=0)
        self.assertGreater(float(rcentre[0]), float(rco[members(round_belt, "strap"), 0].max()))
        plain = details.belt(body, height=1.2, buckle=None)
        self.assertEqual(len(members(plain, "buckle")), 0)

        empty = bpy.data.objects.new("Empty", None)
        before = counts()
        for kwargs, word in (({"height": 3.0}, "height"), ({"height": 1.0, "buckle": "STAR"}, "buckle"),
                             ({"height": 1.0, "width": 0.0}, "width"), ({"height": 1.0, "offset": -0.01}, "offset"),
                             ({"height": 1.0, "forward": (0.0, 0.0, 1.0)}, "forward")):
            with self.assertRaisesRegex(ValueError, word, msg=str(kwargs)):
                _ = details.belt(body, **kwargs)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _ = details.belt(empty, height=1.0)
        self.assertEqual(counts(), before)

    def test_bow_symmetric(self) -> None:
        for location, normal, up in (((0.1, -0.2, 1.3), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
                                     ((0.0, 0.0, 0.0), (1.0, -1.0, 0.2), (0.0, 0.3, 1.0))):
            bow = details.bow(location, normal=normal, up=up)
            right, upward, front = bow_frame(normal, up)
            co = world_co(bow) - np.array(location)
            mirrored = co - 2.0 * (co @ right)[:, None] * right
            self.assertLess(float(nearest(mirrored, co).max()), 1e-4, f"mirrored across its up axis ({normal})")
            across = co @ right
            self.assertAlmostEqual(float(np.ptp(across)), 0.08, delta=0.006, msg="width")
            self.assertLess(float(np.ptp(co @ front)), 0.05, "a bow lies near its plane")
            self.assertLess(float((co @ upward).min()), -0.04, "the tails hang below the knot")
        self.assertEqual(bow.name, "Bow.001")
        self.assertTrue((face_sizes(bow) >= 3).all())

        single = details.bow((0.0, 0.0, 0.0), tails=1)
        sco = world_co(single)
        self.assertLess(float(nearest(sco * np.array([-1.0, 1.0, 1.0]), sco).max()), 1e-4)
        none = details.bow((0.0, 0.0, 0.0), tails=0)
        self.assertGreater(float(world_co(none)[:, 2].min()), -0.03, "no tails: nothing hangs")

        before = counts()
        for kwargs, word in (({"width": 0.0}, "width"), ({"tails": 5}, "tails"), ({"normal": (0, 0, 0)}, "normal"),
                             ({"up": (0.0, -2.0, 0.0)}, "up"), ({"thickness": 0.05}, "thickness"),
                             ({"loop_height": -1.0}, "loop_height"), ({"name": ""}, "name")):
            with self.assertRaisesRegex(ValueError, word, msg=str(kwargs)):
                _ = details.bow((0.0, 0.0, 0.0), **kwargs)  # pyright: ignore[reportArgumentType]
        self.assertEqual(counts(), before)

    def test_buttons(self) -> None:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, segments=48, ring_count=24)
        body = bpy.context.active_object
        assert body is not None
        surface = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
        own = len(mesh_of(body).polygons)
        points = [(0.0, -0.3, z) for z in (-0.1, -0.05, 0.0, 0.05, 0.1)]
        held = details.buttons(body, points, radius=0.006, holes=4)
        self.assertEqual(held, body)
        ids = face_ints(body, "agent_insert")
        self.assertTrue((ids[:own] == 0).all())
        made = sorted(set(ids[own:].tolist()))
        self.assertEqual(len(made), 5, "a button a point")
        mesh = mesh_of(body)
        co = world_co(body)
        corners = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", corners)
        sizes = face_sizes(body)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        corner_face = np.repeat(np.arange(len(sizes)), sizes)
        following = np.arange(len(corners)) + 1
        following[starts + sizes - 1] = starts
        sides = np.sort(np.stack([corners, corners[following]], axis=1), axis=1)
        for button in made:
            mine = ids[corner_face] == button
            verts = np.unique(corners[mine])
            gaps = [float(surface.find_nearest(Vector(co[v].tolist()))[3] or 0.0) for v in verts.tolist()]
            self.assertAlmostEqual(min(gaps), 0.001, delta=0.0002, msg=f"button {button} 1 mm off the surface")
            euler = len(verts) - len(np.unique(sides[mine], axis=0)) + int((ids == button).sum())
            self.assertEqual(euler, 2 - 2 * 4, "a closed button with 4 holes")

        # SEPARATE: one new object holding them all, parented to the target.
        before = counts()
        separate = details.buttons(body, points[:3], holes=2, mode="SEPARATE", name="Studs")
        self.assertEqual(counts(), (before[0] + 1, before[1] + 1), "one new object and mesh, nothing left over")
        self.assertEqual(separate.name, "Studs")
        self.assertEqual(separate.parent, body)
        self.assertEqual(len(set(face_ints(separate, "agent_insert").tolist())), 3)

        before, faces_before = counts(), len(mesh_of(body).polygons)
        for args, kwargs, word in ((([(0.0, 0.0)],), {}, "points"), (([],), {}, "points"),
                                   ((points,), {"holes": 1}, "holes"), ((points,), {"radius": 0.0}, "radius"),
                                   ((points,), {"mode": "GLUE"}, "mode")):
            with self.assertRaisesRegex(ValueError, word, msg=str(kwargs)):
                _ = details.buttons(body, *args, **kwargs)  # pyright: ignore[reportArgumentType]
        self.assertEqual((counts(), len(mesh_of(body).polygons)), (before, faces_before))

    def test_lace_survives_saving(self) -> None:
        """A generated image's pixels are not saved with the file: lace made without a filepath came
        back an opaque black strip (Phase B review C2)."""
        lace = details.lace([(0.0, 0.0, 0.0), (0.3, 0.0, 0.0)], width=0.03, texture_size=64)
        material = lace.active_material
        assert material is not None and material.node_tree is not None
        image = next(n.image for n in material.node_tree.nodes if isinstance(n, bpy.types.ShaderNodeTexImage))
        assert image is not None
        name, before = image.name, image_values(image)
        np.testing.assert_allclose(reloaded_pixels([image])[name], before, atol=1e-6)

    def test_lace_alpha(self) -> None:
        for pattern in details.LACE_PATTERNS:
            lace = details.lace([(0.0, 0.0, 0.0), (0.3, 0.0, 0.0)], width=0.03, pattern=pattern, texture_size=256)
            material = lace.active_material
            assert material is not None and material.node_tree is not None
            self.assertEqual(material.surface_render_method, 'DITHERED')
            image = next(n.image for n in material.node_tree.nodes if isinstance(n, bpy.types.ShaderNodeTexImage))
            assert image is not None
            size = np.zeros(2, dtype=np.int32)
            image.size.foreach_get(size)
            self.assertEqual(size.tolist(), [256, 256])
            pixels = np.zeros(256 * 256 * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            alpha = pixels.reshape(256, 256, 4)[..., 3]
            share = float((alpha == 0.0).mean())
            self.assertTrue(0.3 <= share <= 0.7, f"{pattern}: {share:.2f} of the lace is holes")
            np.testing.assert_allclose(alpha[:, 0], alpha[:, -1], atol=0.51, err_msg="tiles left to right")
            mesh = mesh_of(lace)
            uv = np.zeros(len(mesh.loops) * 2)
            mesh.uv_layers["UVMap"].uv.foreach_get("vector", uv)
            uv = uv.reshape(-1, 2)
            self.assertAlmostEqual(float(uv[:, 1].min()), 0.0, places=6)
            self.assertAlmostEqual(float(uv[:, 1].max()), 1.0, places=6)
            self.assertAlmostEqual(float(uv[:, 0].max()), 0.3 / 0.03, places=4, msg="a repeat a width along")

        path = Path(bpy.app.tempdir) / "agent_lace_test.png"
        saved = details.lace([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)], filepath=str(path))
        material = saved.active_material
        assert material is not None and material.node_tree is not None
        image = next(n.image for n in material.node_tree.nodes if isinstance(n, bpy.types.ShaderNodeTexImage))
        assert image is not None
        self.assertEqual(image.source, 'FILE')
        self.assertTrue(path.is_file())
        path.unlink()

        before = (counts(), len(bpy.data.images), len(bpy.data.materials))
        for kwargs, word in (({"pattern": "LEAF"}, "pattern"), ({"texture_size": 8}, "texture_size"),
                             ({"width": 0.0}, "width"), ({"name": ""}, "name")):
            with self.assertRaisesRegex(ValueError, word, msg=str(kwargs)):
                _ = details.lace([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)], **kwargs)  # pyright: ignore[reportArgumentType]
        self.assertEqual((counts(), len(bpy.data.images), len(bpy.data.materials)), before)


class DetailMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for outfit details (G32)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_bow_names_the_least_width(self) -> None:
        """A bow too narrow for its ribbon names the width its guard asks for, thickness over
        (1 - 2 knot), and one just over it is made."""
        with self.assertRaisesRegex(ValueError, r"width must be over 0\.025 m"):
            _ = details.bow((0.0, 0.0, 1.0), width=0.024, loop_height=0.05, thickness=0.02)
        self.assertEqual(details.bow((0.0, 0.0, 1.0), width=0.026, loop_height=0.05, thickness=0.02).type, 'MESH')

    def test_grown_corners_are_bounded(self) -> None:
        """A sliver corner of a hull grows by at most twice the gap (a mitre limit), not a spike,
        and the grown polygon still goes round every corner."""
        polygon = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.02]])
        grown = details._grown(polygon, 0.01)  # pyright: ignore[reportPrivateUsage] (the belt's hull offset under test)
        self.assertLessEqual(float(np.linalg.norm(grown - polygon, axis=1).max()), 0.02 + 1e-12)
        ahead = np.roll(grown, -1, axis=0) - grown
        for point in polygon:
            towards = point - grown
            self.assertTrue(np.all(ahead[:, 0] * towards[:, 1] - ahead[:, 1] * towards[:, 0] >= -1e-12), point)

    def test_buttons_refuse_a_long_name_before_building(self) -> None:
        """A SEPARATE name over 63 characters is refused before anything is built: no rollback,
        so references to the file's objects stay good."""
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2)
        body = bpy.context.active_object
        assert body is not None
        with self.assertRaisesRegex(ValueError, "63"):
            _ = details.buttons(body, [(0.0, -0.3, 0.0)], mode="SEPARATE", name="b" * 64)
        self.assertEqual(body.name, "Sphere")

    def test_separate_buttons_mesh_is_named(self) -> None:
        """The SEPARATE object's mesh takes its name, not the temporary _agent_button."""
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2)
        body = bpy.context.active_object
        assert body is not None
        held = details.buttons(body, [(0.0, -0.3, 0.0), (0.0, -0.3, 0.05)], mode="SEPARATE", name="Studs")
        self.assertEqual(held.data.name if held.data is not None else None, held.name)


if __name__ == "__main__":
    unittest.main()
