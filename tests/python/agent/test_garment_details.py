# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Garment details: ``agent.garment.details`` pleated skirts, frills and ruffles on garment edges."""

import math
import unittest
from collections.abc import Callable
from typing import Any, override

import agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent.garment import details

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


if __name__ == "__main__":
    unittest.main()
