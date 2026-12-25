# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Gameplay metadata (``agent.gameplay``): ledges, climbable walls, grapple points, vaults, tags,
and their export in engine axes and units."""

import collections
import json
import math
import random
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import building, gameplay
from agent.export import EXPORT_SETTINGS, TARGETS, hlod, to_engine
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    """``obj``'s mesh."""
    return cast(bpy.types.Mesh, obj.data)


def world(obj: bpy.types.Object, points: Any) -> Floats:
    """``points`` (local [x, y, z]s) where ``obj`` places them."""
    return np.array([(obj.matrix_world @ Vector(point))[:] for point in points], dtype=np.float64)


def box(name: str, size: tuple[float, float, float], location: tuple[float, float, float] = (0.0, 0.0, 0.0), *,
        cuts: int = 0, link: bool = True) -> bpy.types.Object:
    """A closed box, its base centred on its origin; ``cuts`` subdivides every edge."""
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    if cuts:
        _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)
    for vert in bm.verts:
        vert.co = (vert.co.x * size[0], vert.co.y * size[1], (vert.co.z + 0.5) * size[2])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    if link:
        bpy.context.collection.objects.link(obj)
    return obj


def ground(size: float = 80.0) -> bpy.types.Object:
    """A flat square at z 0 facing up."""
    half = 0.5 * size
    mesh = bpy.data.meshes.new("Ground")
    mesh.from_pydata([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)], [],
                     [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("Ground", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def strip(x0: float, x1: float) -> bpy.types.Object:
    """Flat ground at z 0 from x ``x0`` to ``x1``, 80 m long in y, facing up."""
    mesh = bpy.data.meshes.new("Street")
    mesh.from_pydata([(x0, -40.0, 0.0), (x1, -40.0, 0.0), (x1, 40.0, 0.0), (x0, 40.0, 0.0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("Street", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def pole(name: str, height: float, location: tuple[float, float, float]) -> bpy.types.Object:
    """A thin closed cylinder standing on its origin."""
    bm = bmesh.new()
    _ = bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.15, radius2=0.15, depth=height)
    for vert in bm.verts:
        vert.co.z += 0.5 * height
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.collection.objects.link(obj)
    return obj


def ends(ledge: dict[str, Any]) -> tuple[Floats, Floats]:
    return np.array(ledge["start"], dtype=np.float64), np.array(ledge["end"], dtype=np.float64)


def solid(name: str, bottom: list[tuple[float, float, float]], top: list[tuple[float, float, float]]) -> bpy.types.Object:
    """A closed solid between two outlines of as many points, counterclockwise seen from above:
    the top as one n-gon, the bottom as another, a quad a side."""
    count = len(bottom)
    sides = [(i, (i + 1) % count, count + (i + 1) % count, count + i) for i in range(count)]
    faces = [tuple(range(count, 2 * count)), tuple(reversed(range(count))), *sides]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([*bottom, *top], [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def blocks(name: str, count: int, pitch: float) -> bpy.types.Object:
    """``count`` x ``count`` closed 8 x 8 x 10 m boxes ``pitch`` metres apart round the origin, as one mesh."""
    points: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for row in range(count):
        for column in range(count):
            x, y, start = (column - 0.5 * (count - 1)) * pitch, (row - 0.5 * (count - 1)) * pitch, len(points)
            points.extend((x + dx, y + dy, z) for z in (0.0, 10.0) for dx, dy in ((-4, -4), (4, -4), (4, 4), (-4, 4)))
            faces.extend(tuple(start + i for i in face) for face in
                         ((4, 5, 6, 7), (3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def inside(outline: Floats, point: Floats) -> bool:
    """Whether ``point`` (x, y) lies inside the polygon ``outline`` (x, y rows), by ray crossing."""
    crossings = 0
    for (x0, y0), (x1, y1) in zip(outline.tolist(), np.roll(outline, -1, axis=0).tolist(), strict=True):
        if (y0 > point[1]) != (y1 > point[1]) and point[0] < x0 + (point[1] - y0) * (x1 - x0) / (y1 - y0):
            crossings += 1
    return crossings % 2 == 1


class GameplayTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_gameplay_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def assert_roof(self, found: list[dict[str, Any]], corners: Floats, owner: str) -> None:
        """Four ledges round a roof whose corners are ``corners`` (in order round it)."""
        self.assertEqual(len(found), 4, found)
        expected = {frozenset((i, (i + 1) % 4)) for i in range(4)}
        seen: set[frozenset[int]] = set()
        middle = corners.mean(axis=0)
        for ledge in found:
            self.assertEqual(set(ledge), {"start", "end", "normal", "object"})
            self.assertEqual(ledge["object"], owner)
            start, end = ends(ledge)
            which = [int(np.argmin(np.linalg.norm(corners - point, axis=1))) for point in (start, end)]
            np.testing.assert_allclose(start, corners[which[0]], atol=1e-4)
            np.testing.assert_allclose(end, corners[which[1]], atol=1e-4)
            seen.add(frozenset(which))
            normal = np.array(ledge["normal"])
            self.assertAlmostEqual(float(np.linalg.norm(normal)), 1.0, places=5)
            self.assertAlmostEqual(float(normal[2]), 0.0, places=5)
            self.assertGreater(float((0.5 * (start + end) - middle)[:2] @ normal[:2]), 0.0)  # outward
            # Start to end runs counterclockwise seen from above (the drop on the right).
            self.assertGreater(float(np.cross(normal, end - start)[2]), 0.0)
        self.assertEqual(seen, expected)

    def test_roof_ledges(self) -> None:
        floor = ground()
        corners = np.array([(4.0, 4.0, 10.0), (-4.0, 4.0, 10.0), (-4.0, -4.0, 10.0), (4.0, -4.0, 10.0)])
        for cuts in (0, 3):  # a subdivided roof still gives one ledge a side
            with self.subTest(cuts=cuts):
                building = box(f"Building{cuts}", (8.0, 8.0, 10.0), cuts=cuts)
                meshes = len(bpy.data.meshes)
                found = gameplay.ledges([building, floor])
                self.assert_roof(found, corners, building.name)
                self.assertEqual(len(bpy.data.meshes), meshes)  # nothing left behind
                bpy.data.objects.remove(building)
        building = box("Building", (8.0, 8.0, 10.0))
        self.assertEqual(gameplay.ledges([building, floor], min_length=8.5), [])
        # A short drop is no ledge (a 1 m wall), nor is a roof without head room.
        low = box("Low", (4.0, 4.0, 1.0), (20.0, 0.0, 0.0))
        self.assertEqual(gameplay.ledges([low, floor]), [])
        lid = box("Lid", (10.0, 10.0, 0.2), (0.0, 0.0, 10.5))
        self.assertEqual([ledge for ledge in gameplay.ledges([building, floor, lid]) if ledge["object"] == "Building"],
                         [])
        # Half the roof under a shelter: the ledges under it stop where it starts.
        shelter = box("Shelter", (4.0, 10.0, 0.2), (2.0, 0.0, 10.5))
        partial = [ledge for ledge in gameplay.ledges([building, floor, shelter]) if ledge["object"] == "Building"]
        self.assertEqual(len(partial), 3, partial)  # the -x side whole; the y sides cut at x 0 (shelter from 0 to 4)
        for ledge in partial:
            start, end = ends(ledge)
            self.assertLessEqual(max(float(start[0]), float(end[0])), 0.05)
        settings: list[tuple[dict[str, Any], str]] = [
            ({"min_length": -1.0}, "min_length"), ({"min_drop": "far"}, "min_drop"), ({"clearance": 0.0}, "clearance"),
        ]
        for options, message in settings:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = gameplay.ledges([building, floor], **options)
        levels: list[tuple[Any, str]] = [
            ("Building", "objects"), (3, "objects"), ([building, 3], "objects"), (["Missing"], "objects"),
            ([], "objects"),
        ]
        for objects, message in levels:
            with self.subTest(objects=objects), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = gameplay.ledges(objects)
        # By name, or a collection, as an MCP caller gives them.
        self.assertEqual(len([ledge for ledge in gameplay.ledges(["Building", "Ground"])
                              if ledge["object"] == "Building"]), 4)

    def test_ledges_on_shaped_roofs(self) -> None:
        floor = ground(200.0)
        # An L-shaped roof as one n-gon, whose vertex average is its inner corner; and its mirror image.
        outline = [(0.0, 0.0), (8.0, 0.0), (8.0, 4.0), (4.0, 4.0), (4.0, 8.0), (0.0, 8.0)]
        for mirrored in (False, True):
            with self.subTest(mirrored=mirrored):
                ell = solid("Ell", [(x, y, 0.0) for x, y in outline], [(x, y, 10.0) for x, y in outline])
                if mirrored:
                    ell.scale = (-1.0, 1.0, 1.0)
                    bpy.context.view_layer.update()
                plan = world(ell, [(x, y, 10.0) for x, y in outline])[:, :2]
                found = [ledge for ledge in gameplay.ledges([ell, floor]) if ledge["object"] == ell.name]
                self.assertEqual(len(found), 6, found)
                for ledge in found:
                    start, end = ends(ledge)
                    normal, middle = np.array(ledge["normal"]), 0.5 * (start + end)
                    self.assertFalse(inside(plan, middle[:2] + 0.1 * normal[:2]), ledge)  # out over the drop
                    self.assertTrue(inside(plan, middle[:2] - 0.1 * normal[:2]), ledge)
                    self.assertGreater(float(np.cross(normal, end - start)[2]), 0.0)
                bpy.data.objects.remove(ell)
        # A shed roof rising 30 degrees: its low eave is a ledge as much as its high edge.
        rise = 8.0 * math.tan(math.radians(30.0))
        square = [(-4.0, -4.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0)]
        shed = solid("Shed", [(x, y + 30.0, 0.0) for x, y in square],
                     [(x, y + 30.0, 6.0 + (y + 4.0) / 8.0 * rise) for x, y in square])
        found = [ledge for ledge in gameplay.ledges([shed, floor]) if ledge["object"] == "Shed"]
        self.assertEqual(sorted(round(float(ends(ledge)[0][2]), 3) for ledge in found), [6.0, round(6.0 + rise, 3)])
        # A round tower of 128 sides: ledges follow the rim (straight runs within 3 cm of it, not a
        # chord across the roof).
        around = np.linspace(0.0, 2.0 * math.pi, 128, endpoint=False)
        ring = [(5.0 * math.cos(a) - 40.0, 5.0 * math.sin(a)) for a in around.tolist()]
        tower = solid("Tower", [(x, y, 0.0) for x, y in ring], [(x, y, 12.0) for x, y in ring])
        found = [ledge for ledge in gameplay.ledges([tower, floor]) if ledge["object"] == "Tower"]
        self.assertAlmostEqual(sum(float(np.linalg.norm(np.subtract(*ends(ledge)))) for ledge in found),
                               2.0 * math.pi * 5.0, delta=0.02 * 2.0 * math.pi * 5.0)
        for ledge in found:
            start, end = ends(ledge)
            middle = 0.5 * (start + end)[:2] - (-40.0, 0.0)
            self.assertAlmostEqual(float(np.linalg.norm(middle)), 5.0, delta=0.03)
            self.assertGreater(float(np.array(ledge["normal"])[:2] @ middle) / float(np.linalg.norm(middle)),
                               math.cos(math.radians(5.0)))
        # A battered keep: walls leaning in 1 m over 12 m still drop 12 m below the roof's edge.
        base = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
        keep = solid("Keep", [(x, y - 40.0, 0.0) for x, y in base], [(0.8 * x, 0.8 * y - 40.0, 12.0) for x, y in base])
        self.assertEqual(len([ledge for ledge in gameplay.ledges([keep, floor]) if ledge["object"] == "Keep"]), 4)

    def test_grapple_scale(self) -> None:
        floor = ground(700.0)
        city = blocks("City", 30, 20.0)  # 900 buildings in one mesh, 12 m streets between them
        began = time.perf_counter()
        found = gameplay.grapple_points([city, floor])
        took = time.perf_counter() - began
        self.assertLess(took, 15.0)
        self.assertGreaterEqual(len(found), 3000)  # nearly every roof corner
        tree = KDTree(len(found))
        for i, point in enumerate(found):
            tree.insert(point["position"], i)
        tree.balance()
        for point in found:  # each alone within the spacing
            self.assertEqual(len(tree.find_range(point["position"], 8.0 - 1e-6)), 1)

    def test_ledges_on_parented_building(self) -> None:
        floor = ground(200.0)
        pivot = bpy.data.objects.new("Pivot", None)
        bpy.context.collection.objects.link(pivot)
        pivot.location = (5.0, -3.0, 2.0)
        pivot.rotation_euler = (0.0, 0.0, math.radians(30.0))
        pivot.scale = (2.0, 2.0, 2.0)
        building = box("Building", (4.0, 4.0, 5.0))
        building.parent = pivot
        bpy.context.view_layer.update()
        local = [(2.0, 2.0, 5.0), (-2.0, 2.0, 5.0), (-2.0, -2.0, 5.0), (2.0, -2.0, 5.0)]
        self.assert_roof(gameplay.ledges([building, floor]), world(building, local), "Building")
        # The same building placed as a collection instance (a kit level): ledges where it stands.
        kit = bpy.data.collections.new("Kit")
        tower = box("Tower", (4.0, 4.0, 5.0), link=False)
        kit.objects.link(tower)
        kit.instance_offset = (0.0, 0.0, 0.0)
        placed = bpy.data.objects.new("Placed", None)
        placed.instance_type = 'COLLECTION'
        placed.instance_collection = kit
        placed.location = (40.0, 0.0, 0.0)
        placed.rotation_euler = (0.0, 0.0, math.radians(90.0))
        bpy.context.collection.objects.link(placed)
        bpy.context.view_layer.update()
        self.assert_roof(gameplay.ledges([placed, floor]), world(placed, local), "Placed")

    def test_ledges_skip_stand_ins(self) -> None:
        """An HLOD proxy stands where the building it stands in for does: the rims are the
        building's, read once."""
        floor = ground(200.0)
        building = box("Building", (4.0, 4.0, 5.0))
        proxy = box("HLOD", (4.0, 4.0, 5.0))
        proxy[hlod.HLOD_RECORD] = {"sources": ["Building"], "ratio": 0.1}
        bpy.context.view_layer.update()
        local = [(2.0, 2.0, 5.0), (-2.0, 2.0, 5.0), (-2.0, -2.0, 5.0), (2.0, -2.0, 5.0)]
        self.assert_roof(gameplay.ledges([building, proxy, floor]), world(building, local), "Building")

    def test_climbable(self) -> None:
        floor = ground()
        building = box("Building", (8.0, 8.0, 10.0))
        low = box("Low", (4.0, 0.3, 1.0), (0.0, 20.0, 0.0))
        self.assertEqual(gameplay.climbable([building, low, floor]), 4)  # four walls; not the low one
        attribute = mesh_of(building).attributes["climbable"]
        self.assertEqual((attribute.domain, attribute.data_type), ('FACE', 'BOOLEAN'))
        assert isinstance(attribute, bpy.types.BoolAttribute)
        marked = np.zeros(len(attribute.data), dtype=bool)
        attribute.data.foreach_get("value", marked)
        normals = np.zeros(len(mesh_of(building).polygons) * 3)
        mesh_of(building).polygons.foreach_get("normal", normals)
        np.testing.assert_array_equal(marked, np.abs(normals.reshape(-1, 3)[:, 2]) < 0.5)
        self.assertEqual(gameplay.climbable([building, low, floor]), 4)  # again: the same
        # A wall leaning out 30 degrees past vertical is an overhang, unless allowed.
        leaning = box("Leaning", (8.0, 8.0, 10.0), (30.0, 0.0, 0.0))
        for vert in mesh_of(leaning).vertices:
            if vert.co.x > 0.0 and vert.co.z > 5.0:
                vert.co.x += 10.0 * math.tan(math.radians(30.0))
        self.assertEqual(gameplay.climbable([leaning]), 3)
        self.assertEqual(gameplay.climbable([leaning], max_overhang=45.0), 4)
        # Bad settings and names change nothing.
        before = sorted(mesh_of(building).attributes.keys())
        cases: list[tuple[dict[str, Any], str]] = [
            ({"attribute": ""}, "attribute"), ({"attribute": "sharp_face"}, "attribute"),
            ({"attribute": ".hidden"}, "attribute"), ({"attribute": 3}, "attribute"),
            ({"min_height": -1.0}, "min_height"), ({"max_overhang": 95.0}, "max_overhang"),
        ]
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = gameplay.climbable([building], **options)
        _ = mesh_of(building).attributes.new("taken", 'FLOAT', 'POINT')
        with self.assertRaisesRegex(ValueError, "attribute"):
            _ = gameplay.climbable([building], attribute="taken")
        self.assertEqual(sorted(mesh_of(building).attributes.keys()), sorted([*before, "taken"]))

    def test_grapple_points(self) -> None:
        floor = ground()
        building = box("Building", (8.0, 8.0, 10.0))
        mast = pole("Mast", 6.0, (15.0, 0.0, 0.0))
        shed = box("Shed", (3.0, 3.0, 2.0), (-15.0, 0.0, 0.0))
        found = gameplay.grapple_points([building, mast, shed, floor], spacing=8.0, seed=1)
        positions = np.array([point["position"] for point in found])
        for corner in ((4.0, 4.0, 10.0), (-4.0, 4.0, 10.0), (-4.0, -4.0, 10.0), (4.0, -4.0, 10.0), (15.0, 0.0, 6.0)):
            self.assertLess(float(np.linalg.norm(positions - np.array(corner), axis=1).min()), 1e-4, corner)
        self.assertTrue(np.all(np.linalg.norm(positions[:, :2] - (-15.0, 0.0), axis=1) > 3.0))  # the shed is low
        gaps = np.linalg.norm(positions[:, None] - positions[None], axis=2)
        np.fill_diagonal(gaps, np.inf)
        self.assertGreaterEqual(float(gaps.min()), 8.0 - 1e-6)
        for point in found:
            self.assertEqual(set(point), {"position", "normal", "visible_from"})
            self.assertTrue(1 <= point["visible_from"] <= 64)
            self.assertAlmostEqual(float(np.linalg.norm(point["normal"])), 1.0, places=5)
        self.assertEqual(found, gameplay.grapple_points([building, mast, shed, floor], spacing=8.0, seed=1))
        # Seen from nowhere: the only street lies behind a 30 m wall, so the building's corners have
        # no line of sight from it and are left out; the wall's street-side top edge is seen from the
        # street (and its back edge from the building's roof: a walkable roof counts as ground).
        street = strip(10.0, 40.0)
        wall = box("Wall", (1.0, 100.0, 30.0), (7.0, 0.0, 0.0))
        hidden = gameplay.grapple_points([building, wall, street], spacing=8.0)
        self.assertTrue(hidden)
        for point in hidden:
            self.assertAlmostEqual(point["position"][2], 30.0, places=4)
            self.assertTrue(6.5 - 1e-4 <= point["position"][0] <= 7.5 + 1e-4, point)
        self.assertTrue(any(abs(point["position"][0] - 7.5) < 1e-4 and point["normal"][0] > 0.99 for point in hidden))
        settings: list[tuple[dict[str, Any], str]] = [
            ({"spacing": 0.0}, "spacing"), ({"samples": 0}, "samples"), ({"from_ground": -1.0}, "from_ground"),
            ({"seed": -1}, "seed"), ({"min_height": "high"}, "min_height"),
        ]
        for options, message in settings:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = gameplay.grapple_points([building, floor], **options)

    def test_vaults(self) -> None:
        floor = ground()
        _ = box("Low", (4.0, 0.3, 1.0))
        _ = box("Tall", (4.0, 0.3, 3.0), (0.0, 10.0, 0.0))
        _ = box("Deep", (4.0, 2.0, 1.0), (0.0, 20.0, 0.0))
        _ = box("Kerb", (4.0, 0.3, 0.2), (0.0, 30.0, 0.0))
        found = gameplay.vaults(list(bpy.data.objects))
        self.assertEqual({vault["object"] for vault in found}, {"Low"})
        self.assertEqual(len(found), 2)  # one from each side
        for vault in found:
            self.assertEqual(set(vault), {"start", "end", "normal", "height", "depth", "object"})
            self.assertAlmostEqual(vault["height"], 1.0, places=3)
            self.assertAlmostEqual(vault["depth"], 0.3, delta=0.02)
            start, end = ends(vault)
            self.assertAlmostEqual(float(np.linalg.norm(end - start)), 4.0, delta=0.01)
            self.assertAlmostEqual(abs(float(vault["normal"][1])), 1.0, places=5)
        self.assertEqual({round(float(v["normal"][1])) for v in found}, {-1, 1})
        self.assertEqual({v["object"] for v in gameplay.vaults([floor, bpy.data.objects["Deep"]], max_depth=2.5)},
                         {"Deep"})
        settings: list[tuple[dict[str, Any], str]] = [
            ({"heights": (1.3, 0.5)}, "heights"), ({"heights": (0.5,)}, "heights"), ({"heights": "low"}, "heights"),
            ({"max_depth": 0.0}, "max_depth"),
        ]
        for options, message in settings:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = gameplay.vaults([floor], **options)

    def test_tag(self) -> None:
        crate = box("Crate", (1.0, 1.0, 1.0))
        gameplay.tag(crate, "interactable", prompt="Open", weight=2, loot=["coin", "gem"], spot={"x": 1.5})
        self.assertEqual(crate["agent_gameplay"].to_dict(),
                         {"kind": "INTERACTABLE",
                          "data": {"prompt": "Open", "weight": 2, "loot": ["coin", "gem"], "spot": {"x": 1.5}}})
        gameplay.tag(crate, "COVER")  # a second tag replaces the first
        self.assertEqual(crate["agent_gameplay"].to_dict(), {"kind": "COVER", "data": {}})
        spawn = bpy.data.objects.new("Spawn", None)  # tags go on any object
        gameplay.tag(spawn, "SPAWN", team="blue")
        cases: list[tuple[Any, Any, dict[str, Any], str]] = [
            (crate, "DOOR", {}, "kind"), (crate, 3, {}, "kind"), ("Crate", "COVER", {}, "obj"),
            (crate, "COVER", {"x": None}, "x"), (crate, "COVER", {"x": math.nan}, "x"),
            (crate, "COVER", {"x": [1, object()]}, "x"), (crate, "COVER", {"x": {3: 1}}, "x"),
        ]
        for obj, kind, data, message in cases:
            with self.subTest(kind=kind, data=data), self.assertRaisesRegex((TypeError, ValueError), message):
                gameplay.tag(obj, kind, **data)
            self.assertEqual(crate["agent_gameplay"].to_dict(), {"kind": "COVER", "data": {}})

    def test_export_axes(self) -> None:
        floor = ground()
        building = box("Building", (8.0, 8.0, 10.0), (3.0, 1.0, 0.0))
        wall = box("Low", (4.0, 0.3, 1.0), (20.0, 0.0, 0.0))
        building.rotation_euler = (0.0, 0.0, math.radians(20.0))
        bpy.context.view_layer.update()
        self.assertEqual(gameplay.climbable([building, wall, floor]), 4)
        gameplay.tag(building, "COVER", height=2.5, team="blue")
        objects = [building, wall, floor]
        ledges = gameplay.ledges(objects)
        vaults = gameplay.vaults(objects)
        points = gameplay.grapple_points(objects)
        path = self.folder / "level" / "gameplay.json"
        for target in ("UE5", "UNITY", "GODOT"):
            with self.subTest(target=target):
                result = gameplay.export_gameplay(objects, str(path), target=target)
                written = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(json.loads(json.dumps(result)), written)
                per_meter = float(EXPORT_SETTINGS[target]["per_meter"])
                engine = to_engine(target)
                axes = engine / per_meter
                self.assertEqual((written["format"], written["target"], written["units"]),
                                 (gameplay.GAMEPLAY_FORMAT, target, {"per_meter": per_meter}))
                self.assertEqual(len(written["ledges"]), len(ledges))
                for ours, theirs in zip(ledges, written["ledges"], strict=True):
                    np.testing.assert_allclose(theirs["start"], engine @ np.array(ours["start"]), atol=1e-4 * per_meter)
                    np.testing.assert_allclose(theirs["end"], engine @ np.array(ours["end"]), atol=1e-4 * per_meter)
                    np.testing.assert_allclose(theirs["normal"], axes @ np.array(ours["normal"]), atol=1e-6)
                    self.assertEqual(theirs["object"], ours["object"])
                self.assertEqual(len(written["vaults"]), len(vaults))
                for ours, theirs in zip(vaults, written["vaults"], strict=True):
                    self.assertAlmostEqual(theirs["height"], ours["height"] * per_meter, places=3)
                    self.assertAlmostEqual(theirs["depth"], ours["depth"] * per_meter, places=3)
                self.assertEqual(len(written["grapple_points"]), len(points))
                for ours, theirs in zip(points, written["grapple_points"], strict=True):
                    np.testing.assert_allclose(theirs["position"], engine @ np.array(ours["position"]),
                                               atol=1e-4 * per_meter)
                    self.assertEqual(theirs["visible_from"], ours["visible_from"])
                (climb,) = written["climbable"]
                self.assertEqual((climb["object"], climb["faces"]), ("Building", 4))
                corners = world(building, [(x, y, z) for x in (-4.0, 4.0) for y in (-4.0, 4.0) for z in (0.0, 10.0)])
                converted = corners @ engine.T
                np.testing.assert_allclose(climb["min"], converted.min(axis=0), atol=1e-4 * per_meter)
                np.testing.assert_allclose(climb["max"], converted.max(axis=0), atol=1e-4 * per_meter)
                (tagged,) = written["tags"]
                self.assertEqual((tagged["object"], tagged["kind"], tagged["data"]),
                                 ("Building", "COVER", {"height": 2.5, "team": "blue"}))
                np.testing.assert_allclose(tagged["location"], engine @ np.array((3.0, 1.0, 0.0)), atol=1e-4 * per_meter)
        for kwargs, message in (({"target": "CRY"}, "target"), ({"filepath": ""}, "filepath"),
                                ({"filepath": str(self.folder / "new" / "gameplay.txt")}, "filepath")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                options: dict[str, Any] = {"filepath": str(self.folder / "new" / "gameplay.json"), **kwargs}
                _ = gameplay.export_gameplay(objects, **options)
            self.assertFalse((self.folder / "new").exists())

    def test_export_tagged_empty(self) -> None:
        # A trigger volume is an empty: its bounds are the box it shows, not a point.
        floor = ground()
        zone = bpy.data.objects.new("Zone", None)
        bpy.context.collection.objects.link(zone)
        zone.empty_display_type = 'CUBE'
        zone.empty_display_size = 1.5
        zone.location = (10.0, 0.0, 1.0)
        zone.scale = (1.0, 2.0, 1.0)
        bpy.context.view_layer.update()
        gameplay.tag(zone, "TRIGGER", event="ambush")
        box_corners = np.array([(x, y, z) for x in (8.5, 11.5) for y in (-3.0, 3.0) for z in (-0.5, 2.5)])
        for target in TARGETS:
            with self.subTest(target=target):
                result = gameplay.export_gameplay([floor, zone], str(self.folder / "zone.json"), target=target)
                (tagged,) = result["tags"]
                converted = box_corners @ to_engine(target).T
                scale = float(EXPORT_SETTINGS[target]["per_meter"])
                np.testing.assert_allclose(tagged["min"], converted.min(axis=0), atol=1e-4 * scale)
                np.testing.assert_allclose(tagged["max"], converted.max(axis=0), atol=1e-4 * scale)


def octagon(name: str, radius: float, height: float, turn: float) -> bpy.types.Object:
    """A closed regular octagonal block standing on the origin, turned ``turn`` degrees."""
    outline = [(radius * math.cos(math.radians(turn + 45.0 * i)), radius * math.sin(math.radians(turn + 45.0 * i)))
               for i in range(8)]
    return solid(name, [(x, y, 0.0) for x, y in outline], [(x, y, height) for x, y in outline])


class GameplayMinorsTest(unittest.TestCase):
    """Gap list 5's deferred gameplay minors (G43)."""

    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_gameplay_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_tag_long_keys_and_nul_refused(self) -> None:
        crate = box("Crate", (1.0, 1.0, 1.0))
        gameplay.tag(crate, "COVER")
        cases: list[dict[str, Any]] = [
            {"k" * 64: 1}, {"\u00e9" * 32: 1}, {"spot": {"k" * 64: 1}}, {"name": "a\x00b"}, {"spot": {"a\x00": 1}},
            {"a\x00": 1}, {"loot": ["coin", "g\x00m"]},
        ]
        for data in cases:
            with self.subTest(keys=[len(k) for k in data]), self.assertRaisesRegex(ValueError, "data"):
                gameplay.tag(crate, "COVER", **data)
            self.assertEqual(crate["agent_gameplay"].to_dict(), {"kind": "COVER", "data": {}})
        gameplay.tag(crate, "COVER", **{"k" * 63: 1}, spot={"j" * 63: 2})  # 63 bytes is the most
        self.assertEqual(crate["agent_gameplay"].to_dict()["data"], {"k" * 63: 1, "spot": {"j" * 63: 2}})

    def test_poles_measured_in_their_own_box(self) -> None:
        # A thin plank turned 45° fits a 1 m box on the world's axes but is 1.3 m long: no pole. A
        # 0.9 m square post turned 45° spans 1.27 m on the world's axes but is a pole.
        floor = ground()
        plank = box("Plank", (1.3, 0.1, 5.0), (10.0, 0.0, 0.0))
        post = box("Post", (0.9, 0.9, 5.0), (-10.0, 0.0, 0.0))
        for obj in (plank, post):
            obj.rotation_euler = (0.0, 0.0, math.radians(45.0))
        bpy.context.view_layer.update()
        found = gameplay.grapple_points([plank, post, floor], spacing=4.0, seed=1)
        tops = [point for point in found if point["normal"][2] > 0.99]
        self.assertEqual(len(tops), 1, found)
        np.testing.assert_allclose(tops[0]["position"], (-10.0, 0.0, 5.0), atol=1e-4)

    def test_octagon_turns_are_no_corners(self) -> None:
        # A regular octagon turns 45° exactly at each vertex: never a corner, whatever its float noise.
        floor = ground()
        for turn in (0.0, 7.0, 13.0, 22.5, 31.0):
            with self.subTest(turn=turn):
                block = octagon("Tower", 6.0, 10.0, turn)
                vertices = np.array([v.co[:] for v in mesh_of(block).vertices], dtype=np.float64)
                found = gameplay.grapple_points([block, floor], spacing=1.0, seed=1)
                self.assertTrue(found)
                positions = np.array([point["position"] for point in found])
                gaps = np.linalg.norm(positions[:, None] - vertices[None], axis=2)
                self.assertGreater(float(gaps.min()), 1e-3)
                bpy.data.objects.remove(block)

    def test_generated_buildings_markers_pinned(self) -> None:
        """Each style's closed building (Task 176) on an 8 x 6 m footprint, two floors and a FLAT
        roof, gives the ledges, vaults, climbable faces and grapple points pinned here, its ledges
        at the heights pinned (to the centimetre): its sills, string courses, cornices and coping;
        and the same ones moved and turned by a hair, as rounding does on another processor.
        A deliberate change to those parts re-pins them after a look at what moved."""
        pinned: dict[str, dict[str, Any]] = {
            "VICTORIAN": {"counts": (52, 76, 640, 1),
                          "ledge_heights": [(3.25, 24), (3.6, 4), (4.4, 8), (7.2, 16)]},
            "MODERN": {"counts": (66, 18, 376, 2),
                       "ledge_heights": [(2.6, 8), (4.06, 36), (7.8, 22)]},
            "EAST_ASIAN": {"counts": (28, 42, 368, 2),
                           "ledge_heights": [(2.3, 4), (2.5, 8), (4.16, 12), (7.6, 4)]},
            "GOTHIC": {"counts": (46, 50, 956, 2),
                       "ledge_heights": [(3.3, 4), (3.4, 8), (4.0, 14), (4.6, 6), (8.0, 14)]},
            "INDUSTRIAL": {"counts": (96, 140, 496, 2),
                           "ledge_heights": [(1.52, 4), (1.53, 4), (1.62, 4), (1.63, 4), (1.72, 4), (1.73, 4),
                                             (1.83, 4), (3.2, 4), (3.3, 8), (4.0, 8), (4.96, 6), (7.3, 12),
                                             (8.0, 10), (8.1, 4), (8.8, 16)]},
            "COTTAGE": {"counts": (20, 40, 240, 2),
                        "ledge_heights": [(2.1, 8), (3.66, 8), (6.4, 4)]},
        }
        self.assertEqual(sorted(pinned), sorted(building.STYLES))
        for style, want in pinned.items():
            _ = bpy.ops.wm.read_factory_settings(use_empty=True)
            made = building.mass([(0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0)], floors=2, style=style,
                                 roof="FLAT", seed=0)
            level = [*made.all_objects, ground()]
            bpy.context.view_layer.update()
            placed = [obj.matrix_world.copy() for obj in level]
            draw = random.Random(1)
            for k in range(4):
                hair = Matrix.Translation([draw.uniform(-2e-6, 2e-6) for _ in range(3)]) @ Matrix.Rotation(
                    draw.uniform(-3e-7, 3e-7), 4, [draw.uniform(-1.0, 1.0) for _ in range(3)])
                for obj, matrix in zip(level, placed, strict=True):
                    obj.matrix_world = hair @ matrix if k else matrix
                with self.subTest(style=style, moved=k):
                    found = gameplay.ledges(level)
                    counts = (len(found), len(gameplay.vaults(level)), gameplay.climbable(level),
                              len(gameplay.grapple_points(level)))
                    heights = collections.Counter(round(float(ledge["start"][2]), 2) for ledge in found)
                    self.assertEqual({"counts": counts, "ledge_heights": sorted(heights.items())}, want)

    def test_vault_at_the_top_of_its_heights(self) -> None:
        # A wall 1.3 m tall, the highest vault, is one wherever it stands.
        _ = ground()
        _ = box("Wall", (4.0, 0.3, 1.3))
        _ = solid("Deck", [(x, y, 0.0) for x, y in ((16.0, -4.0), (24.0, -4.0), (24.0, 4.0), (16.0, 4.0))],
                       [(x, y, 0.7) for x, y in ((16.0, -4.0), (24.0, -4.0), (24.0, 4.0), (16.0, 4.0))])
        _ = box("High", (4.0, 0.3, 1.3), (20.0, 0.0, 0.7))
        found = gameplay.vaults([*bpy.data.objects])
        self.assertEqual(sorted(v["object"] for v in found), ["High", "High", "Wall", "Wall"])
        for vault in found:
            self.assertAlmostEqual(vault["height"], 1.3, places=3)

    def test_export_refuses_a_folder_and_numbers_json_cannot_hold(self) -> None:
        floor = ground()
        folder = self.folder / "level.json"
        folder.mkdir()
        with self.assertRaisesRegex(ValueError, "folder"):
            _ = gameplay.export_gameplay([floor], str(folder))
        trigger = bpy.data.objects.new("Trigger", None)
        bpy.context.collection.objects.link(trigger)
        gameplay.tag(trigger, "TRIGGER")
        trigger.location = (math.nan, 0.0, 0.0)
        bpy.context.view_layer.update()
        path = self.folder / "nan.json"
        with self.assertRaisesRegex(ValueError, "not finite"):
            _ = gameplay.export_gameplay([floor, trigger], str(path))
        self.assertFalse(path.exists())

    def test_tags_in_placed_collections_export_per_placement(self) -> None:
        floor = ground()
        kit = bpy.data.collections.new("Kit")
        door = box("Door", (1.0, 0.1, 2.0), (1.0, 0.0, 0.0), link=False)
        kit.objects.link(door)
        gameplay.tag(door, "INTERACTABLE", prompt="Open")
        houses: list[bpy.types.Object] = []
        for i, x in enumerate((10.0, 20.0)):
            house = bpy.data.objects.new(f"House{i}", None)
            house.instance_type = 'COLLECTION'
            house.instance_collection = kit
            house.location = (x, 0.0, 0.0)
            bpy.context.collection.objects.link(house)
            houses.append(house)
        bpy.context.view_layer.update()
        result = gameplay.export_gameplay([floor, *houses], str(self.folder / "kit.json"), target="GODOT")
        self.assertEqual(sorted(t["object"] for t in result["tags"]), ["House0/Door", "House1/Door"])
        engine = to_engine("GODOT")
        for tagged in result["tags"]:
            x = 10.0 if tagged["object"].startswith("House0") else 20.0
            self.assertEqual((tagged["kind"], tagged["data"]), ("INTERACTABLE", {"prompt": "Open"}))
            np.testing.assert_allclose(tagged["location"], engine @ np.array((x + 1.0, 0.0, 0.0)), atol=1e-4)

    def test_export_without_a_mesh_gives_empty_lists(self) -> None:
        trigger = bpy.data.objects.new("Trigger", None)
        bpy.context.collection.objects.link(trigger)
        gameplay.tag(trigger, "TRIGGER", event="ambush")
        result = gameplay.export_gameplay([trigger], str(self.folder / "empty.json"))
        self.assertEqual([result[key] for key in ("ledges", "vaults", "grapple_points", "climbable")], [[], [], [], []])
        self.assertEqual([t["object"] for t in result["tags"]], ["Trigger"])


if __name__ == "__main__":
    unittest.main()
