# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Gameplay metadata (``agent.gameplay``): ledges, climbable walls, grapple points, vaults, tags,
and their export in engine axes and units."""

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import gameplay
from agent.export import EXPORT_SETTINGS, to_engine
from mathutils import Vector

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


if __name__ == "__main__":
    unittest.main()
