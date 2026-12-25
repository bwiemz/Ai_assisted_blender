# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""
Footpaths over a landscape: they lead to its places the way feet would go, on ground that hardly moves, clear of what is
locked, and taken away they leave the ground as it was, to the last bit. And what a character can walk to on it.
"""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast, override

import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import _mcp, landscape
from agent.landscape import _routes, plants
from agent.landscape.rivers import RIVER, Waters
from agent.terrain import Heightfield

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
LAND: dict[str, Any] = {"size": 300, "detail": "LOW", "density": 0.4, "rivers": 0, "lakes": 0, "waterfalls": 0, "seed": 4}


def build(kind: str = "HILLS", **settings: Any) -> bpy.types.Collection:
    return bpy.data.collections[landscape.build(kind, **{**LAND, **settings})["collection"]]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def terrain(home: bpy.types.Collection) -> bpy.types.Object:
    return next(obj for obj in home.all_objects if "agent_field" in obj)


def places(mesh: bpy.types.Mesh) -> F32:
    co = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", co.ravel())
    return co


def colours(mesh: bpy.types.Mesh, name: str = "ground_colour") -> F32:
    attribute: Any = mesh.attributes[name]
    out = np.empty((len(mesh.vertices), 4), dtype=np.float32)
    attribute.data.foreach_get("color", out.ravel())
    return out


def growing(home: bpy.types.Collection) -> int:
    return sum(len(mesh_of(obj).vertices) for obj in home.all_objects if plants.RECORD in obj)


def course(name: str) -> Floats:
    return np.array(bpy.data.objects[name]["agent_path"]["course"], dtype=np.float64).reshape(-1, 3)


def apart(points: npt.NDArray[Any], line: Floats) -> Floats:
    """How far places are from the points of a line, from above."""
    return np.array([np.hypot(line[:, 0] - x, line[:, 1] - y).min() for x, y in points[:, :2].tolist()])


def put(name: str, at: tuple[float, float, float], size: float = 6.0) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_cube_add(size=size, location=at)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def still(hf: Heightfield) -> Waters:
    """Waters with none in them."""
    shape = hf.data.shape
    return Waters((), (), (), None, np.full(shape, np.nan, np.float32), np.zeros(shape, np.uint8), np.zeros(shape, np.float32),
                  np.zeros((*shape, 2), np.float32), np.zeros(shape, np.float32))


def across(hf: Heightfield, waters: Waters, start: tuple[float, float], end: tuple[float, float], **country: Any) -> Floats:
    """The way feet would go from one place to another over a ground."""
    land = _routes.Country(hf, waters, np.zeros(hf.data.shape, dtype=np.bool_), seed=1, **country)
    first, last = (land.add_stop(_routes.Stop(name, "PLACE", (*at, 0.0), ((*at, 0.0),))) for name, at in (("a", start), ("b", end)))
    route = land.route(land.reach(first), last)
    assert route is not None
    return np.concatenate(_routes.fresh(route))


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)


class TestRoutes(unittest.TestCase):
    """Where feet would go, on grids alone."""

    def test_round_what_is_steep(self) -> None:
        x = np.linspace(-100.0, 100.0, 201)
        # A steep ridge along x = 0, with a gap in it at y = 60.
        ridge = 25.0 * np.exp(-(x[None] / 8.0) ** 2) * (1.0 - np.exp(-((x[:, None] - 60.0) / 14.0) ** 2))
        hf = Heightfield(ridge.astype(np.float32), 1.0)
        way = across(hf, still(hf), (-60.0, -20.0), (60.0, -20.0), steepest=0.35)
        middle = way[int(np.argmin(np.abs(way[:, 0])))]
        self.assertGreater(middle[1], 45.0, "it goes over the ridge, not through the gap")
        flat = Heightfield(np.zeros_like(hf.data), 1.0)
        straight = across(flat, still(flat), (-60.0, -20.0), (60.0, -20.0), steepest=0.35)
        long = float(np.linalg.norm(np.diff(straight, axis=0), axis=1).sum())
        self.assertLess(long, 1.12 * 120.0)

    def test_from_side_to_side_up_a_slope(self) -> None:
        y = np.linspace(-100.0, 100.0, 201)
        hf = Heightfield(np.broadcast_to((0.55 * y)[:, None], (201, 201)).astype(np.float32).copy(), 1.0)

        def climb(steepest: float) -> tuple[float, float]:
            way = across(hf, still(hf), (0.0, -70.0), (0.0, 70.0), steepest=steepest)
            run = np.linalg.norm(np.diff(way, axis=0), axis=1)
            return float(run.sum()), float(np.average(0.55 * np.abs(np.diff(way[:, 1])) / run, weights=run))

        (gentle, low), (hard, high) = climb(0.2), climb(0.9)
        self.assertGreater(gentle, 1.5 * hard)
        self.assertLess(low, 0.36)
        self.assertGreater(high, 0.5)

    def test_over_a_river_where_it_is_narrow(self) -> None:
        x = np.linspace(-100.0, 100.0, 201)
        hf = Heightfield(np.zeros((201, 201), np.float32), 1.0)
        half = 9.0 - 6.0 * np.exp(-((x + 40.0) / 15.0) ** 2)  # narrowest at y = -40
        wet = np.abs(x[None]) < half[:, None]
        waters = still(hf)
        waters.kind[wet], waters.depth[wet], waters.level[wet] = RIVER, 1.5, 0.0
        way = across(hf, waters, (-60.0, 10.0), (60.0, 10.0), steepest=0.35)
        middle = way[int(np.argmin(np.abs(way[:, 0])))]
        self.assertLess(abs(middle[1] + 40.0), 16.0)


class TestPaths(Clean):
    """Paths laid on a landscape there is."""

    def assert_ground(self, home: bpy.types.Collection, was: F32) -> None:
        np.testing.assert_array_equal(was, places(mesh_of(terrain(home))))

    def test_lead_to_its_places_and_change_nothing_else(self) -> None:
        home = build("ALPINE", caves=1, villages=1, houses=6)
        mesh = mesh_of(terrain(home))
        before, painted, plants_before = places(mesh), colours(mesh), growing(home)
        there = {each["name"]: each for each in landscape.places()["places"]}
        self.assertLessEqual({"CAVE", "SUMMIT", "VILLAGE"}, {each["what"] for each in there.values()})
        made = landscape.path(count=3)
        self.assertEqual((made["collection"], made["missed"]), (home.name, []))
        self.assertGreaterEqual(len(made["paths"]), 3)
        lines = {each["name"]: course(each["name"]) for each in made["paths"]}
        for each in made["paths"]:
            line = lines[each["name"]]
            end = np.array(there[each["to"]]["at"][:2])
            self.assertLess(float(np.linalg.norm(line[-1, :2] - end)), 9.0, each)
            self.assertAlmostEqual(each["length"], float(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1).sum()), delta=2.0)
        now = {each["name"]: each for each in landscape.places()["places"]}
        self.assertEqual([each["at"][:2] for each in now.values()], [each["at"][:2] for each in there.values()])
        self.assertTrue(all(now[each["to"]]["on_way"] for each in made["paths"]))
        # The ground gives way a little, and only near them.
        after = places(mesh)
        moved = np.abs(after[:, 2] - before[:, 2])
        self.assertLess(float(moved.max()), 1.21)
        self.assertGreater(float(moved.max()), 0.02)
        every = np.concatenate(list(lines.values()))
        self.assertLess(float(apart(before[moved > 0.0], every).max()), 14.0)
        same = np.flatnonzero((colours(mesh) == painted).all(axis=1))
        self.assertGreater(len(same), 0.75 * len(before))
        # Trees are off them, and what was built is still as it was built.
        for obj in home.all_objects:
            if plants.RECORD in obj and obj[plants.RECORD]["kind"] in plants.TREES:
                self.assertGreater(float(apart(places(mesh_of(obj)), every).min()), 0.9)
        self.assertLess(growing(home), plants_before)
        self.assertFalse(landscape.sculpted())
        self.assertEqual(landscape.at_stake(), ["given paths"])
        # Their own ribbon lies on the ground.
        for name, line in lines.items():
            over = places(mesh_of(bpy.data.objects[name]))
            near = np.array([np.argmin(np.hypot(line[:, 0] - x, line[:, 1] - y)) for x, y in over[:, :2].tolist()])
            self.assertLess(float(np.median(np.abs(over[:, 2] - line[near, 2]))), 0.2)
        removed = landscape.remove_path()
        self.assertEqual((removed["removed"], removed["paths"]), (len(made["paths"]), []))
        self.assert_ground(home, before)
        self.assertFalse(landscape.sculpted())
        self.assertFalse([obj for obj in bpy.data.objects if "agent_path" in obj or "agent_path_of" in obj])
        self.assertLess(abs(growing(home) - plants_before), 0.01 * plants_before + 5)
        np.testing.assert_array_equal(painted, colours(mesh))

    def test_one_of_several_taken_away(self) -> None:
        home = build("HILLS")
        mesh = mesh_of(terrain(home))
        before, painted = places(mesh), colours(mesh)
        first = landscape.path((60.0, -60.0), (-60.0, -50.0))["paths"][0]
        between, trodden = places(mesh), colours(mesh)
        second = landscape.path((0.0, 80.0))["paths"][0]  # begins at the first
        self.assertEqual(second["from"], "a road or path")
        self.assertLess(float(apart(course(second["name"])[:1], course(first["name"])).max()), 1.0)
        left = landscape.remove_path(second["name"])
        self.assertEqual(left["paths"], [first["name"]])
        self.assert_ground(home, between)
        np.testing.assert_array_equal(trodden, colours(mesh))
        self.assertEqual([each["name"] for each in landscape.paths()], [first["name"]])
        # The one laid first goes first, in the file read again.
        again = landscape.path((0.0, 80.0))["paths"][0]
        with TemporaryDirectory() as folder:
            file = str(Path(folder) / "land.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=file)
            _ = bpy.ops.wm.open_mainfile(filepath=file)
        home = bpy.data.collections["Landscape"]
        mesh = mesh_of(terrain(home))
        self.assertEqual(landscape.remove_path(first["name"])["paths"], [again["name"]])
        colour = colours(mesh)
        # What somebody paints on it since stays theirs.
        line = course(again["name"])
        mine = np.flatnonzero(np.hypot(before[:, 0] - line[-1, 0], before[:, 1] - line[-1, 1]) < 3.0)
        colour[mine] = (0.9, 0.1, 0.8, 0.0)
        attribute: Any = mesh.attributes["ground_colour"]
        attribute.data.foreach_set("color", colour.ravel())
        _ = landscape.remove_path()
        self.assert_ground(home, before)
        now = colours(mesh)
        np.testing.assert_array_equal(np.delete(painted, mine, axis=0), np.delete(now, mine, axis=0))
        self.assertGreater(float(now[mine, 0].min()), 0.6)

    def test_over_water_and_up_steps(self) -> None:
        def river(width: float) -> bpy.types.Collection:
            return build(painted=[{"what": "MOUNTAINS", "at": (90, 80), "radius": 60},
                                  {"what": "RIVER", "path": [(-60, 220), (-10, 40), (20, -20), (0, -220)], "width": width}],
                         density=0.0, replace=True, discard_edits=True)

        home = river(11.0)
        made = landscape.path((90.0, 0.0), (-90.0, 0.0))["paths"][0]
        self.assertEqual((made["bridges"], made["fords"]), (1, 0))
        works = next(obj for obj in home.all_objects if obj.get("agent_path_of") == bpy.data.objects[made["name"]])
        line = course(made["name"])
        first, last, bridge = (int(v) for v in bpy.data.objects[made["name"]]["agent_path"]["over"][0])
        self.assertTrue(bridge)
        middle = line[(first + last) // 2]
        level = float(np.interp(0.5, (0.0, 1.0), line[[first, last], 2]))
        self.assertGreater(middle[2], level - 0.5)
        deck = places(mesh_of(works))
        over = deck[np.hypot(deck[:, 0] - middle[0], deck[:, 1] - middle[1]) < 2.0]
        self.assertGreater(len(over), 20)
        # A character walks over it, and not without it.
        self.assertTrue(landscape.walk((-90.0, 0.0), (90.0, 0.0))["route"]["distance"] < 1.6 * 180.0)
        home = river(3.0)
        made = landscape.path((90.0, 0.0), (-90.0, 0.0))["paths"][0]
        self.assertEqual((made["bridges"], made["fords"]), (0, 1))
        up = landscape.path("SUMMIT", (0.0, 60.0), steepest=0.3)["paths"][0]
        self.assertGreater(up["climb"], 10.0)
        self.assertGreater(up["steps"], 3)

    def test_clear_of_what_is_locked(self) -> None:
        home = build("HILLS")
        _ = landscape.lock({"at": (0.0, -40.0), "radius": 35.0}, name="Keep")
        before = places(mesh_of(terrain(home)))
        made = landscape.path((90.0, -40.0), (-90.0, -40.0))["paths"][0]
        line = course(made["name"])
        self.assertGreater(float(np.hypot(line[:, 0], line[:, 1] + 40.0).min()), 34.0)
        after = places(mesh_of(terrain(home)))
        kept = np.hypot(before[:, 0], before[:, 1] + 40.0) < 34.0
        np.testing.assert_array_equal(before[kept], after[kept])
        with self.assertRaisesRegex(ValueError, "locked"):
            _ = landscape.path(along=[(-90.0, -40.0), (90.0, -40.0)])
        with self.assertRaisesRegex(ValueError, "no path to 0, -40: .* locked"):
            _ = landscape.path((0.0, -40.0))
        self.assert_ground(home, after)

    def test_to_what_somebody_put_there(self) -> None:
        home = build("HILLS")
        field = landscape.read(terrain(home))
        z = float(field.data[field.height // 2 + 40, field.width // 2 + 40])
        x = 40 * field.cell_size
        tower = put("Old Tower", (x, x, z + 2.5))
        tower.rotation_euler.z = math.radians(90.0)  # its front, -Y, looks along +X
        first = landscape.places()["places"][0]
        self.assertEqual((first["name"], first["what"], first["on_way"]), ("Old Tower", "THING", False))
        made = landscape.path("Old Tower", start="EAST")["paths"][0]
        self.assertEqual((made["from"], made["to"]), ("the east edge", "Old Tower"))
        line = course(made["name"])
        self.assertGreater(line[0, 0], 145.0)
        self.assertLess(float(np.linalg.norm(line[-1, :2] - (x + 4.2, x))), 1.5)
        self.assertGreater(float(np.maximum(np.abs(line[:, 0] - x), np.abs(line[:, 1] - x)).min()), 3.0, "through the tower")
        with self.assertRaisesRegex(ValueError, "leads there already"):
            _ = landscape.path(tower)

    def test_along_a_line_drawn(self) -> None:
        _ = build("HILLS")
        drawn = [(-80.0, 20.0), (0.0, 45.0), (70.0, 10.0)]
        made = landscape.path(along=drawn, width=2.0)["paths"][0]
        line = course(made["name"])
        self.assertLess(float(apart(np.array(drawn)[[0, 2]], line).max()), 1.0)
        self.assertEqual(made["width"], 2.0)
        data = bpy.data.curves.new("Way", 'CURVE')
        spline = data.splines.new('POLY')
        spline.points.add(2)
        for point, (x, y) in zip(spline.points, [(-80.0, -60.0), (0.0, -75.0), (70.0, -50.0)], strict=True):
            point.co = (x, y, 0.0, 1.0)
        way = bpy.data.objects.new("Way", data)
        assert bpy.context.scene is not None
        bpy.context.scene.collection.objects.link(way)
        self.assertGreater(landscape.path(along="Way")["paths"][0]["length"], 145.0)

    def test_errors_change_nothing(self) -> None:
        home = build("HILLS")
        before, objects = places(mesh_of(terrain(home))), len(bpy.data.objects)
        wrong: tuple[tuple[dict[str, Any], str], ...] = (
            ({"to": "Nowhere"}, "no place or object"), ({"to": "CAVE"}, "has no cave"), ({"to": (400.0, 0.0)}, "not on the land"),
                            ({"to": "EDGE"}, "give it as start"), ({"along": [(0.0, 0.0)]}, "two or more"), ({"width": 9.0}, "width"),
                            ({"along": [(0.0, 0.0), (900.0, 0.0)]}, "leaves the land"), ({"to": "SUMMIT", "along": [(0, 0), (9, 9)]}, "whole path"),
                            ({"to": (1.0,)}, "x, y"), ({"steepest": 0.0}, "steepest"), ({"count": 99}, "count"))
        for given, said in wrong:
            with self.subTest(given), self.assertRaisesRegex(ValueError, said):
                _ = landscape.path(**given)
        with self.assertRaisesRegex(ValueError, "has no path 'Trail'"):
            _ = landscape.remove_path("Trail")
        self.assert_ground(home, before)
        self.assertEqual(len(bpy.data.objects), objects)

    def test_over_layers_and_beside_parts_made_anew(self) -> None:
        home = build("HILLS")
        before = places(mesh_of(terrain(home)))
        _ = landscape.layer("Rise", "RAISE", {"at": (0.0, 0.0), "radius": 60.0}, height=6.0)
        raised = places(mesh_of(terrain(home)))
        made = landscape.path((80.0, 0.0), (-80.0, 10.0))["paths"][0]
        line = course(made["name"])
        # A part made anew leaves the path, and the ground it lies on.
        _ = landscape.regenerate("MOUNTAINS", {"at": (0.0, 60.0), "radius": 70.0}, seed=3)
        self.assertIn(made["name"], bpy.data.objects)
        now = landscape.read(terrain(home))
        lies = now.data[np.rint(line[:, 1] / now.cell_size + 0.5 * (now.height - 1)).astype(int),
                        np.rint(line[:, 0] / now.cell_size + 0.5 * (now.width - 1)).astype(int)]
        self.assertLess(float(np.abs(lies - line[:, 2]).max()), 1.2)
        home = build("HILLS", replace=True, discard_edits=True)
        self.assert_ground(home, before)
        _ = landscape.layer("Rise", "RAISE", {"at": (0.0, 0.0), "radius": 60.0}, height=6.0)
        self.assert_ground(home, raised)
        _ = landscape.path((80.0, 0.0), (-80.0, 10.0))
        _ = landscape.remove_path()
        np.testing.assert_allclose(raised, places(mesh_of(terrain(home))), atol=2e-5)
        _ = landscape.remove_layer("Rise")
        np.testing.assert_allclose(before, places(mesh_of(terrain(home))), atol=2e-5)

    def test_built_with_them(self) -> None:
        with TemporaryDirectory() as folder:
            settings: dict[str, Any] = {**LAND, "caves": 1, "paths": 2, "export_dir": Path(folder)}
            made = landscape.build("ALPINE", **settings)
            home = bpy.data.collections[made["collection"]]
            self.assertEqual(len(made["paths"]), 2)
            self.assertEqual({each["name"] for each in made["paths"]}, {each["name"] for each in landscape.paths()})
            grown = {str(obj[plants.RECORD]["kind"]): len(mesh_of(obj).vertices) for obj in home.all_objects if plants.RECORD in obj}
            self.assertEqual({kind: count for kind, count in made["plants"].items() if count}, grown)
        # They are part of what it was built from, not something done to it since.
        self.assertEqual((landscape.at_stake(), landscape.sculpted(), landscape.settings_of()["paths"]), ([], False, 2))
        again = landscape.change(density=0.2)
        self.assertEqual(len(again["paths"]), 2)
        _ = landscape.path((60.0, 60.0))
        with self.assertRaisesRegex(ValueError, "given paths"):
            _ = landscape.change(density=0.1)
        self.assertEqual(landscape.change(paths=0, discard_edits=True)["paths"], [])

    def test_on_a_land_of_ones_own(self) -> None:
        """One built on a heightfield does not keep its biomes: its paths are laid all the same."""
        x = np.linspace(-1.0, 1.0, 129)
        field = Heightfield((12.0 * np.exp(-4.0 * (x[None] ** 2 + x[:, None] ** 2))).astype(np.float32), 1.5)
        home = bpy.data.collections[landscape.build(field=field, rivers=0, lakes=0, waterfalls=0, density=0.2, erosion=0.0,
                                                    crags=0.0)["collection"]]
        before = places(mesh_of(terrain(home)))
        made = landscape.path("SUMMIT")
        self.assertEqual(len(made["paths"]), 1)
        self.assertTrue(any("keeps its colours" in note for note in made["notes"]))
        _ = landscape.remove_path()
        self.assert_ground(home, before)


class TestWalking(Clean):
    """Where a character can walk."""

    def made(self, heights: Floats, **settings: Any) -> bpy.types.Collection:
        return bpy.data.collections[landscape.build(field=Heightfield(heights.astype(np.float32), 1.0), rivers=0, lakes=0,
                                                    waterfalls=0, density=0.0, erosion=0.0, crags=0.0, **settings)["collection"]]

    def test_cut_off_and_trapped(self) -> None:
        x = np.linspace(-64.0, 64.0, 129)
        far = np.maximum(np.abs(x[None] + 30.0), np.abs(x[:, None]))
        pit = np.maximum(np.abs(x[None] - 30.0), np.abs(x[:, None]))
        # A table 10 m high that nobody can climb, and a pit as deep.
        home = self.made(np.where(far < 12.0, 10.0, 0.0) + np.where(pit < 12.0, -10.0, 0.0))
        found = landscape.walk()
        self.assertGreater(found["reachable"], 0.9)
        self.assertEqual(len(found["cut_off"]), 2)
        by_height = sorted(found["cut_off"], key=lambda each: each["at"][2])
        self.assertEqual([each["why"] for each in by_height], ["STEEP", "STEEP"])
        self.assertEqual([each["trap"] for each in by_height], [True, False])
        self.assertAlmostEqual(by_height[0]["at"][0], 30.0, delta=1.0)
        self.assertAlmostEqual(by_height[0]["area"], 23.0 ** 2, delta=60.0)
        # From up there one can drop off, and the pit is still a trap.
        above = landscape.walk((-30.0, 0.0), (0.0, 40.0))
        self.assertIsNone(above["route"])
        self.assertIn("nobody can walk", above["notes"][0])
        self.assertTrue(above["cut_off"][0]["trap"])
        # A ramp of 30 degrees leads up.
        ramp = np.where((np.abs(x[:, None]) < 8.0) & (x[None] >= -18.5), np.clip(10.0 - (x[None] + 18.5) * 0.55, 0.0, 10.0), 0.0)
        home.name = "Old"
        _ = self.made(np.maximum(np.where(far < 12.0, 10.0, 0.0), ramp))
        up = landscape.walk((40.0, 40.0), (-30.0, 0.0), landscape="Landscape")
        self.assertEqual(up["cut_off"], [])
        self.assertGreater(up["route"]["climb"], 9.0)
        self.assertLess(up["route"]["steepest"], 44.0)
        self.assertGreater(up["route"]["minutes"], up["route"]["distance"] / 100.0)
        with self.assertRaisesRegex(ValueError, "nobody can stand at -10, 0"):
            _ = landscape.walk((-10.0, 0.0), slope=5.0, landscape="Landscape")

    def test_water_keeps_one_out(self) -> None:
        x = np.abs(np.linspace(-64.0, 64.0, 129))
        _ = self.made(np.broadcast_to(np.clip(0.4 * (x - 14.0), -4.0, 4.0), (129, 129)), sea_level=0.0)
        found = landscape.walk((-50.0, 0.0), (50.0, 0.0))
        self.assertIsNone(found["route"])
        self.assertEqual((found["cut_off"][0]["why"], found["cut_off"][0]["trap"]), ("WATER", False))
        self.assertAlmostEqual(found["reachable"], 0.5, delta=0.02)
        with self.assertRaisesRegex(ValueError, "no path to 50, 0: water"):
            _ = landscape.path((50.0, 0.0), (-50.0, 0.0))
        home = build(painted=[{"what": "RIVER", "path": [(0, 220), (0, 0), (0, -220)], "width": 12}], density=0.0,
                     replace=True, discard_edits=True)
        round_ = landscape.walk((-80.0, -20.0), (80.0, -20.0))["route"]["distance"]
        self.assertGreater(round_, 300.0)  # by its source
        # A footbridge is nearer.
        self.assertEqual(landscape.path((80.0, -20.0), (-80.0, -20.0))["paths"][0]["bridges"], 1)
        over = landscape.walk((-80.0, -20.0), (80.0, -20.0), show=True)
        self.assertLess(over["route"]["distance"], 210.0)
        self.assertEqual(over["cut_off"], [])
        mesh = mesh_of(terrain(home))
        seen = colours(mesh, "Walkable")
        self.assertGreater(float((seen[:, 1] > seen[:, 2]).mean()), 0.8)  # green
        self.assertEqual(mesh.color_attributes.active_color_name, "Walkable")
        _ = landscape.walk(show=False)
        self.assertNotIn("Walkable", mesh.attributes)
        self.assertFalse(landscape.sculpted())

    def test_places_reached(self) -> None:
        _ = build("ALPINE", caves=1, paths=2)
        led = {each["to"]: each["name"] for each in landscape.paths()}
        found = landscape.walk(tuple(course(next(iter(led.values())))[0, :2]))
        told = {each["name"]: each for each in found["places"]}
        self.assertTrue(led)
        for name in led:
            self.assertTrue(told[name]["reached"], name)
            self.assertGreater(told[name]["minutes"], 0.0)


class TestTools(Clean):
    """The agent's calls and the panel."""

    def test_agent_calls(self) -> None:
        _ = build("HILLS")
        told = _mcp.landscape_path(None, None, False, None, {"count": 0})
        self.assertEqual(told["paths"], [])
        self.assertTrue(told["places"])
        made = _mcp.landscape_path([60.0, -60.0], None, False, None, {"start": [-60.0, -50.0], "marks": False})
        self.assertEqual(len(made["paths"]), 1)
        walked = _mcp.landscape_walk([-120.0, -120.0], [120.0, 120.0], None, {"show": None})
        self.assertEqual(len(walked["route"]["points"]), 40)
        with self.assertRaisesRegex(ValueError, "remove"):
            _ = _mcp.landscape_path([0.0, 0.0], None, True, None, {})
        gone = _mcp.landscape_path(None, None, made["paths"][0]["name"], None, {})
        self.assertEqual((gone["removed"], gone["paths"]), (1, []))

    def test_what_is_done_is_kept_for_a_script(self) -> None:
        """Every call that changes a landscape is one a session's script has."""
        from agent import _ran

        calls = {name for name in _mcp.__all__ if name.startswith("landscape_")}
        self.assertEqual(calls - _ran.MAKERS, {"landscape_walk"})

    def test_panel(self) -> None:
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(lambda: addon_utils.disable("agent_bridge"))
        calls = cast(Any, bpy.ops).agent_bridge
        scene: Any = bpy.context.scene
        home = build("HILLS", paths=1)
        self.assertEqual(calls.landscape_settings(), {'FINISHED'})
        given = scene.agent_landscape
        self.assertEqual(given.paths, 1)
        given.path_to, given.path_width = 'CURSOR', 1.5
        scene.cursor.location = (60.0, -60.0, 0.0)
        self.assertEqual(calls.landscape_path(), {'FINISHED'})
        there = landscape.paths()
        self.assertEqual((len(there), there[-1]["width"], there[-1]["to"]), (2, 1.5, "60, -60"))
        self.assertEqual(calls.landscape_path_remove(path=there[-1]["name"]), {'FINISHED'})
        self.assertEqual(len(landscape.paths()), 1)
        given.path_to = 'CURVE'
        with self.assertRaisesRegex(RuntimeError, "Select the curve"):
            _ = calls.landscape_path()
        mesh = mesh_of(terrain(home))
        self.assertEqual(calls.landscape_walk(), {'FINISHED'})
        self.assertIn("Walkable", mesh.attributes)
        self.assertEqual(calls.landscape_walk(hide=True), {'FINISHED'})
        self.assertNotIn("Walkable", mesh.attributes)


if __name__ == "__main__":
    unittest.main()
