# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
One part of a landscape made anew: everything outside it, and what is locked in it, stays bit for bit as it
was, sculpted by hand or not; inside, the ground, the plants or the villages are others, or what was asked for.
"""

import unittest
from collections.abc import Iterable
from typing import Any, ClassVar, override
from unittest import mock

import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import landscape
from agent.landscape import plants, roads
from agent.landscape._make import LANDSCAPE
from agent.landscape.rivers import carve
from agent.terrain import Heightfield, generate

Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
LAND: dict[str, Any] = {"size": 400, "detail": "LOW", "density": 0.5, "rivers": 2, "lakes": 1, "waterfalls": 1, "seed": 5}
AREA: dict[str, Any] = {"at": (-60.0, 50.0), "radius": 80.0}


def build(kind: str = "HILLS", **settings: Any) -> bpy.types.Collection:
    return bpy.data.collections[landscape.build(kind, **{**LAND, **settings})["collection"]]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def terrain(home: bpy.types.Collection) -> bpy.types.Object:
    return next(obj for obj in home.all_objects if "agent_field" in obj)


def rows(mesh: bpy.types.Mesh) -> npt.NDArray[np.float32]:
    """Everything each vertex has: its place, then its attributes in the order of their names."""
    out: list[npt.NDArray[np.float32]] = []
    for attribute in sorted(mesh.attributes, key=lambda a: (a.name != "position", a.name)):
        if attribute.domain != 'POINT' or attribute.name.startswith("."):
            continue
        width, field = {'FLOAT_VECTOR': (3, "vector"), 'FLOAT_COLOR': (4, "color"), 'FLOAT2': (2, "vector")}.get(
            attribute.data_type, (1, "value"))
        values = np.empty((len(mesh.vertices), width), dtype=np.int32 if attribute.data_type == 'INT' else np.float32)
        any_attribute: Any = attribute
        any_attribute.data.foreach_get(field, values.ravel())
        out.append(values.astype(np.float32))
    return np.concatenate(out, axis=1)


def in_shape(points: npt.NDArray[Any], shape: dict[str, Any], more: float = 0.0) -> Mask:
    return np.hypot(points[:, 0] - shape["at"][0], points[:, 1] - shape["at"][1]) <= shape["radius"] + more


def growing(home: bpy.types.Collection) -> dict[str, npt.NDArray[np.float32]]:
    """Each kind's plants, with all they have."""
    return {str(obj[plants.RECORD]["kind"]): rows(mesh_of(obj)) for obj in home.all_objects if plants.RECORD in obj}


def ordered(values: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return values[np.lexsort(values.T[::-1])] if len(values) else values


class State:
    """A landscape as it is, to compare with later."""

    def __init__(self, home: bpy.types.Collection) -> None:
        bpy.context.view_layer.update()
        self.ground: npt.NDArray[np.float32] = rows(mesh_of(terrain(home)))
        self.plants: dict[str, npt.NDArray[np.float32]] = growing(home)
        self.rest: dict[str, tuple[npt.NDArray[np.float32], Floats]] = {
            obj.name: (rows(mesh_of(obj)), np.array(obj.matrix_world)) for obj in home.all_objects
            if obj.type == 'MESH' and plants.RECORD not in obj and "agent_field" not in obj}


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    def same_outside(self, before: State, after: State, area: dict[str, Any], *, gone: Iterable[str] = ()) -> None:
        """Not a vertex, a plant or an object outside the area has changed."""
        outside = ~in_shape(before.ground, area)
        self.assertGreater(int(outside.sum()), 1000)
        np.testing.assert_array_equal(before.ground[outside], after.ground[outside])
        # A plant stands by its foot, sunk a little toward its lean: give the edge a cell.
        for kind in before.plants.keys() | after.plants.keys():
            other = before.plants.get(kind, after.plants.get(kind))
            assert other is not None
            was, now = (state.plants.get(kind, other[:0]) for state in (before, after))
            np.testing.assert_array_equal(*(ordered(each[~in_shape(each, area, 2.0)]) for each in (was, now)), err_msg=kind)
        for name, (mesh, place) in before.rest.items():
            if name in gone:
                self.assertNotIn(name, after.rest)
                continue
            np.testing.assert_array_equal(mesh, after.rest[name][0], err_msg=name)
            np.testing.assert_array_equal(place, after.rest[name][1], err_msg=name)


class GroundTest(Clean):
    def test_only_the_area_changes(self) -> None:
        home = build("ALPINE", villages=1, houses=8, roads=1)
        before = State(home)
        made = landscape.regenerate("LAND", AREA)
        after = State(home)
        self.same_outside(before, after, AREA)
        moved = np.abs(after.ground[:, 2] - before.ground[:, 2])
        self.assertAlmostEqual(float(moved.max()), made["moved"], places=3)
        self.assertGreater(made["moved"], 3.0)
        self.assertGreater(float((moved[in_shape(before.ground, AREA)] > 0.5).mean()), 0.3)
        self.assertGreater(made["plants"]["removed"], 20)
        self.assertGreater(sum(made["plants"]["planted"].values()), 20)
        self.assertAlmostEqual(made["area"], np.pi * 80.0 ** 2 / 400.0 ** 2, delta=0.01)

    def test_the_new_ground_meets_the_old(self) -> None:
        home = build("ALPINE")
        _ = landscape.regenerate("MOUNTAINS", AREA, relief=60.0)
        heights = landscape.read(terrain(home)).data
        step = np.maximum(np.abs(np.diff(heights, axis=0))[:, :-1], np.abs(np.diff(heights, axis=1))[:-1])
        x = (np.arange(256) - 127.5) * 400.0 / 256.0
        rim = np.abs(np.hypot(x[None] - AREA["at"][0], x[:, None] - AREA["at"][1]) - AREA["radius"]) < 6.0
        self.assertLess(float(step[rim].max()), 1.5 * float(np.percentile(step[~rim], 99.5)), "no cliff along the edge")

    def test_into_what_was_asked(self) -> None:
        home = build("HILLS", rivers=0, lakes=0, waterfalls=0)
        inner = in_shape(rows(mesh_of(terrain(home))), {**AREA, "radius": 45.0})

        def heights() -> npt.NDArray[np.float32]:
            return rows(mesh_of(terrain(home)))[inner, 2]

        level = float(np.median(heights()))
        made = landscape.regenerate("MOUNTAINS", AREA, relief=70.0)
        self.assertGreater(made["highest"], level + 40.0)
        self.assertLess(made["highest"], level + 100.0)
        self.assertGreater(float(np.ptp(heights())), 30.0)
        _ = landscape.regenerate("PLAINS", AREA)
        self.assertLess(float(np.ptp(heights())), 12.0)
        self.assertLess(abs(float(np.median(heights())) - level), 12.0, "back on the lie of the land round it")
        _ = landscape.regenerate("PLATEAU", AREA, relief=30.0)
        self.assertAlmostEqual(float(np.median(heights())), level + 30.0, delta=12.0)
        self.assertLess(float(np.percentile(heights(), 90) - np.percentile(heights(), 40)), 9.0, "its top is level")

    def test_waters_stay_in_their_beds(self) -> None:
        home = build("ALPINE", rivers=3, lakes=2)
        water = next(obj for obj in home.all_objects if obj.name.endswith("Water"))
        surface = rows(mesh_of(water))
        middle = surface[len(surface) // 2, :2].tolist()
        before = State(home)
        area = {"at": tuple(middle), "radius": 90.0}
        made = landscape.regenerate("MOUNTAINS", area)
        self.assertIn("water", made["kept"])
        after = State(home)
        self.same_outside(before, after, area)
        ground = {tuple(np.round(row[:2], 2)): row[2] for row in after.ground}
        was = {tuple(np.round(row[:2], 2)): row[2] for row in before.ground}
        for x, y in np.round(surface[:, :2], 2):
            self.assertEqual(ground[x, y], was[x, y], "the bed and the banks are not touched")

    def test_the_sea_stays_a_sea_and_the_land_dry(self) -> None:
        home = build("COAST", rivers=0, lakes=0, waterfalls=0)
        before = rows(mesh_of(terrain(home)))[:, 2]
        shore = rows(mesh_of(terrain(home)))[np.argmin(np.abs(before)), :2]
        _ = landscape.regenerate("LAND", {"at": shore.tolist(), "radius": 90.0})
        after = rows(mesh_of(terrain(home)))[:, 2]
        np.testing.assert_array_equal(before < 0.0, after < 0.0)
        self.assertFalse(np.array_equal(before, after))


class LockTest(Clean):
    LOCKED: ClassVar[dict[str, Any]] = {"at": (-60.0, 90.0), "radius": 30.0}

    def test_locked_areas_stay(self) -> None:
        home = build("ALPINE", villages=1, houses=8)
        there = landscape.lock(self.LOCKED, name="Old wood")
        self.assertEqual([each["name"] for each in there], ["Old wood"])
        before = State(home)
        for what in ("LAND", "MOUNTAINS", "DESERT", "VILLAGES"):
            made = landscape.regenerate(what)
            self.assertLess(made["area"], 1.0)
        after = State(home)
        inside = in_shape(before.ground, self.LOCKED)
        self.assertGreater(int(inside.sum()), 500)
        np.testing.assert_array_equal(before.ground[inside], after.ground[inside])
        self.assertGreater(float(np.abs(before.ground[~inside, 2] - after.ground[~inside, 2]).max()), 5.0)
        for kind, was in before.plants.items():
            np.testing.assert_array_equal(*(ordered(each[in_shape(each, self.LOCKED, -2.0)])
                                            for each in (was, after.plants[kind])), err_msg=kind)

    def test_a_locked_house_stays(self) -> None:
        home = build("HILLS", villages=1, houses=12)
        houses = [obj for obj in home.all_objects if obj.name.startswith("Landscape House")]
        chosen = houses[0]
        at = tuple(chosen.location[:2])
        _ = landscape.lock({"at": at, "radius": 14.0})
        made = landscape.regenerate("VILLAGES", {"at": at, "radius": 120.0})
        self.assertEqual(chosen.name, next(obj.name for obj in home.all_objects if tuple(obj.location[:2]) == at))
        self.assertIn("locked areas", made["kept"])
        self.assertLess(made["houses"]["removed"], len(houses))

    def test_names(self) -> None:
        _ = build()
        _ = landscape.lock(AREA)
        self.assertEqual([each["name"] for each in landscape.lock(self.LOCKED)], ["Area 1", "Area 2"])
        self.assertEqual(len(landscape.lock(AREA, name="Area 2")), 2, "one of that name is replaced")
        self.assertEqual(landscape.locks()[1]["shapes"], [{"at": [-60.0, 50.0], "radius": 80.0}])
        with self.assertRaisesRegex(ValueError, "Area 1"):
            _ = landscape.unlock("Area 3")
        self.assertEqual([each["name"] for each in landscape.unlock("Area 1")], ["Area 2"])
        self.assertEqual(landscape.unlock(), [])
        self.assertEqual(landscape.locks(), [])
        with self.assertRaisesRegex(ValueError, "nothing of the land"):
            _ = landscape.lock({"at": (900, 0), "radius": 20})

    def test_building_again_asks_first(self) -> None:
        home = build()
        _ = landscape.lock(AREA)
        for call in (lambda: landscape.change(seed=9), lambda: landscape.build("HILLS", replace=True, **LAND)):
            with self.assertRaisesRegex(ValueError, "locked in part.*discard_edits"):
                _ = call()
        self.assertEqual(landscape.change(season="WINTER")["collection"], home.name, "the season builds nothing")
        _ = landscape.unlock()
        _ = landscape.regenerate("PLANTS", AREA)
        with self.assertRaisesRegex(ValueError, "made anew in part.*discard_edits"):
            _ = landscape.change(seed=9)
        _ = landscape.change(seed=9, discard_edits=True)
        self.assertEqual(landscape.settings_of()["seed"], 9)


class HandWorkTest(Clean):
    def test_what_was_sculpted_elsewhere_stays(self) -> None:
        home = build()
        mesh = mesh_of(terrain(home))
        at = rows(mesh)
        far = int(np.argmin(np.hypot(at[:, 0] - 120.0, at[:, 1] + 120.0)))
        mesh.vertices[far].co.z += 9.0
        tree = next(obj for obj in home.all_objects if plants.RECORD in obj)
        mesh_of(tree).vertices[0].co.x += 0.25
        tree.name = "My trees"
        before = State(home)
        self.assertTrue(landscape.sculpted())
        _ = landscape.regenerate("LAND", AREA)
        self.same_outside(before, State(home), AREA)
        self.assertTrue(landscape.sculpted(), "still changed by hand")
        self.assertEqual(tree.name, "My trees")

    def test_alone_it_does_not_count_as_sculpted(self) -> None:
        _ = build()
        _ = landscape.regenerate("LAND", AREA)
        self.assertFalse(landscape.sculpted())

    def test_a_landscape_moved_as_a_whole(self) -> None:
        home = build("HILLS", villages=1, houses=8)
        handle = bpy.data.objects.new("Handle", None)
        home.objects.link(handle)
        for obj in home.all_objects:
            if obj != handle:
                obj.parent = handle
        handle.location = (1000.0, 200.0, 30.0)
        bpy.context.view_layer.update()
        before = State(home)
        middle = np.mean([obj.matrix_basis.translation[:2] for obj in home.all_objects if obj.name.startswith("Landscape House")], axis=0)
        area = {"at": tuple(middle.tolist()), "radius": 90.0}
        made = landscape.regenerate(["VILLAGES", "PLANTS"], area)
        bpy.context.view_layer.update()
        self.assertGreaterEqual(made["houses"]["built"], 3)
        after = State(home)
        for state in (before, after):
            state.rest = {name: each for name, each in state.rest.items() if "House" not in name and "Road" not in name}
        self.same_outside(before, after, area)
        for obj in home.all_objects:
            if obj.name.startswith("Landscape House"):
                self.assertLess(float(np.hypot(*(np.array(obj.matrix_world.translation[:2]) - middle - (1000.0, 200.0)))), 95.0)
                self.assertGreater(obj.matrix_world.translation.z, 25.0)

    def test_it_says_what_the_ground_moved_under(self) -> None:
        home = build("ALPINE", rivers=0, lakes=0, waterfalls=0)
        statue = bpy.data.objects.new("Statue", bpy.data.meshes.new("Statue"))
        statue.location = (-60.0, 50.0, 0.0)
        home.objects.link(statue)
        made = landscape.regenerate("MOUNTAINS", AREA)
        self.assertIn("Statue", " ".join(made["notes"]))
        self.assertIn(statue, home.objects.values())


class PlantsTest(Clean):
    def test_another_wood_on_the_same_ground(self) -> None:
        home = build("HILLS", density=1.0)
        before = State(home)
        made = landscape.regenerate("PLANTS", AREA, seed=77)
        after = State(home)
        np.testing.assert_array_equal(before.ground, after.ground)
        self.same_outside(before, after, AREA)
        planted = sum(made["plants"]["planted"].values())
        self.assertAlmostEqual(planted / made["plants"]["removed"], 1.0, delta=0.35, msg="about as thick as it was")
        self.assertEqual(sum(map(len, after.plants.values())),
                         sum(map(len, before.plants.values())) - made["plants"]["removed"] + planted)
        for obj in home.all_objects:
            if plants.RECORD in obj:
                self.assertEqual(obj[plants.RECORD]["count"], len(mesh_of(obj).vertices))

    def test_trees_keep_their_room_across_the_edge(self) -> None:
        home = build("HILLS", density=1.5, climate="BOREAL")
        _ = landscape.regenerate("PLANTS", AREA)
        points = growing(home)["PINE"][:, :2]
        near = points[np.abs(np.hypot(points[:, 0] + 60.0, points[:, 1] - 50.0) - 80.0) < 12.0]
        gaps = np.linalg.norm(near[:, None] - near[None], axis=2) + 1e9 * np.eye(len(near))
        self.assertGreater(float(gaps.min()), 1.0)

    def dry(self, made: dict[str, Any]) -> None:
        """Most of the area is desert, and round it and along its lake lies what grows between a desert and a wood."""
        found = made["biomes"]
        self.assertGreater(found["DESERT"], 0.45)
        self.assertGreater(sum(found.get(name, 0.0) for name in ("DESERT", "SHRUBLAND", "SAVANNA", "GRASSLAND")), 0.8)

    def test_another_biome_and_it_is_remembered(self) -> None:
        home = build("HILLS", density=1.0)
        before = State(home)
        made = landscape.regenerate("DESERT", AREA)
        self.dry(made)
        self.assertGreater(made["plants"]["planted"].get("CACTUS", 0), 0)
        after = State(home)
        self.same_outside(before, after, AREA)
        np.testing.assert_array_equal(before.ground[:, :3], after.ground[:, :3])
        self.dry(landscape.regenerate("PLANTS", AREA))
        self.dry(landscape.regenerate("LAND", AREA))
        self.assertGreater(landscape.regenerate("PLANTS", AREA, ecology=0.0)["biomes"]["DESERT"], 0.6)
        self.assertLess(landscape.regenerate("FOREST", AREA)["biomes"].get("DESERT", 0.0), 0.2)

    def test_after_a_map(self) -> None:
        _ = landscape.build(painted=[{"what": "SNOW", "at": (-60, 50), "radius": 100}], **LAND)
        self.assertGreater(landscape.regenerate("PLANTS", {"at": (-60, 50), "radius": 60})["biomes"]["SNOW"], 0.8)


class VillageTest(Clean):
    def test_a_village_laid_out_anew(self) -> None:
        home = build("HILLS", villages=2, houses=12, roads=1)
        houses = {obj.name: np.array(obj.location[:2]) for obj in home.all_objects if obj.name.startswith("Landscape House")}
        first = next(iter(houses.values()))
        near = {name for name, at in houses.items() if np.linalg.norm(at - first) < 100.0}
        self.assertLess(len(near), len(houses))
        area = {"at": tuple(np.mean([houses[name] for name in near], axis=0).tolist()), "radius": 95.0}
        before = State(home)
        made = landscape.regenerate("VILLAGES", area)
        after = State(home)
        lanes = {name for name in before.rest if name not in after.rest and "House" not in name}
        self.assertEqual(made["houses"]["removed"], len(near))
        self.assertGreaterEqual(made["houses"]["built"], len(near) // 2)
        self.assertEqual(len(lanes), made["roads"]["removed"] + sum("Bridge" in name for name in lanes))
        self.assertIn("roads", made["kept"], "the road to the other village")
        # The new ones may have taken the names of those that went.
        for state in (before, after):
            state.rest = {name: each for name, each in state.rest.items() if not (
                "House" in name and in_shape(each[1][None, :2, 3], area)[0]) and not (
                "Road" in name and in_shape(each[0][:, :2], area).all())}
        self.same_outside(before, after, area)
        self.clear_of_the_roads(home)

    def clear_of_the_roads(self, home: bpy.types.Collection) -> None:
        laid = [road for obj in home.all_objects if "Road" in obj.name and (road := roads.read(rows(mesh_of(obj))[:, :3].astype(np.float64)))]
        houses = [obj for obj in home.all_objects if obj.name.startswith("Landscape House")]
        self.assertTrue(laid)
        self.assertTrue(houses)
        ground = landscape.read(terrain(home))
        standing = np.concatenate([each[:, :3] for each in growing(home).values()])
        for obj in houses:
            into = np.linalg.inv(np.array(obj.matrix_basis))
            deep = obj.bound_box[6][1]
            feet = standing @ into[:3, :3].T + into[:3, 3]
            self.assertFalse(((np.abs(feet[:, 0]) < 0.5 * obj.dimensions.x) & (feet[:, 1] > 0.0) & (feet[:, 1] < deep)).any(),
                             f"nothing grows in {obj.name}")
            for road in laid:
                at = road.course @ into[:3, :3].T + into[:3, 3]
                self.assertFalse(((np.abs(at[:, 0]) < 0.5 * obj.dimensions.x) & (at[:, 1] > 0.0) & (at[:, 1] < deep)).any(), obj.name)
            x, y, z = obj.location
            column, row = (round(v / ground.cell_size + 128) for v in (x, y))
            self.assertLess(abs(float(ground.data[row, column]) - z), 1.6, f"{obj.name} stands on the ground")

    def test_a_village_where_there_was_none(self) -> None:
        home = build("HILLS", rivers=1, lakes=0)
        self.assertIn("VILLAGE lays one", " ".join(landscape.regenerate("VILLAGES", AREA)["notes"]))
        before = State(home)
        made = landscape.regenerate(["PLAINS", "VILLAGE"], AREA, houses=9)
        self.assertGreaterEqual(made["houses"]["built"], 4, "about half of those asked for, as in a landscape built whole")
        after = State(home)
        self.same_outside(before, after, AREA)
        for name, (mesh, place) in after.rest.items():
            if name not in before.rest:
                at = mesh[:, :3] @ place[:3, :3].T + place[:3, 3]
                self.assertTrue(in_shape(at, AREA, 8.0).all(), name)
        self.clear_of_the_roads(home)
        again = landscape.regenerate("VILLAGES", AREA)
        self.assertEqual(again["houses"]["removed"], made["houses"]["built"])

    def test_all_of_it_goes_with_the_landscape(self) -> None:
        home = build("HILLS")
        for what in (["PLAINS", "VILLAGE"], "MUSHROOM", "VILLAGES"):
            _ = landscape.regenerate(what, AREA)
        self.assertIsNotNone(home.get(LANDSCAPE))
        _ = landscape.remove(home)
        self.assertEqual([obj.name for obj in bpy.data.objects], [])
        self.assertEqual([c.name for c in bpy.data.collections], [])
        self.assertEqual([m.name for m in bpy.data.meshes], [])


class AreaTest(Clean):
    def test_an_object_drawn_round_it(self) -> None:
        _ = build("HILLS", rivers=0, lakes=0, waterfalls=0)
        assert bpy.context.scene is not None
        link = bpy.context.scene.collection.objects.link
        curve = bpy.data.curves.new("Round", 'CURVE')
        spline = curve.splines.new('POLY')
        spline.points.add(3)
        for point, (x, y) in zip(spline.points, ((-50, -50), (50, -50), (50, 50), (-50, 50)), strict=True):
            point.co = (x, y, 0.0, 1.0)
        spline.use_cyclic_u = True
        ring = bpy.data.objects.new("Ring", curve)
        ring.location = (30.0, 0.0, 80.0)
        link(ring)
        square = 100.0 ** 2 / 400.0 ** 2
        self.assertAlmostEqual(landscape.regenerate("PLANTS", ring)["area"], square, delta=0.004)
        self.assertAlmostEqual(landscape.regenerate("PLANTS", "Ring")["area"], square, delta=0.004)
        plane = bpy.data.meshes.new("Plane")
        plane.from_pydata([(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0), (0, 50, 0)], [], [(0, 1, 2, 4), (0, 4, 3)])
        sheet = bpy.data.objects.new("Sheet", plane)
        link(sheet)
        self.assertAlmostEqual(landscape.regenerate("PLANTS", sheet)["area"], square, delta=0.004)
        empty = bpy.data.objects.new("Here", None)
        empty.empty_display_size = 50.0
        link(empty)
        self.assertAlmostEqual(landscape.regenerate("PLANTS", empty)["area"], np.pi * 50.0 ** 2 / 400.0 ** 2, delta=0.004)
        corners = landscape.lock(ring)[0]["shapes"][0]["area"]
        self.assertEqual(sorted(corners), [[-20.0, -50.0], [-20.0, 50.0], [80.0, -50.0], [80.0, 50.0]])

    def test_mistakes_change_nothing(self) -> None:
        home = build()
        before = State(home)
        count = len(bpy.data.objects), len(bpy.data.meshes)
        for error, words, call in (
                (ValueError, "MOUNTAIN", lambda: landscape.regenerate("MOUNTAIN", AREA)),
                (ValueError, "RIVER", lambda: landscape.regenerate("RIVER", AREA)),
                (ValueError, "one shape", lambda: landscape.regenerate(["HILLS", "PLAINS"], AREA)),
                (ValueError, "too few", lambda: landscape.regenerate("LAND", {"at": (0, 0), "radius": 3})),
                (ValueError, "too few", lambda: landscape.regenerate("LAND", {"at": (900, 0), "radius": 30})),
                (ValueError, "no place", lambda: landscape.regenerate("LAND", {})),
                (ValueError, "unknown key 'what'", lambda: landscape.regenerate("LAND", {"what": "SEA", "at": (0, 0)})),
                (ValueError, "relief", lambda: landscape.regenerate("LAND", AREA, relief=10.0)),
                (ValueError, "no object", lambda: landscape.regenerate("LAND", "Nothing")),
                (ValueError, "house_style", lambda: landscape.regenerate("VILLAGE", AREA, house_style="MUD")),
                (ValueError, "no locked area|has none", lambda: landscape.unlock("x"))):
            with self.subTest(words), self.assertRaisesRegex(error, words):
                _ = call()
        with mock.patch.object(landscape.regions, "replant", side_effect=MemoryError), self.assertRaises(MemoryError):
            _ = landscape.regenerate(["PLAINS", "VILLAGE"], AREA)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes)), count)
        after = State(home)
        self.same_outside(before, after, {"at": (0.0, 0.0), "radius": 0.0})
        self.assertFalse(landscape.regions.made_anew(home))

    def test_the_same_seed_the_same_land(self) -> None:
        found: list[State] = []
        for _ in range(2):
            _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
            home = build("ALPINE")
            self.assertEqual(landscape.regenerate(["MOUNTAINS", "AUTUMN"], AREA)["seed"], 6)
            found.append(State(home))
        np.testing.assert_array_equal(found[0].ground, found[1].ground)
        self.assertEqual({kind: len(each) for kind, each in found[0].plants.items()},
                         {kind: len(each) for kind, each in found[1].plants.items()})


class PanelTest(Clean):
    def test_a_part_made_anew_and_locked_from_the_panel(self) -> None:
        _ = addon_utils.enable("agent_bridge", default_set=False)
        home = build("HILLS")
        scene = bpy.context.scene
        assert scene is not None
        given: Any = getattr(scene, "agent_landscape")  # noqa: B009 (the add-on registers it)
        operator: Any = getattr(bpy.ops, "agent_bridge")  # noqa: B009 (the add-on registers it)
        scene.cursor.location = (-60.0, 50.0, 0.0)
        given.part, given.part_radius = "LAND", 80.0
        before = State(home)
        self.assertEqual(operator.landscape_part(), {'FINISHED'})
        after = State(home)
        self.same_outside(before, after, AREA)
        self.assertFalse(np.array_equal(before.ground, after.ground))
        here = bpy.data.objects.new("Glade", None)
        here.location, here.empty_display_size = (-60.0, 50.0, 0.0), 80.0
        scene.collection.objects.link(here)
        given.part_round = here
        self.assertEqual(operator.landscape_lock(), {'FINISHED'})
        self.assertEqual([each["name"] for each in landscape.locks()], ["Glade"])
        with self.assertRaisesRegex(RuntimeError, "locked"):
            _ = operator.landscape_part()
        self.assertEqual(operator.landscape_unlock(area="Glade"), {'FINISHED'})
        self.assertEqual(landscape.locks(), [])
        self.assertEqual(landscape.at_stake(), ["made anew in part"])


class SettleTest(unittest.TestCase):
    """``roads.settle`` among roads and houses that are there already."""

    def test_new_roads_join_the_old_and_stay_inside(self) -> None:
        hf, waters = carve(generate(257, cell_size=2.0, kind="HILLS", seed=3), rivers=1, lakes=0, waterfalls=0, seed=3)
        ground, ways = roads.settle(hf, waters, villages=1, roads=1, houses=10, seed=3)
        within = np.zeros(hf.data.shape, dtype=np.bool_)
        within[30:120, 20:130] = True
        settled, more = roads.settle(ground, waters, villages=0, roads=0, houses=6, places=[(-110.0, -110.0, 50.0)], there=ways,
                                     within=within, seed=4)
        np.testing.assert_array_equal(settled.data[~within], ground.data[~within])
        self.assertFalse(np.array_equal(settled.data, ground.data))
        self.assertFalse({id(road) for road in more.roads} & {id(road) for road in ways.roads}, "only what is new")
        self.assertTrue((more.clear | ~ways.clear).all(), "clear of both")
        with self.assertRaisesRegex(ValueError, "within"):
            _ = roads.settle(ground, waters, within=np.ones((3, 3), dtype=np.bool_))

    def test_a_road_read_back_from_its_surface(self) -> None:
        _, ways = roads.settle(Heightfield(generate(129, cell_size=3.0, kind="HILLS", seed=2).data, 3.0), villages=0, roads=1)
        self.assertTrue(ways.roads)
        for road in ways.roads:
            mesh = roads._ribbon(road, "Road")  # pyright: ignore[reportPrivateUsage]
            back = roads.read(rows(mesh)[:, :3].astype(np.float64))
            assert back is not None
            np.testing.assert_allclose(back.course, road.course, atol=0.08)
            self.assertAlmostEqual(back.width, road.width, places=2)
        self.assertIsNone(roads.read(np.random.default_rng(0).random((70, 3))))


if __name__ == "__main__":
    unittest.main()
