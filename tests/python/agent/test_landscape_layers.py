# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The layers of a landscape's ground: off, weakened or taken away, the ground is what it is without them, to the last
bit; what is sculpted goes into the active one; plants follow, and what must keep its ground does.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, override
from unittest import mock

import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import landscape
from agent.landscape import layering, plants

F32 = npt.NDArray[np.float32]
LAND: dict[str, Any] = {"size": 400, "detail": "LOW", "density": 0.4, "rivers": 0, "lakes": 0, "waterfalls": 0, "seed": 5}
AREA: dict[str, Any] = {"at": (-60.0, 50.0), "radius": 80.0}


def build(kind: str = "HILLS", **settings: Any) -> bpy.types.Collection:
    return bpy.data.collections[landscape.build(kind, **{**LAND, **settings})["collection"]]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def ground(home: bpy.types.Collection) -> bpy.types.Mesh:
    return mesh_of(next(obj for obj in home.all_objects if "agent_field" in obj))


def places(mesh: bpy.types.Mesh) -> F32:
    co = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", co.ravel())
    return co


def values(mesh: bpy.types.Mesh, name: str) -> F32:
    attribute: Any = mesh.attributes[name]
    colour = attribute.data_type == 'FLOAT_COLOR'
    out = np.empty((len(mesh.vertices), 4 if colour else 1), dtype=np.float32)
    attribute.data.foreach_get("color" if colour else "value", out.ravel())
    return out


def growing(home: bpy.types.Collection) -> F32:
    return np.concatenate([places(mesh_of(obj)) for obj in home.all_objects if plants.RECORD in obj])


def inside(co: F32, area: dict[str, Any] = AREA, less: float = 0.0) -> npt.NDArray[np.bool_]:
    return np.hypot(co[:, 0] - area["at"][0], co[:, 1] - area["at"][1]) <= area["radius"] - less


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    def assert_as(self, home: bpy.types.Collection, look: tuple[F32, F32, F32]) -> None:
        mesh = ground(home)
        for name, was, now in zip(("height", "colour", "warmth"), look, self.look(home), strict=True):
            np.testing.assert_array_equal(was, now, err_msg=name)
        self.assertGreater(len(mesh.vertices), 0)

    def look(self, home: bpy.types.Collection) -> tuple[F32, F32, F32]:
        mesh = ground(home)
        return places(mesh), values(mesh, "ground_colour"), values(mesh, "warmth")


class LayerTest(Clean):
    def test_every_kind_lies_in_its_area_and_goes_without_a_trace(self) -> None:
        home = build("ALPINE", villages=1, houses=8, roads=1, rivers=2, lakes=1)
        bpy.context.view_layer.update()
        was, trees = self.look(home), growing(home)
        rest = {obj.name: (places(mesh_of(obj)), obj.matrix_world.copy()) for obj in home.all_objects
                if obj.type == 'MESH' and "agent_field" not in obj and plants.RECORD not in obj}
        for kind in layering.KINDS:
            with self.subTest(kind):
                made = landscape.layer("One", kind, AREA)
                co = places(ground(home))
                np.testing.assert_array_equal(co[~inside(co)], was[0][~inside(co)])
                np.testing.assert_array_equal(co[:, :2], was[0][:, :2])
                self.assertGreater(made["moved"], 1.0)
                self.assertAlmostEqual(made["moved"], float(np.abs(co[:, 2] - was[0][:, 2]).max()), places=3)
                self.assertEqual(landscape.at_stake(), ["given layers"])
                for name, (mesh, matrix) in rest.items():
                    obj = bpy.data.objects[name]
                    np.testing.assert_array_equal(places(mesh_of(obj)), mesh, err_msg=name)
                    self.assertEqual(obj.matrix_world, matrix)
                    self.assertNotIn(name, " ".join(made["notes"]), "nothing moved under it")
                _ = landscape.remove_layer("One")
                self.assert_as(home, was)
                np.testing.assert_allclose(growing(home), trees, atol=1e-4)
        self.assertEqual(landscape.at_stake(), [])
        self.assertFalse([a.name for a in ground(home).attributes if a.name.startswith(("agent_base", "agent_layer"))])

    def test_on_off_and_by_how_much(self) -> None:
        home = build()
        was = self.look(home)
        _ = landscape.layer("Hill", "RAISE", AREA, height=20.0, strength=0.5)
        middle = int(np.argmin(np.hypot(was[0][:, 0] + 60.0, was[0][:, 1] - 50.0)))

        def up() -> float:
            return float(places(ground(home))[middle, 2] - was[0][middle, 2])

        self.assertAlmostEqual(up(), 10.0, places=3)
        _ = landscape.change_layer("Hill", strength=1.5)
        self.assertAlmostEqual(up(), 30.0, places=3)
        half = self.look(home)
        _ = landscape.change_layer("Hill", on=False)
        self.assert_as(home, was)
        _ = landscape.change_layer("Hill", on=True)
        self.assert_as(home, half)
        _ = landscape.layer("Dip", "LOWER", {"at": (-60.0, 50.0), "radius": 40.0}, height=5.0)
        self.assertAlmostEqual(up(), 25.0, places=3)
        both = self.look(home)
        _ = landscape.change_layer("Hill", strength=0.0)
        self.assertAlmostEqual(up(), -5.0, places=3)
        _ = landscape.change_layer("Hill", strength=1.5)
        self.assert_as(home, both)
        told = landscape.layers()
        self.assertEqual([(each["name"], each["what"], each["strength"], each["on"], each["active"]) for each in told],
                         [("Hill", "RAISE", 1.5, True, False), ("Dip", "LOWER", 1.0, True, False)])
        self.assertAlmostEqual(told[0]["highest"], 20.0, places=2)
        self.assertAlmostEqual(told[1]["lowest"], -5.0, places=2)

    def test_level_ground(self) -> None:
        home = build()
        was = self.look(home)
        near = np.hypot(was[0][:, 0] + 60.0, was[0][:, 1] - 50.0) < 15.0
        for height in (None, 12.5, -3.0):
            _ = landscape.layer("Yard", "LEVEL", {"at": (-60.0, 50.0), "radius": 40.0}, height=height, edge=20.0)
            here = places(ground(home))[near, 2]
            self.assertLess(float(np.ptp(here)), 1e-3)
            if height is not None:
                self.assertAlmostEqual(float(here.mean()), height, places=3)
            else:
                self.assertAlmostEqual(float(here.mean()), float(was[0][near, 2].mean()), delta=3.0)
        _ = landscape.remove_layer("Yard")
        self.assert_as(home, was)

    def test_the_same_layer_another_way(self) -> None:
        home = build()
        _ = landscape.layer("Peak", "MOUNTAINS", AREA, height=40.0)
        first = places(ground(home))
        made = landscape.layer("Peak", "MOUNTAINS", height=40.0)
        self.assertEqual(len(made["layers"]), 1)
        self.assertGreater(made["moved"], 3.0, "another mountain")
        co = places(ground(home))
        np.testing.assert_array_equal(co[~inside(co)], first[~inside(co)])
        _ = landscape.layer("Peak", "MOUNTAINS", height=40.0, seed=0)
        np.testing.assert_array_equal(places(ground(home)), first)

    def test_steep_and_high_ground_looks_it(self) -> None:
        home = build("PLATEAU")
        was = self.look(home)
        _ = landscape.layer(None, "MOUNTAINS", AREA, height=130.0)
        now = self.look(home)
        there = inside(was[0], less=25.0) & (now[0][:, 2] - was[0][:, 2] > 60.0)
        self.assertGreater(float(now[1][there, 3].mean()), float(was[1][there, 3].mean()) + 0.2, "more rock")
        self.assertLess(float(now[2][there].mean()), float(was[2][there].mean()) - 0.2, "colder")

    def test_merged_into_the_ground(self) -> None:
        home = build()
        _ = landscape.layer("Hill", "RAISE", AREA, height=20.0)
        _ = landscape.layer("Steps", "TERRACES", {"at": (60.0, -40.0), "radius": 60.0})
        both, trees = self.look(home), growing(home)
        made = landscape.remove_layer("Hill", keep=True)
        self.assertEqual([each["name"] for each in made["layers"]], ["Steps"])
        np.testing.assert_allclose(self.look(home)[0], both[0], atol=1e-4)
        np.testing.assert_allclose(self.look(home)[1], both[1], atol=1e-3)
        np.testing.assert_allclose(growing(home), trees, atol=1e-4)
        _ = landscape.remove_layer("Steps", keep=True)
        np.testing.assert_allclose(self.look(home)[0], both[0], atol=1e-4)
        self.assertEqual(landscape.at_stake(), ["changed by hand"], "it is part of the ground now")

    def test_plants_follow(self) -> None:
        home = build(density=1.0)
        before = growing(home)
        _ = landscape.layer("Hill", "RAISE", AREA, height=20.0)
        after = growing(home)
        self.assertEqual(before.shape, after.shape)
        up = after[:, 2] - before[:, 2]
        np.testing.assert_array_equal(up[~inside(before, less=-3.0)], 0.0)
        self.assertGreater(int(inside(before, less=40.0).sum()), 5)
        self.assertGreater(float(np.median(up[inside(before, less=40.0)])), 15.0)
        field = landscape.read(next(obj for obj in home.all_objects if "agent_field" in obj))
        self.assertAlmostEqual(float(field.data.max()), float(places(ground(home))[:, 2].max()), places=4)


class SculptTest(Clean):
    def test_what_is_sculpted_goes_into_the_active_layer(self) -> None:
        home = build(density=1.0)
        was, trees = self.look(home), growing(home)
        made = landscape.layer("Mine")
        self.assertTrue(made["layers"][0]["active"])
        self.assertEqual(made["layers"][0]["what"], "SCULPTED")
        at = int(np.argmax(inside(trees, less=60.0)))
        co = places(ground(home))
        brushed = np.hypot(co[:, 0] - trees[at, 0], co[:, 1] - trees[at, 1]) < 12.0
        co[brushed, 2] += 6.0
        ground(home).vertices.foreach_set("co", co.ravel())
        self.assertTrue(landscape.sculpted())
        _ = landscape.change_layer("Mine", active=False)
        np.testing.assert_allclose(places(ground(home)), co, atol=1e-4)
        self.assertFalse(landscape.sculpted(), "it is in the layer, not in the ground")
        self.assertAlmostEqual(float(growing(home)[at, 2] - trees[at, 2]), 6.0, places=3, msg="the plants come along then")
        _ = landscape.change_layer("Mine", strength=0.5)
        self.assertAlmostEqual(float(places(ground(home))[brushed, 2].mean() - was[0][brushed, 2].mean()), 3.0, places=3)
        _ = landscape.change_layer("Mine", on=False)
        self.assert_as(home, was)

    def test_with_none_active_it_is_the_ground(self) -> None:
        home = build()
        _ = landscape.layer("Hill", "RAISE", AREA, height=20.0)
        mesh = ground(home)
        was = places(mesh)
        mesh.vertices[0].co.z += 4.0
        _ = landscape.remove_layer("Hill")
        self.assertAlmostEqual(float(places(mesh)[0, 2]), float(was[0, 2]) + 4.0, places=4)
        self.assertEqual(landscape.at_stake(), ["changed by hand"])

    def test_only_one_is_active(self) -> None:
        _ = build()
        _ = landscape.layer("One")
        _ = landscape.layer("Two")
        self.assertEqual([each["active"] for each in landscape.layers()], [False, True])
        _ = landscape.change_layer("One", active=True)
        self.assertEqual([each["active"] for each in landscape.layers()], [True, False])
        _ = landscape.layer("Hill", "RAISE", AREA)
        self.assertEqual([each["active"] for each in landscape.layers()], [True, False, False])

    def test_saved_with_the_file(self) -> None:
        home = build()
        was = self.look(home)
        _ = landscape.layer("Hill", "HILLS", AREA)
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "land.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=path)
            _ = bpy.ops.wm.open_mainfile(filepath=path)
        home = bpy.data.collections["Landscape"]
        self.assertFalse(landscape.sculpted())
        _ = landscape.change_layer("Hill", on=False)
        self.assert_as(home, was)


class TogetherTest(Clean):
    def test_locked_ground_does_not_move(self) -> None:
        home = build()
        kept = {"at": (-60.0, 90.0), "radius": 25.0}
        _ = landscape.lock(kept, name="Old wood")
        was = self.look(home)
        _ = landscape.layer("Hill", "RAISE", AREA)
        there = inside(was[0], kept)
        np.testing.assert_array_equal(self.look(home)[0][there], was[0][there])
        np.testing.assert_array_equal(self.look(home)[1][there], was[1][there])
        _ = landscape.lock({"at": (-60.0, 20.0), "radius": 10.0}, name="Glade")
        now = self.look(home)
        for call in (lambda: landscape.change_layer("Hill", on=False), lambda: landscape.change_layer("Hill", strength=2.0),
                     lambda: landscape.remove_layer("Hill"), lambda: landscape.layer("Hill", "LOWER", AREA)):
            with self.assertRaisesRegex(ValueError, "locked .Glade."):
                _ = call()
        self.assert_as(home, now)
        self.assertEqual(landscape.change_layer("Hill", rename="Knoll")["layers"][0]["name"], "Knoll", "that moves nothing")

    def test_made_anew_under_a_layer(self) -> None:
        home = build()
        _ = landscape.layer("Hill", "RAISE", AREA, height=20.0)
        with_it = places(ground(home))
        made = landscape.regenerate("LAND", {"at": (-20.0, 50.0), "radius": 70.0})
        self.assertGreater(made["moved"], 0.5)
        self.assertEqual(landscape.at_stake(), ["made anew in part", "given layers"])
        now = self.look(home)
        here = inside(now[0], {"at": (-20.0, 50.0), "radius": 70.0})
        np.testing.assert_array_equal(now[0][~here], with_it[~here])
        _ = landscape.change_layer("Hill", on=False)
        without = places(ground(home))
        lifted = now[0][:, 2] - without[:, 2]
        self.assertAlmostEqual(float(lifted.max()), 20.0, places=3)
        np.testing.assert_allclose(lifted[~inside(now[0])], 0.0, atol=1e-5)
        _ = landscape.change_layer("Hill", on=True)
        away = np.hypot(now[0][:, 0] + 20.0, now[0][:, 1] - 50.0)
        rim = (away > 70.0) & (away < 72.5)  # kept as it was, though its slope is not quite: the ground beside it is new
        for was, again in zip(now, self.look(home), strict=True):
            np.testing.assert_allclose(again[~rim], was[~rim], atol=2e-3)

    def test_sculpted_in_a_layer_before_a_part_is_made_anew(self) -> None:
        home = build()
        was = places(ground(home))
        _ = landscape.layer("Mine")
        mesh = ground(home)
        far = int(np.argmin(np.hypot(was[:, 0] - 120.0, was[:, 1] + 120.0)))
        mesh.vertices[far].co.z += 9.0
        _ = landscape.regenerate("LAND", AREA)
        self.assertAlmostEqual(landscape.layers()[0]["highest"], 9.0, places=3)
        self.assertFalse(landscape.sculpted())
        _ = landscape.change_layer("Mine", on=False)
        co = places(ground(home))
        np.testing.assert_array_equal(co[~inside(co)], was[~inside(co)])

    def test_building_again_asks_first(self) -> None:
        _ = build()
        _ = landscape.layer("Hill", "RAISE", AREA)
        with self.assertRaisesRegex(ValueError, "given layers.*discard_edits"):
            _ = landscape.change(seed=9)
        _ = landscape.change(seed=9, discard_edits=True)
        self.assertEqual(landscape.layers(), [])

    def test_the_sea_stays_where_it_is(self) -> None:
        home = build("COAST")
        was = places(ground(home))[:, 2]
        shore = places(ground(home))[np.argmin(np.abs(was)), :2].tolist()
        _ = landscape.layer(None, "LOWER", {"at": shore, "radius": 90.0}, height=60.0)
        now = places(ground(home))[:, 2]
        np.testing.assert_array_equal(was < 0.0, now < 0.0)
        self.assertGreater(float((was - now).max()), 1.0)

    def test_it_says_what_stands_on_moved_ground(self) -> None:
        home = build(villages=1, houses=8)
        house = next(obj for obj in home.all_objects if obj.name.startswith("Landscape House"))
        _ = landscape.layer("Mine")
        mesh = ground(home)
        co = places(mesh)
        co[np.hypot(co[:, 0] - house.location.x, co[:, 1] - house.location.y) < 6.0, 2] += 3.0
        mesh.vertices.foreach_set("co", co.ravel())
        _ = landscape.change_layer("Mine", active=False)
        self.assertIn(house.name, " ".join(landscape.change_layer("Mine", on=False)["notes"]))


class MistakesTest(Clean):
    def test_they_change_nothing(self) -> None:
        home = build()
        _ = landscape.layer("Hill", "RAISE", AREA)
        was, told = self.look(home), landscape.layers()
        for words, call in (
                ("RAISE", lambda: landscape.layer("New", "RAIS", AREA)),
                ("no layer 'Hil'.*'Hill'", lambda: landscape.change_layer("Hil", on=False)),
                ("there is a layer", lambda: landscape.layer("Hill")),
                ("takes no area", lambda: landscape.layer("New", area=AREA)),
                ("SMOOTH takes no height", lambda: landscape.layer("New", "SMOOTH", AREA, height=3.0)),
                ("strength", lambda: landscape.change_layer("Hill", strength=4.0)),
                ("strength", lambda: landscape.layer("New", strength=0.0)),
                ("too few", lambda: landscape.layer("New", "RAISE", {"at": (0, 0), "radius": 2})),
                ("must not be empty", lambda: landscape.layer(" ", "RAISE", AREA)),
                ("rename", lambda: landscape.change_layer("Hill", rename=""))):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                _ = call()
        with mock.patch.object(layering, "cover", side_effect=MemoryError), self.assertRaises(MemoryError):
            _ = landscape.change_layer("Hill", strength=0.3)
        self.assert_as(home, was)
        self.assertEqual(landscape.layers(), told)

    def test_a_ground_two_objects_share(self) -> None:
        home = build()
        mesh = ground(home)
        other = bpy.data.objects.new("Copy", mesh)
        was = places(mesh)
        _ = landscape.layer("Hill", "RAISE", AREA)
        np.testing.assert_array_equal(places(mesh_of(other)), was)
        self.assertGreater(float(np.abs(places(ground(home)) - was).max()), 1.0)


class PanelTest(Clean):
    def test_layers_from_the_panel(self) -> None:
        _ = addon_utils.enable("agent_bridge", default_set=False)
        home = build()
        was = self.look(home)
        scene = bpy.context.scene
        assert scene is not None
        given: Any = getattr(scene, "agent_landscape")  # noqa: B009 (the add-on registers it)
        operator: Any = getattr(bpy.ops, "agent_bridge")  # noqa: B009 (the add-on registers it)
        scene.cursor.location = (-60.0, 50.0, 0.0)
        given.layer, given.layer_height, given.part_radius = "RAISE", 12.0, 80.0
        self.assertEqual(operator.landscape_lay(), {'FINISHED'})
        self.assertEqual([(each["name"], each["highest"]) for each in landscape.layers()], [("Raise", 12.0)])
        self.assertEqual(operator.landscape_layer_change(layer="Raise", do="STRENGTH", strength=0.5), {'FINISHED'})
        self.assertEqual(landscape.layers()[0]["strength"], 0.5)
        self.assertEqual(operator.landscape_layer_change(layer="Raise", do="SCULPT"), {'FINISHED'})
        self.assertTrue(landscape.layers()[0]["active"])
        self.assertEqual(operator.landscape_layer_change(layer="Raise", do="SHOW"), {'FINISHED'})
        self.assert_as(home, was)
        given.layer = "SCULPTED"
        self.assertEqual(operator.landscape_lay(), {'FINISHED'})
        self.assertEqual([each["active"] for each in landscape.layers()], [False, True])
        for each in landscape.layers():
            self.assertEqual(operator.landscape_layer_change(layer=each["name"], do="REMOVE"), {'FINISHED'})
        self.assertEqual(landscape.layers(), [])
        with self.assertRaisesRegex(RuntimeError, "no layer"):
            _ = operator.landscape_layer_change(layer="Raise", do="SHOW")


if __name__ == "__main__":
    unittest.main()
