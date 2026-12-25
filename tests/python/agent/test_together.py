# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Tests for what one part of the agent makes in what another made: a castle, rocks and paths in one landscape, ruins in a
town with districts, and all of it sent to Unreal, looked over and photographed."""

import os
import tempfile
import unittest
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
import numpy.typing as npt
from agent import (
    checkup,
    city,
    composition,
    create,
    geology,
    landmarks,
    landscape,
    themes,
    weather,
)
from agent.export import sync
from agent.landscape._there import read_land

Floats = npt.NDArray[np.float64]


def growing_in(home: bpy.types.Collection, obj: bpy.types.Object) -> int:
    """How many of a landscape's plants stand within the box about an object."""
    land = read_land(home)
    into = np.array(obj.matrix_world.inverted() @ land.terrain.matrix_world)
    corners = np.array([corner[:] for corner in obj.bound_box])
    count = 0
    for points in land.plants.values():
        own = points @ into[:3, :3].T + into[:3, 3]
        count += int(((own[:, :2] > corners.min(axis=0)[:2]) & (own[:, :2] < corners.max(axis=0)[:2])).all(axis=1).sum())
    return count


def misplaced(home: bpy.types.Collection) -> int:
    """How many plants stand where they could not."""
    return sum(each["count"] for each in landscape.survey(home)["misplaced"])


def ground_at(home: bpy.types.Collection, obj: bpy.types.Object) -> float:
    land = read_land(home)
    return float(land.hf.data[land.cells(np.array([obj.matrix_world.translation[:]]))][0])


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)


class LandTest(Clean):
    """A village, footpaths, a rock formation, a ruined castle and woods in one landscape."""

    def made(self, **settings: Any) -> tuple[bpy.types.Collection, bpy.types.Object, bpy.types.Object]:
        """The landscape, its castle and its rocks."""
        wanted: dict[str, Any] = {"size": 260, "kind": "HILLS", "climate": "TEMPERATE", "villages": 1, "houses": 6, "paths": 1,
                                  "density": 0.4, "seed": 3, "name": "Land", **settings}
        _ = landscape.build(**wanted)
        home = bpy.data.collections["Land"]
        self.assertLess(misplaced(home), 3)
        rock = geology.fill(home, 1, kinds=["TOR"], seed=1)["formations"][0]["object"]
        castle = landmarks.place("CASTLE", ruin=0.3, overgrown=0.4)["object"]
        return home, bpy.data.objects[castle], bpy.data.objects[rock]

    def test_nothing_grows_in_a_castle_but_its_own(self) -> None:
        home, castle, rock = self.made()
        self.assertEqual(growing_in(home, castle), 0)
        self.assertLess(misplaced(home), 3)
        x, y = castle.matrix_world.translation[:2]
        for area in ({"at": (x, y), "radius": 50.0}, None):  # the woods made anew
            grown = landscape.regenerate("PLANTS", area)
            self.assertGreater(sum(grown["plants"]["planted"].values()), 100)
            self.assertEqual(growing_in(home, castle), 0)
            self.assertLess(misplaced(home), 3)
        # The ground made anew stays as it is under both.
        stood = [ground_at(home, each) for each in (castle, rock)]
        moved = landscape.regenerate("LAND", {"at": (x, y), "radius": 60.0})["moved"]
        self.assertGreater(moved, 0.2)
        np.testing.assert_allclose([ground_at(home, each) for each in (castle, rock)], stood, atol=1e-4)
        self.assertEqual(growing_in(home, castle), 0)

    def test_paths_between_what_was_put_there(self) -> None:
        home, castle, rock = self.made(paths=0)
        before = sum(landscape.survey(home)["plants"].values())
        laid = landscape.path([rock.name, castle.name])
        self.assertEqual({each["to"] for each in laid["paths"]}, {rock.name, castle.name})
        self.assertEqual(laid["missed"], [])
        land = read_land(home)
        walked = [road.course for road in land.roads.values() if road.foot]
        self.assertEqual(len(walked), 2)
        for course in walked:  # round both
            self.assertFalse((land.rooted | land.built)[land.cells(course)][:-2].any())
        self.assertLess(misplaced(home), 3)
        self.assertLess(sum(landscape.survey(home)["plants"].values()), before)
        _ = landscape.remove_path()
        self.assertFalse([road for road in read_land(home).roads.values() if road.foot])
        self.assertAlmostEqual(sum(landscape.survey(home)["plants"].values()) / before, 1.0, delta=0.02)
        self.assertEqual(growing_in(home, castle), 0)

    def test_a_ruined_house_goes_with_its_village(self) -> None:
        home, _castle, _rock = self.made()
        house = next(each for each in read_land(home).houses)
        about = landmarks.ruin(house, 0.6, overgrown=0.5)["about"]
        self.assertTrue(about)
        built = landscape.regenerate("VILLAGES")["houses"]["built"]
        self.assertFalse([name for name in about if name in bpy.data.objects])
        self.assertEqual(len(read_land(home).houses), built)

    def test_looked_over_photographed_and_sent(self) -> None:
        home, castle, rock = self.made()
        _ = weather.make("RAIN")
        found = checkup.look(use="GAME")
        self.assertFalse([each for each in found["findings"] if each["level"] == "ERROR"], found["findings"])
        spot = castle.matrix_world.translation
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        camera.location = (spot.x, spot.y - 70.0, spot.z + 25.0)
        camera.rotation_euler = (1.35, 0.0, 0.0)
        home.objects.link(camera)
        bpy.context.scene.camera = camera
        seen = composition.evaluate(subject=castle, size=240, samples=4)
        self.assertGreater(seen["score"], 0.0)
        with tempfile.TemporaryDirectory() as folder:
            sent = sync.send(home, folder=folder)
            self.assertEqual(sent["failed"], {})
            again = sync.send(home, folder=folder)
        self.assertTrue({castle.name, rock.name} <= {name.replace("_", " ") for name in sent["sent"]["models"]})
        self.assertFalse(again["changed"], again["sent"])


class TownTest(Clean):
    """Ruins and styles in a town with districts."""

    def made(self, **settings: Any) -> tuple[bpy.types.Object, bpy.types.Collection]:
        built = create.make("TOWN", {"districts": "MARKET_TOWN", "length": 250.0, "depth": 200.0, "variety": 2, "seed": 4,
                                     **settings})
        root = bpy.data.objects[built["object"]]
        return root, root.users_collection[0]

    def test_ruined_house(self) -> None:
        root, _home = self.made()
        homes = next(each for each in city.districts() if each["kind"] == "HOMES")
        houses = [obj for obj in create.pieces_of(root) if obj.get("agent_district") == homes["name"] and "House" in obj.name]
        about = landmarks.ruin(houses[0], 0.5, overgrown=0.5)["about"]
        self.assertTrue(about)
        self.assertTrue(create.edited(root))
        whole = [mesh.name for mesh in bpy.data.meshes if mesh.users == 0]
        _ = city.renew(homes["name"], seed=9)
        self.assertFalse([name for name in about if name in bpy.data.objects])
        self.assertFalse(create.edited(root))
        self.assertEqual([mesh.name for mesh in bpy.data.meshes if mesh.users == 0], whole)
        # In another, and all of the town made anew.
        other = next(obj for obj in create.pieces_of(root) if "House" in obj.name)
        about = landmarks.ruin(other, 0.5, overgrown=0.5)["about"]
        with self.assertRaisesRegex(ValueError, "edited by hand"):
            _ = create.change(root, {"seed": 5})
        _ = create.change(root, {"seed": 5}, force=True)
        self.assertFalse([name for name in about if name in bpy.data.objects])

    def test_the_style_of_a_town_with_a_ruin(self) -> None:
        root, home = self.made(style="MEDITERRANEAN")
        house = next(obj for obj in create.pieces_of(root) if "House" in obj.name)
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"AGENT_STYLES": folder}):
            before = themes.capture(home, "Hill Town")["style"]
            _ = landmarks.ruin(house, 0.7, overgrown=0.8)
            after = themes.capture(home, "Fallen Town")["style"]
        self.assertEqual({**after["colours"], "wall": set(after["colours"]["wall"])},
                         {**before["colours"], "wall": set(before["colours"]["wall"])})


if __name__ == "__main__":
    _ = unittest.main()
