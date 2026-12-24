# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Where things are, what is free and what fits: a furnished room, straight and turned, and scenes without one."""

import base64
import math
import unittest
from collections.abc import Sequence
from typing import Any, override

import bpy
import numpy as np
from agent import _mcp, contact, image, scenemap
from mathutils import Matrix

Box = tuple[tuple[float, float, float], tuple[float, float, float]]
FREE = np.array((0.200, 0.549, 0.929))


def boxes(name: str, parts: Sequence[Box], at: tuple[float, float, float] = (0.0, 0.0, 0.0), turn: float = 0.0,
          *, flip: bool = False) -> bpy.types.Object:
    """An object made of boxes: the middle of each one's base, and its size."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for (x, y, z), (wide, deep, high) in parts:
        first = len(verts)
        verts += [(x + a * wide, y + b * deep, z + c * high) for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (0, 1)]
        for face in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            faces.append(tuple(first + index for index in (face[::-1] if flip else face)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = at
    obj.rotation_euler.z = math.radians(turn)
    return obj


def room() -> None:
    """5 x 4 m and 2.6 m high inside: a table with four chairs, a cup and a lamp over it, a bookcase, a cabinet, a rug."""
    _ = boxes("Floor", [((0, 0, -0.1), (5.3, 4.3, 0.1))])
    _ = boxes("Ceiling", [((0, 0, 2.6), (5.3, 4.3, 0.1))])
    _ = boxes("Walls", [((0, 2.075, 0), (5.3, 0.15, 2.6)), ((0, -2.075, 0), (5.3, 0.15, 2.6)),
                        ((2.575, 0, 0), (0.15, 4, 2.6)), ((-2.575, 0, 0), (0.15, 4, 2.6))])
    legs: list[Box] = [((x, y, 0.0), (0.06, 0.06, 0.72)) for x in (-0.7, 0.7) for y in (-0.35, 0.35)]
    _ = boxes("Table", [((0, 0, 0.72), (1.6, 0.9, 0.04)), *legs], (1.0, 0.6, 0.0))
    feet: list[Box] = [((x, y, 0.0), (0.04, 0.04, 0.43)) for x in (-0.18, 0.18) for y in (-0.18, 0.18)]
    for x, y, turn in ((0.6, -0.2, 180.0), (1.4, -0.2, 180.0), (0.6, 1.4, 0.0), (1.4, 1.4, 0.0)):
        _ = boxes("Chair", [((0, 0, 0.43), (0.42, 0.42, 0.04)), ((0, 0.19, 0.47), (0.42, 0.04, 0.45)), *feet], (x, y, 0.0), turn)
    shelves: list[Box] = [((0, 0, z), (0.88, 0.3, 0.03)) for z in (0.05, 0.45, 0.85, 1.25, 1.65, 1.97)]
    _ = boxes("Bookcase", [((-0.44, 0, 0), (0.03, 0.3, 2)), ((0.44, 0, 0), (0.03, 0.3, 2)), ((0, 0.14, 0), (0.9, 0.02, 2)),
                           *shelves], (-1.6, 1.83, 0.0))
    _ = boxes("Cabinet", [((0, 0, 0), (1.2, 0.5, 0.8))], (-1.8, -1.74, 0.0))
    _ = boxes("Rug", [((0, 0, 0), (1.6, 1.1, 0.01))], (-1.0, 0.0, 0.0))
    _ = boxes("Lamp", [((0, 0, 1.7), (0.4, 0.4, 0.25)), ((0, 0, 1.95), (0.02, 0.02, 0.65))], (1.0, 0.6, 0.0))
    _ = boxes("Cup", [((0, 0, 0), (0.08, 0.08, 0.1))], (0.7, 0.5, 0.76))


def turn_all(degrees: float) -> Matrix:
    """Turn the whole scene and set it elsewhere."""
    move = Matrix.Rotation(math.radians(degrees), 4, 'Z') @ Matrix.Translation((3.0, 1.0, 0.0))
    for obj in bpy.context.scene.objects:
        obj.matrix_world = move @ obj.matrix_basis
    bpy.context.view_layer.update()
    return move


def named(found: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in found["items"] if item["name"] == name)


class Empty(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def assertNear(self, a: Sequence[float], b: Sequence[float], delta: float = 0.01) -> None:
        self.assertEqual(len(a), len(b))
        for one, other in zip(a, b, strict=True):
            self.assertAlmostEqual(one, other, delta=delta, msg=f"{a} is not {b}")


class SurveyTest(Empty):
    def test_what_is_where_in_a_room(self) -> None:
        room()
        found = scenemap.survey(picture=False)
        self.assertNotIn("filepath", found)
        on = {item["name"]: item.get("on") for item in found["items"]}
        self.assertEqual(on, {"Walls": "Floor", "Ceiling": "Walls", "Floor": None, "Table": "Floor", "Bookcase": "Floor",
                              "Cabinet": "Floor", "Chair": "Floor", "Lamp": None, "Rug": "Floor", "Cup": "Table"})
        self.assertTrue(named(found, "Walls")["room"])
        table = named(found, "Table")
        self.assertNear(table["at"], (1.0, 0.6, 0.0))
        self.assertNear(table["size"], (1.6, 0.9, 0.76))
        self.assertAlmostEqual(table["near"][0]["gap"], 0.14, delta=0.01)
        self.assertIn(table["near"][0]["way"], ("-x+y", "+x+y"))
        chairs = named(found, "Chair")
        self.assertEqual((chairs["count"], len(chairs["names"]), len(chairs["others_at"])), (4, 4, 3))
        lamp = named(found, "Lamp")
        self.assertEqual((lamp["above"], lamp["hangs_from"]), ("Table", "Ceiling"))
        self.assertAlmostEqual(lamp["gap"], 0.94, delta=0.01)

    def test_what_is_free(self) -> None:
        room()
        found = scenemap.survey(picture=False)
        floor = found["floors"][0]
        self.assertEqual((floor["on"], floor["z"]), ("Floor", 0.0))
        self.assertAlmostEqual(floor["height"], 2.6, delta=0.01)
        # Inside the walls, less what stands there: the hollow of the walls is none of it.
        self.assertAlmostEqual(floor["area"], 20.0 - 0.6 - 0.27, delta=0.5)
        self.assertLess(floor["free"], floor["area"] - 1.5)
        for place in floor["places"]:
            (x, y, _z), (wide, deep) = place["at"], place["size"]
            for item in ("Table", "Cabinet", "Bookcase"):
                its = named(found, item)
                apart = max(abs(x - its["at"][0]) - 0.5 * (wide + its["size"][0]),
                            abs(y - its["at"][1]) - 0.5 * (deep + its["size"][1]))
                self.assertGreater(apart, -0.05, f"{place} is in the {item}")
        shelves = sorted(entry["z"] for entry in found["floors"] if entry["on"] == "Bookcase")
        self.assertNear(shelves, (0.08, 0.48, 0.88, 1.28, 1.68, 2.0))
        shelf = next(entry for entry in found["floors"] if entry["on"] == "Bookcase" and entry["z"] < 0.2)
        self.assertAlmostEqual(shelf["height"], 0.37, delta=0.01)
        self.assertNotIn("Cup", [entry["on"] for entry in found["floors"][:4]])

    def test_a_turned_room_is_the_same(self) -> None:
        room()
        straight = scenemap.survey(picture=False)
        move = turn_all(25.0)
        found = scenemap.survey(picture=False)
        for item in ("Table", "Bookcase", "Cabinet", "Rug", "Cup"):
            before, after = named(straight, item), named(found, item)
            self.assertNear(after["at"], (move @ Matrix.Translation(before["at"])).translation[:])
            self.assertNear(after["size"], before["size"])
            self.assertEqual((after["turned"], after.get("on")), (25.0, before.get("on")))
        self.assertAlmostEqual(found["floors"][0]["area"], straight["floors"][0]["area"], delta=0.2)
        self.assertEqual(found["floors"][0]["places"][0]["turned"], 25.0)

    def test_the_plan(self) -> None:
        room()
        found = scenemap.survey(size=500)
        pixels = image.read(found["filepath"], origin="TOP")
        self.assertEqual(pixels.shape[:2], (found["height"], found["width"]))
        self.assertGreater(int((np.abs(pixels[..., :3] - FREE).max(axis=-1) < 0.02).sum()), 1000)
        # The walls are cut, not the ceiling's top over everything.
        section = np.abs(pixels[..., :3] - (0.80, 0.80, 0.78)).max(axis=-1) < 0.02
        self.assertTrue(0.03 < section.mean() < 0.4, section.mean())

    def test_scenes_without_a_floor_or_with_a_huge_one(self) -> None:
        _ = boxes("Stool", [((0, 0, 0.4), (0.4, 0.4, 0.05)), *[((x, y, 0.0), (0.04, 0.04, 0.4))
                            for x in (-0.15, 0.15) for y in (-0.15, 0.15)]])
        beside = scenemap.fit((0.3, 0.3, 0.6), near="Stool")["spots"][0]
        self.assertEqual((beside["on"], beside["at"][2]), ("GROUND", 0.0))
        found = scenemap.survey(picture=False)
        self.assertEqual(named(found, "Stool")["on"], "GROUND")
        self.assertIn("nothing in the scene is its ground", found["notes"][0])
        self.assertEqual(found["floors"][0]["on"], "GROUND")
        _ = boxes("Earth", [((0, 0, -1), (3000, 3000, 1))])
        found = scenemap.survey(picture=False)
        self.assertEqual(named(found, "Stool")["on"], "Earth")
        self.assertLess(found["window"][1][0], 5.0)  # it looks at the stool
        self.assertEqual(len(found["notes"]), 1)

    def test_a_solid_thing_by_itself_is_not_the_ground(self) -> None:
        _ = boxes("Block", [((0, 0, -1), (2, 2, 2))])
        self.assertEqual(named(scenemap.survey(picture=False), "Block")["on"], "GROUND")
        self.assertNear(scenemap.fit((1.0, 1.0, 1.0), near="Block")["spots"][0]["at"][2:], (-1.0,))

    def test_a_cube_seen_from_inside_is_a_room(self) -> None:
        _ = boxes("Hall", [((0, 0, 0), (6, 5, 3))])  # its faces look outwards
        _ = boxes("Bed", [((0, 0, 0), (1.6, 2.0, 0.5))], (-1.0, 0.0, 0.0))
        found = scenemap.survey(picture=False)
        self.assertTrue(named(found, "Hall")["room"])
        self.assertEqual(named(found, "Bed")["on"], "Hall")
        self.assertNear([found["floors"][0]["z"], found["floors"][0]["height"]], (0.0, 3.0), 0.03)

    def test_parts_make_one_thing(self) -> None:
        _ = boxes("Floor", [((0, 0, -0.1), (6, 6, 0.1))])
        empty = bpy.data.objects.new("Bench", None)
        bpy.context.scene.collection.objects.link(empty)
        for name, part in (("Seat", ((0, 0, 0.4), (1.2, 0.4, 0.05))), ("Leg", ((-0.5, 0, 0), (0.05, 0.35, 0.4))),
                           ("Leg", ((0.5, 0, 0), (0.05, 0.35, 0.4)))):
            boxes(name, [part]).parent = empty
        found = scenemap.survey(picture=False)
        self.assertEqual({item["name"] for item in found["items"]}, {"Floor", "Bench"})
        self.assertNear(named(found, "Bench")["size"], (1.2, 0.4, 0.45))

    def test_what_is_parented(self) -> None:
        floor = boxes("Floor", [((0, 0, -0.1), (6, 6, 0.1))])
        for x in (-2.0, 2.0):
            table = boxes("Top", [((0, 0, 0.7), (1.0, 1.0, 0.05))], (x, 0.0, 0.0))
            table.parent = floor  # stands on it: a thing of its own
            for y in (-0.4, 0.4):
                boxes("Leg", [((0, y, 0), (0.8, 0.05, 0.7))]).parent = table
        found = scenemap.survey(picture=False)
        self.assertEqual(sorted(item["name"] for item in found["items"]), ["Floor", "Top", "Top.001"])
        self.assertEqual(named(found, "Top")["on"], "Floor")

    def test_near_and_bad_input(self) -> None:
        room()
        found = scenemap.survey("Bookcase", reach=0.7, picture=False)
        self.assertNotIn("Cabinet", [item["name"] for item in found["items"]])
        self.assertLess(found["cell"], 0.01)
        for call, message in ((lambda: scenemap.survey("Tabel"), "Table"), (lambda: scenemap.survey(size=10), "size"),
                              (lambda: scenemap.survey((1.0,)), "near"), (lambda: scenemap.survey(reach=-1.0), "reach")):
            with self.assertRaisesRegex(ValueError, message):
                _ = call()
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with self.assertRaisesRegex(ValueError, "nothing in the scene"):
            _ = scenemap.survey()


class FitTest(Empty):
    def _touches(self, name: str) -> dict[str, float]:
        """What an object runs into, and how deep."""
        found: dict[str, float] = {}
        for entry in contact.report([name])["contacts"]:
            if entry["depth"] > 1e-4:
                pair = [entry[key] for key in ("a", "b")]
                found[next(other for other in pair if other != name)] = entry["depth"]
        return found

    def test_against_a_wall_whichever_way_the_room_is_turned(self) -> None:
        for degrees in (0.0, 25.0):
            with self.subTest(degrees=degrees):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                room()
                _ = turn_all(degrees)
                sofa = boxes("Sofa", [((0, 0, 0), (1.8, 0.8, 0.4)), ((0, 0.33, 0.4), (1.8, 0.14, 0.4))], (0.3, 0.2, 5.0), 40.0)
                found = scenemap.fit("Sofa", against="WALL", place=True)
                spot = found["spots"][0]
                self.assertTrue(found["placed"])
                self.assertEqual((spot["on"], spot["next_to"]["back"]), ("Floor", "Walls"))
                self.assertLess(spot["gaps"]["back"], 0.004)
                self.assertGreater(spot["gaps"]["front"], 0.3)
                self.assertNear(sofa.matrix_world.translation[:], spot["location"], 1e-3)
                self.assertAlmostEqual((spot["turned"] - degrees) % 90.0 % 89.95, 0.0, delta=0.1)
                self.assertLess(max(self._touches("Sofa").values(), default=0.0), 0.011)  # the rug, at most

    def test_on_a_shelf_with_height_for_it(self) -> None:
        room()
        _ = boxes("Vase", [((0, 0, 0), (0.12, 0.12, 0.33))], (9.0, 0.0, 0.0))
        found = scenemap.fit("Vase", on="Bookcase", count=8)
        heights = {round(spot["at"][2], 2) for spot in found["spots"]}
        self.assertTrue(heights <= {0.08, 0.48, 0.88, 1.28, 2.0}, heights)  # 0.29 m over the fifth is too low
        self.assertGreater(len(heights), 2)
        _ = scenemap.fit("Vase", on="Table", place=True)
        self.assertAlmostEqual(bpy.data.objects["Vase"].location.z, 0.76, delta=0.002)
        self.assertEqual(self._touches("Vase"), {})

    def test_near_facing_front_and_clearance(self) -> None:
        room()
        beside = scenemap.fit((0.4, 0.4, 0.5), near="Cabinet")["spots"][0]
        self.assertEqual(beside["on"], "Floor")
        self.assertLess(min(gap for side, gap in beside["gaps"].items() if beside["next_to"].get(side) == "Cabinet"), 0.05)
        stool = scenemap.fit((0.4, 0.4, 0.4), near="Table", facing="Table")["spots"][0]
        way = math.radians(stool["turned"])
        toward = np.array((1.0, 0.6)) - stool["at"][:2]
        self.assertGreater(float(np.array((math.sin(way), -math.cos(way))) @ toward), 0.5)
        self.assertGreater(max(abs(toward) - (0.8, 0.45)), 0.15)  # before the table, not under it
        for spot in scenemap.fit((1.2, 0.6, 2.2), against="WALL", front=0.7, count=4)["spots"]:
            self.assertGreaterEqual(spot["gaps"]["front"], 0.69)
        for spot in scenemap.fit((0.5, 0.5, 0.5), clearance=0.4, on="FLOOR", count=4)["spots"]:
            self.assertTrue(all(gap is None or gap >= 0.39 for side, gap in spot["gaps"].items() if side != "above"), spot)

    def test_why_nothing_fits(self) -> None:
        room()
        found = scenemap.fit((4.0, 3.0, 1.0))
        self.assertEqual((found["spots"], found["placed"]), ([], False))
        self.assertRegex(found["why"], "largest free place of that height is .* on Floor")
        self.assertIn("nowhere is it that high (at most 2.6 m)", scenemap.fit((0.4, 0.4, 3.0))["why"])

    def test_inside_solid_things_is_no_place(self) -> None:
        _ = boxes("Floor", [((0, 0, -0.1), (3, 3, 0.1))])
        _ = boxes("Crate", [((0, 0, 0), (2.8, 2.8, 2))])
        found = scenemap.fit((0.5, 0.5, 0.5))
        self.assertEqual([spot["on"] for spot in found["spots"]], ["Crate"] * len(found["spots"]))
        self.assertEqual(scenemap.fit((0.5, 0.5, 0.5), on="FLOOR")["spots"], [])

    def test_level_ground_on_a_hill(self) -> None:
        size = 40
        verts = [(x - 20.0, y - 20.0, max(0.0, (y - 15.0) * 0.4)) for y in range(size + 1) for x in range(size + 1)]
        faces = [(a, a + 1, a + size + 2, a + size + 1) for y in range(size) for x in range(size) for a in (y * (size + 1) + x,)]
        mesh = bpy.data.meshes.new("Hill")
        mesh.from_pydata(verts, [], faces)
        bpy.context.scene.collection.objects.link(bpy.data.objects.new("Hill", mesh))
        for spot in scenemap.fit((6.0, 5.0, 6.0), count=3)["spots"]:
            self.assertLess(spot["at"][1] + 2.5, -4.0)  # where it is level
        self.assertGreater(scenemap.fit((6.0, 5.0, 6.0), near=(0.0, 12.0), uneven=2.5)["spots"][0]["at"][1], 5.0)

    def test_a_lake_is_no_ground_but_for_a_boat(self) -> None:
        _ = boxes("Shore", [((-6, 0, -2), (8, 12, 2)), ((2, 0, -2), (8, 12, 0.5))])
        lake = boxes("Lake", [((2, 0, 0), (8, 12, 0.0))])
        lake.data.materials.append(bpy.data.materials.new("Clear Water"))  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        for spot in scenemap.fit((2.0, 2.0, 1.0), near=(1.0, 0.0))["spots"]:
            self.assertEqual(spot["on"], "Shore")
            self.assertLess(spot["at"][0], -2.9)
        self.assertEqual({entry["on"] for entry in scenemap.survey(picture=False)["floors"]}, {"Shore"})
        self.assertEqual(scenemap.fit((2.0, 1.0, 1.0), on="Lake")["spots"][0]["on"], "Lake")

    def test_bad_input(self) -> None:
        room()
        for call, message in ((lambda: scenemap.fit("Sofaa"), "Sofaa"), (lambda: scenemap.fit((1.0, 1.0)), "size"),
                              (lambda: scenemap.fit((1.0, 1.0, -1.0)), "size"), (lambda: scenemap.fit("Cup", on="Tabel"), "Table"),
                              (lambda: scenemap.fit((1.0, 1.0, 1.0), place=True), "object"),
                              (lambda: scenemap.fit("Cup", count=0), "count"), (lambda: scenemap.fit("Cup", against="Wal"), "Walls")):
            with self.assertRaisesRegex(ValueError, message):
                _ = call()


class ToolsTest(Empty):
    def test_the_agents_tools(self) -> None:
        room()
        found = _mcp.scene_map({"near": "Table", "size": 300})
        self.assertTrue(base64.b64decode(found["png_base64"]).startswith(b"\x89PNG"))
        self.assertNotIn("filepath", found)
        self.assertNotIn("png_base64", _mcp.scene_map({"picture": False}))
        self.assertTrue(_mcp.find_space("Cup", {"on": "Cabinet", "place": True})["placed"])
        self.assertAlmostEqual(bpy.data.objects["Cup"].location.z, 0.8, delta=0.002)


if __name__ == "__main__":
    unittest.main()
