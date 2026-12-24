# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false, reportArgumentType=false

"""
``agent.interior``: every piece a sound mesh that stands or hangs where it should, every room furnished
without overlaps and with a way to everything, homes whose rooms are joined, floor plans furnished.
"""

import json
import math
import unittest
from typing import override

import bmesh
import bpy
import numpy as np
from agent import _mcp, building, interior
from agent.interior import homes, looks, pieces, rooms
from agent.interior.plan import Opening, Placed, Space, _meet

SEATS = {"CHAIR", "BENCH", "STOOL", "DESK_CHAIR", "BAR_STOOL"}


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)


class PieceTest(Clean):
    def check(self, mesh: bpy.types.Mesh) -> None:
        """No open solids turned inside out, no faces twice, normals that agree with their faces."""
        self.assertFalse(mesh.validate())
        faces = np.empty(len(mesh.polygons) * 3, dtype=np.float32)
        mesh.polygons.foreach_get("normal", faces)
        corners = np.empty(len(mesh.loops) * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", corners)
        sides = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", sides)
        area = np.empty(len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("area", area)
        along = (np.repeat(faces.reshape(-1, 3), sides, axis=0) * corners.reshape(-1, 3)).sum(axis=1)
        self.assertFalse(((along < -0.05) & (np.repeat(area, sides) > 1e-7)).any(), "normals against their faces")
        bm = bmesh.new()
        self.addCleanup(bm.free)
        bm.from_mesh(mesh)
        seen: set[int] = set()
        for start in bm.faces:
            if start.index in seen:
                continue
            seen.add(start.index)
            part, todo = [], [start]
            while todo:
                face = todo.pop()
                part.append(face)
                for other in (one for edge in face.edges for one in edge.link_faces if one.index not in seen):
                    if other.index not in seen:
                        seen.add(other.index)
                        todo.append(other)
            if all(len(edge.link_faces) == 2 for face in part for edge in face.edges):
                volume = sum(face.verts[0].co.dot(face.verts[i].co.cross(face.verts[i + 1].co))
                             for face in part for i in range(1, len(face.verts) - 1))
                self.assertGreater(volume, -1e-8, "inside out")

    def test_every_piece_in_every_style(self) -> None:
        for style in looks.STYLES:
            for name, make in pieces.PIECES.items():
                with self.subTest(style=style, piece=name):
                    piece = make(pieces.Kit(style, 3))
                    low, high = piece.shape.bounds()
                    slots = [bpy.data.materials.get(slot) or bpy.data.materials.new(slot) for slot in piece.shape.slots]
                    mesh = piece.shape.mesh(name, slots)
                    self.check(mesh)
                    mesh.calc_loop_triangles()
                    self.assertLess(len(mesh.loop_triangles), 25_000)
                    bpy.data.meshes.remove(mesh)
                    if not piece.hangs:
                        self.assertAlmostEqual(low[2], 0.0, delta=0.02)
                    elif piece.hangs == "WALL":
                        self.assertLess(high[1], 0.012)
                    else:
                        self.assertLess(high[2], 0.002)
                    for top in piece.tops:
                        self.assertGreater(top.x1, top.x0)
                        self.assertLessEqual(top.z, high[2] + 0.02)

    def test_furniture_is_one_piece_with_its_lamps(self) -> None:
        made = interior.furniture("TABLE_LAMP", style="CLASSIC", at=(1.0, 2.0, 0.5))
        lamp = bpy.data.objects[made["object"]]
        self.assertEqual(tuple(round(v, 4) for v in lamp.location), (1.0, 2.0, 0.5))
        light, = (child for child in lamp.children if child.type == 'LIGHT')
        self.assertGreater(light.data.energy, 0.0)
        dark = interior.furniture("TABLE_LAMP", lamps=False)
        self.assertEqual(len(bpy.data.objects[dark["object"]].children), 0)
        for wrong in ("THRONE", 3):
            with self.assertRaisesRegex(ValueError, "ARMCHAIR"):
                _ = interior.furniture(wrong)
        with self.assertRaisesRegex(ValueError, "RUSTIC"):
            _ = interior.furniture("CHAIR", style="RUSTY")


def openings(kind: str, width: float, depth: float, height: float) -> list[Opening]:
    """A door and two windows, as such a room has them."""
    recipe = rooms.ROOMS[kind]
    made = [Opening("S", recipe.door * (width / 2.0 - 0.65), 0.9, 0.0, 2.05)]
    for wall in dict.fromkeys(recipe.windows):
        across = width if wall in "NS" else depth
        made.append(Opening(wall, 0.0, 1.3 if across > 2.6 else 0.7, recipe.sill or 0.8,
                            2.2 if height > 2.4 else 2.0, "WINDOW"))
    return made[:3]


class SpaceTest(Clean):
    def check(self, space: Space) -> None:
        """Nothing in another thing or beyond the walls, and a way to the front of everything."""
        self.assertTrue(space.walkable(), "no way through")
        standing = [one for one in space.placed if one.on is None and one.kind != "RUG"]

        def span(one: Placed) -> tuple[float, float]:
            return one.z + one.piece.bounds[2], one.z + one.piece.bounds[5]
        for i, a in enumerate(standing):
            self.assertLess(max(-a.rect[0], a.rect[2]), space.width / 2.0 + 0.05, a.kind)
            self.assertLess(max(-a.rect[1], a.rect[3]), space.depth / 2.0 + 0.05, a.kind)
            for b in standing[i + 1:]:
                if {a.kind, b.kind} & SEATS:  # pushed in under tables
                    continue
                apart = span(a)[0] > span(b)[1] - 0.01 or span(b)[0] > span(a)[1] - 0.01
                self.assertTrue(apart or not _meet(a.rect, b.rect, 0.03), f"{a.kind} in {b.kind}")

    def test_every_room_small_and_large(self) -> None:
        # What makes a room that kind of room must be there even in a small one.
        musts = {"BEDROOM": {"BED"}, "KITCHEN": {"COOKER", "COUNTER"}, "BATHROOM": {"TOILET"}, "TAVERN": {"BAR"},
                 "CLASSROOM": {"BLACKBOARD"}, "LIBRARY": {"BOOKCASE"}, "DINING_ROOM": {"CHAIR"}}
        for kind, recipe in rooms.ROOMS.items():
            for style, scale, seed in (("MODERN", 1.0, 0), ("RUSTIC", 0.65, 1), ("CLASSIC", 1.6, 2)):
                with self.subTest(kind=kind, style=style, scale=scale):
                    width, depth = (max(2.0, round(size * scale, 1)) for size in recipe.size[:2])
                    height = recipe.size[2]
                    space = Space(width, depth, height, openings(kind, width, depth, height), pieces.Kit(style, seed),
                                  seed=seed)
                    rooms.furnish_space(space, kind)
                    self.check(space)
                    self.assertLessEqual(musts.get(kind, set()), {one.kind for one in space.placed})
                    self.assertTrue(any(one.piece.lamps for one in space.placed), "no lamp")

    def test_a_seed_is_a_room(self) -> None:
        def laid(seed: int) -> list[tuple[str, float, float]]:
            space = Space(5.0, 4.0, 2.6, openings("LIVING_ROOM", 5.0, 4.0, 2.6), pieces.Kit("MODERN", seed), seed=seed)
            rooms.furnish_space(space, "LIVING_ROOM")
            return [(one.kind, round(one.x, 4), round(one.y, 4)) for one in space.placed]
        self.assertEqual(laid(4), laid(4))
        self.assertGreater(len({str(laid(seed)) for seed in range(5)}), 3)


class RoomTest(Clean):
    def test_a_room_is_made_where_asked(self) -> None:
        made = interior.room("KITCHEN", style="RUSTIC", width=4.0, depth=3.5, seed=2, at=(10.0, 5.0, 1.0), turn=90.0)
        shell = bpy.data.objects[made["object"]]
        self.assertEqual(made["rooms"], ["KITCHEN"])
        self.assertIn("Cooker", made["things"])
        self.assertGreater(made["lights"], 0)
        self.assertEqual(tuple(round(v, 4) for v in shell.location), (10.0, 5.0, 1.0))
        for obj in bpy.data.collections[made["collection"]].all_objects:
            top = obj
            while top.parent is not None:
                top = top.parent
            self.assertEqual(top, shell)
        there, = interior.rooms_in()
        corners = np.array(there["corners"])
        self.assertEqual((there["kind"], there["object"], there["see_in"]), ("KITCHEN", shell.name, True))
        self.assertTrue(np.allclose(corners.mean(axis=0), (10.0, 5.0, 1.0), atol=1e-4))
        # Turned, its width lies along Y.
        self.assertTrue(np.allclose(np.ptp(corners, axis=0)[:2], (3.5, 4.0), atol=1e-4))

    def test_things_share_their_meshes(self) -> None:
        _ = interior.room("DINING_ROOM", seed=1)
        chairs = [obj for obj in bpy.data.objects if obj.name.startswith("Chair") and obj.type == 'MESH']
        self.assertGreaterEqual(len(chairs), 4)
        self.assertLessEqual(len({obj.data for obj in chairs}), 2)

    def test_from_outside_a_wall_is_there_or_not(self) -> None:
        for see_in, unseen in ((True, True), (False, False)):
            made = interior.room("BEDROOM", see_in=see_in, seed=1)
            slots = bpy.data.objects[made["object"]].material_slots
            self.assertEqual(any("Unseen" in slot.material.name for slot in slots), unseen)

    def test_nothing_is_left_of_a_room_refused(self) -> None:
        for given, error in (({"width": 0.5}, ValueError), ({"style": "BAROQUE"}, ValueError),
                             ({"width": "4"}, TypeError),
                             ({"things": -1.0}, ValueError), ({"at": (1.0, 2.0)}, TypeError)):
            with self.subTest(given=given), self.assertRaises(error):
                _ = interior.room("BEDROOM", **given)
        with self.assertRaisesRegex(ValueError, "TAVERN"):
            _ = interior.room("TAVREN")
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.collections)), (0, 0, 0))


class HomeTest(Clean):
    def test_every_room_of_a_home_is_reached_from_its_door(self) -> None:
        for width, depth, bedrooms, dining, study in ((8.0, 7.0, 1, False, False), (12.0, 9.5, 2, False, False),
                                                      (15.0, 11.0, 3, True, True)):
            with self.subTest(width=width, bedrooms=bedrooms):
                cells = homes.layout(width, depth, 2.6, bedrooms, "MODERN", dining=dining, study=study, seed=0)
                kinds = [cell.kind for cell in cells]
                self.assertEqual(kinds.count("BEDROOM"), bedrooms)
                self.assertLessEqual({"KITCHEN", "BATHROOM"}, set(kinds))
                self.assertEqual(("DINING_ROOM" in kinds, "STUDY" in kinds), (dining, study))
                for i, a in enumerate(cells):
                    self.assertTrue(any(one.kind != "WINDOW" for one in a.openings), f"no way into the {a.kind}")
                    for b in cells[i + 1:]:
                        across = abs(a.x - b.x) - (a.width + b.width) / 2.0, abs(a.y - b.y) - (a.depth + b.depth) / 2.0
                        self.assertGreater(max(across), -1e-6, f"{a.kind} in {b.kind}")

    def test_a_home_is_made(self) -> None:
        made = interior.home(width=9.0, depth=8.0, bedrooms=1, style="CLASSIC", seed=3)
        self.assertEqual(sorted(made["rooms"]), sorted(one["kind"] for one in interior.rooms_in()))
        self.assertLessEqual({"Bed", "Sofa", "Toilet", "Cooker"}, set(made["things"]))
        with self.assertRaises(ValueError):
            _ = interior.home(width=4.0, depth=4.0, bedrooms=4)


class FurnishTest(Clean):
    def plan(self) -> bpy.types.Object:
        return building.floor_plan([(0, 0), (11, 0), (11, 8), (0, 8)], rooms=4)

    def test_a_floor_plan_is_furnished_within_its_walls(self) -> None:
        plan = self.plan()
        walls = len(plan.data.polygons)
        count = len(json.loads(plan[building.PLAN_RECORD])["rooms"])
        kinds = ["LIVING_ROOM", "KITCHEN", "BEDROOM", "", *[""] * count][:count]
        made = interior.furnish(plan, kinds, seed=2)
        self.assertEqual(made["rooms"], kinds)
        self.assertEqual(len(plan.data.polygons), walls)
        bpy.context.view_layer.update()
        for obj in bpy.data.collections[made["collection"]].all_objects:
            if obj.type == 'MESH':
                points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
                self.assertTrue((points.min(axis=0) > (-0.3, -0.3, -0.05)).all(), obj.name)
                self.assertTrue((points.max(axis=0)[:2] < (11.3, 8.3)).all(), obj.name)

    def test_what_it_cannot_furnish(self) -> None:
        cube = bpy.data.objects.new("Cube", None)
        with self.assertRaisesRegex(ValueError, "floor_plan"):
            _ = interior.furnish(cube)
        with self.assertRaisesRegex(ValueError, "rooms"):
            _ = interior.furnish(self.plan(), ["KITCHEN"])
        with self.assertRaises(TypeError):
            _ = interior.furnish("Plan")

    def test_through_mcp(self) -> None:
        plan = self.plan()
        made = _mcp.furnish(plan.name, {"style": "RUSTIC", "seed": 1})
        self.assertIn("BATHROOM", made["rooms"])
        _ = json.dumps(made)


class DoorTest(Clean):
    def test_a_door_opens_into_the_room(self) -> None:
        def leaf(degrees: float) -> bpy.types.Object:
            made = interior.room("BEDROOM", doors_open=degrees, seed=1)
            found = [obj for obj in bpy.data.collections[made["collection"]].all_objects if obj.name.startswith("Door")]
            self.assertEqual(len(found), 1)
            return found[0]
        shut, wide = leaf(0.0), leaf(90.0)
        self.assertAlmostEqual(abs(math.remainder(wide.rotation_euler.z - shut.rotation_euler.z, math.tau)),
                               math.pi / 2,
                               places=4)
        bpy.context.view_layer.update()
        inside = [max(abs((wide.parent.matrix_world.inverted() @ wide.matrix_world @ v.co).y)
                      for v in wide.data.vertices)]
        room = np.array(interior.rooms_in()[-1]["corners"])
        self.assertLess(max(inside), np.ptp(room, axis=0)[1] / 2.0 + 0.3)


if __name__ == "__main__":
    unittest.main()
