# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# The add-on's operators and properties are not in the stubs:
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportArgumentType=false

"""
A town's districts: which block is what, what stands in each, and one made anew while the rest of the
town stays as it is.
"""

import itertools
import json
import re
import unittest
from collections import Counter
from typing import Any, cast, override

import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import _mcp, city, create
from agent.city import layout, zoning
from agent.city.town import streets
from mathutils import Vector

Floats = npt.NDArray[np.float64]
SMALL: dict[str, Any] = {"districts": "MARKET_TOWN", "length": 250.0, "depth": 200.0, "variety": 2, "seed": 4}


def plan(size: tuple[float, float], kind: str = "GRID", seed: int = 0) -> tuple[list[Floats], list[list[int]]]:
    """A town's blocks, and the road along each side of each."""
    graph = city.road_network((-0.5 * size[0], -0.5 * size[1], 0.5 * size[0], 0.5 * size[1]), kind=kind, seed=seed)
    found = layout.faced_blocks(graph.nodes, graph.edges)
    return [outline for _corners, _sides, outline in found], [sides for _corners, sides, _outline in found]


def joined(blocks: tuple[int, ...], links: list[set[int]]) -> bool:
    """Whether blocks lie side by side."""
    seen, todo = {blocks[0]}, [blocks[0]]
    while todo:
        for near in links[todo.pop()] & set(blocks) - seen:
            seen.add(near)
            todo.append(near)
    return len(seen) == len(blocks)


class ZoneTest(unittest.TestCase):
    """``zone``: numbers only."""

    def test_every_block_is_in_one_district(self) -> None:
        for name, size, kind, seed in itertools.product(city.PLANS, ((240, 200), (700, 500)), ("GRID", "RADIAL"), (0, 3)):
            with self.subTest(plan=name, size=size, kind=kind, seed=seed):
                outlines, sides = plan(size, kind, seed)
                zones = city.zone(outlines, sides, name, seed=seed)
                links = zoning.beside(sides)
                self.assertEqual(sorted(block for each in zones for block in each.blocks), list(range(len(outlines))))
                self.assertEqual(len({each.name for each in zones}), len(zones))
                kinds = {block: each.kind for each in zones for block in each.blocks}
                for each in zones:
                    entry = city.DISTRICTS[each.kind]
                    self.assertTrue(joined(each.blocks, links), each)
                    self.assertLessEqual(len(each.blocks), entry.patch)
                    for block in each.blocks:
                        self.assertFalse({kinds[near] for near in links[block]} & set(entry.apart), each)
                        self.assertGreaterEqual(zoning.room_of(outlines[block]), entry.room)
                self.assertEqual([each.blocks for each in city.zone(outlines, sides, name, seed=seed)],
                                 [each.blocks for each in zones])

    def test_each_kind_has_its_share_and_its_place(self) -> None:
        outlines, sides = plan((900, 700))
        middles = np.array([zoning.middle_of(outline)[0] for outline in outlines])
        out = np.linalg.norm(middles, axis=1)
        zones = city.zone(outlines, sides, "MARKET_TOWN", seed=2)
        count = Counter(each.kind for each in zones for _block in each.blocks)
        for kind, share in city.PLANS["MARKET_TOWN"].items():
            self.assertAlmostEqual(count[kind] / len(outlines), share, delta=0.02, msg=kind)
        away = {kind: float(np.mean([out[block] for each in zones if each.kind == kind for block in each.blocks]))
                for kind in count}
        self.assertLess(out[zones[0].blocks[0]], 70.0)  # the first market is in the middle
        self.assertLess(away["SHOPS"], away["HOMES"])
        self.assertLess(away["HOMES"], away["FARMS"])
        works, villas = (np.mean([middles[block] for each in zones if each.kind == kind for block in each.blocks], axis=0)
                         for kind in ("WORKS", "VILLAS"))
        self.assertLess(float(works @ villas), 0.0)  # on either side of it
        self.assertNotEqual([each.blocks for each in zones],
                            [each.blocks for each in city.zone(outlines, sides, "MARKET_TOWN", seed=3)])

    def test_you_say_where(self) -> None:
        outlines, sides = plan((500, 420))
        middles = np.array([zoning.middle_of(outline)[0] for outline in outlines])
        zones = city.zone(outlines, sides, "MARKET_TOWN", places=[
            {"what": "PARK", "at": (150, 100), "radius": 100}, {"what": "WORKS", "at": (150, 100), "radius": 1}])
        park, works = zones[0], zones[1]
        self.assertEqual((park.kind, works.kind, len(works.blocks)), ("PARK", "WORKS", 1))  # the later one lies over the first
        near = np.linalg.norm(middles - (150, 100), axis=1)
        self.assertEqual(set(park.blocks) | set(works.blocks), set(np.flatnonzero(near <= 100.0).tolist()))
        self.assertEqual(sum(each.kind == "MARKET" for each in zones), 2)
        alone = city.zone(outlines, sides, {}, places=[{"what": "MARKET", "at": (0, 0), "radius": 1}])
        self.assertEqual({each.kind for each in alone}, {"MARKET", "HOMES"})

    def test_a_plan_of_your_own_and_refusals(self) -> None:
        outlines, sides = plan((500, 420))
        count = Counter(each.kind for each in city.zone(outlines, sides, {"FARMS": 1.0}) for _block in each.blocks)
        self.assertEqual(count, {"FARMS": len(outlines)})
        self.assertEqual(city.zone([], [], "CITY"), [])
        refused: list[tuple[Any, dict[str, Any], str]] = [
            ("MARKT_TOWN", {}, "MARKET_TOWN"), ({"PRAK": 0.1}, {}, "PARK"), ({"PARK": 0.7, "FARMS": 0.6}, {}, "over 1"),
            ({"PARK": -0.1}, {}, "PARK"), ("CITY", {"places": [{"what": "PRAK", "at": (0, 0)}]}, "PARK"),
            ("CITY", {"places": [{"what": "PARK"}]}, "no place")]
        for shares, given, message in refused:
            with self.subTest(plan=shares, given=given), self.assertRaisesRegex(ValueError, message):
                _ = city.zone(outlines, sides, shares, **given)
        with self.assertRaisesRegex(TypeError, "plan"):
            _ = city.zone(outlines, sides, cast(Any, 3))


# -- In the file ----------------------------------------------------------------------------------


def part(obj: bpy.types.Object) -> str:
    """What an object of a town is: "House", "Tree", "Bounds"."""
    return re.sub(r"\.\d+$", "", obj.name).split()[-1]


def feet(obj: bpy.types.Object) -> Floats:
    """The corners of the box round an object's walls, seen from above; a cornice reaches over the house beside it."""
    co = np.empty(3 * len(obj.data.vertices))
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    low = co[(co[:, 2] > 0.3) & (co[:, 2] < 2.5)]
    low = low if len(low) else co[co[:, 2] < 0.3]  # a barn's walls have corners at their foot only
    (x0, y0, _z0), (x1, y1, _z1) = low.min(axis=0), low.max(axis=0)
    return np.array([(obj.matrix_world @ Vector((x, y, 0.0)))[:2] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])


def depth(a: Floats, b: Floats) -> float:
    """How far two rectangles reach into one another; under 0, how far apart they are."""
    found = np.inf
    for edges in (np.roll(a, -1, axis=0) - a, np.roll(b, -1, axis=0) - b):
        for x, y in edges / np.linalg.norm(edges, axis=1)[:, None]:
            pa, pb = a @ (-y, x), b @ (-y, x)
            found = min(found, float(min(pa.max(), pb.max()) - max(pa.min(), pb.min())))
    return found


def inside(points: Floats, outline: Floats, slack: float) -> bool:
    """Whether points lie in a counter-clockwise outline with no hollows."""
    edges = np.roll(outline, -1, axis=0) - outline
    normals = np.column_stack((-edges[:, 1], edges[:, 0])) / np.linalg.norm(edges, axis=1)[:, None]
    return bool((((points[:, None] - outline) * normals).sum(-1) > -slack).all())


def whole(mesh: bpy.types.Mesh) -> bool:
    """Whether a mesh is closed solids, their faces looking out."""
    edges = Counter(tuple(sorted(key)) for polygon in mesh.polygons for key in polygon.edge_keys)
    mesh.calc_loop_triangles()
    co = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", co)
    corners = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    a, b, c = co.reshape(-1, 3)[corners.reshape(-1, 3)].transpose(1, 0, 2)
    return set(edges.values()) == {2} and float((a * np.cross(b, c)).sum()) > 0.0


def state(home: bpy.types.Collection, but: str = "") -> dict[str, Any]:
    """Where everything in a town is and what it looks like, ``but`` for one district."""
    return {obj.name: (obj.data.name, [round(value, 4) for row in obj.matrix_world for value in row],
                       [c.name for c in obj.users_collection]) for obj in home.all_objects if obj.get("agent_district") != but}


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)


class TownTest(Clean):
    def test_each_district_has_what_belongs_in_it(self) -> None:
        home = city.town((420, 340), districts="MARKET_TOWN", variety=3, seed=6, name="Bree")
        bpy.context.view_layer.update()
        told = json.loads(home[city.TOWN_RECORD])
        there = {each["name"]: each for each in city.districts(home)}
        self.assertEqual({each["kind"] for each in there.values()}, set(city.DISTRICTS) - {"TOWERS"})
        self.assertEqual(sum(each["houses"] for each in there.values()), told["houses"])
        self.assertGreater(told["houses"], 80)

        outlines = [outline for outline, _sides in streets((420, 340), "GRID", (80, 60), 6)[1]]
        parts = {
            "MARKET": {"Stall", "Fountain", "Bench", "Tree"}, "CIVIC": {"House", "Tower", "Tree"}, "SHOPS": {"House"},
            "HOMES": {"House", "Bounds", "Tree"}, "VILLAS": {"House", "Bounds", "Tree"}, "PARK": {"Paths", "Bench", "Tree"},
            "WORKS": {"House", "Bounds", "Crates"}, "FARMS": {"House", "Bounds", "Fields", "Barn"}}
        for record in told["districts"]:
            name, kind = record["name"], record["kind"]
            folder = bpy.data.collections[f"Bree {name}"]
            mine = list(folder.objects)
            self.assertLessEqual(parts[kind], {part(obj) for obj in mine}, name)
            self.assertEqual({obj["agent_district"] for obj in mine}, {name})
            blocks = [outlines[k] for k in record["blocks"]]
            stand = [obj for obj in mine if part(obj) in {"House", "Tower", "Barn"}]
            for obj in mine:
                at = feet(obj) if obj in stand else np.array(obj.matrix_world.translation)[None, :2]
                if part(obj) not in {"Bounds", "Fields", "Paths"}:  # those are the whole district's
                    self.assertTrue(any(inside(at, block, 0.6) for block in blocks), obj.name)
            for a, b in itertools.combinations(stand, 2):
                self.assertLess(depth(feet(a), feet(b)), 2.0 if "Tower" in a.name + b.name else 0.2, f"{a.name}, {b.name}")
            boxes = [feet(obj) for obj in stand]
            for obj in mine:  # nothing stands in a house
                if part(obj) in {"Tree", "Tank", "Chimney", "Crates", "Hay", "Stall"}:
                    at = np.array(obj.matrix_world.translation)[None, :2]
                    self.assertFalse(any(inside(at, box, -0.3) for box in boxes), obj.name)

        # What the blocks are laid with, and that all of it but the houses, which have their own tests, is solid.
        ground = next(obj for obj in home.objects if obj.name.endswith("Ground")).data
        for record in told["districts"]:
            laid = {ground.materials[ground.polygons[k].material_index].name for k in record["blocks"]}
            self.assertEqual(laid, {{"GRASS": "AgentCity_yard", "PAVING": "AgentCity_paving", "HARD": "AgentCity_hard"}[
                city.DISTRICTS[record["kind"]].ground]})
        shapes = {obj.data for each in there for obj in bpy.data.collections[f"Bree {each}"].objects
                  if part(obj) not in {"House", "Tower", "Tree"}}
        self.assertGreater(len(shapes), 12)
        for mesh in shapes:
            self.assertTrue(whole(mesh), mesh.name)
        self.assertFalse([mesh.name for mesh in bpy.data.meshes if mesh.users == 0])

    def test_every_layout_and_plan(self) -> None:
        for layout_kind, name in zip(city.TOWN_LAYOUTS, city.PLANS, strict=True):
            with self.subTest(layout=layout_kind, plan=name):
                home = city.town((330, 280), layout=layout_kind, districts=name, variety=1, tree=None, lamps=False, seed=1,
                                 style="MODERN")
                there = city.districts(home)
                self.assertGreater(len(there), 3)
                self.assertGreater(sum(each["houses"] for each in there), 5)
                there = [obj for obj in home.all_objects if part(obj) in {"Tree", "Lamp"}]
                self.assertTrue(there)  # a park or garden has trees where the streets have none
                self.assertTrue(all("agent_district" in obj for obj in there))

    def test_places_and_refusals(self) -> None:
        home = city.town((250, 200), places=[{"what": "PARK", "at": (0, 0), "radius": 5}], variety=1, lamps=False)
        self.assertEqual({each["kind"] for each in city.districts(home)}, {"PARK", "HOMES"})
        before = {kind: len(getattr(bpy.data, kind)) for kind in ("objects", "meshes", "collections")}
        for given, message in (({"districts": "MARKT_TOWN"}, "MARKET_TOWN"), ({"districts": {"PRAK": 1.0}}, "PARK"),
                               ({"places": [{"what": "PARK"}]}, "no place")):
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, message):
                _ = city.town((250, 200), **cast(Any, given))
        self.assertEqual({kind: len(getattr(bpy.data, kind)) for kind in before}, before)
        plain = city.town((160, 140), variety=1, tree=None, lamps=False)
        self.assertEqual(city.districts(plain), [])
        with self.assertRaisesRegex(ValueError, "2 towns"):
            _ = city.districts()
        with self.assertRaisesRegex(ValueError, "no districts"):
            _ = city.renew("Homes", town=plain)


class RenewTest(Clean):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = create.make("TOWN", SMALL, at=(40, -20, 2), name="Bree")
        bpy.context.view_layer.update()

    @property
    def town(self) -> bpy.types.Object:
        return bpy.data.objects["Bree"]

    @property
    def home(self) -> bpy.types.Collection:
        return self.town.users_collection[0]

    def find(self, kind: str) -> str:
        return next(each["name"] for each in city.districts(self.town) if each["kind"] == kind)

    def test_the_rest_stays_as_it_is(self) -> None:
        homes = self.find("HOMES")
        other = next(obj for obj in self.home.all_objects if obj.get("agent_district") == self.find("SHOPS"))
        other.location.z += 1.5  # moved by hand
        bpy.context.view_layer.update()
        before, own = state(self.home, homes), {
            name: at for name, (_data, at, _in) in state(self.home).items() if name not in state(self.home, homes)}
        made = city.renew(homes, town=self.town)
        bpy.context.view_layer.update()
        self.assertEqual((made["name"], made["kind"], made["given"]), (homes, "HOMES", {"seed": 1}))
        self.assertEqual(state(self.home, homes), before)
        now = {name: at for name, (_data, at, _in) in state(self.home).items() if name not in before}
        self.assertNotEqual(now, own)
        self.assertAlmostEqual(np.mean([at[11] for at in now.values()]), 2.15, places=2)  # on the town's ground, where it is
        self.assertTrue(create.edited(self.town))  # by the hand that moved that house, not by this
        other.location.z -= 1.5
        bpy.context.view_layer.update()
        self.assertFalse(create.edited(self.town))
        self.assertFalse([mesh.name for mesh in bpy.data.meshes if mesh.users == 0])
        self.assertEqual(len(create.pieces_of(self.town)), len(self.home.all_objects))

    def test_another_kind_or_other_houses(self) -> None:
        farms, before = self.find("FARMS"), city.districts(self.town)
        house = next(obj for obj in self.home.all_objects if obj.get("agent_district") == farms)
        made = city.renew(house, "PARK")
        self.assertEqual((made["name"], made["houses"]), ("Park 2" if any(each["kind"] == "PARK" for each in before) else "Park", 0))
        self.assertNotIn(f"Bree {farms}", bpy.data.collections)
        self.assertIn(f"Bree {made['name']}", bpy.data.collections)
        ground, record = self.town.data, json.loads(self.home[city.TOWN_RECORD])
        block = next(each["blocks"][0] for each in record["districts"] if each["name"] == made["name"])
        self.assertEqual(ground.materials[ground.polygons[block].material_index].name, "AgentCity_yard")
        shops = self.find("SHOPS")
        made = city.renew(shops, floors=(1, 1), style="COTTAGE", town="Bree")
        self.assertEqual(made["given"], {"style": "COTTAGE", "floors": [1, 1]})
        tall = max(obj.dimensions.z for obj in self.home.all_objects if obj.get("agent_district") == shops and "House" in obj.name)
        self.assertLess(tall, 8.0)
        self.assertEqual(city.renew(shops)["given"], {"style": "COTTAGE", "floors": [1, 1], "seed": 1})  # and keeps them

    def test_refuses_and_leaves_it(self) -> None:
        market, shops, before = self.find("MARKET"), self.find("SHOPS"), state(self.home)
        locked = city.lock_district(market, town=self.town)
        self.assertTrue(next(each["locked"] for each in locked if each["name"] == market))
        refused: list[tuple[str, dict[str, Any], str]] = [
            (market, {}, "locked"), ("Homs", {}, "it has"), (shops, {"kind": "PRAK"}, "PARK"), (shops, {"style": "GOTIC"}, "GOTHIC"),
            (shops, {"floors": (3, 1)}, "floors"), (shops, {"kind": "PARK", "floors": (1, 2)}, "no houses"),
            (shops, {"frontage": 1.0}, "frontage"), (shops, {"kind": "CIVIC", "gap": 2.0}, "lots"), (shops, {"seed": -1}, "seed")]
        for name, given, message in refused:
            with self.subTest(district=name, given=given), self.assertRaisesRegex(ValueError, message):
                _ = city.renew(name, town=self.town, **given)
        self.assertEqual(state(self.home), before)
        self.assertTrue(city.renew(market, town=self.town, force=True)["locked"])
        self.assertFalse(any(each["locked"] for each in city.lock_district(market, False, town=self.town)))

    def test_the_town_made_again_keeps_them(self) -> None:
        homes = self.find("HOMES")
        made = city.renew(homes, "FARMS", seed=3, town=self.town)
        _ = city.lock_district(self.find("MARKET"), town=self.town)
        bpy.context.view_layer.update()
        told = city.districts(self.town)
        mine = {name: at for name, (_data, at, _in) in state(self.home).items() if name.startswith(f"Bree {made['name']} ")}
        self.assertGreater(len(mine), 5)
        _ = create.change(self.town, {"lamps": False})
        bpy.context.view_layer.update()
        self.assertEqual(city.districts(self.town), told)
        self.assertEqual({name: at for name, (_data, at, _in) in state(self.home).items() if name in mine}, mine)
        self.assertFalse(create.edited(self.town))
        with self.assertRaisesRegex(ValueError, f"Market, {made['name']}"):  # other streets have other blocks
            _ = create.change(self.town, {"seed": 9})
        _ = create.change(self.town, {"seed": 9}, force=True)
        self.assertFalse(any(each["locked"] or each["given"] for each in city.districts(self.town)))

    def test_through_the_tool(self) -> None:
        parts = json.loads(json.dumps(_mcp.town_district()))
        self.assertIsNone(parts["made"])
        self.assertEqual(parts["districts"], json.loads(json.dumps(city.districts(self.town))))
        homes = self.find("HOMES")
        house = next(obj.name for obj in self.home.all_objects if obj.get("agent_district") == homes)
        made = _mcp.town_district(house, homes, {"kind": "PARK", "style": None, "floors": None, "seed": None, "force": False})
        self.assertEqual(made["made"]["kind"], "PARK")
        locked = _mcp.town_district(district=made["made"]["name"], lock=True)["districts"]
        self.assertEqual([each["name"] for each in locked if each["locked"]], [made["made"]["name"]])
        with self.assertRaisesRegex(ValueError, "say which"):
            _ = _mcp.town_district(options={"kind": "PARK"})
        with self.assertRaisesRegex(ValueError, "leave out"):
            _ = _mcp.town_district(district="Shops", options={"kind": "PARK"}, lock=True)


class PanelTest(Clean):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_the_buttons(self) -> None:
        operators = cast(Any, bpy.ops).agent_bridge
        given = bpy.context.scene.agent_create.town
        given.districts, given.length, given.depth, given.variety, given.seed = "MARKET_TOWN", 250.0, 200.0, 2, 4
        self.assertFalse(operators.district_renew.poll())
        self.assertEqual(operators.create(kind="TOWN"), {'FINISHED'})
        town = bpy.context.object
        shops = next(each["name"] for each in city.districts(town) if each["kind"] == "SHOPS")
        self.assertEqual(operators.district_select(district=shops), {'FINISHED'})
        self.assertEqual({obj["agent_district"] for obj in bpy.context.selected_objects}, {shops})
        self.assertEqual(operators.district_renew(district=shops), {'FINISHED'})
        self.assertEqual(bpy.context.object, town)
        self.assertEqual(operators.district_change(district=shops, kind="HOMES", style="COTTAGE", floors_most=1), {'FINISHED'})
        made = next(each for each in city.districts(town) if each["given"].get("style") == "COTTAGE")
        self.assertEqual((made["kind"], made["given"]["floors"]), ("HOMES", [1, 1]))
        self.assertEqual(operators.district_lock(district=made["name"]), {'FINISHED'})
        with self.assertRaisesRegex(RuntimeError, "locked"):
            _ = operators.district_renew(district=made["name"])
        self.assertEqual(operators.district_lock(district=made["name"]), {'FINISHED'})
        self.assertFalse(any(each["locked"] for each in city.districts(town)))


if __name__ == "__main__":
    unittest.main()
