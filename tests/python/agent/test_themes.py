# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# The add-on's operators and properties are not in the stubs:
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false

"""
``agent.themes``: the ready-made styles hold together and can be built, one's own are kept, found,
shared and taken from what was made; styles' looks and inheritance (``agent.building.styles``);
buildings of shared pieces (``building.modular``, ``building.pieces``); and the add-on's side.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import addon_utils
import bmesh
import bpy
import numpy as np
from agent import _mcp, building, city, create, gate, materials, themes
from agent._settings import checked
from agent.building import styles
from agent.city import town
from agent.city.town import _homely
from agent.themes import library

ASH: dict[str, Any] = {
    "based_on": "TIMBER_FRAMED", "floors": [1, 2], "colours": {"wall": ["#5B5754", "#6B6460"], "roof": "#2B2624"},
    "town": {"tree": "DEAD_TREE"}, "land": {"kind": "VOLCANO", "biomes": ["VOLCANIC"]}}
L_SHAPE = [(0, 0), (18, 0), (18, 9), (9, 9), (9, 18), (0, 18)]


def open_edges(mesh: bpy.types.Mesh) -> int:
    """How many of a mesh's edges have not two faces."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        return sum(len(edge.link_faces) != 2 for edge in bm.edges)
    finally:
        bm.free()


def everything() -> dict[str, set[str]]:
    kinds = ("objects", "collections", "meshes", "materials", "texts")
    return {kind: {block.name for block in getattr(bpy.data, kind)} for kind in kinds}


class Clean(unittest.TestCase):
    """An empty file, and a folder of styles of the test's own."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        folder = tempfile.TemporaryDirectory(prefix="agent_styles_")
        self.addCleanup(folder.cleanup)
        change = mock.patch.dict(os.environ, {"AGENT_STYLES": str(Path(folder.name) / "styles")})
        _ = change.start()
        self.addCleanup(change.stop)


class ReadyTest(Clean):
    def test_each_can_be_built_at_every_width_a_house_has(self) -> None:
        for name in themes.THEMES:
            with self.subTest(style=name):
                self.assertEqual(library._tried(library._whole({"name": name, **themes.THEMES[name]})), [])

    def test_each_makes_a_house_that_passes_the_gate(self) -> None:
        for name in themes.THEMES:
            with self.subTest(style=name):
                _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
                made = create.make("BUILDING", {"style": name, "floors": 2}, at=(0, 0, 0))
                obj = bpy.data.objects[made["object"]]
                self.assertEqual(open_edges(cast(bpy.types.Mesh, obj.data)), 0)
                doors = [check for check in gate.check(obj, "T2", "building")["checks"] if "door" in json.dumps(check).lower()]
                self.assertTrue(all(check["passed"] for check in doors), doors)

    def test_each_says_only_what_things_know(self) -> None:
        for name in themes.THEMES:
            told = themes.describe(name)
            with self.subTest(style=name):
                self.assertTrue(told["about"])
                self.assertEqual(told["where"], "BUILT_IN")
                self.assertEqual(told["settings"]["TOWN"]["style"], name)
                for kind in ("TOWN", "BUILDING", "MODULAR_BUILDING", "BUILDING_KIT"):
                    known = {setting.key: setting for setting in create.THINGS[kind].settings}
                    for key, value in told["settings"][kind].items():
                        self.assertEqual(checked(kind, known[key], value), value)

    def test_towns_streets_and_houses_take_their_style(self) -> None:
        made = create.make("TOWN", {"style": "DESERT_TOWN", "length": 80.0, "depth": 80.0, "variety": 2}, at=(0, 0, 0))
        self.assertEqual((made["settings"]["layout"], made["settings"]["tree"], made["settings"]["lamps"]),
                         ("CROOKED", "PALM", False))
        used = {slot.material.name for obj in bpy.data.objects for slot in obj.material_slots if slot.material}
        self.assertIn("AgentCity_asphalt_B28E5B", used)
        self.assertIn("AgentCity_yard_C2A06C", used)
        self.assertNotIn("AgentCity_paint", used)  # nobody paints lines on sand
        given = create.make("TOWN", {"style": "DESERT_TOWN", "length": 80.0, "depth": 80.0, "variety": 2, "tree": "OAK"},
                            at=(300, 0, 0))
        self.assertEqual(given["settings"]["tree"], "OAK")  # what is given comes first


class LookTest(Clean):
    def test_colours_and_materials(self) -> None:
        self.assertEqual(styles.look("#FF0000").colour, (1.0, 0.0, 0.0))
        self.assertEqual(styles.look([0.1, 0.2, 0.3]).colour, (0.1, 0.2, 0.3))
        self.assertEqual(styles.look({"colour": "#FFFFFF", "glow": 3}).glow, 3.0)
        self.assertEqual(styles.look("OLD_BRICKS").material, "OLD_BRICKS")
        for wrong, message in (("#12345", "no colour"), ("BRIKS", "BRICKS"), ({"colour": "#FFFFFF", "material": "BRICKS"}, "one of"),
                               ({"material": "BRICKS", "settings": {"colr": 1}}, "colour"), ([0.1, 2.0, 0.0], "at most 1"),
                               ({"material": "BRICKS", "glow": 2}, "glow")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, message):
                _ = styles.look(wrong)

    def test_one_style_on_top_of_another(self) -> None:
        plain, own = styles.resolve("GOTHIC"), styles.resolve({"based_on": "GOTHIC", "colours": {"wall": "#202020"}})
        self.assertEqual(own.rules, plain.rules)
        self.assertEqual((own.floor_height, own.corner, own.roofs), (plain.floor_height, plain.corner, plain.roofs))
        self.assertEqual(set(own.looks), {"wall"})
        more = styles.resolve({"based_on": "DARK_GOTHIC", "colours": {"wall": "#202020"}, "floor_height": 5.0})
        self.assertIn("roof", more.looks)  # the others stay
        self.assertEqual(more.floor_height, 5.0)
        with self.assertRaisesRegex(ValueError, "GOTHIC"):
            _ = styles.resolve({"based_on": "GOTIC"})

    def test_a_building_has_one_look_and_the_seed_picks_it(self) -> None:
        style = {"based_on": "COTTAGE", "colours": {"wall": ["#102030", "#405060", "#708090"], "roof": "#ABCDEF"}}
        seen: set[str] = set()
        for seed in range(20):
            made = building.mass([(0, 0), (9, 0), (9, 7), (0, 7)], floors=2, style=style, roof="GABLE", seed=seed)
            walls = {m.name for obj in made.objects for m in obj.data.materials if m.name.startswith("AgentFacade_wall")}
            self.assertEqual(len(walls), 1, walls)
            seen |= walls
        self.assertEqual(seen, {"AgentFacade_wall_102030", "AgentFacade_wall_405060", "AgentFacade_wall_708090"})
        self.assertIn("AgentRoof_ABCDEF", bpy.data.materials)

    def test_plain_styles_share_the_plain_materials(self) -> None:
        _ = building.facade(9.0, 8.0, style="GOTHIC")
        self.assertEqual({m.name for m in bpy.data.materials}, {f"AgentFacade_{slot}" for slot in building.SLOTS})


class KeepTest(Clean):
    def test_kept_found_built_in_and_removed(self) -> None:
        kept = themes.save(ASH, "Ash Town", about="After the fire")
        self.assertEqual((kept["name"], kept["where"], kept["too_narrow"]), ("Ash Town", "FOLDER", []))
        self.assertTrue(Path(kept["path"]).is_file())
        self.assertEqual(themes.names()[-1], "Ash Town")
        found = themes.find("ash town")
        assert found is not None
        self.assertEqual((found["name"], found["about"]), ("Ash Town", "After the fire"))
        told = themes.settings("Ash Town", "TOWN")
        self.assertEqual((told["tree"], told["layout"], told["floors_least"], told["floors_most"]), ("DEAD_TREE", "ORGANIC", 1, 2))
        land = themes.settings("Ash Town", "LANDSCAPE")
        self.assertEqual((land["kind"], land["biomes"], land["villages"], land["house_style"]),
                         ("VOLCANO", ["VOLCANIC"], 3, "Ash Town"))
        self.assertEqual(themes.settings("Ash Town", "ROOM"), {"style": "RUSTIC"})
        self.assertEqual(themes.settings("GOTHIC", "ROOM"), {})
        self.assertEqual(create.make("BUILDING", {"style": "ash town"}, at=(0, 0, 0))["settings"]["style"], "Ash Town")
        self.assertIn("AgentRoof_2B2624", bpy.data.materials)
        self.assertEqual(themes.remove("Ash Town"), kept["path"])
        self.assertFalse(Path(kept["path"]).exists())
        # The file it was used in still has it, so that the building can be changed.
        self.assertEqual(themes.describe("Ash Town")["where"], "FILE")
        obj = bpy.data.objects["Building"]
        self.assertEqual(create.change(obj, {"floors": 3})["settings"]["style"], "Ash Town")
        self.assertEqual(themes.remove("Ash Town"), "Ash Town.style.json")
        self.assertIsNone(themes.find("Ash Town"))

    def test_what_cannot_be_kept_is_told_and_leaves_nothing(self) -> None:
        cases: tuple[tuple[dict[str, Any], str, str], ...] = (
            (ASH, "gothic", "built-in"), (ASH, "a/b", "letters"), ({**ASH, "town": {"trees": "OAK"}}, "X", "'tree'"),
            ({**ASH, "town": {"tree": "ELM"}}, "X", "ELM"), ({**ASH, "land": {"kind": "HILL"}}, "X", "HILLS"),
            ({**ASH, "land": {"climate": "HOT"}}, "X", "HOT"), ({**ASH, "floors": [3, 1]}, "X", "fewest"),
            ({**ASH, "interior": "RUSTY"}, "X", "RUSTIC"), ({**ASH, "roofs": ["DOME"]}, "X", "DOME"),
            ({**ASH, "colors": {}}, "X", "colours"), ({"start": "a", "rules": {"a": {"split": "X", "parts": [
                {"size": "40m", "rule": "WALL"}, {"size": "1r", "rule": "WALL"}]}}}, "X", "no facade of it"),
            ({"based_on": "X"}, "X", "itself"))
        before = everything()
        for style, name, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                _ = themes.save(style, name)
        self.assertEqual(everything(), before)
        self.assertEqual(themes.names(), [*building.STYLES, *themes.THEMES])

    def test_one_of_a_name_is_only_replaced_when_asked(self) -> None:
        _ = themes.save(ASH, "Mine")
        with self.assertRaisesRegex(ValueError, "replace"):
            _ = themes.save({**ASH, "floors": [2, 2]}, "MINE")
        _ = themes.save({**ASH, "floors": [2, 2]}, "MINE", replace=True)
        self.assertEqual([path.name for path in Path(themes.folder()).iterdir()], ["MINE.json"])
        self.assertEqual(themes.settings("mine", "TOWN")["floors_least"], 2)

    def test_a_ring_of_styles_is_refused(self) -> None:
        _ = themes.save({"based_on": "NORDIC"}, "One")
        _ = themes.save({"based_on": "One"}, "Two")
        with self.assertRaisesRegex(ValueError, "itself"):
            _ = themes.save({"based_on": "Two"}, "One", replace=True)

    def test_a_broken_file_does_not_hide_the_others(self) -> None:
        kept = themes.save(ASH, "Mine")
        _ = Path(kept["path"]).with_name("Broken.json").write_text("{", encoding="utf-8")
        told = {style["name"]: style for style in themes.describe()["styles"]}
        self.assertIn("not JSON", told["Broken"]["wrong"])
        self.assertIn("TOWN", told["Mine"]["for"])

    def test_given_to_someone_as_one_file(self) -> None:
        _ = themes.save(ASH, "Ash Town")
        _ = themes.save({"based_on": "Ash Town", "colours": {"trim": "#111111"}}, "Darker")
        with tempfile.TemporaryDirectory() as there:
            path = themes.write("Darker", there)
            for name in ("Darker", "Ash Town"):  # someone who has neither
                _ = themes.remove(name)
            self.assertEqual(themes.take(path)["name"], "Darker")
            looks = styles.resolve("Darker").looks
            self.assertEqual({"wall", "roof", "trim"} - set(looks), set())
            with self.assertRaisesRegex(ValueError, "no file"):
                _ = themes.take(Path(there) / "nothing.json")

    def test_styles_of_the_person_go_with_the_file(self) -> None:
        _ = themes.save(ASH, "Ash Town")
        _ = themes.save({"based_on": "Ash Town"}, "Darker")
        _ = create.make("BUILDING", {"style": "Darker"}, at=(0, 0, 0))
        self.assertEqual({text.name for text in bpy.data.texts}, {"Darker.style.json", "Ash Town.style.json"})
        _ = create.make("BUILDING", {"style": "NORDIC"}, at=(30, 0, 0))
        self.assertEqual(len(bpy.data.texts), 2)  # everyone has that one


class CaptureTest(Clean):
    def test_a_town_repainted_by_hand(self) -> None:
        made = create.make("TOWN", {"style": "NORDIC", "length": 90.0, "depth": 80.0, "variety": 3, "tree": "BIRCH"}, at=(0, 0, 0))
        for material in bpy.data.materials:
            if material.name.startswith("AgentRoof"):
                material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.0, 0.0, 1.0, 1.0)
        kept = themes.capture(made["object"], "Harbour", about="Blue roofs")
        self.assertEqual(kept["style"]["based_on"], "NORDIC")
        self.assertEqual(kept["style"]["colours"]["roof"], "#0000FF")
        self.assertEqual(kept["style"]["town"]["tree"], "BIRCH")
        self.assertEqual(kept["style"]["floors"], [1, 3])
        again = create.make("TOWN", {"style": "Harbour", "length": 90.0, "depth": 80.0, "variety": 2}, at=(200, 0, 0))
        self.assertEqual(again["settings"]["tree"], "BIRCH")
        self.assertIn("AgentRoof_0000FF", bpy.data.materials)

    def test_a_house_with_a_material_on_it(self) -> None:
        made = create.make("BUILDING", {"style": "COTTAGE", "floors": 2}, at=(0, 0, 0))
        obj = bpy.data.objects[made["object"]]
        wall = next(k for k, m in enumerate(obj.data.materials) if m.name == "AgentFacade_wall")
        _ = materials.make("BRICKS", {"worn": 0.9}, on=obj, slot=wall)
        style = themes.capture(obj, "Brick Cottage", where="FILE")["style"]
        self.assertEqual(style["colours"]["wall"], {"material": "BRICKS", "settings": {"worn": 0.9}})
        self.assertNotIn("trim", style["colours"])  # as it always is
        self.assertEqual(library._where("Brick Cottage"), "FILE")

    def test_a_modular_building(self) -> None:
        made = create.make("MODULAR_BUILDING", {"style": "ART_DECO", "floors": 5}, at=(0, 0, 0))
        style = themes.capture(made["object"], "Deco")["style"]
        self.assertEqual((style["based_on"], style["floors"]), ("ART_DECO", [5, 5]))
        self.assertIn("wall", style["colours"])

    def test_what_has_no_style(self) -> None:
        cube = bpy.data.objects.new("Cube", bpy.data.meshes.new("Cube"))
        bpy.context.collection.objects.link(cube)
        with self.assertRaisesRegex(ValueError, "Cube"):
            _ = themes.capture(cube, "X")
        mixed = create.make("TOWN", {"style": "MIXED", "length": 90.0, "depth": 80.0, "variety": 2}, at=(0, 0, 0))
        with self.assertRaisesRegex(ValueError, "several styles"):
            _ = themes.capture(mixed["object"], "X")
        self.assertEqual(themes.names(), [*building.STYLES, *themes.THEMES])


class ModularTest(Clean):
    def test_every_style_goes_together_from_a_few_pieces(self) -> None:
        for name in (*building.STYLES, *themes.THEMES):
            with self.subTest(style=name):
                _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
                roof = next(roof for roof in styles.resolve(name).roofs if roof != "MANSARD")
                made = building.modular(L_SHAPE, floors=4, style=name, roof=roof, seed=1)
                shared = {cast(bpy.types.Mesh, obj.data) for obj in made.objects}
                self.assertLess(len(shared), 0.3 * len(made.objects))
                self.assertEqual([mesh.name for mesh in shared if open_edges(mesh)], [])
                count = len(bpy.data.meshes)
                # Another, taller, wider and turned: hardly any piece is new.
                turned = [(100.0 + 0.6 * x - 0.8 * y, 0.8 * x + 0.6 * y) for x, y in ((0, 0), (24, 0), (24, 12), (0, 12))]
                other = building.modular(turned, floors=8, style=name, roof=roof, seed=1)
                self.assertGreater(len(other.objects), 100)
                self.assertLessEqual(len(bpy.data.meshes) - count, 12)

    def test_its_sides_stand_where_a_whole_buildings_do(self) -> None:
        bay = 3.0
        for name in ("VICTORIAN", "MODERN", "EAST_ASIAN"):
            with self.subTest(style=name):
                outline = [(0.0, 0.0), (6 * bay, 0.0), (6 * bay, 4 * bay), (0.0, 4 * bay)]
                parts, whole = building.modular(outline, floors=3, style=name), building.mass(outline, floors=3, style=name)
                bpy.context.view_layer.update()
                boxes = []
                for built in (parts, whole):
                    corners = np.array([obj.matrix_world @ vertex.co for obj in built.objects for vertex in obj.data.vertices])
                    boxes.append((corners.min(axis=0), corners.max(axis=0)))
                np.testing.assert_allclose(boxes[0], boxes[1], atol=0.02)
                np.testing.assert_allclose(json.loads(parts[building.BUILDING_RECORD])["footprint"], outline, atol=1e-5)

    def test_storeys_repeat_as_the_rules_say(self) -> None:
        made = building.modular([(0, 0), (12, 0), (12, 9), (0, 9)], floors=3, style="EAST_ASIAN")
        prefix = made.name
        kinds = [[made.objects[f"{prefix}_{row}_0_{bay}"].data.name.split()[1] for bay in range(4)] for row in range(3)]
        self.assertEqual(kinds, [["door_bay", "lattice_bay"] * 2, ["window_bay"] * 4, ["window_bay"] * 4])
        cottage = building.modular([(0, 0), (14, 0), (14, 8.4), (0, 8.4)], floors=1, style="COTTAGE")
        doors = ["door" in cottage.objects[f"{cottage.name}_0_0_{bay}"].data.name for bay in range(5)]
        self.assertEqual(doors, [False, False, True, False, False])  # one, in the middle

    def test_a_changed_piece_changes_everywhere_and_later_too(self) -> None:
        first = building.modular([(0, 0), (12, 0), (12, 9), (0, 9)], floors=3, style="COTTAGE")
        mesh = next(obj.data for obj in first.objects if obj.data.name.startswith("COTTAGE window_bay") and obj.data.users > 2)
        mesh.vertices[0].co.z += 0.125
        height = mesh.vertices[0].co.z
        second = building.modular([(40, 0), (52, 0), (52, 9), (40, 9)], floors=2, style="COTTAGE")
        self.assertIn(mesh, {obj.data for obj in second.objects})
        self.assertEqual(mesh.vertices[0].co.z, height)

    def test_outlines_are_fitted_to_bays(self) -> None:
        made = building.modular([(0, 0), (13.1, 0), (13.1, 8.2), (0, 8.2)], floors=1, style="VICTORIAN")
        record = json.loads(made[building.BUILDING_RECORD])
        corners = np.array(record["footprint"])
        np.testing.assert_allclose(np.ptp(corners, axis=0), (12.0, 9.0), atol=1e-5)
        np.testing.assert_allclose(corners.mean(axis=0), (6.55, 4.1), atol=1e-5)
        wide = building.modular([(0, 0), (12, 0), (12, 8), (0, 8)], floors=1, bay=4.0, style="VICTORIAN")
        self.assertEqual(json.loads(wide[building.BUILDING_RECORD])["bay"], 4.0)

    def test_what_cannot_be_built_leaves_nothing(self) -> None:
        before = everything()
        square = [(0, 0), (12, 0), (12, 9), (0, 9)]
        for given, options, message in (
                ([(0, 0), (12, 0), (6, 9)], {}, "right angles"), ([(0, 0), (1, 0), (1, 1), (0, 1)], {}, "half a bay"),
                (square, {"bay": 0.9}, "bay"), (square, {"floors": 0}, "floors"), (L_SHAPE, {"roof": "MANSARD"}, "MANSARD"),
                (square, {"style": {"start": "WALL_ONLY", "rules": {"WALL_ONLY": {"split": "X", "parts": [
                    {"size": "1r", "rule": "WALL"}]}}, "floor_height": 3.0}}, "storeys")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                _ = building.modular(given, **cast("dict[str, Any]", {"floors": 2, **options}))
        self.assertEqual(everything(), before)

    def test_all_the_pieces_side_by_side(self) -> None:
        home = building.pieces("ART_DECO")
        meshes = [obj.data for obj in home.objects]
        self.assertEqual(len(meshes), len(set(meshes)))
        self.assertTrue(all(obj.name == obj.data.name for obj in home.objects))
        count = len(bpy.data.meshes)
        made = building.modular([(0, 0), (19.2, 0), (19.2, 9.6), (0, 9.6)], floors=5, style="ART_DECO")
        self.assertEqual({obj.data.name for obj in made.objects} - {mesh.name for mesh in meshes}, {"ART_DECO roof"})
        self.assertEqual(len(bpy.data.meshes), count + 1)

    def test_interiors_see_its_windows(self) -> None:
        made = building.modular([(0, 0), (12, 0), (12, 9), (0, 9)], floors=2, style="MODERN")
        self.assertGreater(len(building.interior_cards(made, depth=2.0).data.polygons), 0)


class AddonTest(Clean):
    @override
    def setUp(self) -> None:
        super().setUp()
        self.assertIsNotNone(addon_utils.enable("agent_bridge", default_set=False))

    def test_other_settings_follow_the_style_until_you_change_them(self) -> None:
        town_of = bpy.context.scene.agent_create.town
        town_of.style = "NORDIC"
        self.assertEqual((town_of.layout, town_of.tree, town_of.floors_most), ("CROOKED", "PINE", 3))
        town_of.tree = "SAKURA"
        town_of.style = "VICTORIAN"
        self.assertEqual((town_of.layout, town_of.tree, town_of.floors_most), ("GRID", "SAKURA", 4))

    def test_your_own_are_listed_kept_and_removed(self) -> None:
        town_of = bpy.context.scene.agent_create.town
        with self.assertRaises(TypeError):
            town_of.style = "Harbour"
        made = create.make("BUILDING", {"style": "NORDIC"}, at=(0, 0, 0))
        obj = bpy.data.objects[made["object"]]
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        operators = getattr(bpy.ops, "agent_bridge")  # noqa: B009
        self.assertEqual(operators.style_save(name="Harbour"), {'FINISHED'})
        town_of.style = "Harbour"
        self.assertEqual(town_of.style, "Harbour")
        obj.agent_made.building.style = "Harbour"
        self.assertEqual((create.settings(obj)["style"], obj.agent_made.building.style), ("Harbour", "Harbour"))
        land = bpy.context.scene.agent_landscape
        land.house_style = "Harbour"
        self.assertEqual(operators.landscape_style(), {'FINISHED'})
        self.assertEqual((land.kind, land.climate, land.choose), ("COAST", "BOREAL", False))
        with tempfile.TemporaryDirectory() as there:
            path = str(Path(there) / "given.json")
            self.assertEqual(operators.style_write(style="Harbour", filepath=path), {'FINISHED'})
            self.assertEqual(operators.style_remove(style="Harbour"), {'FINISHED'})
            self.assertEqual(operators.style_take(filepath=path), {'FINISHED'})
        self.assertEqual(themes.describe("Harbour")["where"], "FOLDER")

    def test_the_tool(self) -> None:
        self.assertEqual({style["name"] for style in _mcp.styles()["styles"]}, {*building.STYLES, *themes.THEMES})
        self.assertEqual(_mcp.styles("Ash Town", style=ASH, where="FILE")["where"], "FILE")
        self.assertEqual(_mcp.styles("Ash Town")["settings"]["TOWN"]["tree"], "DEAD_TREE")
        made = create.make("BUILDING", {"style": "NORDIC"}, at=(0, 0, 0))
        self.assertEqual(_mcp.styles("Harbour", things=[made["object"]])["name"], "Harbour")
        with self.assertRaisesRegex(ValueError, "one of style and things"):
            _ = _mcp.styles("X", style=ASH, things=["Building"])


class TownTest(Clean):
    def test_several_styles_and_what_they_say(self) -> None:
        made = town((90.0, 80.0), variety=4, style=["NORDIC", {"based_on": "NORDIC", "name": "Red", "colours": {
            "wall": "#FF0000"}}], seed=2)
        self.assertEqual(json.loads(made["agent_town"])["styles"], ["NORDIC", "Red"])
        self.assertIn("AgentFacade_wall_FF0000", bpy.data.materials)

    def test_a_towns_districts_are_in_its_style(self) -> None:
        home = town((250.0, 200.0), variety=2, style="NEON_CITY", districts="CITY", seed=4)
        record = json.loads(home["agent_town"])
        styles = {each["kind"]: each["styles"] for each in record["districts"]}
        self.assertEqual(styles["HOMES"], ["NEON_CITY"])
        self.assertEqual(styles.get("TOWERS", ["NEON_CITY"]), ["NEON_CITY"])
        slots = {obj["agent_district"]: {m.name for m in obj.data.materials} for obj in home.all_objects
                 if "House" in obj.name and "agent_district" in obj}
        homes = next(each["name"] for each in record["districts"] if each["kind"] == "HOMES")
        self.assertTrue(any(name.startswith("AgentFacade_wall_") for name in slots[homes]))
        ground = min(home.objects, key=lambda obj: obj.session_uid)
        self.assertIn("AgentCity_pavement_33353C", ground.data.materials)  # its squares, as its pavements

    def test_homes_have_no_shops_in_any_style(self) -> None:
        for name in ("VICTORIAN", "MEDITERRANEAN", "NEON_CITY", "ART_DECO"):
            homely = _homely(name)
            self.assertEqual(styles.resolve(homely).name, name)
            fronts = {look: [building.facade(wide, 9.0, style=style, seed=seed)["agent_facade"]
                             for wide in (5.0, 11.0, 18.0) for seed in range(3)]
                      for look, style in (("shops", name), ("homes", homely))}
            self.assertTrue(any("SHOPFRONT" in front for front in fronts["shops"]), name)
            self.assertFalse(any("SHOPFRONT" in front for front in fronts["homes"]), name)

    def test_a_district_in_a_style_of_the_persons(self) -> None:
        _ = themes.save(ASH, "Ash Town")
        home = town((220.0, 180.0), variety=2, style="NORDIC", districts="VILLAGE", seed=4)
        homes = next(each["name"] for each in city.districts(home) if each["kind"] == "HOMES")
        self.assertEqual(city.renew(homes, style="ash town", town=home)["given"]["style"], "Ash Town")
        self.assertEqual([text.name for text in bpy.data.texts], ["Ash Town.style.json"])  # goes with the file
        red = {"based_on": "NORDIC", "name": "Red", "colours": {"wall": "#FF0000"}}
        self.assertEqual(city.renew(homes, style=red, town=home)["given"]["style"], red)
        self.assertIn("AgentFacade_wall_FF0000", bpy.data.materials)
        with self.assertRaisesRegex(ValueError, "NORDIC"):
            _ = city.renew(homes, style="NORDICK", town=home)

    def test_the_style_of_a_town_is_not_that_of_its_works(self) -> None:
        home = town((250.0, 200.0), variety=2, style="NORDIC", districts="FACTORY_TOWN", seed=4)
        works = {m.name for obj in home.all_objects if "Works" in str(obj.get("agent_district")) and "House" in obj.name
                 for m in obj.data.materials}
        self.assertIn("AgentFacade_wall", works)  # plain, as the works' own style has it
        kept = themes.capture(home, "Harbour", where="FILE")["style"]
        self.assertLessEqual({*kept["colours"]["wall"]}, {*themes.THEMES["NORDIC"]["colours"]["wall"]})


if __name__ == "__main__":
    unittest.main()
