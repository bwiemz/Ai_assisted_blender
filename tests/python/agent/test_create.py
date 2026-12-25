# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# The add-on's operators and properties are not in the stubs:
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportOptionalSubscript=false
# pyright: reportArgumentType=false, reportOperatorIssue=false, reportReturnType=false, reportCallIssue=false

"""
``agent.create``: every kind made and changed in place, what a person did to it kept, nothing left
over; and the Create panel's sliders, buttons and menu.
"""

import json
import unittest
from typing import Any, override

import addon_utils
import bpy
import numpy as np
from agent import (
    _mcp,
    building,
    city,
    create,
    garment,
    geology,
    interior,
    landmarks,
    themes,
)
from agent._things import DISTRICTS, THINGS
from agent.landscape import plants

#: Settings that make each kind quick, and one change to it.
QUICK: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "TOWN": ({"length": 90.0, "depth": 80.0, "variety": 3}, {"style": "MODERN"}),
    "BUILDING": ({"floors": 2}, {"floors": 4, "roof": "GABLE"}),
    "MODULAR_BUILDING": ({"floors": 2}, {"floors": 3, "roof": "GABLE"}),
    "BUILDING_KIT": ({"style": "COTTAGE"}, {"style": "GOTHIC"}),
    "LANDMARK": ({"kind": "OBELISK"}, {"size": 2.0}),
    "ROOF": ({}, {"kind": "GABLE", "width": 7.0}),
    "STAIRS": ({}, {"kind": "SPIRAL"}),
    "ARCH": ({}, {"kind": "POINTED"}),
    "TREE": ({"kind": "CACTUS"}, {"kind": "CRYSTAL"}),
    "ROCK": ({}, {"seed": 3}),
    "FORMATION": ({"kind": "MUSHROOM_ROCK", "detail": 0.3}, {"kind": "COLUMNS", "size": 0.5}),
    "RAILING": ({}, {"height": 1.4}),
    "BRIDGE": ({}, {"width": 5.0}),
    "TRACK": ({}, {"gauge": 1.0}),
    "TUBE": ({}, {"radius": 0.2}),
    "ROOM": ({"kind": "BATHROOM"}, {"style": "RUSTIC"}),
    "HOME": ({"bedrooms": 1, "width": 8.0, "depth": 7.0}, {"bedrooms": 2, "width": 11.0}),
    "FURNITURE": ({"kind": "TABLE_LAMP"}, {"kind": "ARMCHAIR"}),
}


def blocks() -> dict[str, set[str]]:
    """What is in the file, by type."""
    kinds = ("objects", "collections", "meshes", "curves", "materials", "lights", "images", "node_groups", "hair_curves")
    return {kind: {block.name for block in getattr(bpy.data, kind)} for kind in kinds}


def get(made: dict[str, Any]) -> bpy.types.Object:
    return bpy.data.objects[made["object"]]


def nudge(obj: bpy.types.Object) -> None:
    """Edit a mesh by hand."""
    obj.data.vertices[0].co.x += 0.3
    obj.data.update()


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)


class TableTest(unittest.TestCase):
    def test_the_written_out_choices_are_the_builders_own(self) -> None:
        # The table is read as Blender starts, without the builders, so their names are written out in it.
        choices = {kind: {s.key: set(s.choices) for s in thing.settings} for kind, thing in THINGS.items()}
        styles = {*building.STYLES, *themes.THEMES}
        for kind in ("BUILDING", "MODULAR_BUILDING", "BUILDING_KIT"):
            self.assertEqual(choices[kind]["style"], styles)
        self.assertEqual(choices["LANDMARK"]["kind"], set(landmarks.KINDS))
        self.assertEqual(choices["TOWN"]["style"], {"MIXED", *styles})
        self.assertEqual(choices["TOWN"]["layout"], set(city.TOWN_LAYOUTS))
        self.assertEqual(choices["TOWN"]["districts"], {"NONE", *city.PLANS})
        self.assertEqual(DISTRICTS, tuple(city.DISTRICTS))
        self.assertEqual(choices["FORMATION"]["kind"], set(geology.KINDS))
        self.assertEqual(choices["FORMATION"]["stone"], {"AUTO", *geology.STONES, "LAND"})
        self.assertEqual(choices["TOWN"]["tree"], {"NONE", *plants.TREES})
        self.assertEqual(choices["BUILDING"]["roof"], set(building.ROOF_KINDS))
        self.assertEqual(choices["ROOF"]["kind"], {"PAGODA", *building.ROOF_KINDS} - {"FLAT"})
        self.assertEqual(choices["TREE"]["kind"], set(plants.KINDS) - {"BOULDER"})
        self.assertEqual(choices["GARMENT"]["fabric"], set(garment.FABRICS))
        self.assertEqual(choices["ROOM"]["kind"], set(interior.ROOMS))
        self.assertEqual(choices["ROOM"]["style"], {"AUTO", *interior.STYLES})
        self.assertEqual(choices["HOME"]["style"], set(interior.STYLES))
        self.assertEqual(choices["FURNITURE"]["kind"], set(interior.PIECES))
        self.assertEqual(choices["FURNITURE"]["style"], set(interior.STYLES))

    def test_settings_are_whole(self) -> None:
        icons = set(bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items.keys())
        for kind, thing in THINGS.items():
            self.assertIn(thing.icon, icons, kind)
            keys = [setting.key for setting in thing.settings]
            self.assertEqual(len(keys), len(set(keys)), kind)
            for setting in thing.settings:
                with self.subTest(kind=kind, setting=setting.key):
                    self.assertEqual(create.checked(kind, setting, setting.default), setting.default)
                    self.assertLessEqual(set(setting.only), set(keys))
                    if isinstance(setting.default, int | float) and not isinstance(setting.default, bool):
                        assert setting.low is not None and setting.high is not None
                        self.assertLessEqual(setting.low, setting.default)
                        self.assertLessEqual(setting.default, setting.reach or setting.high)

    def test_describe_can_be_sent(self) -> None:
        told = json.loads(json.dumps(create.describe()))
        self.assertEqual(set(told), set(THINGS))
        self.assertEqual(told["HAIR"]["needs"], "CHARACTER")
        self.assertEqual(set(create.describe("ROCK")), {"ROCK"})
        with self.assertRaisesRegex(ValueError, "TOWN"):
            _ = create.describe("TWON")


class MakeTest(Clean):
    def test_every_quick_kind_is_made_and_changed_in_place(self) -> None:
        self.assertEqual(set(QUICK) | {"CHARACTER", "ANIMAL", "HAIR", "GARMENT"}, set(THINGS))
        for kind, (given, other) in QUICK.items():
            with self.subTest(kind=kind):
                _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
                made = create.make(kind, given, at=(4.0, 5.0, 0.5), name="Mine")
                obj = get(made)
                self.assertEqual(obj.name, "Mine")
                self.assertFalse(create.edited(obj))
                self.assertGreater(len(obj.data.polygons), 0)
                if THINGS[kind].needs:
                    self.assertEqual(made["on"], "Mine Path")
                else:
                    np.testing.assert_allclose(obj.matrix_world.translation, (4.0, 5.0, 0.5), atol=1e-6)
                before, mark = blocks(), create._mark(obj)
                place = obj.matrix_world.copy()
                again = create.change(obj, other)
                self.assertEqual(get(again), obj)
                self.assertEqual(again["settings"], {**made["settings"], **other})
                self.assertEqual(create.settings(obj), again["settings"])
                np.testing.assert_allclose(obj.matrix_world, place, atol=1e-6)
                if kind in {"ROOM", "HOME", "FURNITURE", "MODULAR_BUILDING", "BUILDING_KIT"}:  # other things are in it: those, and nothing of the last
                    self.assertEqual(set(bpy.data.objects), set(create.pieces_of(obj)))
                    self.assertTrue(all(mesh.users for mesh in [*bpy.data.meshes, *bpy.data.lights]))
                elif kind != "TOWN":  # its ground may stay the same
                    self.assertNotEqual(create._mark(obj), mark)
                    self.assertEqual({k: len(v) for k, v in blocks().items() if k != "materials"},
                                     {k: len(v) for k, v in before.items() if k != "materials"})
                self.assertFalse(create.edited(obj))

    def test_a_thing_stays_yours(self) -> None:
        obj = get(create.make("BUILDING", {"floors": 2}, at=(0, 0, 0)))
        obj.location, obj.rotation_euler.z = (3, 2, 1), 0.5
        obj.name = "The Mill"
        _ = obj.modifiers.new("Mine", 'BEVEL')
        paint = bpy.data.materials.new("My Paint")
        obj.data.materials[0] = paint
        child = bpy.data.objects.new("Sign", None)
        bpy.context.collection.objects.link(child)
        child.parent = obj
        bpy.context.view_layer.update()
        self.assertFalse(create.edited(obj))
        made = create.change(obj, {"floors": 3})
        self.assertEqual(made["object"], "The Mill")
        self.assertEqual([m.name for m in obj.modifiers], ["Mine"])
        self.assertEqual(obj.data.materials[0], paint)
        self.assertEqual(child.parent, obj)
        np.testing.assert_allclose(obj.location, (3, 2, 1))
        self.assertAlmostEqual(obj.rotation_euler.z, 0.5)

    def test_edits_by_hand_are_not_thrown_away(self) -> None:
        obj = get(create.make("ROCK", at=(0, 0, 0)))
        nudge(obj)
        self.assertTrue(create.edited(obj))
        mark = create._mark(obj)
        with self.assertRaisesRegex(ValueError, "edited by hand"):
            _ = create.change(obj, {"seed": 2})
        self.assertEqual(create._mark(obj), mark)
        self.assertEqual(create.settings(obj)["seed"], 0)
        _ = create.change(obj, {"seed": 2}, force=True)
        self.assertFalse(create.edited(obj))

    def test_a_refused_change_leaves_it_as_it_was(self) -> None:
        obj = get(create.make("BUILDING", {"shape": "L", "floors": 2}, at=(0, 0, 0)))
        before, mark = blocks(), create._mark(obj)
        with self.assertRaises(ValueError):
            _ = create.change(obj, {"roof": "MANSARD"})  # only on a rectangle
        self.assertEqual((blocks(), create._mark(obj)), (before, mark))
        self.assertEqual(create.settings(obj)["roof"], "HIP")

    def test_things_are_named_as_they_are_returned(self) -> None:
        house = create.make("BUILDING", {"floors": 2}, at=(0, 0, 0))
        self.assertEqual(create.change(house["object"], {"floors": 3})["settings"]["floors"], 3)
        self.assertEqual(create.settings(house["object"])["floors"], 3)
        self.assertEqual([obj.name for obj in create.pieces_of(house["object"])], [house["object"]])
        path = bpy.data.objects.new("Path", bpy.data.curves.new("Path", 'CURVE'))
        path.data.splines.new('POLY').points.add(1)
        path.data.splines[0].points[1].co = (4.0, 0.0, 0.0, 1.0)
        bpy.context.scene.collection.objects.link(path)
        self.assertEqual(create.make("RAILING", on="Path")["on"], "Path")
        for call in (lambda: create.change("Gone"), lambda: create.make("RAILING", on="Gone")):
            with self.assertRaisesRegex(ValueError, "no object 'Gone'"):
                _ = call()

    def test_what_is_wrong_is_said(self) -> None:
        for kind, given, message in (("BUILDING", {"flors": 3}, "floors"), ("BUILDING", {"floors": 0}, "floors"),
                                     ("BUILDING", {"style": "GOTIC"}, "GOTHIC"), ("BILDING", {}, "BUILDING"),
                                     ("HAIR", {}, "character")):
            with self.subTest(kind=kind, given=given), self.assertRaisesRegex(ValueError, message):
                _ = create.make(kind, given, at=(0, 0, 0))
        with self.assertRaisesRegex(TypeError, "floors"):
            _ = create.make("BUILDING", {"floors": "3"}, at=(0, 0, 0))
        with self.assertRaisesRegex(ValueError, "leave it out"):
            _ = create.make("ROCK", on=bpy.data.objects.new("Any", None))
        cube = bpy.data.objects.new("Cube", bpy.data.meshes.new("Cube"))
        bpy.context.collection.objects.link(cube)
        with self.assertRaisesRegex(ValueError, "not made by"):
            _ = create.change(cube)
        with self.assertRaisesRegex(ValueError, "follows a curve"):
            _ = create.make("TUBE", on=cube)
        self.assertEqual({o.name for o in bpy.data.objects}, {"Any", "Cube"})

    def test_it_follows_its_curve_again(self) -> None:
        made = create.make("TUBE", at=(0, 0, 0))
        obj, path = get(made), bpy.data.objects[made["on"]]
        long = obj.dimensions.x
        path.data.splines[0].bezier_points[-1].co.x += 5.0
        path.data.update_tag()
        bpy.context.view_layer.update()
        self.assertFalse(create.edited(obj))
        _ = create.change(obj)
        self.assertGreater(obj.dimensions.x, long + 4.0)
        bpy.data.objects.remove(path)
        with self.assertRaisesRegex(ValueError, "gone"):
            _ = create.change(obj)


class TownTest(Clean):
    def test_a_town_is_one_thing(self) -> None:
        made = create.make("TOWN", QUICK["TOWN"][0], at=(10, 0, 0))
        obj = get(made)
        pieces = create.pieces_of(obj)
        self.assertEqual((pieces[0], len(pieces)), (obj, made["objects"]))
        self.assertGreater(len(pieces), 8)
        house = next(piece for piece in pieces if "House" in piece.name)
        self.assertEqual(create.thing_of(house), obj)
        self.assertFalse(create.edited(obj))

        # Moved whole it is not edited, and is made again where it stands.
        for piece in pieces:
            piece.location.x += 100.0
        bpy.context.view_layer.update()
        self.assertFalse(create.edited(obj))
        names = {c.name for c in bpy.data.collections}
        made = create.change(house, {"greenery": 1.0})
        self.assertEqual({c.name for c in bpy.data.collections}, names)
        pieces = create.pieces_of(obj)
        self.assertEqual(len(pieces), made["objects"])
        middle = np.mean([piece.matrix_world.translation for piece in pieces], axis=0)
        self.assertAlmostEqual(middle[0], 110.0, delta=15.0)
        self.assertFalse([mesh.name for mesh in bpy.data.meshes if mesh.users == 0])

        # One house moved is.
        next(piece for piece in pieces if "House" in piece.name).location.y += 1.0
        bpy.context.view_layer.update()
        self.assertTrue(create.edited(obj))
        with self.assertRaisesRegex(ValueError, "edited by hand"):
            _ = create.change(obj, {"seed": 1})


class CharacterTest(Clean):
    def test_a_character_with_hair_and_clothes(self) -> None:
        with self.assertRaisesRegex(ValueError, "make one first"):
            _ = create.make("GARMENT")
        body = get(create.make("CHARACTER", at=(2, 0, 0)))
        rig = body.parent
        self.assertEqual(create.thing_of(rig), body)
        np.testing.assert_allclose(body.matrix_world.translation, (2, 0, 0), atol=1e-5)
        with self.assertRaisesRegex(ValueError, "shape keys"):
            _ = create.change(body)

        hair = get(create.make("HAIR", {"length": 0.3}, on=rig))
        hair.name = "Her Hair"
        curls = len(hair.data.polygons)
        made = create.change(hair, {"locks": 40})
        self.assertEqual((made["object"], made["on"]), ("Her Hair", body.name))
        self.assertNotEqual(len(hair.data.polygons), curls)

        # Made on the hair, it goes on the character under it.
        skirt = get(create.make("GARMENT", {"kind": "SKIRT"}, on=hair))
        self.assertEqual(create.settings(skirt)["kind"], "SKIRT")
        body = bpy.data.objects["Character"]  # draping may have loaded the file again
        co = np.array([skirt.matrix_world @ v.co for v in skirt.data.vertices])
        self.assertLess(abs(co[:, 0].mean() - 2.0), 0.1)
        long = np.ptp(co[:, 2])
        made = create.change(skirt, {"length": 1.4})
        skirt = get(made)
        self.assertEqual(made["on"], body.name)
        co = np.array([skirt.matrix_world @ v.co for v in skirt.data.vertices])
        self.assertGreater(np.ptp(co[:, 2]), 1.15 * long)


class PanelTest(Clean):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_a_slider_makes_it_again(self) -> None:
        given = bpy.context.scene.agent_create
        given.building.floors, given.building.style = 3, "GOTHIC"
        self.assertEqual(bpy.ops.agent_bridge.create(kind="BUILDING"), {'FINISHED'})
        obj = bpy.context.object
        self.assertEqual((obj.name, create.settings(obj)["floors"]), ("Building", 3))
        sliders = obj.agent_made.building
        self.assertEqual((sliders.floors, sliders.style), (3, "GOTHIC"))
        tall = obj.dimensions.z
        for key, value in (("floors", 5), ("style", "MODERN"), ("width", 9.3)):
            setattr(sliders, key, value)
            if "agent_create_draft" in obj:  # a slow computer: it waits for Update
                self.assertEqual(bpy.ops.agent_bridge.create_update(), {'FINISHED'})
            self.assertEqual(create.settings(obj)[key], value)
        self.assertGreater(obj.dimensions.z, tall)

    def test_a_slow_thing_waits_for_update(self) -> None:
        given = bpy.context.scene.agent_create.town
        given.length, given.depth, given.variety = 90.0, 80.0, 3
        self.assertEqual(bpy.ops.agent_bridge.create(kind="TOWN"), {'FINISHED'})
        obj = bpy.context.object
        sliders = obj.agent_made.town
        sliders.style, sliders.seed = "GOTHIC", 7
        self.assertEqual((sliders.style, sliders.seed), ("GOTHIC", 7))
        self.assertEqual(create.settings(obj)["seed"], 0)
        self.assertEqual(bpy.ops.agent_bridge.create_discard(), {'FINISHED'})
        self.assertEqual(sliders.seed, 0)
        sliders.seed = 7
        self.assertEqual(bpy.ops.agent_bridge.create_update(), {'FINISHED'})
        self.assertEqual(create.settings(obj)["seed"], 7)
        self.assertNotIn("agent_create_draft", obj)
        self.assertEqual(bpy.ops.agent_bridge.create_select(), {'FINISHED'})
        self.assertEqual(len(bpy.context.selected_objects), len(create.pieces_of(obj)))

    def test_an_edited_thing_waits_and_a_refusal_is_told(self) -> None:
        self.assertEqual(bpy.ops.agent_bridge.create(kind="ROCK"), {'FINISHED'})
        obj = bpy.context.object
        nudge(obj)
        obj.agent_made.rock.seed = 9
        self.assertEqual(create.settings(obj)["seed"], 0)
        with self.assertRaisesRegex(RuntimeError, "edited by hand"):
            _ = bpy.ops.agent_bridge.create_update()
        self.assertEqual(bpy.ops.agent_bridge.create_update(force=True), {'FINISHED'})
        self.assertEqual(create.settings(obj)["seed"], 9)
        self.assertEqual(bpy.ops.agent_bridge.create_seed(of_thing=True), {'FINISHED'})
        self.assertNotEqual(create.settings(obj)["seed"], 9)

        self.assertEqual(bpy.ops.agent_bridge.create(kind="BUILDING"), {'FINISHED'})
        obj = bpy.context.object
        obj.agent_made.building.shape = "L"
        obj.agent_made.building.roof = "MANSARD"
        if "agent_create_draft" in obj:
            with self.assertRaisesRegex(RuntimeError, r"(?i)mansard|rectang"):
                _ = bpy.ops.agent_bridge.create_update()
        self.assertEqual(create.settings(obj)["roof"], "HIP")

    def test_it_goes_on_what_is_selected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "character"):
            _ = bpy.ops.agent_bridge.create(kind="HAIR")
        self.assertEqual(bpy.ops.agent_bridge.create(kind="TUBE"), {'FINISHED'})
        path = bpy.data.objects["Pipe Path"]
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        path.select_set(True)
        bpy.context.view_layer.objects.active = path
        self.assertEqual(bpy.ops.agent_bridge.create(kind="RAILING"), {'FINISHED'})
        self.assertEqual(bpy.context.object["agent_create_on"], path)
        self.assertEqual(len([o for o in bpy.data.objects if o.type == 'CURVE']), 1)

    def test_every_setting_has_a_property(self) -> None:
        given = bpy.context.scene.agent_create
        for kind, thing in THINGS.items():
            group = getattr(given, kind.lower())
            for setting in thing.settings:
                value = getattr(group, setting.key)
                with self.subTest(kind=kind, setting=setting.key):
                    if isinstance(setting.default, tuple):
                        np.testing.assert_allclose(value, setting.default, atol=1e-6)
                    elif isinstance(setting.default, float):
                        self.assertAlmostEqual(value, setting.default, places=5)
                    else:
                        self.assertEqual(value, setting.default)


class McpTest(Clean):
    def test_list_make_change(self) -> None:
        self.assertEqual(set(_mcp.create()), set(THINGS))
        made = json.loads(json.dumps(_mcp.create("ROCK", settings={"seed": 2}, at=[1, 2, 3], name="Stone")))
        self.assertEqual((made["object"], made["settings"]["seed"]), ("Stone", 2))
        made = _mcp.create(object_name="Stone", settings={"kind": "CLIFF"})
        self.assertEqual((made["object"], made["settings"]["seed"], made["settings"]["kind"]), ("Stone", 2, "CLIFF"))
        path = _mcp.create("TUBE", at=[0, 0, 0])["on"]
        self.assertEqual(_mcp.create("RAILING", on=path)["on"], path)
        with self.assertRaisesRegex(ValueError, "Stone"):
            _ = _mcp.create(object_name=path)
        with self.assertRaisesRegex(ValueError, "leave out"):
            _ = _mcp.create("ROCK", object_name="Stone")
        with self.assertRaisesRegex(ValueError, "give a kind"):
            _ = _mcp.create(settings={"seed": 1})


if __name__ == "__main__":
    unittest.main()
