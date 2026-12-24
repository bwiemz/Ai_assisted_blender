# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Recipes: what was run is remembered, tried on its own before it is kept, and made and changed in any scene."""

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import bpy
from agent import _mcp, _ran, image, recipes

TOP = '''# Table top
import bpy
width = 2.0  # how wide it is
colour = (0.4, 0.2, 0.1)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.95))
top = bpy.context.object
top.name = "Top"
top.scale = (width, 0.8, 0.1)
wood = bpy.data.materials.new("Wood")
wood.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*colour, 1)
top.data.materials.append(wood)
'''
LEGS = '''import bpy
width = 2.0
top = bpy.data.objects["Top"]
for i in range(4):
    x, y = (width / 2 - 0.1) * (1 if i % 2 else -1), 0.3 if i // 2 else -0.3
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, 0.45))
    leg = bpy.context.object
    leg.name, leg.scale = f"Leg {i}", (0.1, 0.1, 0.9)
    leg.data.materials.append(bpy.data.materials["Wood"])
'''
POST = "import bpy\nheight = 2.0\nbpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, height / 2))\n" \
       "bpy.context.object.scale = (0.2, 0.2, height)\nbpy.context.object.name = 'Post'\n"


class Recipes(unittest.TestCase):
    folder: tempfile.TemporaryDirectory[str]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        patch = mock.patch.dict(os.environ, {"AGENT_RECIPES": self.folder.name})
        _ = patch.start()
        self.addCleanup(patch.stop)
        _ran._kept.clear()

    def table(self, *, check: bool = False) -> dict[str, Any]:
        """Keep the table made in two steps."""
        first = _ran._last + 1
        _ran.record(TOP, 0.1)
        _ran.record(LEGS, 0.1)
        return recipes.save("Plain Table", steps=[first, first + 1], about="A table", tags=["furniture"], check=check,
                            settings={"width": {"low": 0.8, "high": 4.0}, "colour": None, "legs": {"default": 4, "low": 0, "high": 4}},
                            edits=[("range(4)", "range(legs)")])

    def names(self) -> list[str]:
        return sorted(obj.name for obj in bpy.data.objects)

    def object(self, name: str) -> bpy.types.Object:
        return bpy.data.objects[name]


class StepsTest(Recipes):
    def test_what_worked_is_remembered_and_looking_is_not(self) -> None:
        call = "import agent._mcp as _agent_mcp\nresult = {{'value': _agent_mcp.{}(**{})}}\n"
        _ran.record(TOP, 0.25)
        _ran.record(call.format("look", {"objects": ["A"]}), 0.1)
        _ran.record(call.format("create", {"kind": "ROCK", "settings": {"seed": 3}, "at": None}), 0.1)
        _ran.record(call.format("find_space", {"thing": "A", "options": {}}), 0.1)
        _ran.record(call.format("find_space", {"thing": "A", "options": {"place": True}}), 0.1)
        found = recipes.steps()
        self.assertEqual([entry["title"] for entry in found],
                         ["Table top", "result = _mcp.create(kind='ROCK', settings={'seed': 3}, at=None)",
                          "result = _mcp.find_space(thing='A', options={'place': True})"])
        self.assertEqual((found[0]["lines"], found[0]["seconds"]), (TOP.count("\n"), 0.25))
        self.assertNotIn("code", found[0])
        self.assertEqual(recipes.steps(found[0]["step"])[0]["code"], TOP)
        with self.assertRaisesRegex(ValueError, "there is no step 9999"):
            _ = recipes.steps(9999)

    def test_only_so_much_is_kept(self) -> None:
        for k in range(400):
            _ran.record(f"x = {k}", 0.0)
        self.assertEqual(len(recipes.steps()), 300)
        self.assertEqual(recipes.steps()[-1]["title"], "x = 399")
        _ran.record("y = '" + "a" * 3_900_000 + "'", 0.0)
        _ran.record("z = '" + "a" * 3_900_000 + "'", 0.0)
        self.assertEqual(len(recipes.steps()), 1)


class SaveTest(Recipes):
    def test_steps_become_a_file_with_its_settings(self) -> None:
        kept = self.table(check=True)
        self.assertEqual(kept["warnings"], [])
        self.assertEqual((kept["makes"]["objects"], kept["makes"]["size"]), (5, [2.0, 0.8, 1.0]))
        self.assertEqual(kept["settings"]["width"],
                         {"type": "FLOAT", "default": 2.0, "low": 0.8, "high": 4.0, "note": "how wide it is"})
        self.assertEqual(kept["settings"]["colour"]["type"], "COLOR")
        pixels = image.read(kept["picture"], origin="TOP")
        self.assertGreater(float((abs(pixels[..., :3] - pixels[0, 0, :3]).max(axis=-1) > 0.1).mean()), 0.1)
        found = recipes.read("plain table")
        self.assertNotIn("width = ", found["code"])
        self.assertIn("range(legs)", found["code"])
        self.assertEqual(self.names(), [])  # this file was not touched
        self.assertEqual([entry["name"] for entry in recipes.find("table")["recipes"]], ["Plain Table"])
        self.assertEqual(recipes.find("chair")["recipes"], [])
        self.assertEqual(len(recipes.find(tags=["Furniture"])["recipes"]), 1)
        with self.assertRaisesRegex(ValueError, "already"):
            _ = self.table()
        self.assertTrue(recipes.remove("Plain Table").endswith("plain_table.py"))
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])

    def test_what_does_not_stand_on_its_own_is_refused(self) -> None:
        cube = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"
        for code, message in (
                ("import bpy\nbpy.ops.object.select_all(action='SELECT')\nbpy.ops.object.delete()\n" + cube, "deletes things it did not make"),
                (cube + "for obj in bpy.data.objects:\n    obj.location.x += 1\n", "changes things it did not make"),
                ("import bpy\nbpy.data.objects['Lamp'].location.x = 3\n", r"line 2, `bpy.data.objects\['Lamp'\].*KeyError"),
                ("import bpy\nbpy.ops.wm.read_homefile(use_empty=True)\n" + cube, "opened another file"),
                ("import sys\nsys.exit()\n", "line 2, `sys.exit\\(\\)`: SystemExit"), ("x = 1\n", "makes nothing"),
                (cube + "if len(bpy.data.objects) > 2:\n    " + cube.splitlines()[1], "a second time")):
            with self.subTest(message=message), self.assertRaisesRegex(recipes.RecipeError, message):
                _ = recipes.save("Bad", code)
        self.assertEqual(recipes.find()["recipes"], [])

    def test_settings_that_do_nothing_or_fail_are_told(self) -> None:
        code = "import bpy\nn = size\nbpy.ops.mesh.primitive_cube_add(size=1 / (3 - count))\n"
        warned = recipes.save("Odd", code, settings={"size": {"default": 1.0, "low": 0.5, "high": 2.0},
                                                     "count": {"default": 1, "low": 1, "high": 3}})["warnings"]
        self.assertEqual(len(warned), 2)
        self.assertRegex(warned[0], r"size changes nothing \(tried 0.5, 2.0\)")
        self.assertRegex(warned[1], "with count=3: line 3, .*ZeroDivisionError")

    def test_code_and_settings_that_do_not_fit(self) -> None:
        for arguments, message in (
                ({"code": POST, "settings": {"heigth": 2.0}}, "heigth is nowhere in the code"),
                ({"code": POST + "height = 3 + 1\n", "settings": ["height"]}, "height is set again on line 5"),
                ({"code": POST, "settings": ["width"]}, "width needs a default"),
                ({"code": POST, "edits": [("size=2", "size=height")]}, "is not in the code"),
                ({"code": POST, "edits": [("height", "tall")]}, "in the code 3 times"),
                ({"code": POST, "settings": {"height": {"lowest": 1}}}, "lowest"),
                ({"code": POST, "settings": {"height": {"low": 3.0, "high": 4.0}}}, "at least 3"),
                ({"code": POST, "settings": {"print": 2}}, "cannot be a name"),
                ({"code": "def (", "settings": {}}, "does not read as Python"), ({"steps": [99999]}, "no step 99999"),
                ({"code": POST, "steps": [1]}, "either code, or steps"), ({}, "either code, or steps")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                _ = recipes.save("Post", check=False, **arguments)
        kept = recipes.save("Post", POST, check=False, settings=["height"], edits=[("bpy.context.object", "bpy.context.active_object", "ALL")])
        self.assertIsNone(kept["makes"])
        self.assertEqual(recipes.read("Post")["code"].count("active_object"), 2)

    def test_a_broken_file_is_told_and_does_not_hide_the_others(self) -> None:
        _ = recipes.save("Post", POST, check=False)
        broken = Path(self.folder.name) / "broken.py"
        _ = broken.write_text("RECIPE = {'name': 'Broken'}\nraise SystemExit\n", encoding="utf-8")
        found = recipes.find()
        self.assertEqual([entry["name"] for entry in found["recipes"]], ["Post"])
        self.assertIn("settings", found["unreadable"]["broken.py"])
        with self.assertRaisesRegex(recipes.RecipeError, "not a recipe"):
            _ = recipes.make("broken")

    def test_annotations_of_the_future(self) -> None:
        code = "from __future__ import annotations\nimport bpy\ndef post(size: Metres) -> Thing:\n" \
               "    bpy.ops.mesh.primitive_cube_add(size=size)\npost(size)\n"
        _ = recipes.save("Future", code, settings={"size": 1.0}, check=False)
        self.assertEqual(recipes.make("Future", {"size": 2.0})["size"], [2.0, 2.0, 2.0])


class MakeTest(Recipes):
    def test_two_in_one_scene_do_not_mix(self) -> None:
        _ = self.table()
        mesh = bpy.data.meshes.new("Theirs")
        yours = bpy.data.objects.new("Top", mesh)  # a name the recipe uses
        bpy.context.scene.collection.objects.link(yours)
        bpy.context.scene.cursor.location = (9.0, 9.0, 9.0)
        yours.select_set(True)
        bpy.context.view_layer.objects.active = yours
        one = recipes.make("Plain Table", {"width": 3.0}, at=(5, 0, 0), turned=90)
        two = recipes.make("Plain Table", at=(0, 5, 0))
        self.assertEqual((one["object"], two["object"]), ("Plain Table", "Plain Table.001"))
        self.assertEqual((one["size"], two["size"]), ([3.0, 0.8, 1.0], [2.0, 0.8, 1.0]))
        self.assertEqual((yours.name, yours.data), ("Top", mesh))
        self.assertEqual(bpy.context.scene.cursor.location[:], (9.0, 9.0, 9.0))
        self.assertEqual((bpy.context.view_layer.objects.active, bpy.context.selected_objects), (yours, [yours]))
        first = recipes.parts_of(self.object(one["object"]))
        self.assertEqual([part.name for part in first], ["Plain Table", "Leg 0", "Leg 1", "Leg 2", "Leg 3", "Top.001"])
        corner = self.object("Leg 1").matrix_world.translation
        self.assertAlmostEqual(corner.x, 5.3, places=4)  # turned a quarter
        self.assertAlmostEqual(corner.y, 1.4, places=4)
        self.assertEqual([m.name for m in bpy.data.materials if m.name.startswith("Wood")], ["Wood"])  # shared
        self.assertEqual(recipes.made_of(self.object("Leg 1")), self.object("Plain Table"))
        self.assertIsNone(recipes.made_of(yours))

    def test_change_in_place(self) -> None:
        _ = self.table()
        made = self.object(recipes.make("Plain Table", at=(5, 0, 0), turned=30)["object"])
        made.name = "Dining Table"
        cup = bpy.data.objects.new("Cup", None)
        home = bpy.data.collections.new("Kitchen")
        bpy.context.scene.collection.children.link(home)
        bpy.context.scene.collection.objects.link(cup)
        cup.parent = self.object("Top")
        for part in recipes.parts_of(made):
            home.objects.link(part)
            bpy.context.scene.collection.objects.unlink(part)
        made.location.z = 0.5
        bpy.context.view_layer.update()
        told = recipes.change(self.object("Leg 2"), {"width": 1.0, "legs": 3})
        self.assertEqual((told["object"], told["settings"]["width"], told["settings"]["legs"]), ("Dining Table", 1.0, 3))
        self.assertEqual(self.names(), ["Cup", "Dining Table", "Leg 0", "Leg 1", "Leg 2", "Top"])
        made = self.object("Dining Table")
        self.assertEqual(tuple(round(v, 4) for v in made.matrix_world.translation), (5.0, 0.0, 0.5))
        self.assertAlmostEqual(made.matrix_world.to_euler().z, 0.5236, places=3)
        self.assertEqual(cup.parent, self.object("Top"))
        self.assertEqual(sorted(obj.name for obj in home.objects), ["Dining Table", "Leg 0", "Leg 1", "Leg 2", "Top"])
        self.assertEqual([obj.name for obj in bpy.context.scene.collection.objects], ["Cup"])
        self.assertEqual(len(bpy.data.meshes), 4)
        self.assertEqual(recipes.settings(made)["colour"], [0.4, 0.2, 0.1])

    def test_work_by_hand_is_not_lost_unasked(self) -> None:
        _ = self.table()
        made = self.object(recipes.make("Plain Table")["object"])
        self.assertEqual(recipes.edited(made), [])
        made.location.x += 3.0
        self.object("Top").hide_viewport = True
        self.assertEqual(recipes.edited(made), [])
        self.object("Leg 0").data.vertices[0].co.x += 0.2
        self.object("Leg 1").location.x += 0.2
        self.object("Top").data.materials[0] = bpy.data.materials.new("Marble")
        self.assertEqual(sorted(recipes.edited(made)), ["Leg 0", "Leg 1", "Top"])
        bpy.data.objects.remove(self.object("Leg 3"))
        self.assertIn("1 taken away", recipes.edited(made))
        with self.assertRaisesRegex(ValueError, "worked on by hand"):
            _ = recipes.change(made, {"width": 3.0})
        self.assertEqual(recipes.change(made, {"width": 3.0}, force=True)["objects"], 5)
        self.assertEqual(recipes.edited(self.object("Plain Table")), [])

    def test_one_object_is_the_thing_itself(self) -> None:
        _ = recipes.save("Post", POST, check=False, settings={"height": {"low": 1.0, "high": 5.0, "note": "In metres"}})
        told = recipes.make("Post", {"height": 3.0}, at=(1, 2, 0))
        self.assertEqual((told["object"], told["objects"], told["size"]), ("Post", 1, [0.2, 0.2, 3.0]))
        post = self.object("Post")
        self.assertEqual(tuple(round(v, 4) for v in post.location), (1.0, 2.0, 1.5))
        held = post.id_properties_ui("recipe_height").as_dict()
        self.assertEqual((post["recipe_height"], held["min"], held["max"], held["description"]), (3.0, 1.0, 5.0, "In metres"))
        self.assertEqual(recipes.change(post, {"height": 1.0})["size"], [0.2, 0.2, 1.0])
        self.assertEqual(tuple(round(v, 4) for v in self.object("Post").location), (1.0, 2.0, 0.5))

    def test_a_recipe_that_works_on_an_object(self) -> None:
        wall = bpy.data.objects.new("Wall", bpy.data.meshes.new("Wall"))
        wall.data.from_pydata([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [], [(0, 1, 2, 3)])
        bpy.context.scene.collection.objects.link(wall)
        bpy.context.view_layer.update()
        code = "import bpy\nbpy.ops.mesh.primitive_plane_add(size=size, location=wall.matrix_world @ wall.data.vertices[2].co)\n"
        kept = recipes.save("Sign", code, settings={"size": 0.5, "wall": {"type": "OBJECT", "example": "Wall"}})
        self.assertEqual((kept["warnings"], kept["makes"]["objects"]), ([], 1))
        with self.assertRaisesRegex(ValueError, "wall must be an object"):
            _ = recipes.make("Sign")
        made = self.object(recipes.make("Sign", {"wall": "Wall"})["object"])
        wall.name = "North Wall"
        wall.location.x = 2.0
        bpy.context.view_layer.update()
        self.assertEqual(recipes.settings(made)["wall"], "North Wall")
        told = recipes.change(made, {"size": 1.0})
        self.assertEqual((told["settings"]["wall"], told["size"][0]), ("North Wall", 1.0))
        dent = recipes.save("Dent", "wall.modifiers.new('Bevel', 'BEVEL').width = width\n", check=False,
                            settings={"width": 0.1, "wall": {"type": "OBJECT"}})
        self.assertEqual(recipes.make(dent["name"], {"wall": wall})["object"], None)
        self.assertEqual(len(wall.modifiers), 1)

    def test_a_failure_leaves_the_file_as_it_was(self) -> None:
        _ = recipes.save("Half", "import bpy\nbpy.ops.mesh.primitive_cube_add()\nx = 1 / (count - 3)\n", check=False,
                         settings={"count": {"default": 1, "low": 1, "high": 5}})
        made = recipes.make("Half")["object"]
        for call in (lambda: recipes.make("Half", {"count": 3}), lambda: recipes.change(self.object(made), {"count": 3})):
            with self.assertRaisesRegex(recipes.RecipeError, "Half: line 3, `x = .*ZeroDivisionError"):
                _ = call()
            self.assertEqual(self.names(), ["Cube"])
        self.assertEqual(recipes.settings(self.object(made)), {"count": 1})
        with self.assertRaisesRegex(ValueError, "at most 5"):
            _ = recipes.make("Half", {"count": 6})
        with self.assertRaisesRegex(ValueError, "count"):
            _ = recipes.make("Half", {"cuont": 2})
        with self.assertRaisesRegex(ValueError, "Half"):
            _ = recipes.make("Halv")
        _ = recipes.remove("Half")
        with self.assertRaisesRegex(ValueError, "no recipe named 'Half'"):
            _ = recipes.change(self.object(made))

    def test_what_agent_create_makes(self) -> None:
        code = "from agent import _mcp\n\nresult = _mcp.create(kind='STAIRS', settings={'height': height})\n"
        kept = recipes.save("Steps", code, settings={"height": {"default": 3.0, "low": 2.0, "high": 5.0}})
        self.assertEqual(kept["warnings"], [])
        self.assertAlmostEqual(recipes.make("Steps", {"height": 4.0})["size"][2], 4.0, delta=0.3)


class ToolsTest(Recipes):
    def test_the_agents_tools(self) -> None:
        _ran.record(POST, 0.1)
        step = _mcp.recipes(steps=True)["steps"][-1]["step"]
        self.assertEqual(_mcp.recipes(step=step)["steps"][0]["code"], POST)
        self.assertEqual(_mcp.recipe_save("Post", {"steps": [step], "settings": {"height": None}, "check": False})["name"], "Post")
        self.assertEqual(_mcp.recipes(query="post")["recipes"][0]["settings"], {"height": 2.0})
        self.assertIn("height / 2", _mcp.recipes("Post")["code"])
        self.assertEqual(_mcp.recipe_make("Post", at=[1, 0, 0])["object"], "Post")
        self.assertEqual(_mcp.recipe_make(object_name="Post", settings={"height": 1.0})["size"][2], 1.0)
        for arguments in ({}, {"name": "Post", "object_name": "Post"}, {"object_name": "Post", "at": [0, 0, 0]}):
            with self.assertRaises(ValueError):
                _ = _mcp.recipe_make(**arguments)


if __name__ == "__main__":
    unittest.main()
