# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Replacing or removing a landscape takes away that one and what it made, and nothing else: not another
landscape Blender numbered, not one with ground sculpted by hand, not a person's object or collection,
whatever they are called.
"""

import tempfile
import unittest
from pathlib import Path
from typing import Any, override

import addon_utils
import bpy
from agent import landscape
from agent.landscape import sky
from agent.landscape._make import LANDSCAPE, PARTS

SMALL: dict[str, Any] = {"size": 200, "detail": "LOW", "density": 0.2, "rivers": 1, "lakes": 0, "waterfalls": 0, "erosion": 0.0}


def build(**settings: Any) -> bpy.types.Collection:
    return bpy.data.collections[landscape.build("HILLS", **{**SMALL, **settings})["collection"]]


def lands() -> list[str]:
    return sorted(c.name for c in bpy.data.collections if LANDSCAPE in c)


def terrain(home: bpy.types.Collection) -> bpy.types.Object:
    return next(obj for obj in home.all_objects if "agent_field" in obj)


def water(home: bpy.types.Collection) -> bpy.types.Object:
    return next(obj for obj in home.all_objects if "Water" in obj.name)


def seed(home: bpy.types.Collection) -> int:
    return int(landscape.settings_of(home)["seed"])


def sculpt(home: bpy.types.Collection) -> float:
    mesh = terrain(home).data
    assert isinstance(mesh, bpy.types.Mesh)
    mesh.vertices[100].co.z += 7.0
    return mesh.vertices[100].co.z


def height(home: bpy.types.Collection) -> float:
    mesh = terrain(home).data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh.vertices[100].co.z


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)


class SiblingsTest(Clean):
    """Several landscapes of a name, which Blender numbers."""

    def test_replace_takes_the_one_of_the_very_name(self) -> None:
        for i in range(3):
            _ = build(seed=i)
        self.assertEqual(lands(), ["Landscape", "Landscape.001", "Landscape.002"])
        others = {name: set(bpy.data.collections[name].all_objects) for name in ("Landscape.001", "Landscape.002")}
        new = build(seed=9, replace=True)
        self.assertEqual(new.name, "Landscape")
        self.assertEqual(lands(), ["Landscape", "Landscape.001", "Landscape.002"])
        self.assertEqual([seed(bpy.data.collections[name]) for name in lands()], [9, 1, 2])
        for name, objects in others.items():
            self.assertEqual(set(bpy.data.collections[name].all_objects), objects)

    def test_change_a_numbered_one_in_its_place(self) -> None:
        for i in range(3):
            _ = build(seed=i)
        made = landscape.change("Landscape.001", seed=9)
        self.assertEqual(made["collection"], "Landscape.001")
        self.assertEqual([seed(bpy.data.collections[name]) for name in lands()], [0, 9, 2])
        _ = landscape.change(made["terrain"], seed=8)
        self.assertEqual([seed(bpy.data.collections[name]) for name in lands()], [0, 8, 2])

    def test_a_sculpted_sibling_is_left_alone(self) -> None:
        first, second = build(seed=0), build(seed=1)
        z = sculpt(second)
        _ = landscape.change(first, seed=5)
        self.assertEqual(lands(), ["Landscape", "Landscape.001"])
        self.assertEqual(height(second), z)
        self.assertTrue(landscape.sculpted(second))

    def test_the_one_to_replace_is_named_or_not_guessed(self) -> None:
        mine = bpy.data.collections.new("Landscape")  # a person's, so landscapes get numbers
        self.assertEqual(build(seed=0).name, "Landscape.001")
        self.assertEqual(build(seed=1, replace=True).name, "Landscape.001")  # the only one
        _ = build(seed=2)
        before = set(bpy.data.objects)
        with self.assertRaisesRegex(ValueError, "which landscape"):
            _ = build(seed=3, replace=True)
        self.assertEqual(set(bpy.data.objects), before)
        _ = build(seed=3, replace="Landscape.002")
        self.assertEqual([seed(bpy.data.collections[name]) for name in lands()], [1, 3])
        self.assertEqual(bpy.data.collections["Landscape"], mine)

    def test_a_renamed_one_is_no_longer_of_that_name(self) -> None:
        kept = build(seed=0)
        kept.name = "North Vale"
        _ = build(seed=1, replace=True)
        self.assertEqual(lands(), ["Landscape", "North Vale"])
        made = landscape.change("North Vale", seed=4)
        self.assertEqual((made["collection"], made["terrain"]), ("North Vale", "North Vale Terrain"))
        # A name of its own that ends as Blender's numbers do.
        _ = build(seed=5, name="Zone.001")
        self.assertEqual(landscape.change("Zone.001", seed=6)["collection"], "Zone.001")
        self.assertIsNone(landscape.replaced("Zone"))

    def test_replaced_where_it_was(self) -> None:
        world = bpy.data.collections.new("World")
        bpy.context.scene.collection.children.link(world)
        home = build(seed=0)
        world.children.link(home)
        bpy.context.scene.collection.children.unlink(home)
        _ = landscape.change(seed=1)
        self.assertEqual([c.name for c in world.children], ["Landscape"])
        self.assertNotIn("Landscape", bpy.context.scene.collection.children)


class EditsTest(Clean):
    def test_build_does_not_undo_sculpting_unasked(self) -> None:
        home = build(seed=0)
        z = sculpt(home)
        before = set(bpy.data.objects)
        for replace in (True, "Landscape", home):
            with self.subTest(replace=str(replace)), self.assertRaisesRegex(ValueError, "discard_edits"):
                _ = build(seed=1, replace=replace)
        self.assertEqual((set(bpy.data.objects), height(home)), (before, z))
        self.assertEqual(seed(build(seed=1, replace=True, discard_edits=True)), 1)
        self.assertEqual(lands(), ["Landscape"])

    def test_the_ground_is_known_whatever_it_is_called(self) -> None:
        home = build(seed=0)
        ground = terrain(home)
        name, ground.name = ground.name, "My Ground"
        home.objects.link(bpy.data.objects.new(name, bpy.data.meshes.new(name)))
        self.assertFalse(landscape.sculpted(home))
        _ = sculpt(home)
        with self.assertRaisesRegex(ValueError, "discard_edits"):
            _ = landscape.change(seed=1)

    def test_edits_still_in_edit_mode_count(self) -> None:
        import bmesh

        home = build(seed=0)
        bpy.context.view_layer.objects.active = terrain(home)
        _ = bpy.ops.object.mode_set(mode='EDIT')
        mesh = terrain(home).data
        assert isinstance(mesh, bpy.types.Mesh)
        edited = bmesh.from_edit_mesh(mesh)
        edited.verts.ensure_lookup_table()
        edited.verts[100].co.z += 4.0
        self.assertTrue(landscape.sculpted(home))
        _ = bpy.ops.object.mode_set(mode='OBJECT')


class OwnTest(Clean):
    """What a person has in a landscape's collection."""

    def test_a_persons_object_with_a_generated_ones_name(self) -> None:
        home = build(seed=0)
        generated = water(home)
        name, generated.name = generated.name, "Old Water"
        mine = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        home.objects.link(mine)
        self.assertEqual(mine.name, name)
        _ = landscape.change(seed=1)
        self.assertIn(mine, set(bpy.data.objects))
        self.assertEqual(mine.name, name)
        self.assertNotIn("Old Water", bpy.data.objects, "renaming a generated object does not make it another's")
        _ = landscape.remove("Landscape")
        self.assertEqual(set(bpy.context.scene.collection.all_objects), {mine})

    def test_a_copy_is_its_makers(self) -> None:
        home = build(seed=0)
        bpy.context.view_layer.update()
        original = water(home)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj == original)
        bpy.context.view_layer.objects.active = original
        _ = bpy.ops.object.duplicate()
        copy = bpy.context.view_layer.objects.active
        assert copy is not None
        name = original.name
        bpy.data.objects.remove(original)
        copy.name = name
        _ = landscape.change(seed=1)
        self.assertIn(copy, set(bpy.data.objects))

    def test_deleted_by_hand_goes_for_good(self) -> None:
        home = build(seed=0, hour=9)
        gone = [terrain(home), next(obj for obj in home.all_objects if "Moon" in obj.name)]
        for obj in gone:
            home.objects.unlink(obj)
        _ = landscape.remove(home)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials)), (0, 0, 0))

    def test_moved_out_is_kept(self) -> None:
        home, mine = build(seed=0), bpy.data.collections.new("Mine")
        bpy.context.scene.collection.children.link(mine)
        pond = water(home)
        mine.objects.link(pond)
        for c in pond.users_collection:
            if c != mine:
                c.objects.unlink(pond)
        _ = landscape.change(seed=1)
        self.assertIn(pond, set(mine.objects))

    def test_a_persons_collection_is_not_the_landscapes(self) -> None:
        home = build(seed=0)
        inside, shared = bpy.data.collections.new("Camp"), bpy.data.collections.new("Props")
        tent = bpy.data.objects.new("Tent", None)
        inside.objects.link(tent)
        home.children.link(inside)
        grown = next(c for c in home.children if c.name.endswith("Plants"))
        grown.children.link(shared)
        bpy.context.scene.collection.children.link(shared)
        _ = landscape.change(seed=1)
        self.assertLessEqual({"Landscape", "Camp", "Props"}, {c.name for c in bpy.context.scene.collection.children})
        self.assertEqual(list(inside.objects), [tent])

    def test_a_landscape_inside_another(self) -> None:
        outer, inner = build(seed=0), build(seed=1)
        outer.children.link(inner)
        bpy.context.scene.collection.children.unlink(inner)
        objects = set(inner.all_objects)
        # An object of the inner one means the inner one.
        self.assertEqual(landscape.settings_of(terrain(inner))["seed"], 1)
        _ = landscape.remove(outer)
        self.assertEqual(lands(), [inner.name])
        self.assertEqual(set(inner.all_objects), objects)
        self.assertIn(inner.name, bpy.context.scene.collection.children)

    def test_a_copy_of_the_collection_shares_its_objects(self) -> None:
        home = build(seed=0)
        copy = home.copy()
        bpy.context.scene.collection.children.link(copy)
        objects = set(home.all_objects)
        _ = landscape.remove(copy)
        self.assertEqual(set(home.all_objects), objects)
        _ = landscape.remove(home)
        self.assertEqual(len(bpy.data.objects), 0)

    def test_a_sun_added_later_is_its_own(self) -> None:
        home = build(seed=0)
        _ = landscape.daylight(9)
        self.assertEqual(sum(sky.RECORD in obj for obj in bpy.data.objects), 1)
        _ = landscape.remove(home)
        self.assertEqual(len(bpy.data.objects), 0)


class FileTest(Clean):
    def test_known_after_saving(self) -> None:
        _ = build(seed=0)
        _ = build(seed=1)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "land.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=path)
            _ = bpy.ops.wm.open_mainfile(filepath=path)
            home = bpy.data.collections["Landscape"]
            mine = bpy.data.objects.new("Mine", None)
            home.objects.link(mine)
            _ = landscape.change("Landscape", seed=5)
            self.assertEqual([seed(bpy.data.collections[name]) for name in lands()], [5, 1])
            self.assertIn(mine, set(bpy.context.scene.collection.objects))

    def test_one_from_before_references(self) -> None:
        home = build(seed=0, hour=9)
        ground, record = terrain(home), home[LANDSCAPE].to_dict()
        del record[PARTS]
        del record["name"]
        home[LANDSCAPE] = {**record, "objects": [obj.name for obj in home.all_objects], "terrain": ground.name}
        self.assertFalse(landscape.sculpted(home))
        # A name of its list that passed to a person's object.
        generated = next(obj for obj in home.all_objects if "agent_plants" in obj)
        name, generated.name = generated.name, "Moved"
        mine = bpy.data.objects.new(name, None)
        home.objects.link(mine)
        _ = build(seed=1, replace=True)
        self.assertEqual(lands(), ["Landscape"])
        self.assertIn(mine, set(bpy.context.scene.collection.objects))
        self.assertEqual(sum("agent_field" in obj for obj in bpy.data.objects), 1, "the old ground is gone")


class PanelTest(Clean):
    def test_the_panel_replaces_only_the_one_named(self) -> None:
        _ = addon_utils.enable("agent_bridge", default_set=False)
        _, second = build(seed=0), build(seed=1)
        z = sculpt(second)
        given: Any = bpy.context.scene.agent_landscape
        given.size, given.detail, given.sky, given.rivers, given.lakes = 200.0, "LOW", False, 1, 0
        given.waterfalls, given.caves, given.density, given.replace, given.seed = 0, 0, 0.2, True, 7
        operator: Any = bpy.ops.agent_bridge
        self.assertEqual(operator.landscape(), {'FINISHED'})
        self.assertEqual(lands(), ["Landscape", "Landscape.001"])
        self.assertEqual((seed(bpy.data.collections["Landscape"]), height(second)), (7, z))
        given.name = "Landscape.001"
        with self.assertRaisesRegex(RuntimeError, "changed by hand"):
            _ = operator.landscape()
        self.assertEqual(height(second), z)
        self.assertEqual(operator.landscape(discard_edits=True), {'FINISHED'})
        self.assertEqual(seed(bpy.data.collections["Landscape.001"]), 7)
