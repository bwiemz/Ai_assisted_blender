# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUninitializedInstanceVariable=false
# pyright: reportArgumentType=false, reportCallIssue=false, reportUnannotatedClassAttribute=false
# pyright: reportOptionalSubscript=false, reportPrivateUsage=false

"""
Playing the scene (``agent.play``): what each thing does in the game, the sky, where it begins, getting Godot, the Play
Your Scene panel; and a game walked about in, with a real Godot where there is one (``AGENT_GODOT`` names it).
"""

import hashlib
import http.server
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from typing import Any, ClassVar, override
from unittest import mock

import addon_utils
import bpy
import numpy as np
from agent import _mcp, interior, play
from agent.export import _shared
from agent.play import _build, _running, _sky, godot
from mathutils import Euler, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from panel_fixtures import drawn
from test_sync import box, files, link, put, rig
from test_sync_project import GODOT, surface


def block(name: str, material: str, size: tuple[float, float, float], at: tuple[float, float, float],
          edge: float = 0.0) -> bpy.types.Object:
    """A box of ``size`` that stands on the height of ``at``; ``edge`` moves its origin along x, in half widths."""
    mesh = box(name, 1.0, material)
    for vertex in mesh.vertices:
        vertex.co = ((vertex.co.x - 0.5 * edge) * size[0], vertex.co.y * size[1], (vertex.co.z + 0.5) * size[2])
    return put(name, mesh, *at)


def lamp(kind: str, energy: float, at: tuple[float, float, float] = (0.0, 0.0, 3.0)) -> bpy.types.Object:
    light = bpy.data.lights.new(kind.title(), kind)
    light.energy = energy
    obj = link(bpy.data.objects.new(kind.title(), light))
    obj.location = at
    return obj


class PlayCase(unittest.TestCase):
    """Scenes that are made ready for the game."""

    kept: ClassVar[Path]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        cls.kept = Path(tempfile.mkdtemp(prefix="agent_play_test_"))
        cls.addClassCleanup(shutil.rmtree, cls.kept, ignore_errors=True)

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        self.root = Path(tempfile.mkdtemp(dir=self.kept))
        patch = mock.patch.dict(os.environ, {"BLENDER_AGENT_ROOT": str(self.root)})
        _ = patch.start()
        self.addCleanup(patch.stop)

    def yard(self) -> dict[str, bpy.types.Object]:
        """A wall with a door in it, a table with a mug and a book, a window, a crate."""
        surface("Glass", Transmission_Weight=1.0)
        made = [
            block("Ground", "Paving Stone", (16.0, 16.0, 0.1), (0.0, 0.0, -0.1)),
            block("Wall", "Bricks", (3.0, 0.2, 2.6), (-1.95, 2.0, 0.0)),
            block("Wall.001", "Bricks", (3.0, 0.2, 2.6), (1.95, 2.0, 0.0)),
            block("Back Wall", "Bricks", (0.2, 5.0, 2.6), (-3.4, 4.5, 0.0)),
            block("Back Wall.001", "Bricks", (0.2, 5.0, 2.6), (3.4, 4.5, 0.0)),
            block("Back Wall.002", "Bricks", (7.0, 0.2, 2.6), (0.0, 7.0, 0.0)),
            block("Door", "Oak", (0.88, 0.04, 2.0), (-0.44, 2.0, 0.01), edge=-1.0),
            block("Table", "Oak", (1.4, 0.8, 0.75), (2.0, -1.0, 0.0)),
            block("Mug", "Ceramic", (0.08, 0.08, 0.1), (1.6, -1.0, 0.75)),
            block("Book", "Paper", (0.2, 0.15, 0.03), (2.2, -1.0, 0.75)),
            block("Window", "Glass", (1.2, 0.01, 1.4), (-2.0, -2.0, 0.0)),
            block("Crate", "Pine Wood", (0.35, 0.35, 0.35), (-1.0, -3.0, 0.0)),
        ]
        bpy.context.view_layer.update()
        return {obj.name: obj for obj in made}

    def built(self, start: str = "AUTO", patience: float | None = None, detail: str = "NONE", **given: Any
              ) -> _build.Built:
        bpy.context.view_layer.update()
        return _build.build(bpy.context.scene, start=start, detail=detail, patience=patience, view=given.pop("view", None),
                            called=given.pop("called", {}))

    def told(self, built: _build.Built) -> dict[str, Any]:
        """What the game reads."""
        return json.loads((built.project / "blender_play" / built.name / "play.json").read_text(encoding="utf-8"))


class RolesTest(PlayCase):
    def test_what_things_do_by_themselves(self) -> None:
        _ = self.yard()
        roles = self.built().roles
        self.assertEqual(list(roles.doors), ["Door"])
        self.assertEqual(set(roles.loose), {"Mug", "Book", "Crate"})  # not the window, nor the table: it is too heavy
        self.assertEqual(set(roles.breaks), {"Mug", "Window", "Crate"})
        door = roles.doors["Door"]
        self.assertEqual((door.shut, door.wide, door.both), (0.0, 100.0, True))
        np.testing.assert_allclose(door.hinge, (0.0, 0.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(door.middle, (0.44, 0.0, 1.0), atol=1e-6)
        self.assertGreater(roles.bodies["Crate"].mass, roles.bodies["Mug"].mass)

    def test_what_one_walks_through(self) -> None:
        """Told by what it is called and how it lies: leaves lie every way, a lawn is the ground."""
        ways = np.random.default_rng(3).normal(size=(60, 2, 3))
        ways /= np.linalg.norm(ways, axis=2)[:, :, None]
        spots = np.random.default_rng(4).uniform(-1.8, 1.8, size=(60, 1, 3)) + (0.0, 0.0, 2.0)
        corners = spots + 0.1 * np.stack([ways[:, 0], ways[:, 1], -ways[:, 0], -ways[:, 1]], axis=1)
        bush = bpy.data.meshes.new("Bush")
        bush.from_pydata(corners.reshape(-1, 3).tolist(), [], np.arange(240).reshape(-1, 4).tolist())
        bush.materials.append(surface("Leaves"))
        _ = put("Bush", bush, 0.0, 0.0, 0.0)
        for name, material in (("Lawn", "Grass"), ("Lake", "Water"), ("Ford", "River Rock"), ("Bale", "Hay")):
            _ = block(name, material, (6.0, 6.0, 0.2), (8.0, 0.0, 0.0))
        roles = self.built().roles
        self.assertEqual((roles.airy, roles.water), (["Bush"], ["Lake"]))

    def test_what_somebody_said(self) -> None:
        things = self.yard()
        self.assertEqual(play.mark("Mug", "stays"), {"does": "STAYS", "objects": ["Mug"]})
        self.assertEqual(play.mark([things["Table"], "Back Wall"], "MOVES")["objects"], ["Table", "Back Wall"])
        _ = play.mark("Window", "PASSES")
        _ = play.mark("Back Wall.001", "OPENS")
        self.assertEqual(play.marks()["marked"], {"Mug": "STAYS", "Table": "MOVES", "Back Wall": "MOVES",
                                                  "Back Wall.001": "OPENS", "Window": "PASSES"})
        self.assertEqual((play.doing(things["Mug"]), play.doing(things["Book"])), ("STAYS", "AUTO"))
        built = self.built()
        self.assertEqual(set(built.roles.loose), {"Table", "Back Wall", "Book", "Crate"})
        self.assertEqual(set(built.roles.doors), {"Door", "Back Wall.001"})
        self.assertEqual(set(built.roles.breaks), {"Crate"})
        self.assertEqual(self.told(built)["passes"], ["Window"])
        _ = play.mark(["Mug", "Window"], "AUTO")
        self.assertNotIn("agent_play", things["Mug"])
        self.assertIn("Mug", self.built().roles.loose)
        with self.assertRaisesRegex(ValueError, "does must be one of .*closest: 'BREAKS'"):
            _ = play.mark("Mug", "BREAK")
        with self.assertRaisesRegex(ValueError, "begins at one object"):
            _ = play.mark(["Mug", "Book"], "START")

    def test_what_bears_something_stays(self) -> None:
        things = self.yard()
        _ = block("Lid", "Iron", (0.5, 0.5, 0.2), (-1.0, -3.0, 0.35))  # 390 kg
        self.assertEqual(set(self.built().roles.loose), {"Mug", "Book"})
        bpy.data.objects.remove(bpy.data.objects["Lid"])
        things["Crate"].location.z = 1.0  # it hangs in the air
        self.assertEqual(set(self.built().roles.loose), {"Mug", "Book"})

    def test_bodies_of_blenders_own(self) -> None:
        things = self.yard()
        bpy.ops.rigidbody.world_add()
        for name, kind in (("Table", 'ACTIVE'), ("Crate", 'PASSIVE')):
            with bpy.context.temp_override(object=things[name], selected_objects=[things[name]]):
                bpy.ops.rigidbody.object_add(type=kind)
        things["Table"].rigid_body.mass = 7.0
        roles = self.built().roles
        self.assertEqual(set(roles.loose), {"Table", "Mug", "Book"})
        self.assertEqual(roles.bodies["Table"].mass, 7.0)

    def test_doors_of_rooms_open_into_their_free_place(self) -> None:
        for seed, stands in ((0, 0.0), (0, 60.0), (3, 45.0)):
            with self.subTest(seed=seed, stands=stands):
                bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
                _ = interior.room("BEDROOM", doors_open=stands, seed=seed)
                doors = self.built().roles.doors
                self.assertTrue(doors)
                for name, door in doors.items():
                    turn = math.degrees(bpy.data.objects[name].rotation_euler.z) + door.shut
                    self.assertAlmostEqual((turn + 45.0) % 90.0, 45.0, 3)  # in its wall
                    self.assertAlmostEqual(abs(door.shut), stands, 3)
                    self.assertEqual((abs(door.wide), door.both), (95.0, False))
                    if stands:
                        self.assertLess(door.shut * door.wide, 0.0)  # it goes on opening the way it does

    def test_weather_and_water(self) -> None:
        from agent import weather

        _ = self.yard()
        pond = block("Pond", "Lake Water", (3.0, 3.0, 0.02), (5.0, -5.0, 0.0))
        _ = lamp('SUN', 3.0)
        bpy.context.scene.camera = link(bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")))
        _ = weather.make("RAIN")
        built = self.built()
        said = self.told(built)
        self.assertEqual(said["water"], [pond.name])
        rain = {obj.name for obj in bpy.data.objects if "agent_stage" in obj and obj.type == 'MESH'}
        self.assertTrue(rain)
        self.assertFalse(rain & {*built.roles.loose, *built.roles.breaks})


class BuildTest(PlayCase):
    def test_what_the_game_reads(self) -> None:
        things = self.yard()
        things["Mug"].name = "Mug.Of.Tea"
        called: dict[str, str] = {}
        built = self.built(called=called)
        said = self.told(built)
        self.assertEqual((built.waiting, built.failed), ([], {}))
        self.assertEqual([each["node"] for each in said["doors"]], ["Door"])
        self.assertEqual(called["Mug.Of.Tea"], "Mug_Of_Tea")
        mug = next(each for each in said["breaks"] if each["node"] == "Mug_Of_Tea")
        self.assertEqual((mug["breaks_at"], mug["stands"]), (3.0, False))
        window = next(each for each in said["breaks"] if each["node"] == "Window")
        self.assertTrue(window["stands"])
        for each in said["breaks"]:
            self.assertTrue((built.folder / each["pieces"]).is_file(), each)
            self.assertIn(each["pieces"], said["broken"])
        self.assertIsNotNone(said["floor"])  # so that nobody falls off the ground's edge
        self.assertEqual(said["print"], built.print)
        for file in ("project.godot", "addons/blender_play/play.tscn", "addons/blender_play/player.gd"):
            self.assertTrue((built.project / file).is_file(), file)

    def test_nothing_is_made_twice(self) -> None:
        things = self.yard()
        first = self.built()
        self.assertEqual(self.built().print, first.print)
        before = files(first.project)
        again = self.built()
        self.assertEqual((again.print, files(first.project)), (first.print, before))
        things["Back Wall"].location.x -= 0.5
        moved = self.built()
        self.assertNotEqual(moved.print, first.print)
        after = files(first.project)
        self.assertFalse([name for name in after if name.endswith(".glb") and after[name] != before.get(name)])

    def test_what_takes_long_waits(self) -> None:
        _ = self.yard()
        built = self.built(patience=0.0)
        self.assertEqual(len(built.waiting), 2, built.waiting)  # one is made whatever it takes
        self.assertEqual(len(self.told(built)["breaks"]), 1)
        built = self.built(patience=60.0)
        self.assertEqual((built.waiting, len(self.told(built)["breaks"])), ([], 3))

    def test_what_cannot_be_broken_up(self) -> None:
        _ = self.yard()
        with mock.patch("agent.play._build.break_up", side_effect=RuntimeError("it is no solid")):
            built = self.built()
        self.assertEqual(set(built.failed.values()), {"it is no solid"})
        self.assertEqual(self.told(built)["breaks"], [])
        self.assertIn("Mug", built.roles.loose)

    def test_each_file_and_scene_has_its_own_project(self) -> None:
        first = _build.project_of(bpy.context.scene)
        self.assertEqual(first.parent, self.root / "play")
        self.assertTrue(first.name.startswith("Untitled-"))
        self.assertNotEqual(first, _build.project_of(bpy.data.scenes.new("Other")))
        path = self.root / "My Häuser.blend"
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(path))
        self.assertNotEqual(first, _build.project_of(bpy.context.scene))
        self.assertRegex(_build.project_of(bpy.context.scene).name, r"^My.H.*-[0-9a-f]{6}$")

    def test_a_materials_kind_is_what_it_was_made_as(self) -> None:
        things = self.yard()
        things["Crate"].data.materials[0]["agent_made_of"] = "GLASS"
        self.assertGreater(self.built().roles.bodies["Crate"].kinds["GLASS"], 0.99)


class LightTest(PlayCase):
    def world(self, colour: tuple[float, float, float], strength: float = 1.0) -> bpy.types.World:
        world = bpy.data.worlds.new("World")
        world.node_tree.nodes["Background"].inputs[0].default_value = (*colour, 1.0)
        world.node_tree.nodes["Background"].inputs[1].default_value = strength
        bpy.context.scene.world = world
        return world

    def test_a_scene_without_light_is_played_by_day(self) -> None:
        _ = self.yard()
        built = self.built()
        self.assertTrue(self.told(built)["sky"]["day"])
        self.assertIn("daylight", built.notes[0])
        glows = surface("Oak", Emission_Color=(1.0, 0.5, 0.2, 1.0), Emission_Strength=5.0)
        self.assertFalse(self.told(self.built())["sky"]["day"])
        glows.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 0.0
        _ = lamp('POINT', 100.0)
        built = self.built()
        self.assertEqual((self.told(built)["sky"]["day"], built.notes), (False, []))

    def test_a_plain_sky(self) -> None:
        _ = self.yard()
        _ = self.world((0.2, 0.4, 0.8), 0.5)
        sky = self.told(self.built())["sky"]
        self.assertEqual((sky["picture"], sky["day"], sky["sun"]), ("", False, None))
        np.testing.assert_allclose(sky["color"], (0.1, 0.2, 0.4), atol=1e-4)

    def test_a_picture_of_a_sky_with_a_sun(self) -> None:
        # 30 degrees up, towards +X and a little +Y.
        toward = Vector((math.cos(math.radians(30)), 0.0, math.sin(math.radians(30))))
        toward.rotate(Euler((0.0, 0.0, math.radians(20))))
        wide, high = 256, 128
        x, y = np.meshgrid((np.arange(wide) + 0.5) / wide, (np.arange(high) + 0.5) / high)
        turn, up = -2.0 * np.pi * (x - 0.5), np.pi * (y - 0.5)
        ways = np.stack([np.cos(up) * np.cos(turn), np.cos(up) * np.sin(turn), np.sin(up)], axis=-1)
        pixels = np.ones((high, wide, 4), dtype=np.float32)
        pixels[..., :3] = (0.3, 0.5, 0.9)
        pixels[ways @ np.array(toward) > math.cos(math.radians(2.0))] = (900.0, 800.0, 600.0, 1.0)
        image = bpy.data.images.new("Sky", wide, high, float_buffer=True)
        image.pixels.foreach_set(pixels.ravel())
        image.pack()
        world = self.world((1.0, 1.0, 1.0))
        tree = world.node_tree
        node = tree.nodes.new("ShaderNodeTexEnvironment")
        node.image = image
        _ = tree.links.new(node.outputs[0], tree.nodes["Background"].inputs[0])
        _ = self.yard()
        built = self.built()
        sky = self.told(built)["sky"]
        self.assertEqual(sky["picture"], "sky.hdr")
        self.assertIsNotNone(sky["sun"])
        self.assertLess(math.degrees(Vector(_build.to_blender(sky["sun"]["toward"])).angle(toward)), 2.5)
        self.assertGreater(sky["sun"]["color"][0], sky["sun"]["color"][2])
        held = bpy.data.images.load(str(built.folder / "sky.hdr"))
        values = np.empty(len(held.pixels), dtype=np.float32)
        held.pixels.foreach_get(values)
        self.assertLess(float(values.max()), 50.0)  # the sun shines as a light of its own, not twice
        np.testing.assert_allclose(np.median(values.reshape(-1, 4), axis=0)[:3], (0.3, 0.5, 0.9), atol=0.02)
        # With a sun in the scene, that of the picture is not wanted; and the picture is not drawn again.
        _ = lamp('SUN', 3.0)
        with mock.patch("agent.play._sky._hdr", side_effect=AssertionError("drawn again")):
            self.assertIsNone(self.told(self.built())["sky"]["sun"])

    def test_no_sky_at_all(self) -> None:
        bpy.context.scene.world = None
        found = _sky.sky_of(None)
        self.assertEqual((found.colour, found.picture, found.sun), ((0.0, 0.0, 0.0), b"", None))


class StartTest(PlayCase):
    def at(self, start: str = "AUTO", **given: Any) -> tuple[Vector, Vector, str]:
        found = self.built(start, **given).start
        return found.at, found.look, found.why

    def test_where_it_suits(self) -> None:
        things = self.yard()
        at, _look, why = self.at()
        self.assertEqual(why, "at a free place")
        self.assertAlmostEqual(at.z, 0.0, 3)
        for obj in things.values():  # in nothing
            low, high = (Vector([pick(corner[k] for corner in obj.bound_box) for k in range(3)]) + obj.location
                         for pick in (min, max))
            self.assertFalse(all(low[k] < (at + Vector((0.0, 0.0, 1.0)))[k] < high[k] for k in range(3)), obj.name)

    def test_at_what_is_marked(self) -> None:
        _ = self.yard()
        here = link(bpy.data.objects.new("Flag", None))
        here.location, here.rotation_euler = (1.0, 4.0, 1.0), (0.0, 0.0, math.radians(90))
        _ = play.mark("Flag", "START")
        at, look, why = self.at()
        self.assertIn("Flag", why)
        self.assertLess((at - Vector((1.0, 4.0, 0.0))).length, 0.05)
        self.assertLess((look - Vector((1.0, 0.0, 0.0))).length, 0.05)  # its front is -Y, and it is turned
        other = link(bpy.data.objects.new("Player Start", None))
        _ = play.mark(other, "START")
        self.assertEqual(play.marks()["marked"], {"Player Start": "START"})

    def test_where_one_is(self) -> None:
        things = self.yard()
        bpy.context.scene.cursor.location = (-2.0, 4.5, 0.0)
        self.assertLess((self.at("CURSOR")[0] - Vector((-2.0, 4.5, 0.0))).length, 0.05)
        bpy.context.view_layer.objects.active = things["Crate"]
        at = self.at("OBJECT")[0]
        self.assertLess((at - things["Crate"].location).length, 1.5)
        look = Vector((0.0, 1.0, -0.2)).normalized()
        at, seen, _why = self.at("VIEW", view=(Vector((2.0, 4.0, 1.7)), look))
        self.assertLess((at - Vector((2.0, 4.0, 0.0))).length, 0.05)
        self.assertLess(seen.angle(look), 0.3)


class GettingTest(PlayCase):
    """Finding Godot, and downloading it from a site of our own."""

    @override
    def setUp(self) -> None:
        super().setUp()
        for patch in (mock.patch.dict(os.environ, {"AGENT_GODOT": "", "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}),
                      mock.patch.object(godot, "_usual", return_value=iter(())), mock.patch.object(godot, "_getting", [])):
            _ = patch.start()
            self.addCleanup(patch.stop)

    def program(self, name: str, says: str = "") -> Path:
        """A program that is called ``name``, and may say something of its version."""
        path = self.root / "programs" / name
        path.parent.mkdir(exist_ok=True)
        _ = path.write_text(f"#!/bin/sh\necho {says}\n")
        path.chmod(0o755)
        return path

    def test_a_download_for_each_computer(self) -> None:
        for system, machine in (("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "arm64"), ("win32", "AMD64")):
            with (self.subTest(system=system, machine=machine), mock.patch.object(sys, "platform", system),
                  mock.patch.object(platform, "machine", return_value=machine)):
                about = godot.offered()
                self.assertIn(godot.VERSION, about.file)
                self.assertGreater(about.unpacked, about.size)
                self.assertEqual(len(about.sha256), 64)
        with mock.patch.object(platform, "machine", return_value="riscv64"):
            self.assertIsNone(godot.offered())
            with self.assertRaisesRegex(RuntimeError, "no download for this computer"):
                _ = godot.start_getting(agreed=True)

    def test_which_one(self) -> None:
        self.assertIsNone(godot.find())
        self.assertEqual(play.status()["stage"], "NONE")
        self.assertIn("not on this computer", play.status()["why"])
        with self.assertRaisesRegex(RuntimeError, "Play Your Scene, with Get Godot"):
            _ = play.start()
        with self.assertRaisesRegex(ValueError, "is not Godot"):
            godot.choose(str(self.root / "nothing"))
        with self.assertRaisesRegex(ValueError, "is not Godot"):
            godot.choose(str(self.program("other")))
        if sys.platform == "win32":
            return  # a script is no program there
        with self.assertRaisesRegex(ValueError, r"that is Godot 4\.3: playing takes 4\.4 or later"):
            godot.choose(str(self.program("old", "4.3.1.stable.official")))
        new = self.program("new", "4.6.stable.official.abc")
        godot.choose(str(new))
        self.assertEqual(godot.find(), godot.Godot(new, (4, 6), ours=False))
        named = self.program("Godot_v4.7-stable_linux.x86_64")  # it says nothing; its name does
        with mock.patch.dict(os.environ, {"AGENT_GODOT": str(named)}):
            self.assertEqual(godot.find(), godot.Godot(named, (4, 7), ours=False))
        new.unlink()
        self.assertIsNone(godot.find())
        godot.choose("")
        self.assertEqual(godot.chosen(), "")

    def site(self, entries: dict[str, bytes], *, damaged: bool = False) -> godot.Offered:
        """A site with a zip of ``entries``, in Godot's place."""
        folder = self.root / "site"
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(folder / "godot.zip", "w") as out:
            for name, data in entries.items():
                info = zipfile.ZipInfo(name)
                info.external_attr = 0o100755 << 16
                out.writestr(info, data)
        data = (folder / "godot.zip").read_bytes()

        class Site(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args: Any) -> None:
                super().__init__(*args, directory=str(folder))

            @override
            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        about = godot.Offered("godot.zip", next(iter(entries)), len(data), sum(map(len, entries.values())),
                              hashlib.sha256(b"" if damaged else data).hexdigest())
        for patch in (mock.patch.object(godot, "_FROM", f"http://127.0.0.1:{server.server_address[1]}/"),
                      mock.patch.object(godot, "offered", return_value=about)):
            _ = patch.start()
            self.addCleanup(patch.stop)
        return about

    def get(self) -> godot.Getting:
        now = godot.start_getting(agreed=True)
        now.wait(30.0)
        self.assertFalse(now.running)
        self.assertIs(godot.getting(), now)
        return now

    def test_getting_it(self) -> None:
        about = self.site({"Godot.app/Contents/MacOS/Godot": b"#!/bin/sh\n", "Godot.app/readme.txt": b"hello"})
        with self.assertRaisesRegex(PermissionError, "once the person says so"):
            _ = godot.start_getting()
        now = self.get()
        self.assertEqual((now.error, now.share), ("", 1.0))
        found = godot.find()
        self.assertEqual((found.path, found.version, found.ours),
                         (godot.home() / godot.VERSION / about.program, (4, 8), True))
        self.assertTrue(os.access(found.path, os.X_OK))
        self.assertEqual([path.name for path in godot.home().iterdir()], [godot.VERSION])  # the zip is gone

    def test_what_is_wrong_is_not_kept(self) -> None:
        _ = self.site({"Godot": b"program"}, damaged=True)
        self.assertNotEqual(self.get().error, "")
        self.assertIsNone(godot.find())

    def test_a_zip_stays_in_its_folder(self) -> None:
        _ = self.site({"Godot": b"program", "../outside": b"no"})
        self.assertIn("outside it", self.get().error)
        self.assertFalse((godot.home() / "outside").exists())
        self.assertIsNone(godot.find())


class PanelTest(PlayCase):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import play_panel

        self.panel = play_panel
        self.godot = godot.Godot(Path("/somewhere/godot"), (4, 8), ours=False)
        play_panel._found[:] = [None, -1e9]

    def drawn(self) -> list[tuple[str, Any]]:
        """What the panel shows: each call on its layout."""
        return drawn(self.panel.AGENT_BRIDGE_PT_play)

    def test_without_godot(self) -> None:
        with mock.patch.object(godot, "find", return_value=None):
            said = self.drawn()
            self.assertIn(("operator", "Get Godot..."), said)
            self.assertIn(("operator", "I Have Godot..."), said)
            self.assertFalse(bpy.ops.agent_bridge.play_start.poll())
            with mock.patch.object(godot, "getting", return_value=mock.Mock(running=True, share=0.42, error="")):
                self.assertIn(("progress", "Getting Godot: 42%"), self.drawn())
            with mock.patch.object(godot, "getting", return_value=mock.Mock(running=False, share=0.0, error="No network")):
                self.assertIn(("label", "No network"), self.drawn())
        with self.assertRaisesRegex(RuntimeError, "is not Godot"):
            _ = bpy.ops.agent_bridge.play_choose(filepath=str(self.root))

    def test_what_is_played(self) -> None:
        things = self.yard()
        bpy.context.view_layer.objects.active = things["Mug"]
        things["Mug"].select_set(True)
        built = self.built(patience=0.0)
        built.failed["pieces of Pot"] = "it is no solid"
        now = mock.Mock(stage="PLAYING", alive=True, busy=False, built=built, why="")
        with mock.patch.object(godot, "find", return_value=self.godot):
            said = self.drawn()
            self.assertIn(("operator", "Play"), said)
            self.assertIn(("operator_menu_enum", "Automatic"), said)
            with mock.patch.object(play, "running", return_value=now):
                said = self.drawn()
                self.assertIn(("operator", "Update"), said)
                for text in ("Playing", "2 still to draw or break up", "1 to open, 3 to push, 3 to break",
                             "pieces of Pot: it is no solid", "W A S D walks, E opens, a click hits"):
                    self.assertIn(("label", text), said)
                now.stage, now.alive, now.why = "FAILED", False, "Godot could not take the scene in"
                self.assertIn(("label", now.why), self.drawn())

    def test_its_buttons(self) -> None:
        things = self.yard()
        ops, scene = bpy.ops.agent_bridge, bpy.context.scene
        for obj in things.values():
            obj.select_set(obj.name in ("Mug", "Book"))
        bpy.context.view_layer.objects.active = things["Mug"]
        self.assertEqual(ops.play_mark(does="STAYS"), {'FINISHED'})
        self.assertEqual(play.marks()["marked"], {"Mug": "STAYS", "Book": "STAYS"})
        self.assertEqual(ops.play_mark(does="START"), {'FINISHED'})
        self.assertEqual(play.marks()["marked"], {"Mug": "START", "Book": "STAYS"})
        scene.agent_play_panel.start, scene.agent_play_panel.detail = "CURSOR", "LOW"
        told = {"stage": "IMPORTING", "why": "", "notes": ["Nothing lights the scene"]}
        with (mock.patch.object(godot, "find", return_value=self.godot),
              mock.patch.object(play, "start", return_value=told) as start):
            self.assertEqual(self.pressed(), {'FINISHED'})
            start.assert_called_once_with("CURSOR", detail="LOW", patience=self.panel._PATIENCE, wait=0.0, holds=True)
            told.update(stage="FAILED", why="Godot could not take the scene in")
            self.assertEqual(self.pressed(), {'CANCELLED'})
            start.side_effect = RuntimeError("there is no scene to play")
            self.assertEqual(self.pressed(), {'CANCELLED'})

    def pressed(self) -> set[str]:
        """What the Play button does; there is no window here for its pointer."""
        context = mock.Mock(scene=bpy.context.scene)
        return self.panel.AGENT_BRIDGE_OT_play_start.execute(mock.Mock(), context)


class ToolTest(PlayCase):
    def test_what_an_ai_is_told(self) -> None:
        _ = self.yard()
        self.assertEqual(_mcp.play("MARK", {"objects": ["Mug"], "does": "STAYS"}), {"does": "STAYS", "objects": ["Mug"]})
        said = _mcp.play()
        self.assertEqual((said["stage"], said["marked"]), ("NONE", {"Mug": "STAYS"}))
        self.assertEqual((set(said["acts"]), set(said["roles"])), (set(play.ACTS), set(play.ROLES)))
        with self.assertRaisesRegex(ValueError, "say what to do"):
            _ = _mcp.play(options={"to": "Mug"})
        with self.assertRaisesRegex(RuntimeError, "start one first"):
            _ = _mcp.play("WALK", {"to": "Mug"})

    @override
    def setUp(self) -> None:
        super().setUp()
        patch = mock.patch.object(play, "_now", None)
        _ = patch.start()
        self.addCleanup(patch.stop)


@unittest.skipUnless(GODOT, "there is no Godot here (AGENT_GODOT)")
class GameTest(PlayCase):
    """Walked about in, with a real Godot that has no window."""

    @override
    def setUp(self) -> None:
        super().setUp()
        patch = mock.patch.dict(os.environ, {"AGENT_GODOT": GODOT})
        _ = patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.over)

    def over(self) -> None:
        """The game ends, and nothing in it went wrong."""
        now = play.running()
        _ = play.stop()
        if now is not None:
            said = (_build.kept(now.project) / "game.log").read_text(encoding="utf-8", errors="replace")
            self.assertNotIn("SCRIPT ERROR", said, said)

    def start(self, **given: Any) -> dict[str, Any]:
        told = play.start(**{"seen": False, "detail": "NONE", **given})
        now = play.running()
        log = _build.kept(now.project)
        self.assertEqual((told["stage"], told["failed"], told["waiting"]), ("PLAYING", {}, []),
                         f"{told['why']}\n" + "\n".join(path.read_text(errors="replace") for path in log.glob("*.log")))
        return told

    def test_walked_about_in(self) -> None:
        things = self.yard()
        told = self.start()
        self.assertEqual((told["doors"], told["loose"], told["breaks"]),
                         (["Door"], ["Book", "Crate", "Mug"], ["Crate", "Mug", "Window"]))
        # Through the door, which opens, and around the walls.
        found = play.act("WALK", to=(0.0, 5.0, 0.0))
        self.assertEqual((found["ok"], found["why"], found["opened"]), (True, "", ["Door"]))
        self.assertGreater(found["walked"], 4.0)
        self.assertLess((Vector(found["now"]["at"]) - Vector((0.0, 5.0, 0.0))).length, 0.4)
        self.assertEqual(found["now"]["open"], ["Door"])
        found = play.act("WALK", to=(0.0, 7.0, 2.6))  # up on the wall
        self.assertFalse(found["ok"])
        self.assertIn("no way leads closer", found["why"])
        # Something picked up, carried and put down; something thrown at the ground.
        found = play.act("WALK", to="Mug")
        self.assertEqual((found["ok"], found["now"]["before"]), (True, "Mug"))  # one looks at it
        self.assertEqual(play.act("USE", "Mug")["did"], "picked up Mug")
        self.assertEqual(play.act("WAIT", seconds=0.5)["now"]["holds"], "Mug")
        found = play.act("HIT")
        self.assertEqual((found["did"], found["now"]["holds"]), ("threw Mug", ""))
        self.assertIn("Mug", play.act("WAIT", seconds=1.5)["now"]["broken"])
        found = play.act("STAND", to=(-2.0, -4.0, 0.0), look="Window")
        self.assertEqual(found["now"]["before"], "Window")
        _ = play.act("STAND", to=(-2.0, -5.5, 0.0), look=(1.0, 0.0, 0.0))
        found = play.act("USE", "Window")
        self.assertFalse(found["ok"])
        self.assertTrue(play.act("WALK", to="Window")["ok"])
        found = play.act("HIT", "Window")
        self.assertTrue(found["ok"], found)
        self.assertIn("Window", found["now"]["broken"])
        # Out of reach, and what is no longer there.
        self.assertIn("out of reach", play.act("USE", "Door")["why"])
        with self.assertRaisesRegex(ValueError, "to must be an object or a point"):
            _ = play.act("WALK", to=3)
        # The scene is as it was.
        self.assertEqual(things["Window"].location[:], (-2.0, -2.0, 0.0))

    def pond(self) -> None:
        """Water 2.3 m deep in the ground, with a bank at one end and an edge straight up at the other."""
        side = [(-9.0, 0.0), (-4.0, 0.0), (0.0, -2.5), (3.0, -2.5), (3.0, 0.0), (9.0, 0.0)]
        mesh = bpy.data.meshes.new("Ground")
        mesh.from_pydata([(x, y, z) for x, z in side for y in (-4.0, 4.0)], [],
                         [*((2 * at, 2 * at + 2, 2 * at + 3, 2 * at + 1) for at in range(len(side) - 1)),
                          (3, 5, 7, 9), (8, 6, 4, 2)])
        mesh.materials.append(surface("Grass"))
        _ = put("Ground", mesh, 0.0, 0.0, 0.0)
        water = bpy.data.meshes.new("Pond")
        water.from_pydata([(-5.0, -4.0, 0.0), (3.0, -4.0, 0.0), (3.0, 4.0, 0.0), (-5.0, 4.0, 0.0)], [], [(0, 1, 2, 3)])
        water.materials.append(surface("Pond Water"))
        _ = put("Pond", water, 0.0, 0.0, -0.2)

    def test_swimming(self) -> None:
        self.pond()
        _ = self.start()
        for way, to in (("bank", (-7.0, 0.0, 0.0)), ("edge", (7.0, 0.0, 0.0))):
            with self.subTest(way):
                _ = play.act("STAND", to=(2.0, 0.0, -2.4))
                floats = play.act("WAIT", seconds=5.0)["now"]["at"]
                self.assertAlmostEqual(floats[2], -1.5, delta=0.15)  # the eyes are over the water
                found = play.act("WALK", to=to)
                self.assertTrue(found["ok"], found)
                self.assertAlmostEqual(found["now"]["at"][2], 0.0, delta=0.05)

    def test_brought_up_to_date(self) -> None:
        things = self.yard()
        _ = self.start()
        now = play.running()
        process = now._game.pid
        _ = play.act("STAND", to=(-2.0, 4.0, 0.0), look=(1.0, 0.0, 0.0))
        self.assertGreater(play.act("LOOK", to=(3.0, 4.0, 0.0))["now"]["before_far"], 4.0)
        things["Table"].location = (0.0, 4.0, 0.0)
        things["Table"].scale.z = 3.0
        _ = play.mark("Door", "STAYS")
        told = self.start()
        self.assertEqual((now._game.pid, told["doors"]), (process, []))
        found = play.act("LOOK", to=(3.0, 4.0, 0.5))["now"]
        self.assertEqual(found["before"], "Table")
        self.assertLess((Vector(found["at"]) - Vector((-2.0, 4.0, 0.0))).length, 0.1)  # where they were
        self.assertFalse(play.act("WALK", to=(0.0, 0.0, 0.0))["ok"])  # the door is a wall now
        again = play.act("RESTART")["now"]["at"]
        self.assertLess((Vector(again) - Vector(told["start"]["at"])).length, 0.1)
        self.assertEqual(play.stop()["stage"], "ENDED")
        with self.assertRaisesRegex(RuntimeError, "start it first"):
            _ = play.act("WAIT")
        # Nothing changed since: it is there at once.
        with mock.patch.object(_running.Running, "_run", autospec=True, side_effect=_running.Running._run) as run:
            _ = self.start()
        self.assertNotIn("import.log", [call.args[1] for call in run.call_args_list])

    def test_what_waits_comes_while_it_is_played(self) -> None:
        _ = self.yard()
        told = play.start(seen=False, detail="NONE", patience=0.0)
        self.assertEqual((told["stage"], len(told["waiting"])), ("PLAYING", 2))
        for _turn in range(600):
            if not play.step(5.0) or not play.running().busy and not play.running().built.waiting:
                break
            play.running().wait(60.0)
        self.assertEqual((play.status()["waiting"], play.status()["stage"]), ([], "PLAYING"))
        _ = play.act("WAIT", seconds=1.0)
        for name in ("Crate", "Mug", "Window"):
            found = play.act("WALK", to=name)
            self.assertTrue(found["ok"], (name, found))
            self.assertIn(name, play.act("HIT", name)["now"]["broken"])

    def test_a_home(self) -> None:
        _ = interior.home(doors_open=45.0)
        told = self.start()
        self.assertGreaterEqual(len(told["doors"]), 4)
        self.assertFalse([name for name in told["loose"] if name.startswith(("Window", "Toilet"))])
        for name in told["doors"]:
            found = play.act("WALK", to=name, near=1.0)
            self.assertTrue(found["ok"], (name, found))
        rooms = [obj for obj in bpy.data.objects if obj.name.startswith(("Bed", "Bath", "Sofa", "Fridge", "Hob"))]
        self.assertGreaterEqual(len(rooms), 3)
        for obj in rooms:
            found = play.act("WALK", to=obj)
            self.assertTrue(found["ok"], (obj.name, found))
        # To and fro between rooms: through gaps just so wide that one fits through, and nothing is shoved into a doorway.
        for name in ("Bedside Table", "Table", "Wardrobe", "Fridge", "Bench.001", "Sideboard", "Bedside Table.001", "Washbasin",
                     "Wardrobe.001", "Bench", "Table Lamp.001", "Mug", "Bedside Table"):
            found = play.act("WALK", to=name)
            self.assertTrue(found["ok"], (name, found))
        for name in ("Mirror", "Mirror.001", "Mirror.002"):  # before it, and not behind the wall it hangs on
            found = play.act("WALK", to=name)
            self.assertTrue(found["ok"], (name, found))
            self.assertEqual(found["now"]["before"], name)
        # Its walls are single sheets, seen from inside: solid from outside too.
        middle = bpy.data.objects["Mirror"].matrix_world.translation
        found = play.act("STAND", to=(middle.x + 1.0, middle.y, 0.0), look=(-1.0, 0.0, 0.0))
        self.assertEqual(found["now"]["before"], "Home")

    def test_an_answer_that_is_kept_from_its_place(self) -> None:
        # As on Windows, where a file that is being read cannot be replaced, and is gone for a moment whenever it is.
        _ = self.yard()
        _ = self.start()
        now = play.running()
        place = now.talk / "answer.json"

        def held(path: Path, data: bytes) -> None:
            (place / "kept").mkdir(parents=True)
            threading.Timer(1.0, shutil.rmtree, (place,)).start()
            _shared.put(path, data)

        with mock.patch.object(_running, "put", held):
            found = play.act("LOOK", to=(0.0, 5.0, 1.0))
        self.assertTrue(found["ok"], found)
        self.assertLess(now.silent(), 5.0)
        with mock.patch.object(Path, "stat", side_effect=FileNotFoundError):
            self.assertLess(now.silent(), 5.0)

    def test_figures_move(self) -> None:
        _ = self.yard()
        bones, _body = rig((3.0, -4.0, 0.0))
        action = bpy.data.actions.new("Wave")
        bones.animation_data_create().action = action
        bone = bones.pose.bones["tip"]
        bone.rotation_mode = 'XYZ'
        for frame, angle in ((1, 0.0), (12, 0.6), (24, 0.0)):
            bone.rotation_euler = (angle, 0.0, 0.0)
            _ = bone.keyframe_insert("rotation_euler", frame=frame)
        _ = self.start()
        self.assertEqual(self.told(play.running().built)["moves"], {"Guard": "Wave"})
        self.assertTrue(play.act("WAIT", seconds=0.5)["ok"])


if __name__ == "__main__":
    unittest.main()
