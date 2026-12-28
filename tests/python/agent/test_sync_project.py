# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUninitializedInstanceVariable=false
# pyright: reportArgumentType=false, reportCallIssue=false, reportUnannotatedClassAttribute=false
# pyright: reportOptionalSubscript=false, reportPrivateUsage=false

"""
``agent.export.sync`` to a Godot or a Unity project: what is written into it the first time and after each kind of
change. What Unity's link makes of it is in ``test_sync_unity.py``; Godot's is run here in Godot itself where there is
one: ``AGENT_GODOT`` names it, or it is on the ``PATH``.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar, override
from unittest import mock

import addon_utils
import bpy
import numpy as np
from agent import _mcp, landscape
from agent.export import _project, _shared, sync
from mathutils import Euler, Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_sync import box, files, link, put, rig

KINDS = ("models", "figures", "materials", "pictures", "things")
GODOT = os.environ.get("AGENT_GODOT") or shutil.which("godot") or ""


def surface(material: str, **values: Any) -> bpy.types.Material:
    """A material of one Principled BSDF; ``values`` are its inputs' (``Base_Color``)."""
    made = bpy.data.materials.get(material) or bpy.data.materials.new(material)
    shader = made.node_tree.nodes["Principled BSDF"]
    for name, value in values.items():
        shader.inputs[name.replace("_", " ")].default_value = value
    return made


def picture(name: str, colour: tuple[float, float, float, float], colours: bool = True) -> bpy.types.Image:
    image = bpy.data.images.new(name, 8, 8, is_data=not colours)
    image.pixels = colour * 64
    image.pack()
    return image


def lay(material: bpy.types.Material, image: bpy.types.Image, into: str) -> None:
    tree = material.node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    _ = tree.links.new(node.outputs["Color"], tree.nodes["Principled BSDF"].inputs[into])


def scattered(name: str, spots: "np.ndarray", what: bpy.types.Object) -> bpy.types.Object:
    """An object that puts ``what`` on each of ``spots``."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(spots.tolist(), [], [])
    obj = link(bpy.data.objects.new(name, mesh))
    tree = bpy.data.node_groups.new("Scatter", 'GeometryNodeTree')
    for way in ('INPUT', 'OUTPUT'):
        _ = tree.interface.new_socket("Geometry", in_out=way, socket_type='NodeSocketGeometry')
    given, out, points, info = (tree.nodes.new(kind) for kind in (
        "NodeGroupInput", "NodeGroupOutput", "GeometryNodeInstanceOnPoints", "GeometryNodeObjectInfo"))
    info.inputs["Object"].default_value = what
    info.inputs["As Instance"].default_value = True
    _ = tree.links.new(given.outputs[0], points.inputs["Points"])
    _ = tree.links.new(info.outputs["Geometry"], points.inputs["Instance"])
    _ = tree.links.new(points.outputs[0], out.inputs[0])
    obj.modifiers.new("Scatter", 'NODES').node_group = tree
    return obj


class ProjectCase(unittest.TestCase):
    engine = "GODOT"
    kept: ClassVar[Path]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        cls.kept = Path(tempfile.mkdtemp(prefix="agent_sync_test_"))
        cls.addClassCleanup(shutil.rmtree, cls.kept, ignore_errors=True)

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        self.project = self.make(self.engine)

    def make(self, engine: str) -> Path:
        """An empty project."""
        project = Path(tempfile.mkdtemp(prefix="project_", dir=self.kept))
        self.addCleanup(shutil.rmtree, project, ignore_errors=True)
        if engine == "GODOT":
            (project / "project.godot").write_text('config_version=5\n\n[application]\n\nconfig/name="Try"\n')
            self.out = project / "blender" / "Harbour"
        else:
            (project / "Assets").mkdir()
            (project / "ProjectSettings").mkdir()
            self.out = project / "Assets" / "Blender" / "Harbour"
        return project

    def send(self, **given: Any) -> dict[str, Any]:
        result = sync.send(**{"engine": self.engine, "folder": str(self.project), "name": "Harbour", **given})
        self.assertEqual(result["failed"], {})
        return result

    def sent(self, **given: Any) -> dict[str, list[str]]:
        """What a send wrote, by kind, only the kinds with any."""
        return {kind: names for kind, names in self.send(**given)["sent"].items() if names}

    def status(self) -> dict[str, Any]:
        return sync.status(engine=self.engine)

    def read(self, file: str) -> Any:
        return json.loads((self.out / file).read_text(encoding="utf-8"))

    def pictured(self, name: str) -> None:
        """Gives a material a picture for its shape and one for how rough it is."""
        material = surface(name)
        lay(material, picture("Rough", (0.5, 0.5, 0.5, 1.0), colours=False), "Roughness")
        tree = material.node_tree
        image, bend = tree.nodes.new("ShaderNodeTexImage"), tree.nodes.new("ShaderNodeNormalMap")
        image.image = picture("Bumps", (0.5, 0.5, 1.0, 1.0), colours=False)
        _ = tree.links.new(image.outputs["Color"], bend.inputs["Color"])
        _ = tree.links.new(bend.outputs["Normal"], tree.nodes["Principled BSDF"].inputs["Normal"])

    def harbour(self) -> dict[str, bpy.types.Object]:
        """A scene with one of each thing there can be."""
        _ = surface("Stone", Base_Color=(0.35, 0.3, 0.25, 1.0), Roughness=0.8)
        lay(surface("Wood"), picture("Planks", (0.7, 0.4, 0.2, 1.0)), "Base Color")
        rock = box("Rock", 1.0, "Stone")
        rock.vertices[0].co.x -= 0.4  # so that one turned or mirrored is another
        things = {"Rock.A": put("Rock.A", rock, -3.0, 0.0, 0.5), "Rock.B": put("Rock.B", rock, 3.0, 0.0, 1.0),
                  "Hut": put("Hut", box("Hut", 2.0, "Wood"), 0.0, 3.0, 1.0),
                  "Ground": put("Ground", box("Ground", 1.0, "Stone"), 0.0, 0.0, -0.05)}
        things["Rock.B"].scale, things["Rock.B"].rotation_euler = (2.0, 1.5, 1.0), Euler((0.2, 0.1, 0.6))
        things["Ground"].scale = (30.0, 30.0, 0.1)
        things["Guard"], things["Guard Body"] = rig((-1.0, -3.0, 0.0))
        action = bpy.data.actions.new("Wave")
        action.use_cyclic = True
        things["Guard"].animation_data_create().action = action
        bone = things["Guard"].pose.bones["tip"]
        bone.rotation_mode = 'XYZ'
        for frame, angle in ((1, 0.0), (12, 0.6), (24, 0.0)):
            bone.rotation_euler = (angle, 0.0, 0.0)
            _ = bone.keyframe_insert("rotation_euler", frame=frame)
        for name, kind, energy in (("Sun", 'SUN', 3.0), ("Lamp", 'POINT', 200.0)):
            light = bpy.data.lights.new(name, kind)
            light.energy = energy
            things[name] = link(bpy.data.objects.new(name, light))
        things["Sun"].rotation_euler = (math.radians(50), 0.0, math.radians(30))
        things["Lamp"].location = (-3.0, -2.0, 2.0)
        things["Start"] = link(bpy.data.objects.new("Start", None))
        things["Start"].location = (0.0, -6.0, 0.0)
        tufts = bpy.data.collections.new("Tufts")  # not in the scene itself
        tufts.objects.link(bpy.data.objects.new("Tuft", box("Tuft", 0.2, "Stone")))
        spots = np.random.default_rng(1).uniform((-12.0, -12.0, 0.1), (12.0, 12.0, 0.1), (200, 3))
        things["Meadow"] = scattered("Meadow", spots, bpy.data.objects["Tuft"])
        post = bpy.data.collections.new("Post")
        post.objects.link(bpy.data.objects.new("Pole", box("Pole", 0.3, "Wood")))
        bulb = bpy.data.lights.new("Bulb", 'SPOT')
        bulb.energy, bulb.spot_size = 300.0, 1.2
        post.objects.link(bpy.data.objects.new("Bulb", bulb))
        bpy.data.objects["Bulb"].location = (0.0, 0.0, 3.0)
        things["Post.001"] = link(bpy.data.objects.new("Post.001", None))
        things["Post.001"].instance_type = 'COLLECTION'
        things["Post.001"].instance_collection = post
        things["Post.001"].location = (5.0, -3.0, 0.0)
        bpy.context.view_layer.update()
        return things


class PanelTest(ProjectCase):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_each_engine_has_its_settings(self) -> None:
        from agent_bridge import sync_panel

        things = self.harbour()
        scene, ops = bpy.context.scene, bpy.ops.agent_bridge
        settings = scene.agent_engine
        self.assertEqual((settings.engine, settings.solid, settings.live, settings.on_save),
                         ("UNREAL", True, False, False))
        settings.folder = str(self.kept / "unreal")
        settings.engine = "GODOT"
        self.assertEqual(settings.project, "")
        with self.assertRaisesRegex(RuntimeError, "which Godot project"):
            _ = ops.sync_send()
        settings.project, settings.name_there, settings.solid = str(self.project), "Harbour", False
        self.assertIsNone(sync_panel._held(scene))
        self.assertEqual(ops.sync_send(), {'FINISHED'})
        self.assertFalse(self.read(".link/state.json")["solid"])
        self.assertRegex(sync_panel._told(sync_panel._last[scene.name]),
                         "^5 models, 1 figure, 3 materials, 1 picture, ")
        held = sync_panel._held(scene)
        self.assertEqual((held["name"], held["answer"], held["command"]), ("Harbour", {}, ""))
        self.assertIn("Harbour.blenderlevel", held["next"])
        self.assertIs(sync_panel._held(scene), held)  # not read again for every redraw
        with self.assertRaisesRegex(RuntimeError, "to Unreal first"):
            _ = ops.sync_copy()
        _ = (self.out / ".link" / "engine.json").write_text('{"revision": 1, "problems": []}')
        self.assertEqual((sync_panel._held(scene)["answer"]["revision"], sync_panel._held(scene)["next"]), (1, ""))
        settings.engine = "UNREAL"
        self.assertEqual((settings.folder, settings.solid), (str(self.kept / "unreal"), True))
        self.assertIsNone(sync_panel._held(scene))
        settings.engine = "GODOT"
        # Sent by a script, which knows what the panel was told.
        things["Hut"].location.x += 1.0
        self.assertEqual(sync.send()["sent"]["things"], ["Hut"])
        self.assertEqual(sync_panel._held(scene)["revision"], 2)

    def test_sends_as_one_works(self) -> None:
        from agent_bridge import sync_panel

        things = self.harbour()
        scene, live = bpy.context.scene, sync_panel._live
        settings = scene.agent_engine
        settings.engine, settings.project, settings.name_there = "GODOT", str(self.project), "Harbour"
        settings.live = True
        self.assertTrue(settings.live and bpy.app.timers.is_registered(sync_panel._tick))
        self.addCleanup(sync_panel._forget)
        live.changed = 0.0
        bpy.context.view_layer.update()

        def noticed() -> bool:
            live.changed = 0.0
            bpy.context.view_layer.update()
            return bool(live.changed)

        things["Hut"].location.x += 1.0
        self.assertTrue(noticed())
        self.assertFalse(noticed())
        things["Hut"].select_set(True)
        self.assertFalse(noticed())
        things["Hut"].hide_set(True)
        self.assertTrue(noticed())
        surface("Stone", Roughness=0.2)
        self.assertTrue(noticed())
        # A send changes nothing that would be sent.
        live.changed = 0.0
        _ = sync_panel._send(scene)
        bpy.context.view_layer.update()
        self.assertEqual((live.changed, live.sending), (0.0, False))
        self.assertTrue((self.out / "Harbour.blenderlevel").is_file())
        for busy in (True, False):  # not while a picture is rendered, and then it is
            things["Rock.A"].location.x += 1.0
            bpy.context.view_layer.update()
            live.changed -= 60.0
            with mock.patch.object(sync_panel, "_busy", return_value=busy):
                _ = sync_panel._tick()
            self.assertEqual((self.status()["revision"], bool(live.changed)), (1, True) if busy else (2, False))
        self.assertFalse(sync_panel._busy())
        # Not kept in the file: opening one never sends by itself.
        file = str(self.kept / "live.blend")
        _ = bpy.ops.wm.save_as_mainfile(filepath=file)
        _ = bpy.ops.wm.open_mainfile(filepath=file)
        settings = bpy.context.scene.agent_engine
        self.assertEqual((settings.live, settings.engine, settings.name_there), (False, "GODOT", "Harbour"))
        self.assertIsNone(sync_panel._tick())

    def test_tool(self) -> None:
        self.harbour()
        told = _mcp.sync("PREVIEW", {"engine": "GODOT", "folder": str(self.project), "name": "Harbour"})
        self.assertTrue(told["changed"])
        self.assertFalse(self.out.exists())
        told = _mcp.sync("SEND", {"engine": "GODOT", "folder": str(self.project), "name": "Harbour", "solid": False})
        self.assertLessEqual(len(told["sent"]["things"]), 21)
        status = _mcp.sync("STATUS")
        self.assertEqual((status["engine"], status["revision"], status["answer"]), ("GODOT", 1, {}))
        with self.assertRaisesRegex(ValueError, "not sent to Unity"):
            _ = _mcp.sync("STATUS", {"engine": "UNITY"})
        json.dumps([told, status])


class SendTest(ProjectCase):
    def test_first_send(self) -> None:
        self.harbour()
        for engine in _project.ENGINES:
            with self.subTest(engine=engine):
                self.engine, self.project = engine, self.make(engine)
                first = self.send()
                self.assertTrue(first["changed"] and first["written"])
                self.assertEqual(first["revision"], 1)
                self.assertEqual({kind: first["sent"][kind] for kind in KINDS[:-1]}, {
                    "models": ["Ground", "Hut", "Pole", "Rock", "Tuft"], "figures": ["Guard"],
                    "materials": ["Cloth", "Stone", "Wood"], "pictures": ["Planks"]})
                self.assertIn("Harbour.blenderlevel", first["next"])
                before = files(self.project)
                again = self.send()
                self.assertFalse(again["changed"] or again["written"])
                self.assertEqual(again["sent"], {kind: [] for kind in KINDS})
                self.assertEqual(files(self.project), before)
                self.assertEqual(self.status()["holds"], {"models": 5, "figures": 1, "materials": 3, "pictures": 1,
                                                          "things": len(self.read(".link/state.json")["things"])})
                listed = self.read("Harbour.blenderlevel")
                self.assertEqual({thing["kind"] for thing in listed["things"]},
                                 {"model", "figure", "light", "empty", "group", "scattered"})
                meadow = self.read("scattered/Meadow.blenderscatter")
                self.assertEqual({thing["kind"] for thing in meadow["things"]}, {"many"})
                for file in self.out.rglob("*"):
                    self.assertFalse(file.name.startswith("tmp"), file)

    def test_change_sends_only_itself(self) -> None:
        things = self.harbour()
        for engine in _project.ENGINES:
            with self.subTest(engine=engine):
                self.engine, self.project = engine, self.make(engine)
                _ = self.send()
                things["Hut"].location.x += 1.0
                self.assertEqual(self.sent(), {"things": ["Hut"]})
                things["Lamp"].data.energy *= 2.0
                self.assertEqual(self.sent(), {"things": ["Lamp"]})
                things["Hut"].data.vertices[0].co.x -= 0.25
                self.assertEqual(self.sent(), {"models": ["Hut"]})
                shader = bpy.data.materials["Stone"].node_tree.nodes["Principled BSDF"]
                shader.inputs["Roughness"].default_value *= 0.5
                self.assertEqual(self.sent(), {"materials": ["Stone"]})
                bpy.data.objects["Bulb"].location.z += 0.1
                self.assertEqual(self.sent(), {"things": ["Post_001/Bulb"]})
                written = (self.out / ".link/revision").read_text().split("\n")
                self.assertEqual(written, ["6", "Harbour.blenderlevel", ""])

    def test_action_that_goes_round(self) -> None:
        self.harbour()
        _ = self.send()
        bpy.data.actions["Wave"].use_cyclic = False
        self.assertEqual(self.sent(), {"figures": ["Guard"]})

    def test_what_is_gone_goes(self) -> None:
        things = self.harbour()
        _ = self.send()
        held = files(self.out)
        beside = self.out / "models" / "Hut.glb.import"  # Godot's note
        beside.write_text("")
        (self.out / "models" / "mine.txt").write_text("somebody's own")
        bpy.data.objects.remove(things["Hut"])
        result = self.send()
        self.assertEqual({kind: names for kind, names in result["gone"].items() if names},
                         {"models": ["Hut"], "things": ["Hut"]})
        self.assertFalse(beside.exists())
        self.assertEqual(set(held) - set(files(self.out)), {"models/Hut.glb"})
        self.assertTrue((self.out / "models" / "mine.txt").exists())
        # One that comes back is called as it was.
        _ = put("Hut", box("Hut", 2.0, "Wood"), 0.0, 3.0, 1.0)
        self.assertEqual(self.send()["sent"]["models"], ["Hut"])

    def test_renamed_keeps_its_file(self) -> None:
        things = self.harbour()
        _ = self.send()
        things["Hut"].data.name = things["Hut"].name = "Cabin"
        result = self.send()
        self.assertEqual(result["renamed"], {"Hut": "Cabin"})
        self.assertEqual((result["sent"]["models"], result["sent"]["things"]), ([], ["Cabin"]))
        self.assertIn("Hut", [thing["of"] for thing in self.read("Harbour.blenderlevel")["things"]])

    def test_material_changed_in_godot_stays(self) -> None:
        self.harbour()
        _ = self.send()
        file = self.out / "materials" / "Stone.tres"
        file.write_text(file.read_text().replace("roughness = 0.8", "roughness = 0.11"))
        self.assertEqual(self.send()["kept"], {"Stone": "changed in Godot"})
        _ = surface("Stone", Roughness=0.4)
        result = self.send()
        self.assertEqual(result["kept"], {"Stone": "changed in Godot, and in Blender since"})
        self.assertIn("roughness = 0.11", file.read_text())
        self.assertEqual(self.send(overwrite=True)["kept"], {})
        self.assertIn("roughness = 0.4", file.read_text())
        self.assertEqual(self.send()["kept"], {})

    def test_dry_run_writes_nothing(self) -> None:
        self.harbour()
        before = files(self.project)
        result = self.send(dry_run=True)
        self.assertTrue(result["changed"])
        self.assertFalse(result["written"])
        self.assertEqual(files(self.project), before)
        self.assertEqual(len(result["sent"]["models"]), 5)

    def test_waits_for_a_file_the_engine_reads(self) -> None:
        path, replace, tries = self.kept / "read.txt", os.replace, [0]

        def held(source: str, target: Path) -> None:
            tries[0] += 1
            if tries[0] < 3:
                raise PermissionError(13, "The process cannot access the file because it is being used")
            replace(source, target)

        with mock.patch("os.replace", held):
            _shared.put(path, b"new")
        self.assertEqual((path.read_bytes(), tries[0]), (b"new", 3))
        with (mock.patch("os.replace", side_effect=PermissionError),
                mock.patch("time.sleep"), self.assertRaises(PermissionError)):
            _shared.put(path, b"newer")
        self.assertEqual(path.read_bytes(), b"new")
        self.assertEqual([each.name for each in self.kept.glob(".agent_*")], [])

    def test_broken_off_is_done_again(self) -> None:
        self.harbour()
        off = mock.patch.object(_project, "_write_assets", side_effect=KeyboardInterrupt)
        with off, self.assertRaises(KeyboardInterrupt):
            _ = self.send()
        self.assertEqual(len(self.send()["sent"]["models"]), 5)
        self.assertFalse(self.send()["changed"])

    def test_remembers(self) -> None:
        self.harbour()
        _ = self.send(solid=False)
        self.assertFalse(sync.send()["changed"])  # to the same engine, project and name
        unity = self.make("UNITY")
        _ = sync.send(engine="UNITY", folder=str(unity), name="Harbour")
        self.assertEqual(sync.send()["engine"], "UNITY")
        self.assertFalse(sync.send(engine="GODOT")["changed"])

    def test_refuses(self) -> None:
        self.harbour()
        with self.assertRaisesRegex(ValueError, "not in a Godot project"):
            _ = self.send(folder=str(self.kept))
        with self.assertRaisesRegex(ValueError, "not saved"):
            _ = self.send(folder="//game")
        with self.assertRaisesRegex(ValueError, "terrain"):
            _ = self.send(terrain="MESH")
        with self.assertRaisesRegex(ValueError, "engine"):
            _ = sync.send(engine="GAMEMAKER", folder=str(self.project))
        with self.assertRaises(TypeError):
            _ = self.send(solid="yes")
        self.out.mkdir(parents=True)
        (self.out / "mine.txt").write_text("")
        with self.assertRaisesRegex(ValueError, "not from here"):
            _ = self.send()
        self.assertEqual([path.name for path in self.out.iterdir()], ["mine.txt"])
        some = bpy.data.collections.new("Some")
        bpy.context.scene.collection.children.link(some)
        some.objects.link(bpy.data.objects["Hut"])
        _ = self.send(name="Other", collection="Some")
        with self.assertRaisesRegex(ValueError, "was made from"):
            _ = self.send(name="Other", collection="")

    def test_project_settings_are_kept(self) -> None:
        """Godot's plugin is ticked once, and what else the settings say stays as it is."""
        _ = put("Hut", box("Hut", 2.0, "Wood"), 0.0, 0.0, 1.0)
        settings = self.project / "project.godot"
        mine = ('config_version=5\r\n\r\n[editor_plugins]\r\n\r\n'
                'enabled=PackedStringArray("res://addons/mine/plugin.cfg")\r\n\r\n[rendering]\r\n\r\nname="Größe"\r\n')
        settings.write_bytes(mine.encode())
        _ = self.send()
        now = settings.read_bytes().decode()
        self.assertEqual(now, mine.replace('plugin.cfg")', 'plugin.cfg", "res://addons/blender_link/plugin.cfg")'))
        settings.write_bytes(mine.encode())  # unticked again: that is somebody's choice
        bpy.data.objects["Hut"].location.x = 2.0
        _ = self.send()
        self.assertEqual(settings.read_bytes().decode(), mine)
        # The link itself is brought up to date.
        script = self.project / "addons" / "blender_link" / "blender_link.gd"
        whole = script.read_bytes()
        script.write_text("old")
        _ = self.send()
        self.assertEqual(script.read_bytes(), whole)

    def test_landscape_has_its_colours(self) -> None:
        _ = landscape.build("HILLS", size=64.0, detail="LOW", rivers=0, lakes=0, waterfalls=0, density=0.0, name="Isle")
        means: list[np.ndarray] = []
        for detail in ("NONE", "LOW"):
            result = self.send(detail=detail)
            ground = next(name for name in result["sent"]["models"] if "Terrain" in name)
            level = self.read("Harbour.blenderlevel")
            self.assertIn(ground, [thing["of"] for thing in level["things"]])
            entry, = self.read(".link/state.json")["materials"].values()
            image = bpy.data.images.load(str(self.out / entry["pictures"]["base"]))
            values = np.array(image.pixels).reshape(-1, 4)[:, :3]
            self.assertGreater(float(values.std(axis=0).max()), 0.01)
            means.append(values.mean(axis=0))
            self.assertFalse(self.send()["changed"])
        np.testing.assert_allclose(means[0], means[1], atol=0.06)  # drawn in full, it is the same land

    def test_picture_of_how_rough(self) -> None:
        _ = put("Hut", box("Hut", 2.0, "Wood"), 0.0, 0.0, 1.0)
        self.pictured("Wood")
        _ = self.send()
        text = (self.out / "materials" / "Wood.tres").read_text()
        self.assertRegex(text, r'normal_texture = ExtResource\("\d"\)')
        self.assertRegex(text, r'roughness_texture = ExtResource\("\d"\)')
        self.assertIn("compress/normal_map=1", (self.out / "pictures" / "Bumps_normal.png.import").read_text())


LOOK = """
extends SceneTree

func _init() -> void:
	var out := {}
	var level: Node = load("res://blender/Harbour/Harbour.blenderlevel").instantiate()
	root.add_child(level)
	for node in level.find_children("*", "Node3D", true, false):
		var place := place_of(node)
		var about := {"kind": node.get_class()}
		if node is MeshInstance3D:
			var points := []
			for at: Vector3 in node.mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]:
				var there: Vector3 = place * at
				points.append([there.x, there.y, there.z])
			about["points"] = points
			about["material"] = node.mesh.surface_get_material(0).resource_path
		if node is MultiMeshInstance3D:
			about["buffer"] = Array(node.multimesh.buffer)
		if node is Light3D:
			about["energy"] = node.light_energy
		if node.find_children("*", "AnimationPlayer", false, false):
			var player: AnimationPlayer = node.find_children("*", "AnimationPlayer", false, false)[0]
			about["loops"] = {}
			for name in player.get_animation_list():
				about["loops"][name] = player.get_animation(name).loop_mode != Animation.LOOP_NONE
		out[str(level.get_path_to(node))] = about
	FileAccess.open("res://seen.json", FileAccess.WRITE).store_string(JSON.stringify(out))
	quit()

## Where a node is; it is not in the tree yet.
func place_of(node: Node) -> Transform3D:
	var above := node.get_parent()
	var place: Transform3D = place_of(above) if above is Node3D else Transform3D.IDENTITY
	return place * node.transform
"""


@unittest.skipUnless(GODOT, "there is no Godot here (AGENT_GODOT)")
class GodotTest(ProjectCase):
    def run_godot(self, *args: str) -> str:
        done = subprocess.run([GODOT, "--headless", "--path", str(self.project), *args], capture_output=True, text=True,
                              timeout=150, check=False, env={**os.environ, "HOME": str(self.kept)})
        return done.stdout + done.stderr

    def look(self) -> dict[str, dict[str, Any]]:
        said = self.run_godot("--import")
        self.assertNotIn("ERROR", said)
        (self.project / "look.gd").write_text(LOOK)
        said = self.run_godot("--script", "res://look.gd")
        self.assertTrue((self.project / "seen.json").is_file(), said)
        return json.loads((self.project / "seen.json").read_text())

    def test_everything_is_where_it_was(self) -> None:
        things = self.harbour()
        _ = self.send()
        seen = self.look()
        turn = np.array(((1, 0, 0), (0, 0, 1), (0, -1, 0)), dtype=np.float64)

        def there(obj: bpy.types.Object, place: Matrix) -> set[tuple[float, ...]]:
            return {tuple(np.round(turn @ np.array(place @ v.co), 2) + 0.0) for v in obj.data.vertices}

        def points(at: str) -> set[tuple[float, ...]]:
            found = [each["points"] for name, each in seen.items() if name.startswith(at) and "points" in each]
            return {tuple(np.round(each, 2) + 0.0) for part in found for each in part}

        for name in ("Rock.A", "Rock.B", "Hut", "Ground", "Guard Body"):
            at = "Guard" if name == "Guard Body" else name.replace(".", "_")
            self.assertEqual(points(at), there(things[name], things[name].matrix_world), name)
        pole = bpy.data.objects["Pole"]
        self.assertEqual(points("Post_001/Pole"), there(pole, things["Post.001"].matrix_world @ pole.matrix_world))
        self.assertLessEqual({"DirectionalLight3D", "OmniLight3D", "SpotLight3D", "Marker3D"},
                             {each["kind"] for each in seen.values()})
        self.assertEqual({name.split("/")[0] for name, each in seen.items() if each["kind"] == "StaticBody3D"},
                         {"Rock_A", "Rock_B", "Hut", "Ground", "Post_001"})  # solid; what is scattered is not
        rows = np.concatenate([np.reshape(each["buffer"], (-1, 3, 4)) for each in seen.values() if "buffer" in each])
        wanted = np.array([v.co for v in things["Meadow"].data.vertices]) @ turn.T
        self.assertEqual({tuple(np.round(each, 2) + 0.0) for each in rows[:, :, 3]},
                         {tuple(np.round(each, 2) + 0.0) for each in wanted})
        self.assertEqual([each["loops"] for each in seen.values() if "loops" in each], [{"Wave": True}])
        self.assertTrue(all(each["material"].startswith("res://blender/Harbour/materials/")
                            for each in seen.values() if "material" in each))


if __name__ == "__main__":
    unittest.main()
