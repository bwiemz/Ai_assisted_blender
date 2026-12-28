# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUninitializedInstanceVariable=false
# pyright: reportArgumentType=false, reportCallIssue=false, reportUnannotatedClassAttribute=false
# pyright: reportOptionalSubscript=false, reportPrivateUsage=false

"""
``agent.export.sync``: what a scene sends the first time and after each kind of change, and what the script beside it
makes of that in a stand-in for the Unreal Editor (``unreal_stand_in.py``). None of it has Unreal itself.
"""

import json
import math
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import _mcp, export, landscape, terrain, toon
from agent.export import _fingerprint, _gathered, sync
from agent.export._looks import look
from agent.texture import _png
from mathutils import Euler, Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))

import unreal_stand_in as stand_in

NOTHING: dict[str, list[str]] = {kind: [] for kind in ("models", "figures", "materials", "pictures", "lands", "cells")}


def link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    return obj


def box(name: str, size: float = 1.0, material: str | None = None) -> bpy.types.Mesh:
    """A cube's mesh with UVs."""
    bpy.ops.mesh.primitive_cube_add(size=size)
    obj = bpy.context.object
    assert obj is not None
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    bpy.data.objects.remove(obj)
    mesh.name = name
    if material is not None:
        mesh.materials.append(bpy.data.materials.get(material) or bpy.data.materials.new(material))
    return mesh


def put(name: str, mesh: bpy.types.Mesh, *at: float) -> bpy.types.Object:
    obj = link(bpy.data.objects.new(name, mesh))
    obj.location = at
    return obj


def files(folder: Path) -> dict[str, tuple[int, int, int]]:
    """Every file with when it was written, how long it is, and its number: one written anew is another file. Windows'
    clock moves in steps that two sends can fall into one of."""
    found = {path.relative_to(folder).as_posix(): path.stat() for path in folder.rglob("*") if path.is_file()}
    return {name: (stat.st_mtime_ns, stat.st_size, stat.st_ino) for name, stat in found.items()}


def corners(fbx: Path) -> tuple[list[float], list[float]]:
    """The least and greatest coordinates (m) of all the meshes in an FBX file."""
    before = set(bpy.data.objects)
    _ = bpy.ops.import_scene.fbx(filepath=str(fbx))
    bpy.context.view_layer.update()
    made = [obj for obj in bpy.data.objects if obj not in before]
    points = np.array([obj.matrix_world @ v.co for obj in made if obj.type == 'MESH' for v in obj.data.vertices])
    bpy.data.batch_remove(made)
    return points.min(axis=0).tolist(), points.max(axis=0).tolist()


def rig(at: tuple[float, float, float] = (5.0, 4.0, 0.0)) -> tuple[bpy.types.Object, bpy.types.Object]:
    """An armature of two bones and the box it deforms, stood at ``at`` and turned."""
    bones = link(bpy.data.objects.new("Guard", bpy.data.armatures.new("Guard")))
    bpy.context.view_layer.objects.active = bones
    bpy.ops.object.mode_set(mode='EDIT')
    assert isinstance(bones.data, bpy.types.Armature)
    root = bones.data.edit_bones.new("root")
    root.head, root.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 0.5)
    tip = bones.data.edit_bones.new("tip")
    tip.head, tip.tail, tip.parent = (0.0, 0.0, 0.5), (0.0, 0.0, 1.0), root
    bpy.ops.object.mode_set(mode='OBJECT')
    body = put("Guard Body", box("Guard Body", 1.0, "Cloth"), 0.0, 0.0, 0.5)
    for index, bone in enumerate(("root", "tip")):
        group = body.vertex_groups.new(name=bone)
        group.add([v.index for v in body.data.vertices if (v.co.z > 0) == bool(index)], 1.0, 'REPLACE')
    modifier = body.modifiers.new("Armature", 'ARMATURE')
    modifier.object = bones
    body.parent = bones
    bones.location = at
    bones.rotation_euler = Euler((0.0, 0.0, math.radians(90.0)))
    bpy.context.view_layer.update()
    return bones, body


def picture(name: str, *, alpha: bool = False) -> bpy.types.Image:
    """An image of four colours, clear on its left half with ``alpha``."""
    image = bpy.data.images.new(name, 4, 4, alpha=True)
    values = np.ones((4, 4, 4), dtype=np.float32)
    values[:2, :, 0], values[:, :2, 1] = 0.2, 0.4
    values[:, :2, 3] = 0.0 if alpha else 1.0
    image.pixels.foreach_set(values.ravel())
    image.pack()
    return image


def shaded(name: str, **nodes: tuple[str, dict[str, Any], dict[str, Any]]) -> bpy.types.Material:
    """
    A material of ``nodes``, by their names: type, properties and inputs. An input is a number, a colour, or
    ``(node, output)``; the node ``out`` is what the material shows.
    """
    material = bpy.data.materials.new(name)
    tree: Any = material.node_tree
    tree.nodes.clear()
    made = {key: tree.nodes.new(kind) for key, (kind, _set, _in) in nodes.items()}
    for key, (_kind, settings, inputs) in nodes.items():
        for setting, value in settings.items():
            setattr(made[key], setting, value)
        for where, value in inputs.items():
            socket = next(each for each in made[key].inputs if where in (each.identifier, each.name))
            if isinstance(value, tuple) and value[0] in made:
                tree.links.new(made[value[0]].outputs[value[1]], socket)
            else:
                socket.default_value = value
    return material


def with_shader(name: str, shader: tuple[str, str], **nodes: Any) -> bpy.types.Material:
    return shaded(name, **nodes, out=("ShaderNodeOutputMaterial", {}, {"Surface": shader}))


def leaves(name: str = "Leaves") -> bpy.types.Material:
    """Leaves as ``agent.landscape`` makes them: light through them, and the alpha of their picture cuts out both."""
    return with_shader(
        name, ("cut", "Shader"),
        painted=("ShaderNodeTexImage", {"image": picture(f"{name} Atlas", alpha=True)}, {}),
        shade=("ShaderNodeHueSaturation", {}, {"Color": ("painted", "Color"), "Value": 0.9}),
        chance=("ShaderNodeObjectInfo", {}, {}),
        turned=("ShaderNodeMix", {"data_type": 'RGBA'}, {"Factor_Float": ("chance", "Random"), "A_Color": ("shade", "Color"),
                                                        "B_Color": (0.8, 0.3, 0.0, 1.0)}),
        leaf=("ShaderNodeBsdfPrincipled", {}, {"Base Color": ("turned", "Result"), "Roughness": 0.7}),
        through=("ShaderNodeBsdfTranslucent", {}, {"Color": ("turned", "Result")}),
        both=("ShaderNodeMixShader", {}, {"Fac": 0.35, "Shader": ("leaf", "BSDF"), "Shader_001": ("through", "BSDF")}),
        clear=("ShaderNodeBsdfTransparent", {}, {}),
        cut=("ShaderNodeMixShader", {}, {"Fac": ("painted", "Alpha"), "Shader": ("clear", "BSDF"),
                                         "Shader_001": ("both", "Shader")}))


def drawn_lines(name: str, uv_map: str) -> bpy.types.Material:
    """Lines drawn over a face, as ``agent.expressions.overlay`` makes them: flat, and laid by a UV map of their own."""
    material = with_shader(
        name, ("cut", "Shader"),
        uv=("ShaderNodeUVMap", {"uv_map": uv_map}, {}),
        painted=("ShaderNodeTexImage", {"image": picture(f"{name} Picture", alpha=True)}, {"Vector": ("uv", "UV")}),
        limit=("ShaderNodeMath", {"operation": 'GREATER_THAN'}, {"Value": ("painted", "Alpha"), "Value_001": 0.5}),
        flat=("ShaderNodeEmission", {}, {"Color": ("painted", "Color")}),
        clear=("ShaderNodeBsdfTransparent", {}, {}),
        cut=("ShaderNodeMixShader", {}, {"Fac": ("limit", "Value"), "Shader": ("clear", "BSDF"),
                                         "Shader_001": ("flat", "Emission")}))
    material["agent_overlay"] = "{}"
    return material


class Case(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_sync_test_"))
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        self.out = self.folder / "unreal"

    def send(self, **given: Any) -> dict[str, Any]:
        return sync.send(**{"folder": str(self.out), "name": "Harbour", **given})

    def sent(self, **given: Any) -> dict[str, list[str]]:
        """What a send wrote, by kind, only the kinds with any."""
        result = self.send(**given)
        self.assertEqual(result["failed"], {})
        return {kind: names for kind, names in result["sent"].items() if names}

    def state(self) -> dict[str, Any]:
        return json.loads((self.out / "sync.json").read_text())

    def village(self) -> dict[str, bpy.types.Object]:
        """Three rocks of one mesh, two of them in one cell, and a hut."""
        rock = box("Rock", 1.0, "Stone")
        return {"a": put("Rock.A", rock, 10.0, 10.0, 0.0), "b": put("Rock.B", rock, 20.0, 10.0, 0.0),
                "c": put("Rock.C", rock, 200.0, 10.0, 0.0), "hut": put("Hut", box("Hut", 4.0, "Wood"), 30.0, 30.0, 2.0)}


class SendTest(Case):
    def test_nothing_changed_writes_nothing(self) -> None:
        self.village()
        first = self.send()
        self.assertEqual(first["sent"], {**NOTHING, "models": ["Hut", "Rock"], "materials": ["MI_Stone", "MI_Wood"],
                                         "cells": ["0,0", "1,0"]})
        self.assertTrue(first["changed"] and first["written"])
        before = files(self.out)
        again = self.send()
        self.assertFalse(again["changed"] or again["written"])
        self.assertEqual(again["sent"], NOTHING)
        self.assertEqual(again["unchanged"], {"models": 2, "figures": 0, "materials": 2, "pictures": 0, "lands": 0,
                                              "cells": 2})
        self.assertEqual(again["revision"], first["revision"])
        for name, size in (("Hut", 4.0), ("Rock", 1.0)):  # the mesh itself, about the origin
            np.testing.assert_allclose(corners(self.out / "models" / name / f"SM_{name}.fbx"),
                                       ([-size / 2] * 3, [size / 2] * 3), atol=1e-5)
        self.assertEqual(files(self.out), before)

    def test_change_sends_only_itself(self) -> None:
        things = self.village()
        _ = self.send()
        before = files(self.out)
        things["c"].location.x += 5.0
        self.assertEqual(self.sent(), {"cells": ["1,0"]})
        changed = {name for name, stamp in files(self.out).items() if before.get(name) != stamp}
        self.assertEqual(changed, {"cells/1_0.json", "sync.json", "sync_Harbour.py"})
        things["hut"].data.vertices[0].co.x -= 1.0
        self.assertEqual(self.sent(), {"models": ["Hut"]})
        bpy.data.materials["Stone"].diffuse_color = (0.2, 0.3, 0.4, 1.0)
        bpy.data.materials["Stone"].roughness = 0.9
        self.assertEqual(self.sent(), {"materials": ["MI_Stone"]} if self.plain("MI_Stone") else {})
        things["b"].location.x = 150.0
        self.assertEqual(self.sent(), {"cells": ["0,0", "1,0"]})

    def plain(self, name: str) -> bool:
        """Whether the material ``name`` is taken from what the viewport shows."""
        return bool(self.state()["materials"][name]["approximate"])

    def test_material_value(self) -> None:
        self.village()
        _ = self.send()
        shader = next(node for node in bpy.data.materials["Stone"].node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
        shader.inputs["Base Color"].default_value = (0.1, 0.2, 0.3, 1.0)
        shader.inputs["Roughness"].default_value = 0.75
        self.assertEqual(self.sent(), {"materials": ["MI_Stone"]})
        entry = self.state()["materials"]["MI_Stone"]
        self.assertEqual((entry["color"], entry["roughness"], entry["blend"]), ([0.1, 0.2, 0.3], 0.75, "OPAQUE"))

    def test_renames_keep_their_names(self) -> None:
        things = self.village()
        _ = self.send()
        things["a"].data.name = "Boulder"
        things["a"].name = "First"
        result = self.send()
        self.assertEqual(result["sent"], NOTHING)
        self.assertEqual(result["renamed"], {"Rock": "Boulder"})
        self.assertTrue(result["written"])
        self.assertEqual(set(self.state()["models"]), {"Hut", "Rock"})
        # Renamed and changed at once: known by its new name now.
        things["a"].data.vertices[0].co.x -= 0.5
        self.assertEqual(self.sent(), {"models": ["Rock"]})
        # A material's name is its slot's, so what wears it goes too; its instance stays the same.
        bpy.data.materials["Wood"].name = "Oak"
        self.assertEqual(self.sent(), {"models": ["Hut"]})
        self.assertEqual(self.state()["models"]["Hut"]["slots"], {"Oak": "MI_Wood"})

    def test_removed_and_back(self) -> None:
        things = self.village()
        _ = self.send()
        hut = things["hut"].data
        bpy.data.objects.remove(things["hut"])
        result = self.send()
        self.assertEqual(result["gone"], {**NOTHING, "models": ["Hut"], "materials": ["MI_Wood"]})
        self.assertEqual(result["sent"], {**NOTHING, "cells": ["0,0"]})
        self.assertFalse((self.out / "models" / "Hut").exists())
        self.assertEqual(sync.status(self.out)["unused"], ["/Game/Harbour/Hut/SM_Hut"])
        _ = put("Other", box("hut", 2.0), 60.0, 0.0, 0.0)  # may not take its name, as Unreal has it still
        self.assertEqual(self.sent()["models"], ["hut_2"])
        _ = put("Hut", hut, 30.0, 30.0, 2.0)
        self.assertEqual(self.sent()["models"], ["Hut"])
        self.assertEqual(sync.status(self.out)["unused"], [])

    def test_noise_is_no_change(self) -> None:
        mesh = box("Rock")
        made = _fingerprint.of_mesh(mesh)
        uvs = np.empty(2 * len(mesh.loops), dtype=np.float32)
        mesh.uv_layers[0].uv.foreach_get("vector", uvs)
        mesh.uv_layers[0].uv.foreach_set("vector", np.nextafter(uvs, np.float32(2.0)))
        noisy = _fingerprint.of_mesh(mesh)
        self.assertNotEqual(noisy.exact, made.exact)
        self.assertTrue(noisy.same(made))
        uvs[3] += 0.001
        mesh.uv_layers[0].uv.foreach_set("vector", uvs)
        self.assertFalse(_fingerprint.of_mesh(mesh).same(made))
        mesh.uv_layers[0].uv.foreach_set("vector", uvs[::-1].copy())
        self.assertFalse(_fingerprint.of_mesh(mesh).same(made))

    def test_one_mesh_shown_in_two_ways(self) -> None:
        """Another material on the object, or a modifier, is another model; the same again is the same."""
        rock = box("Rock", 1.0, "Stone")
        plain, mossy, round_one, round_two = (put(f"Rock.{letter}", rock, 3.0 * index, 0.0, 0.0)
                                              for index, letter in enumerate("ABCD"))
        mossy.material_slots[0].link = 'OBJECT'
        mossy.material_slots[0].material = bpy.data.materials.new("Moss")
        for obj in (round_one, round_two):
            obj.modifiers.new("Bevel", 'BEVEL').segments = 3
        _ = plain
        self.assertEqual(self.sent()["models"], ["Rock", "Rock_B", "Rock_C"])
        state = self.state()["models"]
        self.assertEqual(state["Rock_B"]["slots"], {"Moss": "MI_Moss"})
        self.assertEqual(state["Rock_C"]["sources"], ["object:Rock.C", "object:Rock.D"])
        cell = json.loads((self.out / "cells" / "0_0.json").read_text())["models"]
        self.assertEqual({name: len(each["rows"]) for name, each in cell.items()}, {"Rock": 1, "Rock_B": 1, "Rock_C": 2})
        self.assertEqual(self.send()["sent"], NOTHING)

    def test_places(self) -> None:
        """Each row is ``export_layout``'s transform, in Unreal's axes, for turned, scaled and mirrored things."""
        rock = box("Rock")
        obj = put("Rock", rock, 1.0, 2.0, 3.0)
        obj.rotation_euler = Euler((0.3, -0.4, 2.0))
        obj.scale = (1.5, -0.5, 2.0)
        bpy.context.view_layer.update()
        _ = self.send(cell_size=16.0)
        laid = export.layout.export_layout([obj], str(self.folder / "Level.json"))
        wanted = json.loads(Path(laid["filepath"]).read_text())["placements"][0]["transform"]
        row = json.loads((self.out / "cells" / "0_0.json").read_text())["models"]["Rock"]["rows"][0]
        for held, name in ((row[0:3], "location"), (row[3:7], "rotation"), (row[7:10], "scale")):
            np.testing.assert_allclose(held, wanted[name], atol=1e-2 if name == "location" else 1e-4)

    def test_put_there_by_others(self) -> None:
        """Collection instances and scattered points place models as objects do."""
        rock = box("Rock")
        group = bpy.data.collections.new("Group")
        source = bpy.data.objects.new("Rock", rock)
        group.objects.link(source)
        for x in (0.0, 50.0):
            empty = link(bpy.data.objects.new("Put", None))
            empty.instance_type, empty.instance_collection = 'COLLECTION', group
            empty.location.x = x
        tree = bpy.data.node_groups.new("Row", 'GeometryNodeTree')
        tree.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        line, cone, on, end = (tree.nodes.new(kind) for kind in (
            "GeometryNodeMeshLine", "GeometryNodeMeshCone", "GeometryNodeInstanceOnPoints", "NodeGroupOutput"))
        line.inputs["Count"].default_value = 5
        line.inputs["Offset"].default_value = (0.0, 2.0, 0.0)
        tree.links.new(line.outputs[0], on.inputs["Points"])
        tree.links.new(cone.outputs[0], on.inputs["Instance"])
        tree.links.new(on.outputs[0], end.inputs[0])
        put("Row", bpy.data.meshes.new("Row"), 0.0, 1.0, 0.0).modifiers.new("Row", 'NODES').node_group = tree
        self.assertEqual(len(self.sent()["models"]), 2)
        cell = json.loads((self.out / "cells" / "0_0.json").read_text())["models"]
        self.assertEqual(sorted(len(each["rows"]) for each in cell.values()), [2, 5])
        self.assertEqual(self.send()["sent"], NOTHING)

    def test_levels_collision_and_sockets(self) -> None:
        """They go with their object, and all of it from the origin, wherever that stands; the scene stays as it was."""
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, location=(40.0, 5.0, 1.0))
        ball = bpy.context.object
        assert ball is not None
        ball.name = "Ball"
        ball.rotation_euler.z = 0.7
        bpy.context.view_layer.update()
        _ = export.make_lods(ball, ratios=(1.0, 0.5))
        _ = export.make_collision(ball, kind='BOX')
        _ = export.add_socket(ball, "Top", location=(0.0, 0.0, 1.0))
        bpy.context.view_layer.update()
        before = {obj.name: (tuple(tuple(row) for row in obj.matrix_world), obj.parent) for obj in bpy.data.objects}
        meshes = len(bpy.data.meshes)
        self.assertEqual(self.sent()["models"], ["Ball"])
        self.assertEqual({obj.name: (tuple(tuple(row) for row in obj.matrix_world), obj.parent)
                          for obj in bpy.data.objects}, before)
        self.assertEqual((len(bpy.data.meshes), len(bpy.data.scenes)), (meshes, 1))
        self.assertEqual({part[key]["of"] for key in ("agent_lod", "agent_collision", "agent_socket")
                          for part in bpy.data.objects if key in part}, {"Ball"})
        self.assertEqual(self.send()["sent"], NOTHING)
        manifest = json.loads((self.out / "models" / "Ball" / "manifest.json").read_text())
        self.assertEqual(len(manifest["lods"]), 2)
        self.assertEqual(len(manifest["collision"]), 1)
        self.assertEqual([socket["name"] for socket in manifest["sockets"]], ["Top"])
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        bpy.ops.import_scene.fbx(filepath=str(self.out / "models" / "Ball" / "SM_Ball.fbx"))
        bpy.context.view_layer.update()
        self.assertEqual({obj.name for obj in bpy.data.objects}, {"Ball", "UBX_Ball_00", "SOCKET_Top"})  # Unreal's names
        for name in ("Ball", "UBX_Ball_00"):
            obj = bpy.data.objects[name]
            points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
            np.testing.assert_allclose(points.max(axis=0) + points.min(axis=0), 0.0, atol=1e-3)
        np.testing.assert_allclose(bpy.data.objects["SOCKET_Top"].matrix_world.translation, (0.0, 0.0, 1.0), atol=1e-4)

    def test_figure(self) -> None:
        """A figure is exported from the origin and stays where it stood; moving it sends no file of its."""
        bones, body = rig()
        was = [obj.matrix_world.copy() for obj in (bones, body)]
        self.assertEqual({kind: names for kind, names in self.sent().items() if kind != "materials"},
                         {"figures": ["Guard"]})
        for obj, world in zip((bones, body), was, strict=True):
            np.testing.assert_allclose(obj.matrix_world, world, atol=1e-6)
        place = self.state()["figures"]["Guard"]["place"]
        np.testing.assert_allclose(place[:3], (500.0, -400.0, 0.0), atol=1e-2)
        before = files(self.out)
        bones.location.x = 7.0
        result = self.send()
        self.assertEqual((result["sent"], result["written"]), (NOTHING, True))
        self.assertEqual({name for name, stamp in files(self.out).items() if before[name] != stamp},
                         {"sync.json", "sync_Harbour.py"})
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        bpy.ops.import_scene.fbx(filepath=str(self.out / "figures" / "Guard" / "SK_Guard.fbx"))
        bpy.context.view_layer.update()
        mesh = next(obj for obj in bpy.data.objects if obj.type == 'MESH')
        corners = np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices])
        np.testing.assert_allclose(corners.mean(axis=0)[:2], 0.0, atol=1e-3)

    def test_what_a_bone_carries(self) -> None:
        """An eye that hangs on a bone goes with the figure, not as a thing of its own; posing it sends nothing."""
        bones, _body = rig()
        eye = put("Guard Eye", box("Guard Eye", 0.2, "Iris"), 0.0, 0.0, 0.0)
        eye.parent, eye.parent_type, eye.parent_bone = bones, 'BONE', "tip"
        loose = put("Lamp", box("Lamp", 0.2, "Iris"), 0.0, 0.0, 0.0)  # its bones deform nothing
        stick = link(bpy.data.objects.new("Stick", bones.data.copy()))
        loose.parent, loose.parent_type, loose.parent_bone = stick, 'BONE', "tip"
        bpy.context.view_layer.update()
        sent = self.sent()
        self.assertEqual((sent["figures"], sent["models"]), (["Guard"], ["Lamp"]))
        self.assertEqual(set(self.state()["figures"]["Guard"]["slots"]), {"Cloth", "Iris"})
        bones.pose.bones["tip"].rotation_mode = 'XYZ'
        bones.pose.bones["tip"].rotation_euler = (0.4, 0.2, 0.0)
        self.assertEqual(self.sent(), {})
        eye.location.x = 0.1
        self.assertEqual(self.sent(), {"figures": ["Guard"]})
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        bpy.ops.import_scene.fbx(filepath=str(self.out / "figures" / "Guard" / "SK_Guard.fbx"))
        self.assertEqual({obj.name for obj in bpy.data.objects if obj.type == 'MESH'}, {"Guard Body", "Guard Eye"})

    def test_pictures_on_another_uv_map(self) -> None:
        """Engines read a mesh's first UV map: what a picture is laid by is written there, in the files only."""
        _bones, body = rig()
        hut = box("Hut", 1.0, "Wood")
        for mesh in (body.data, hut):
            mesh.materials.append(drawn_lines(f"Lines {mesh.name}", "Over"))
            mesh.polygons[2].material_index = 1
            over = mesh.uv_layers.new(name="Over")
            over.uv.foreach_set("vector", np.linspace(0.1, 0.9, 2 * len(mesh.loops), dtype=np.float32))
        put("Hut", hut, 20.0, 0.0, 0.0)

        def maps(mesh: Any) -> list[npt.NDArray[np.float32]]:
            out = [np.empty(2 * len(mesh.loops), dtype=np.float32) for _ in mesh.uv_layers]
            for held, layer in zip(out, mesh.uv_layers, strict=True):
                layer.uv.foreach_get("vector", held)
            return [held.reshape(-1, 2) for held in out]

        want: dict[str, tuple[list[npt.NDArray[np.float32]], list[int]]] = {
            mesh.name: (maps(mesh), list(mesh.polygons[2].loop_indices)) for mesh in (body.data, hut)}
        _ = self.sent()
        for mesh in (body.data, hut):
            for now, was in zip(maps(mesh), want[mesh.name][0], strict=True):
                np.testing.assert_array_equal(now, was)
        for file in ("figures/Guard/SK_Guard.fbx", "models/Hut/SM_Hut.fbx"):
            bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
            bpy.ops.import_scene.fbx(filepath=str(self.out / file))
            mesh = next(obj.data for obj in bpy.data.objects if obj.type == 'MESH')
            (first, over), lined = want["Guard Body" if "Guard" in file else "Hut"]
            wanted = first.copy()
            wanted[lined] = over[lined]
            found = {tuple(np.round(uv, 4).tolist()) for uv in maps(mesh)[0]}
            self.assertEqual(found, {tuple(np.round(uv, 4).tolist()) for uv in wanted}, file)

    def test_one_failure_does_not_stop_the_rest(self) -> None:
        self.village()
        real = export.export_asset

        def refuses(objects: Any, **given: Any) -> Any:
            if given["name"] == "Hut":
                raise ValueError("no such hut")
            return real(objects, **given)

        with mock.patch.object(sync, "export_asset", refuses):
            result = self.send()
        self.assertEqual(result["failed"], {"Hut": "no such hut"})
        self.assertEqual(result["sent"]["models"], ["Rock"])
        cell = json.loads((self.out / "cells" / "0_0.json").read_text())["models"]
        self.assertEqual(set(cell), {"Rock"})
        self.assertEqual(self.sent(), {"models": ["Hut"], "cells": ["0,0"]})
        self.assertEqual(self.send()["sent"], NOTHING)

    def test_pictures(self) -> None:
        """An image goes as a file, under a name that lasts, and again only when it is painted on."""
        self.village()
        path = _png.write_png(self.folder / "bark.png", np.full((8, 8, 3), 0.5, dtype=np.float32), bit_depth=8)
        image = bpy.data.images.load(str(path))
        nodes = bpy.data.materials["Wood"].node_tree
        shader = next(node for node in nodes.nodes if node.type == 'BSDF_PRINCIPLED')
        node = nodes.nodes.new('ShaderNodeTexImage')
        node.image = image
        nodes.links.new(node.outputs["Color"], shader.inputs["Base Color"])
        _ = self.send()
        state = self.state()
        self.assertEqual(state["materials"]["MI_Wood"]["pictures"]["color"]["picture"], "T_bark_png")
        self.assertTrue((self.out / state["pictures"]["T_bark_png"]["file"]).is_file())
        image.name = "Bark"
        self.assertEqual(self.sent(), {})
        image.pixels[0] = 1.0
        image.update()
        self.assertEqual(self.sent(), {"pictures": ["T_bark_png"]})
        self.assertEqual(self.send()["sent"], NOTHING)

    def test_landscape(self) -> None:
        """A landscape keeps its frame while its heights stay within it, and is a mesh when asked."""
        rng = np.random.default_rng(1)
        land = terrain.Heightfield(rng.random((65, 65), dtype=np.float32) * 10.0, 2.0)
        ground = terrain.to_mesh(land, name="Ground")
        ground["agent_field"] = {"width": 65, "height": 65, "cell_size": 2.0}
        self.assertEqual(self.sent(), {"lands": ["Ground"]})
        first = self.state()["lands"]["Ground"]
        self.assertEqual(first["frame"]["resolution"], [505, 505])  # the least Unreal recommends
        self.assertTrue((self.out / first["file"]).is_file())
        ground.data.vertices[100].co.z += 1.0
        self.assertEqual(self.sent(), {"lands": ["Ground"]})
        self.assertEqual(self.state()["lands"]["Ground"]["frame"], first["frame"])
        ground.data.vertices[100].co.z += 40.0
        self.assertEqual(self.sent(), {"lands": ["Ground"]})
        self.assertNotEqual(self.state()["lands"]["Ground"]["frame"], first["frame"])
        self.assertEqual(self.send()["sent"], NOTHING)
        result = self.send(terrain="MESH")
        self.assertEqual((result["sent"]["models"], result["gone"]["lands"]), (["Ground"], ["Ground"]))

    def test_landscape_heights(self) -> None:
        """The picture's levels, scale and centre give back the heights where Blender has them."""
        y, x = (each.astype(np.float32) for each in np.meshgrid(*[np.linspace(0.0, 126.0, 127)] * 2, indexing="ij"))
        ground = terrain.to_mesh(terrain.Heightfield(x * 0.5 + y * 0.1, 1.0), name="Slope")
        ground["agent_field"] = {"width": 127, "height": 127, "cell_size": 1.0}
        ground.location = (100.0, 50.0, 3.0)
        _ = self.send()
        entry = self.state()["lands"]["Slope"]
        self.assertEqual(entry["frame"]["centre"][:2], [10000.0, -5000.0])
        image = bpy.data.images.load(str(self.out / entry["file"]))
        image.colorspace_settings.name = 'Non-Color'
        # Blender reads the last row of a picture first: the south one, as Unreal's Y runs south from the first.
        values = np.array(image.pixels[:], dtype=np.float64).reshape(505, 505, -1)[:, :, 0] * 65535.0
        # Unreal: a level's height is (level - 32768) / 128 of the Z scale, from the landscape's own.
        heights = (values - 32768.0) / 128.0 * entry["frame"]["scale"][2] + entry["frame"]["centre"][2]
        y, x = np.meshgrid(*[np.linspace(0.0, 126.0, 505)] * 2, indexing="ij")
        np.testing.assert_allclose(heights, (x * 0.5 + y * 0.1 + 3.0) * 100.0, atol=1.0)

    def test_scope_dry_run_and_memory(self) -> None:
        things = self.village()
        rocks = bpy.data.collections.new("Rocks")
        bpy.context.scene.collection.children.link(rocks)
        rocks.objects.link(things["a"])
        result = self.send(collection=rocks, dry_run=True)
        self.assertTrue(result["changed"])
        self.assertFalse(result["written"] or self.out.exists())
        self.assertNotIn("agent_sync", bpy.context.scene)
        self.assertEqual(self.sent(collection="Rocks")["models"], ["Rock"])
        rocks.objects.link(things["hut"])
        self.assertEqual({k: v for k, v in sync.send()["sent"].items() if v},
                         {"models": ["Hut"], "materials": ["MI_Wood"], "cells": ["0,0"]})
        elsewhere = self.send(collection="", folder=str(self.folder / "all"))
        self.assertEqual(elsewhere["sent"]["models"], ["Hut", "Rock"])
        self.assertEqual(elsewhere["sent"]["cells"], ["0,0", "1,0"])
        _ = self.send(collection=rocks)
        for name in ("Harbour", "Other"):
            with self.assertRaisesRegex(ValueError, "folder of its own"):
                _ = self.send(name=name, collection=None if name == "Other" else self.other_scope())

    def other_scope(self) -> bpy.types.Collection:
        other = bpy.data.collections.new("Others")
        bpy.context.scene.collection.children.link(other)
        return other

    def test_options(self) -> None:
        """A setting of ``export_asset`` for one thing counts as a change of that thing."""
        self.village()
        _ = self.send()
        self.assertEqual(self.sent(options={"Hut": {"collision": False}}), {"models": ["Hut"]})
        self.assertEqual(sync.send()["sent"], NOTHING)

    def test_bad_input(self) -> None:
        self.village()
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"collection": "None Such"}, ValueError, "collection must be"),
            ({"collection": 3}, ValueError, "collection must be"),
            ({"name": " "}, ValueError, "what the level is called"),
            ({"folder": 3}, ValueError, "path of a folder"),
            ({"folder": "somewhere"}, ValueError, "whole path"),
            ({"folder": "//unreal"}, ValueError, "not saved"),
            ({"folder": None}, ValueError, "which folder"),
            ({"cell_size": 0.0}, ValueError, "cell_size"),
            ({"cell_size": "wide"}, TypeError, "cell_size"),
            ({"terrain": "SEA"}, ValueError, "LANDSCAPE, MESH"),
            ({"options": 3}, TypeError, "options must say"),
            ({"options": {"Hut": 3}}, TypeError, "settings of export_asset"),
            ({"options": {"Hut": {"target": "UNITY"}}}, ValueError, "what can be set"),
            ({"dry_run": "no"}, TypeError, "dry_run"),
        ]
        for given, kind, words in cases:
            with self.subTest(given=given), self.assertRaisesRegex(kind, words):
                _ = self.send(**given)
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        (self.out / "sync.json").write_text('{"format": "OTHER"}')
        with self.assertRaisesRegex(ValueError, "another folder"):
            _ = self.send()
        (self.out / "sync.json").write_text("{")
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            _ = self.send()
        with self.assertRaisesRegex(ValueError, "not sent anywhere"):
            _ = sync.status()

    def test_what_is_left_out_is_told(self) -> None:
        self.village()
        _ = link(bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", 'SUN')))
        _ = link(bpy.data.objects.new("Eye", bpy.data.cameras.new("Eye")))
        hidden = put("Hidden", box("Hidden"), 0.0, 0.0, 0.0)
        hidden.hide_viewport = True
        put("Cutter", box("Cutter"), 0.0, 0.0, 0.0).hide_render = True
        put("Mist", box("Mist", 50.0, "Fog"), 0.0, 0.0, 0.0)
        tree = bpy.data.materials["Fog"].node_tree
        end = next(node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL')
        tree.links.remove(end.inputs["Surface"].links[0])
        tree.links.new(tree.nodes.new('ShaderNodeVolumeScatter').outputs[0], end.inputs["Volume"])
        result = self.send()
        self.assertEqual(sorted(name for names in result["skipped"].values() for name in names),
                         ["Cutter", "Eye", "Mist", "Sun"])
        self.assertEqual(result["sent"]["models"], ["Hut", "Rock"])


class UnrealTest(Case):
    @override
    def setUp(self) -> None:
        super().setUp()
        self.editor = stand_in.Editor(self.folder / "Saved")

    def run_in_unreal(self, *words: str) -> dict[str, Any]:
        report = self.editor.run(self.out / "sync_Harbour.py", *words)
        return report

    def took(self, *words: str) -> dict[str, Any]:
        """A run with nothing amiss."""
        report = self.run_in_unreal(*words)
        self.assertEqual(report["problems"], [])
        return report

    def test_first_time_and_again(self) -> None:
        self.village()
        _ = self.send()
        report = self.took()
        self.assertEqual(report["placed"], ["cell 0,0", "cell 1,0"])
        self.assertEqual(sorted(report["imported"]), ["Hut", "Rock"])
        self.assertEqual(self.editor.placed(), {
            "SM_Hut": [(3000.0, -3000.0, 200.0)],
            "SM_Rock": [(1000.0, -1000.0, 0.0), (2000.0, -1000.0, 0.0), (20000.0, -1000.0, 0.0)]})
        rock = self.editor.assets["/Game/Harbour/Rock/SM_Rock"]
        self.assertEqual(rock.values["static_materials"][0].values["material_interface"].path,
                         "/Game/Harbour/Materials/MI_Stone")
        for name in ("SM_Hut", "SM_Rock"):
            self.assertTrue(all(asset.saves for path, asset in self.editor.assets.items() if path.endswith(name)))
        self.assertEqual({actor.root_component.mobility for actor in self.editor.level.actors}, {"STATIC"})
        self.assertEqual(sync.status(self.out)["answer"]["revision"], 1)
        self.editor.imports.clear()
        self.editor.level.reopen()
        report = self.took()
        self.assertEqual((self.editor.imports, self.editor.level.fetched), ([], []))
        self.assertEqual([report[what] for what in ("imported", "materials", "placed", "updated", "removed", "advice")],
                         [[]] * 6)

    def test_loads_and_changes_only_what_is_sent(self) -> None:
        things = self.village()
        _ = self.send()
        _ = self.took()
        self.editor.level.reopen()
        self.editor.imports.clear()
        things["c"].location.x += 5.0
        _ = self.send()
        report = self.took()
        self.assertEqual((report["updated"], report["placed"]), (["cell 1,0"], []))
        self.assertEqual(self.editor.level.fetched, ["Harbour_1_0"])
        self.assertEqual(self.editor.imports, [])
        self.assertIn((20500.0, -1000.0, 0.0), self.editor.placed()["SM_Rock"])
        things["hut"].data.vertices[0].co.x -= 1.0
        _ = self.send()
        self.assertEqual(self.took()["imported"], ["Hut"])
        self.assertEqual(self.editor.imports, ["SM_Hut.fbx"])

    def test_removed_in_blender(self) -> None:
        things = self.village()
        _ = self.send()
        _ = self.took()
        for name in ("hut", "c"):
            bpy.data.objects.remove(things[name])
        _ = self.send()
        report = self.took()
        self.assertEqual((report["removed"], report["updated"]), (["cell 1,0"], ["cell 0,0"]))
        self.assertEqual(set(self.editor.placed()), {"SM_Rock"})
        self.assertIn("/Game/Harbour/Hut/SM_Hut", self.editor.assets)  # an asset is never deleted
        self.assertEqual(len(self.editor.level.actors), 2)

    def test_edits_in_unreal_stay(self) -> None:
        things = self.village()
        _ = self.send()
        _ = self.took()
        rocks = next(each for each in self.editor.cell("Harbour_0_0").components
                     if each.values["static_mesh"].get_name() == "SM_Rock")
        rocks.places[0].translation.x += 77.0
        things["a"].location.y += 4.0
        things["hut"].location.y += 4.0
        _ = self.send()
        report = self.took()
        self.assertEqual(list(report["kept"]), ["cell 0,0 Rock"])
        self.assertEqual(self.editor.placed()["SM_Hut"], [(3000.0, -3400.0, 200.0)])  # the rest is taken
        self.assertNotIn((1000.0, -1400.0, 0.0), self.editor.placed()["SM_Rock"])
        # Still somebody's own the next time, and told of until it is as in Blender.
        things["a"].location.y += 1.0
        _ = self.send()
        self.assertEqual(list(self.took()["kept"]), ["cell 0,0 Rock"])
        report = self.took("overwrite")
        self.assertEqual(report["kept"], {})
        self.assertIn((1000.0, -1500.0, 0.0), self.editor.placed()["SM_Rock"])
        self.assertEqual(self.took()["updated"], [])

    def test_a_moved_cell_stays(self) -> None:
        things = self.village()
        _ = self.send()
        _ = self.took()
        actor = self.editor.cell("Harbour_1_0")
        actor.at.translation.x += 300.0
        things["c"].location.y += 1.0
        _ = self.send()
        self.assertEqual(list(self.took()["kept"]), ["cell 1,0 Rock"])
        self.assertEqual(self.took("overwrite")["kept"], {})
        self.assertIn((20000.0, -1100.0, 0.0), self.editor.placed()["SM_Rock"])
        things["c"].location.y += 1.0
        _ = self.send()
        self.assertEqual(self.took()["kept"], {})

    def test_deletions_in_unreal_stay(self) -> None:
        things = self.village()
        _ = self.send()
        _ = self.took()
        near, far = self.editor.cell("Harbour_0_0"), self.editor.cell("Harbour_1_0")
        near.components = [each for each in near.components if each.values["static_mesh"].get_name() != "SM_Hut"]
        self.editor.level.actors.remove(far)
        self.editor.level.loaded.discard(far)
        for name in ("c", "hut", "a"):
            things[name].location.y += 1.0
        _ = self.send()
        report = self.took()
        self.assertEqual(sorted(report["kept"]), ["cell 0,0 Hut", "cell 1,0"])
        self.assertNotIn("SM_Hut", self.editor.placed())
        self.assertEqual(len(self.editor.placed()["SM_Rock"]), 2)
        self.assertEqual(self.took()["updated"], [])
        self.assertEqual(self.took("overwrite")["kept"], {})
        self.assertEqual({name: len(places) for name, places in self.editor.placed().items()},
                         {"SM_Hut": 1, "SM_Rock": 3})

    def test_materials_chosen_in_unreal_stay(self) -> None:
        things = self.village()
        _ = self.send()
        _ = self.took()
        rock = self.editor.assets["/Game/Harbour/Rock/SM_Rock"]
        mine = self.editor.assets["/Game/Mine/M_Rock"] = stand_in.Material("/Game/Mine/M_Rock")
        rock.values["static_materials"][0].values["material_interface"] = mine
        things["a"].data.vertices[0].co.x -= 0.2
        _ = self.send()
        self.assertEqual(self.took()["imported"], ["Rock"])
        self.assertIs(rock.values["static_materials"][0].values["material_interface"], mine)

    def test_failed_import_is_tried_again(self) -> None:
        self.village()
        _ = self.send()
        self.editor.refused.add("SM_Hut.fbx")
        report = self.run_in_unreal()
        self.assertEqual(len(report["problems"]), 2)
        self.assertNotIn("SM_Hut", self.editor.placed())
        self.assertEqual(len(self.editor.placed()["SM_Rock"]), 3)
        self.editor.refused.clear()
        report = self.took()
        self.assertEqual((report["imported"], report["updated"], report["kept"]), (["Hut"], ["cell 0,0"], {}))
        self.assertEqual({name: len(places) for name, places in self.editor.placed().items()},
                         {"SM_Hut": 1, "SM_Rock": 3})
        self.assertEqual(len(self.editor.level.actors), 3)  # two cells and the ledger's

    def test_an_asset_of_somebody_elses_stays(self) -> None:
        self.village()
        _ = self.send()
        theirs = self.editor.assets["/Game/Harbour/Hut/SM_Hut"] = stand_in.StaticMesh("/Game/Harbour/Hut/SM_Hut")
        report = self.run_in_unreal()
        self.assertIn("not from here", report["problems"][0])
        self.assertEqual(theirs.metadata, {})
        self.assertNotIn("SM_Hut.fbx", self.editor.imports)

    def test_figure(self) -> None:
        bones, _body = rig()
        _ = self.send()
        self.assertEqual(self.took()["placed"], ["Guard"])
        guard = self.editor.cell("Guard")
        self.assertEqual(tuple(round(value) for value in vars(guard.at.translation).values()), (500, -400, 0))
        self.assertAlmostEqual(guard.at.rotation.z, -math.sqrt(0.5), 4)
        bones.location.x = 7.0
        _ = self.send()
        self.editor.imports.clear()
        self.assertEqual((self.took()["updated"], self.editor.imports), (["Guard"], []))
        self.assertEqual(round(guard.at.translation.x), 700)
        guard.at.translation.x = 0.0
        bones.location.x = 9.0
        _ = self.send()
        self.assertEqual(list(self.took()["kept"]), ["figure Guard"])
        self.assertEqual(self.took("overwrite")["kept"], {})
        self.assertEqual(round(guard.at.translation.x), 900)
        surface = self.editor.assets["/Game/BlenderAgent/M_AgentSurface"]
        self.assertIn("MATUSAGE_SKELETAL_MESH", surface.usages)

    def test_landscape(self) -> None:
        """New heights go into the landscape there is; another frame asks first."""
        made = landscape.build("HILLS", size=120, detail="LOW", density=0.0, seed=2)
        ground = bpy.data.objects[made["terrain"]]
        _ = self.send()
        name = next(iter(self.state()["lands"]))
        report = self.took()
        self.assertIn(name, report["placed"])
        there = self.editor.cell(f"Harbour_{name}")
        self.assertIsNotNone(there.layers["Layer"])
        self.assertTrue(there.values["landscape_material"].get_name().startswith("MI_"))
        there.layers["Mine"] = b"sculpted"
        before = there.layers["Layer"]
        self.editor.level.reopen()
        ground.data.vertices[5].co.z += 0.5
        _ = self.send()
        self.assertEqual(self.took()["updated"], [name])
        self.assertNotEqual(there.layers["Layer"], before)
        self.assertEqual(there.layers["Mine"], b"sculpted")
        ground.data.vertices[5].co.z += 400.0
        _ = self.send()
        self.assertEqual(list(self.took()["kept"]), [f"land {name}"])
        self.assertIn(there, self.editor.level.actors)
        report = self.took("overwrite")
        self.assertIn(name, report["placed"])
        self.assertNotIn(there, self.editor.level.actors)

    def test_master_material(self) -> None:
        """With Substrate and without, and made only once."""
        self.village()
        _ = self.send()
        for substrate in (True, False):
            editor = stand_in.Editor(self.folder / f"Saved{substrate}", substrate=substrate)
            self.assertEqual(editor.run(self.out / "sync_Harbour.py")["problems"], [])
            surface = editor.assets["/Game/BlenderAgent/M_AgentSurface"]
            self.assertEqual("MP_FRONT_MATERIAL" in surface.outputs, substrate)
            self.assertEqual("MP_BASE_COLOR" in surface.outputs, not substrate)
            self.assertIn("MP_OPACITY_MASK", surface.outputs)
            self.assertEqual(surface.usages, {"MATUSAGE_INSTANCED_STATIC_MESHES"})
            compiled = surface.compiled
            _ = editor.run(self.out / "sync_Harbour.py")
            self.assertEqual(surface.compiled, compiled)

    def test_slots_and_leaves(self) -> None:
        """A tree has a slot for its bark and one for its leaves, and the leaves are cut out, near and far."""
        tree = box("Oak", 1.0, "Bark")
        tree.materials.append(leaves())
        tree.polygons[5].material_index = 1
        _ = put("Oak", tree, 0.0, 0.0, 0.0)
        self.assertEqual(self.send()["failed"], {})
        self.assertEqual(self.took()["problems"], [])
        slots = self.editor.assets["/Game/Harbour/Oak/SM_Oak"].values["static_materials"]
        self.assertEqual({each.values["material_slot_name"]: each.values["material_interface"].path for each in slots},
                         {"Bark": "/Game/Harbour/Materials/MI_Bark", "Leaves": "/Game/Harbour/Materials/MI_Leaves"})
        worn = self.editor.assets["/Game/Harbour/Materials/MI_Leaves"]
        overrides = worn.values["base_property_overrides"].values
        self.assertEqual((overrides["blend_mode"], overrides["opacity_mask_clip_value"]), ("BLEND_MASKED", 0.5))
        self.assertEqual(worn.parameters["OpacityMap"], worn.parameters["ColorMap"])
        self.assertEqual(worn.parameters["OpacityChannel"], (0.0, 0.0, 0.0, 1.0))
        atlas = self.editor.assets["/Game/Harbour/Textures/T_Leaves_Atlas"].values
        self.assertTrue(atlas["do_scale_mips_for_alpha_coverage"])
        self.assertEqual(atlas["alpha_coverage_thresholds"].w, 0.5)

    def test_level_without_partition(self) -> None:
        things = self.village()
        _ = self.send()
        self.editor = stand_in.Editor(self.folder / "Flat", partitioned=False)
        self.assertEqual(len(self.took()["placed"]), 2)
        things["a"].location.y += 1.0
        _ = self.send()
        self.assertEqual(self.took()["updated"], ["cell 0,0"])

    def test_ledger_that_was_not_loaded(self) -> None:
        """Somebody made the ledger's actor stream with the level: it is found all the same."""
        self.village()
        _ = self.send()
        _ = self.took()
        self.editor.cell("Harbour_Sync").values["is_spatially_loaded"] = True
        self.editor.level.reopen()
        self.assertEqual(self.took()["placed"], [])
        self.assertEqual(len(self.editor.level.actors), 3)

    def test_watch(self) -> None:
        things = self.village()
        _ = self.send()
        _ = self.took("watch")
        self.assertEqual(len(self.editor.ticks), 1)
        clock = [time.monotonic()]
        with mock.patch("time.monotonic", lambda: clock[0]):
            def after(seconds: float) -> list[tuple[float, ...]]:
                clock[0] += seconds
                self.editor.tick()
                return self.editor.placed()["SM_Rock"]

            things["c"].location.x += 5.0
            moved = (20500.0, -1000.0, 0.0)
            _ = self.send()
            self.editor.playing = True
            self.assertNotIn(moved, after(2.0))
            self.editor.playing = False
            self.editor.level.path = "/Game/Maps/Another"
            self.assertNotIn(moved, after(2.0))
            self.editor.level.path = "/Game/Maps/Open"
            self.assertIn(moved, after(2.0))
            _ = self.took("watch")  # one watch, however often it is asked for
            self.assertEqual(len(self.editor.ticks), 1)
        self.editor.run(self.out / "sync_Harbour.py", "stop")
        self.assertEqual(self.editor.ticks, {})

    def test_bad_word(self) -> None:
        self.village()
        _ = self.send()
        with self.assertRaisesRegex(ValueError, "watch, stop, overwrite and save"):
            _ = self.run_in_unreal("everything")


class UseTest(Case):
    """The ways in: the MCP tool's side in Blender and the add-on's panel."""

    def test_mcp(self) -> None:
        _ = self.village()
        for n in range(30):
            _ = put(f"Post{n:02}", box(f"Post{n:02}", 1.0 + n / 10.0), float(n), 50.0, 0.0)
        given = {"folder": str(self.out), "name": "Harbour"}
        with self.assertRaisesRegex(ValueError, "not sent anywhere"):
            _ = _mcp.sync("STATUS")
        told = _mcp.sync("PREVIEW", given)
        self.assertFalse(self.out.exists())
        self.assertEqual((len(told["sent"]["models"]), told["sent"]["models"][-1]), (21, "and 12 more"))
        self.assertNotIn("figures", told["sent"])
        self.assertTrue(_mcp.sync("SEND", given)["written"])
        self.assertEqual(_mcp.sync()["sent"], {})
        status = _mcp.sync("STATUS")
        self.assertEqual((status["holds"]["models"], status["answer"]), (32, {}))
        _ = (self.out / "unreal.json").write_text(json.dumps(
            {"revision": 1, "placed": [f"Post{n}" for n in range(32)], "problems": ["x"] * 25}))
        unreal = _mcp.sync("STATUS", {"folder": str(self.out)})["answer"]
        self.assertEqual((len(unreal["placed"]), len(unreal["problems"])), (21, 25))
        with self.assertRaisesRegex(ValueError, "action"):
            _ = _mcp.sync("PUSH")
        with self.assertRaises(TypeError):
            _ = _mcp.sync("SEND", {"dry": True})
        json.dumps([told, status, unreal])

    def test_panel(self) -> None:
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import sync_panel

        things, scene, ops = self.village(), bpy.context.scene, bpy.ops.agent_bridge
        settings = scene.agent_engine
        with self.assertRaisesRegex(RuntimeError, "which folder"):
            _ = ops.sync_send()
        self.assertIn("which folder", sync_panel._last[scene.name])
        self.assertIsNone(sync_panel._held(scene))
        with self.assertRaisesRegex(RuntimeError, "Send the scene to Unreal first"):
            _ = ops.sync_copy()
        settings.folder, settings.name_there = str(self.out), "Harbour"
        self.assertEqual(ops.sync_send(dry_run=True), {'FINISHED'})
        self.assertFalse(self.out.exists())
        self.assertIsNone(sync_panel._held(scene))
        self.assertEqual(ops.sync_send(), {'FINISHED'})
        self.assertEqual(sync_panel._told(sync_panel._last[scene.name]), "2 models, 2 materials, 2 cells")
        held = sync_panel._held(scene)
        self.assertEqual((held["name"], held["answer"]), ("Harbour", {}))
        self.assertIs(sync_panel._held(scene), held)  # not read again for every redraw
        _ = (self.out / "unreal.json").write_text('{"revision": 1}')
        self.assertEqual(sync_panel._held(scene)["answer"], {"revision": 1})
        self.assertEqual(ops.sync_copy(word="watch"), {'FINISHED'})

        # What a script sent with is what the panel shows, and sends with next.
        rocks = bpy.data.collections.new("Rocks")
        scene.collection.children.link(rocks)
        rocks.objects.link(things["a"])
        _ = sync.send(rocks, folder=self.folder / "rocks", name="Rocks", terrain="MESH")
        self.assertEqual((settings.folder, settings.name_there, settings.collection, settings.terrain),
                         (str(self.folder / "rocks"), "Rocks", "Rocks", "MESH"))
        settings.collection = ""
        settings.folder = str(self.out)
        settings.name_there = "Harbour"
        settings.terrain = "LANDSCAPE"
        self.assertEqual(ops.sync_send(), {'FINISHED'})
        self.assertEqual(sync_panel._told(sync_panel._last[scene.name]), "Nothing changed")

    def test_send_when_saving(self) -> None:
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import sync_panel

        things, scene = self.village(), bpy.context.scene
        file, beside = str(self.folder / "harbour.blend"), self.folder / "harbour_unreal"
        _ = bpy.ops.wm.save_as_mainfile(filepath=file)
        self.assertFalse(beside.exists())  # not asked for
        scene.agent_engine.on_save = True
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(self.folder / "copy.blend"), copy=True)
        self.assertFalse(beside.exists())  # a copy is not this file
        _ = bpy.ops.wm.save_mainfile()
        self.assertEqual(json.loads((beside / "sync.json").read_text())["revision"], 1)
        self.assertTrue(scene.agent_engine.on_save)
        things["hut"].location.x += 1.0
        _ = bpy.ops.wm.save_mainfile()
        self.assertEqual(sync_panel._last[scene.name]["sent"]["cells"], ["0,0"])
        with bpy.context.temp_override(active_object=things["hut"], object=things["hut"]):
            bpy.context.view_layer.objects.active = things["hut"]
            _ = bpy.ops.object.mode_set(mode='EDIT')
        _ = bpy.ops.wm.save_mainfile()  # the file is saved all the same
        self.assertIn("Edit", sync_panel._last[scene.name])


class LookTest(Case):
    """Materials as an engine's plain surface."""

    def test_leaves(self) -> None:
        seen = look(leaves())
        # What light falls through, 0.35 of it, is as rough as can be, and the rest 0.7.
        self.assertEqual((seen.blend, seen.color, round(seen.roughness, 3)), ("MASKED", (1.0, 1.0, 1.0), 0.805))
        self.assertEqual({what: (each.image.name, each.channel) for what, each in seen.pictures.items()},
                         {"color": ("Leaves Atlas", None), "opacity": ("Leaves Atlas", 3)})
        self.assertEqual(seen.approximate, ["Base Color"])  # its shade is another on each tree
        # Mixed over by a pattern, the colour under it is the material's; an image over a plain colour is not.
        rusty = with_shader("Rusty", ("iron", "BSDF"), rust=("ShaderNodeTexImage", {"image": picture("Rust")}, {}),
                            where=("ShaderNodeTexNoise", {}, {}),
                            mixed=("ShaderNodeMix", {"data_type": 'RGBA'},
                                   {"Factor_Float": ("where", 0), "A_Color": (0.1, 0.2, 0.3, 1.0), "B_Color": ("rust", "Color")}),
                            iron=("ShaderNodeBsdfPrincipled", {}, {"Base Color": ("mixed", "Result")}))
        rusty.diffuse_color = (0.3, 0.2, 0.1, 1.0)
        self.assertEqual((look(rusty).pictures, tuple(round(each, 3) for each in look(rusty).color)), ({}, (0.3, 0.2, 0.1)))

    def test_toon(self) -> None:
        """The toon shader's colour or picture, its outline's colour, and what is drawn over a face."""
        obj = put("Head", box("Head", 1.0, "Skin"), 0.0, 0.0, 0.0)
        _ = toon.setup(obj, base_color=(0.9, 0.6, 0.5, 1.0), outline_color=(0.2, 0.1, 0.1, 1.0))
        plain = look(bpy.data.materials["AgentToon_Head"])
        self.assertEqual((tuple(round(each, 3) for each in plain.color), plain.blend, plain.roughness, plain.approximate),
                         ((0.9, 0.6, 0.5), "OPAQUE", 1.0, ["Surface"]))
        outline = look(bpy.data.materials["AgentOutline_Head"])
        self.assertEqual((tuple(round(each, 3) for each in outline.color), outline.emission, outline.culled, outline.blend),
                         ((0.2, 0.1, 0.1), (0.0, 0.0, 0.0), True, "OPAQUE"))
        _ = toon.setup(obj, base_color=picture("Iris", alpha=True).name, alpha_from_base_color=True)
        painted = look(bpy.data.materials["AgentToon_Head"])
        self.assertEqual({what: (each.image.name, each.channel) for what, each in painted.pictures.items()},
                         {"color": ("Iris", None), "opacity": ("Iris", 3)})
        self.assertEqual(painted.blend, "MASKED")
        lines = look(drawn_lines("Lines", "Over"))
        self.assertEqual((lines.blend, lines.emission, lines.approximate, {each.uv_map for each in lines.pictures.values()}),
                         ("MASKED", (0.0, 0.0, 0.0), [], {"Over"}))

    def test_other_shaders(self) -> None:
        lamp = with_shader("Lamp", ("glow", "Emission"),
                           glow=("ShaderNodeEmission", {}, {"Color": (1.0, 0.5, 0.25, 1.0), "Strength": 4.0}))
        self.assertEqual((look(lamp).color, look(lamp).emission, look(lamp).approximate),
                         ((0.0, 0.0, 0.0), (4.0, 2.0, 1.0), []))
        veil = with_shader("Veil", ("half", "Shader"), cloth=("ShaderNodeBsdfPrincipled", {}, {}),
                           clear=("ShaderNodeBsdfTransparent", {}, {}),
                           half=("ShaderNodeMixShader", {}, {"Fac": 0.25, "Shader": ("cloth", "BSDF"),
                                                             "Shader_001": ("clear", "BSDF")}))
        self.assertEqual((look(veil).opacity, look(veil).blend), (0.75, "TRANSLUCENT"))
        torn = with_shader("Torn", ("half", "Shader"), cloth=("ShaderNodeBsdfPrincipled", {}, {}),
                           clear=("ShaderNodeBsdfTransparent", {}, {}), holes=("ShaderNodeTexNoise", {}, {}),
                           half=("ShaderNodeMixShader", {}, {"Fac": ("holes", 0), "Shader": ("cloth", "BSDF"),
                                                             "Shader_001": ("clear", "BSDF")}))
        self.assertEqual((look(torn).blend, look(torn).approximate), ("OPAQUE", ["Alpha"]))
        both = with_shader("Both", ("sum", "Shader"), red=("ShaderNodeBsdfPrincipled", {}, {"Base Color": (0.5, 0.0, 0.0, 1.0)}),
                           glow=("ShaderNodeEmission", {}, {}),
                           sum=("ShaderNodeAddShader", {}, {"Shader": ("glow", "Emission"), "Shader_001": ("red", "BSDF")}))
        self.assertEqual(look(both).color, (0.5, 0.0, 0.0))


class GatherTest(Case):
    def test_snapshot_is_what_was_gathered(self) -> None:
        """Every model's first source gives its own mesh."""
        rock = box("Rock", 1.0, "Stone")
        _ = put("Rock.A", rock, 0.0, 0.0, 0.0)
        bevelled = put("Rock.B", rock, 3.0, 0.0, 0.0)
        bevelled.modifiers.new("Bevel", 'BEVEL').segments = 2
        curve = bpy.data.curves.new("Rail", 'CURVE')
        curve.dimensions, curve.bevel_depth = '3D', 0.1
        curve.splines.new('POLY').points.add(1)
        curve.splines[0].points[1].co = (1.0, 0.0, 0.0, 1.0)
        _ = link(bpy.data.objects.new("Rail", curve))
        seen = _gathered.gather()
        self.assertEqual([model.sources[0] for model in seen.models], ["mesh:Rock", "object:Rail", "object:Rock.B"])
        meshes = _gathered.snapshot([model.sources[0] for model in seen.models])
        self.assertEqual(len(meshes["mesh:Rock"].polygons), 6)
        self.assertGreater(len(meshes["object:Rock.B"].polygons), 6)
        self.assertGreater(len(meshes["object:Rail"].polygons), 6)
        np.testing.assert_allclose(seen.models[2].places[0], np.array(Matrix.Translation((3.0, 0.0, 0.0))))
        self.assertEqual([len(model.places) for model in seen.models], [1, 1, 1])  # the curve is listed twice

    def test_snapshot_keeps_each_face_its_material(self) -> None:
        hut = box("Hut", 1.0, "Wall")
        hut.materials.append(bpy.data.materials.new("Roof"))
        hut.polygons[5].material_index = 1
        plain = put("Hut", hut, 0.0, 0.0, 0.0)
        other = put("Hut.Red", hut, 3.0, 0.0, 0.0)  # with a material of its own on the walls
        other.material_slots[0].link = 'OBJECT'
        other.material_slots[0].material = bpy.data.materials.new("Red")
        other.modifiers.new("Bevel", 'BEVEL')
        bpy.context.view_layer.update()
        meshes = _gathered.snapshot([model.sources[0] for model in _gathered.gather().models])
        for obj, walls in ((plain, "Wall"), (other, "Red")):
            mesh = next(each for source, each in meshes.items() if source in {"mesh:Hut", "object:Hut.Red"}
                        and (source == "mesh:Hut") == (obj is plain))
            self.assertEqual([slot.name for slot in mesh.materials], [walls, "Roof"])
            used = {face.material_index for face in mesh.polygons}
            self.assertEqual(used, {0, 1}, obj.name)


if __name__ == "__main__":
    unittest.main()
