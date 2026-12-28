# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUninitializedInstanceVariable=false
# pyright: reportArgumentType=false, reportCallIssue=false, reportUnannotatedClassAttribute=false
# pyright: reportOptionalSubscript=false, reportPrivateUsage=false

"""
Materials that only Blender can draw, sent to a game engine (``agent.export.sync``): that the pictures show on each face
what the material does there, that nothing is drawn twice, and what waits its turn meanwhile.
"""

import json
import sys
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, override
from unittest import mock

import _agent
import addon_utils
import bpy
import numpy as np
from agent import _mcp
from agent._stage import OWN
from agent.export import _drawn, _layout, _looks, sync

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_sync_project as project
from test_sync import box, files, put, rig
from test_sync_project import lay, picture, surface

RED, BLUE = (0.8, 0.05, 0.05), (0.05, 0.1, 0.7)


def noisy(name: str, scale: float = 4.0) -> bpy.types.Material:
    """A material whose colour comes from noise."""
    material = surface(name)
    tree = material.node_tree
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    _ = tree.links.new(noise.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    return material


def halved(name: str, into: str = "Base Color", values: tuple[Any, Any] = ((*RED, 1.0), (*BLUE, 1.0)),
           source: str = "Generated") -> bpy.types.Material:
    """A material that is one thing below the middle of what it is on, and another above it."""
    material = surface(name)
    tree = material.node_tree
    at, apart, more = (tree.nodes.new(kind) for kind in (
        "ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMath"))
    more.operation = 'GREATER_THAN'
    more.inputs[1].default_value = 0.5 if source == "Generated" else 0.0
    _ = tree.links.new(at.outputs[source], apart.inputs[0])
    _ = tree.links.new(apart.outputs["Z"], more.inputs[0])
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA' if isinstance(values[0], tuple) else 'FLOAT'
    first, second, out = ((mix.inputs[6], mix.inputs[7], mix.outputs[2]) if mix.data_type == 'RGBA'
                          else (mix.inputs[2], mix.inputs[3], mix.outputs[0]))
    first.default_value, second.default_value = values
    _ = tree.links.new(more.outputs[0], mix.inputs[0])
    _ = tree.links.new(out, tree.nodes["Principled BSDF"].inputs[into])
    return material


def stacked(name: str, *materials: str, size: float = 1.0) -> bpy.types.Mesh:
    """A box cut into rows, with two faces to each side of it above each other, no UV map and the faces' materials in
    turn."""
    x, corners = size / 2.0, ((-1, -1), (1, -1), (1, 1), (-1, 1))
    points = [(a * x, b * x, z * x) for z in (-1, 0, 1) for a, b in corners]
    faces = [(3, 2, 1, 0), (8, 9, 10, 11)]
    faces += [(4 * row + at, 4 * row + (at + 1) % 4, 4 * row + 4 + (at + 1) % 4, 4 * row + 4 + at)
              for row in range(2) for at in range(4)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    for material in materials:
        mesh.materials.append(bpy.data.materials[material])
    for index, face in enumerate(mesh.polygons):
        face.material_index = index % len(materials)
    return mesh


def grouped(name: str, *, weather: bool = False) -> bpy.types.NodeTree:
    """A group for shaders: one that lets a shader through, as the weather's do, or else one that is its Lower colour
    below the middle of what it is on, and its Upper one above it."""
    tree: Any = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    add, wire = tree.nodes.new, tree.links.new
    _ = tree.interface.new_socket("Surface", in_out='OUTPUT', socket_type='NodeSocketShader')
    for each in ("Surface",) if weather else ("Lower", "Upper"):
        _ = tree.interface.new_socket(each, in_out='INPUT', socket_type=f"NodeSocket{'Shader' if weather else 'Color'}")
    given, out = add("NodeGroupInput"), add("NodeGroupOutput")
    if weather:
        tree[OWN] = "WEATHER"
        wet = add("ShaderNodeMixShader")
        for index, shader in enumerate((given, add("ShaderNodeBsdfAnisotropic"))):
            _ = wire(shader.outputs[0], wet.inputs[index + 1])
        _ = wire(wet.outputs[0], out.inputs[0])
        return tree
    at, apart, more, mix, shader = (add(f"ShaderNode{kind}") for kind in (
        "TexCoord", "SeparateXYZ", "Math", "Mix", "BsdfPrincipled"))
    more.operation, mix.data_type = 'GREATER_THAN', 'RGBA'
    shader.inputs["Roughness"].default_value = 0.35
    for source, into in ((at.outputs["Generated"], apart.inputs[0]), (apart.outputs["Z"], more.inputs[0]),
                         (more.outputs[0], mix.inputs[0]), (given.outputs[0], mix.inputs[6]),
                         (given.outputs[1], mix.inputs[7]), (mix.outputs[2], shader.inputs["Base Color"]),
                         (shader.outputs[0], out.inputs[0])):
        _ = wire(source, into)
    return tree


def wearing(material: bpy.types.Material, tree: bpy.types.NodeTree) -> bpy.types.Node:
    """Put the group ``tree`` between a material's shader and its output."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    node = nodes.new("ShaderNodeGroup")
    node.node_tree = tree
    end = next(each for each in nodes if each.bl_idname == "ShaderNodeOutputMaterial").inputs["Surface"]
    if node.inputs[0].type == 'SHADER':
        _ = links.new(end.links[0].from_socket, node.inputs[0])
    _ = links.new(node.outputs[0], end)
    return node


def linear(values: np.ndarray) -> np.ndarray:
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


class DrawnCase(project.ProjectCase):
    def pixels(self, file: str, *, colours: bool = True) -> np.ndarray:
        """A picture of the project, its lowest row first."""
        image = bpy.data.images.load(str(self.out / file))
        image.colorspace_settings.name = "Non-Color"
        out = np.empty(4 * image.size[0] * image.size[1], dtype=np.float32)
        image.pixels.foreach_get(out)
        size = tuple(image.size)
        bpy.data.images.remove(image)
        out = out.reshape(size[1], size[0], 4)
        return np.concatenate([linear(out[:, :, :3]), out[:, :, 3:]], axis=2) if colours else out

    def faces(self, model: str) -> list[tuple[np.ndarray, np.ndarray, str]]:
        """Of each triangle in a model's file: its middle in Blender's axes, that in its UV map, and its material."""
        before = set(bpy.data.objects)
        file = self.out / self.read(".link/state.json")["models"][model]["file"]
        if file.suffix == ".glb":
            _ = bpy.ops.import_scene.gltf(filepath=str(file))
        else:
            _ = bpy.ops.import_scene.fbx(filepath=str(file))
        bpy.context.view_layer.update()
        made = [obj for obj in bpy.data.objects if obj not in before]
        out = []
        for obj in made:
            if obj.type == 'MESH':
                mesh, uv = obj.data, obj.data.uv_layers[0].uv
                out += [(np.mean([obj.matrix_world @ mesh.vertices[v].co for v in face.vertices], axis=0),
                         np.mean([uv[at].vector for at in face.loop_indices], axis=0),
                         Path(mesh.materials[face.material_index].name).name.split(".")[0]) for face in mesh.polygons]
        bpy.data.batch_remove(made)
        return out

    def entry(self, model: str, slot: int = 0) -> dict[str, Any]:
        """What the engine has as the material number ``slot`` of a model."""
        state = self.read(".link/state.json")
        return state["materials"][sorted(state["models"][model]["slots"].items())[slot][1]]

    def shown(self, model: str, what: str, *, colours: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
        """Of each face of a model its middle, and what the picture ``what`` of its material shows there."""
        state, pictures, out = self.read(".link/state.json"), {}, []
        slots = state["models"][model]["slots"]  # by which Unity's file calls them; Godot's names the material's file
        for middle, uv, name in self.faces(model):
            file = state["materials"][slots.get(name, name)]["pictures"][what]
            if file not in pictures:
                pictures[file] = self.pixels(file, colours=colours)
            held = pictures[file]
            high, wide = held.shape[:2]
            out.append((middle, held[int(uv[1] * high), int(uv[0] * wide)]))
        return out


class DrawnTest(DrawnCase):
    def test_each_face_shows_what_it_does_in_blender(self) -> None:
        _ = halved("Paint")
        _ = halved("Varnish", "Roughness", (0.2, 0.7))
        lay_on = bpy.data.materials["Varnish"].node_tree
        _ = lay_on.links.new(next(node for node in lay_on.nodes if node.bl_idname == "ShaderNodeMix").outputs[0],
                             lay_on.nodes["Principled BSDF"].inputs["Metallic"])
        _ = put("Post", stacked("Post", "Paint"), 3.0, 0.0, 0.5)
        _ = put("Knob", stacked("Knob", "Varnish"), 0.0, 0.0, 0.5)
        result = self.send()
        self.assertEqual((result["drawn"], result["waiting"], result["approximate"]), (["Knob", "Post"], [], {}))
        # The scene is as it was.
        self.assertEqual([each.name for each in (*bpy.data.materials, *bpy.data.meshes, *bpy.data.images)
                          if "Agent" in each.name or "(drawn" in each.name], [])
        self.assertEqual([scene.name for scene in bpy.data.scenes], ["Scene"])
        self.assertFalse(bpy.data.meshes["Post"].uv_layers)
        for middle, colour in self.shown("Post", "base"):
            np.testing.assert_allclose(colour[:3], BLUE if middle[2] > 0.0 else RED, atol=0.02, err_msg=str(middle))
        for middle, values in self.shown("Knob", "roughness", colours=False):
            rough = 0.7 if middle[2] > 0.0 else 0.2
            np.testing.assert_allclose(values[1:3], (rough, rough), atol=0.01, err_msg=str(middle))
        entry = self.entry("Knob")
        self.assertEqual((entry["roughness"], entry["metallic"], entry["channels"]),
                         (1.0, 1.0, {"roughness": 1, "metallic": 2}))
        self.assertNotIn("base", entry["pictures"])  # its colour is one: no picture of that
        text = (self.out / "materials" / "Knob.tres").read_text()
        self.assertEqual(text.count("Knob_surface.png"), 1)

    def test_bumps(self) -> None:
        material = surface("Cobble")
        tree = material.node_tree
        noise, bump = tree.nodes.new("ShaderNodeTexNoise"), tree.nodes.new("ShaderNodeBump")
        noise.inputs["Scale"].default_value = 6.0
        bump.inputs["Distance"].default_value = 0.1
        _ = tree.links.new(noise.outputs[0], bump.inputs["Height"])
        _ = tree.links.new(bump.outputs[0], tree.nodes["Principled BSDF"].inputs["Normal"])
        _ = put("Path", stacked("Path", "Cobble"), 0.0, 0.0, 0.0)
        _ = self.send()
        entry = self.entry("Path")
        self.assertEqual(list(entry["pictures"]), ["normal"])
        held = 2.0 * self.pixels(entry["pictures"]["normal"], colours=False)[:, :, :3] - 1.0
        np.testing.assert_allclose(np.linalg.norm(held, axis=2), 1.0, atol=0.15)
        self.assertGreater(float(held[:, :, :2].std()), 0.02)
        self.assertGreater(float(held[:, :, 2].min()), 0.0)
        self.assertIn("compress/normal_map=1", (self.out / f"{entry['pictures']['normal']}.import").read_text())

    def test_how_one_sees_through_it(self) -> None:
        for name, low, high, expected in (("Fence", 0.0, 1.0, "transparency = 2"), ("Pond", 0.3, 0.6, "transparency = 1"),
                                          ("Wall", 1.0, 1.0, "")):
            material = surface(name)
            tree = material.node_tree
            noise, more, between = (tree.nodes.new(f"ShaderNode{kind}") for kind in ("TexNoise", "Math", "MapRange"))
            more.operation, more.inputs[1].default_value = 'GREATER_THAN', 0.5
            between.inputs["To Min"].default_value, between.inputs["To Max"].default_value = low, high
            _ = tree.links.new(noise.outputs[0], more.inputs[0])
            _ = tree.links.new(more.outputs[0], between.inputs["Value"])
            _ = tree.links.new(between.outputs[0], tree.nodes["Principled BSDF"].inputs["Alpha"])
            _ = put(name, stacked(name, name), 0.0, 0.0, 0.0)
            _ = self.send()
            for _again in range(2):  # it is known the next time too, when nothing is drawn
                text = (self.out / "materials" / f"{name}.tres").read_text()
                self.assertEqual([line for line in text.splitlines() if "transparency" in line], [expected] * bool(expected))
                self.assertFalse(self.send()["changed"])

    def test_only_what_changed_is_drawn_again(self) -> None:
        material = noisy("Marble")
        _ = noisy("Slate")
        _ = put("Bust", stacked("Bust", "Marble"), 0.0, 0.0, 0.0)
        roof = put("Roof", stacked("Roof", "Slate"), 3.0, 0.0, 0.0)
        self.assertEqual(self.send()["drawn"], ["Bust", "Roof"])
        before = files(self.out)
        result = self.send()
        self.assertEqual((result["changed"], result["drawn"]), (False, []))
        self.assertEqual(files(self.out), before)
        material.node_tree.nodes["Noise Texture"].inputs["Scale"].default_value = 9.0
        result = self.send()
        self.assertEqual({kind: names for kind, names in result["sent"].items() if names}, {"pictures": ["Bust_base"]})
        self.assertEqual(result["drawn"], ["Bust"])
        # Moved, turned: it shows the same. Scaled: there is more of it to draw.
        roof.location.x += 1.0
        roof.rotation_euler.z = 0.5
        result = self.send()
        self.assertEqual((result["drawn"], result["sent"]["things"]), ([], ["Roof"]))
        roof.scale = (3.0, 3.0, 3.0)
        self.assertEqual(self.send()["drawn"], ["Roof"])
        (self.out / "pictures" / "Bust_base.png").unlink()
        self.assertEqual(self.send()["drawn"], ["Bust"])

    def test_dry_run_draws_nothing(self) -> None:
        _ = noisy("Marble")
        _ = put("Bust", stacked("Bust", "Marble"), 0.0, 0.0, 0.0)
        result = self.send(dry_run=True)
        self.assertEqual((result["drawn"], result["sent"]["pictures"]), ([], ["Bust_base"]))
        self.assertFalse(self.out.exists())

    def test_materials_alike_become_one(self) -> None:
        for name in ("Oak", "Ash", "Brass"):
            _ = noisy(name)
        _ = surface("Brass", Metallic=1.0)
        _ = surface("Plain", Base_Color=(0.2, 0.4, 0.1, 1.0))
        _ = surface("Glow", Emission_Strength=2.0)
        lamp = noisy("Glow")
        shader = lamp.node_tree.nodes["Principled BSDF"]
        _ = lamp.node_tree.links.new(lamp.node_tree.nodes["Noise Texture"].outputs[0], shader.inputs["Emission Color"])
        _ = put("Chest", stacked("Chest", "Oak", "Plain", "Ash", "Brass", "Glow"), 0.0, 0.0, 0.0)
        _ = self.send()
        slots = self.read(".link/state.json")["models"]["Chest"]["slots"]
        # Metallic is a number of one of them: with the glowing one apart, two and the plain one, which is not drawn.
        self.assertEqual(sorted(slots), ["Chest (drawn 2)", "Chest (drawn 3)", "Chest (drawn)", "Plain"])
        self.assertEqual(slots["Plain"], "Plain")
        self.assertEqual({name for _middle, _uv, name in self.faces("Chest")}, set(slots.values()))
        state = self.read(".link/state.json")["materials"]
        self.assertEqual(sorted(state[slots[name]]["metallic"] for name in slots), [0.0, 0.0, 0.0, 1.0])
        self.assertEqual({file for name in slots if name != "Plain"
                          for file in [state[slots[name]]["pictures"]["base"]]}, {"pictures/Chest_base.png"})

    def test_large_ones_get_pictures_for_each_material(self) -> None:
        for name in ("Floor", "Wall"):
            _ = noisy(name)
        _ = put("Hall", stacked("Hall", "Floor", "Wall", size=12.0), 0.0, 0.0, 0.0)
        with mock.patch.dict(_drawn.DETAIL, {"NORMAL": _drawn.Detail(8.0, 128, 1)}):
            self.assertEqual(self.send()["drawn"], ["Hall"])
            pictures = self.read(".link/state.json")["pictures"]
            self.assertEqual(sorted(pictures), ["Hall_2_base", "Hall_base"])
            self.assertFalse(self.send()["changed"])

    def test_own_uv_map_is_kept_where_it_does(self) -> None:
        _ = noisy("Marble")
        kept = put("Kept", box("Kept", 1.0, "Marble"), 0.0, 0.0, 0.0)
        own = np.empty(2 * len(kept.data.loops), dtype=np.float32)
        kept.data.uv_layers[0].uv.foreach_get("vector", own)
        tiled = put("Tiled", box("Tiled", 1.0, "Marble"), 3.0, 0.0, 0.0)
        for each in tiled.data.uv_layers[0].uv:
            each.vector *= 3.0
        _ = self.send()
        shown = np.array([uv for _at, uv, _name in self.faces("Kept")])
        for middle in own.reshape(-1, 4, 2).mean(axis=1):  # in the middle between its two triangles
            pairs = 0.5 * (shown[:, None] + shown[None])
            self.assertLess(float(np.abs(pairs - middle).max(axis=2).min()), 1e-3)
        for _at, uv, _name in self.faces("Tiled"):
            self.assertTrue(((uv > 0.0) & (uv < 1.0)).all())

    def test_pictures_alone_are_drawn_once_for_all(self) -> None:
        material = surface("Label")
        image = bpy.data.images.new("Label", 32, 16)
        image.pixels = np.tile(np.repeat([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]], 16, axis=0), (16, 1)).ravel()
        image.pack()
        lay(material, image, "Base Color")
        tree = material.node_tree
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*RED, 1.0), (*BLUE, 1.0)
        _ = tree.links.new(tree.nodes["Image Texture"].outputs[0], ramp.inputs[0])
        _ = tree.links.new(ramp.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
        for index in range(3):
            _ = put(f"Can {index}", box(f"Can {index}", 1.0 + index, "Label"), 4.0 * index, 0.0, 0.0)
        result = self.send()
        self.assertEqual((result["drawn"], result["approximate"]), (["Label"], {}))
        held = self.pixels(self.entry("Can_1")["pictures"]["base"])
        self.assertEqual(held.shape[:2], (16, 32))
        np.testing.assert_allclose(held[8, 4, :3], BLUE, atol=0.02)
        np.testing.assert_allclose(held[8, 28, :3], RED, atol=0.02)

    def test_cut_out_leaves_stay_cut_out(self) -> None:
        material = halved("Leaf")
        image = bpy.data.images.new("Cut", 16, 16, alpha=True)
        image.pixels = np.tile(np.repeat([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]], 8, axis=0), (16, 1)).ravel()
        image.pack()
        tree = material.node_tree
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        _ = tree.links.new(node.outputs["Alpha"], tree.nodes["Principled BSDF"].inputs["Alpha"])
        _ = put("Bush", box("Bush", 1.0, "Leaf"), 0.0, 0.0, 0.0)
        self.assertEqual(self.send()["drawn"], ["Leaf"])
        entry = self.entry("Bush")
        self.assertEqual(entry["blend"], "MASKED")
        held = self.pixels(entry["pictures"]["base"])
        self.assertEqual((float(held[8, 2, 3]), float(held[8, 13, 3])), (1.0, 0.0))
        cut = {each["file"]: each["cut"] for each in self.read(".link/state.json")["pictures"].values()}
        self.assertEqual(cut, {entry["pictures"]["base"]: True})

        # Laid by a UV map of their own: that is the one the engine gets, and the one they are drawn by.
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*RED, 1.0), (*BLUE, 1.0)
        _ = tree.links.new(node.outputs["Alpha"], ramp.inputs[0])
        _ = tree.links.new(ramp.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
        over = tree.nodes.new("ShaderNodeUVMap")
        over.uv_map = "Over"
        _ = tree.links.new(over.outputs[0], node.inputs["Vector"])
        twig = put("Twig", box("Twig", 1.0, "Leaf"), 3.0, 0.0, 0.0)
        for each in twig.data.uv_layers.new(name="Over").uv:
            each.vector = (0.25, 0.5)
        self.assertEqual(self.send()["drawn"], ["Leaf"])
        self.assertEqual({tuple(round(float(each), 3) for each in uv) for _at, uv, _name in self.faces("Twig")}, {(0.25, 0.5)})
        for _middle, shown in self.shown("Twig", "base"):
            np.testing.assert_allclose(shown, (*BLUE, 1.0), atol=0.02)

    def test_beside_a_picture_laid_by_another_uv_map(self) -> None:
        """An engine reads a model's first UV map: what is drawn and what has pictures of its own both lie on that."""
        _ = halved("Paint")
        image = bpy.data.images.new("Sign", 16, 16)
        image.pixels = np.tile(np.repeat([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]], 8, axis=0), (16, 1)).ravel()
        image.pack()
        lay(surface("Sign"), image, "Base Color")
        tree = bpy.data.materials["Sign"].node_tree
        over = tree.nodes.new("ShaderNodeUVMap")
        over.uv_map = "Over"
        _ = tree.links.new(over.outputs[0], tree.nodes["Image Texture"].inputs["Vector"])
        post = put("Post", stacked("Post", "Paint", "Sign"), 0.0, 0.0, 0.5)
        for name, at in (("UVMap", 0.75), ("Lightmap", 0.75), ("Over", 0.25)):
            for each in post.data.uv_layers.new(name=name).uv:
                each.vector = (at, 0.5)
        post.data.uv_layers["Lightmap"].active_render = True
        self.assertEqual(self.send()["drawn"], ["Post"])
        shown = self.shown("Post", "base")
        painted = [(middle, colour) for middle, colour in shown if abs(float(colour[0]) - float(colour[2])) > 0.1]
        self.assertEqual((len(shown), len(painted)), (20, 10))
        for middle, colour in painted:
            np.testing.assert_allclose(colour[:3], BLUE if middle[2] > 0.0 else RED, atol=0.05)
        for middle, colour in shown:
            if not any(middle is each for each, _colour in painted):
                np.testing.assert_allclose(colour[:3], (1.0, 1.0, 1.0), atol=0.02)

    def test_what_groups_are_made_of(self) -> None:
        tree = grouped("Halves")
        for name, x, lower, upper in (("Red", 0.0, RED, BLUE), ("Blue", 3.0, BLUE, RED)):
            node = wearing(surface(name), tree)
            node.inputs[0].default_value, node.inputs[1].default_value = (*lower, 1.0), (*upper, 1.0)
            _ = put(name, stacked(name, name), x, 0.0, 0.0)
        result = self.send()
        self.assertEqual((result["drawn"], result["approximate"]), (["Blue", "Red"], {}))
        for name, lower, upper in (("Red", RED, BLUE), ("Blue", BLUE, RED)):
            for middle, colour in self.shown(name, "base"):
                np.testing.assert_allclose(colour[:3], upper if middle[2] > 0.0 else lower, atol=0.02, err_msg=str(middle))
            self.assertAlmostEqual(self.entry(name)["roughness"], 0.35, places=4)
        self.assertEqual([each.name for each in bpy.data.node_groups], ["Halves"])
        self.assertEqual([socket.name for socket in tree.interface.items_tree], ["Surface", "Lower", "Upper"])
        tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.6
        self.assertEqual(self.send()["sent"]["materials"], ["Blue", "Red"])

    def test_weather_is_no_part_of_a_material(self) -> None:
        material = halved("Slab")
        _ = put("Path", stacked("Path", "Slab"), 0.0, 0.0, 0.0)
        self.assertEqual(self.send()["drawn"], ["Path"])
        before = self.pixels(self.entry("Path")["pictures"]["base"])
        rain = grouped("Rain", weather=True)
        _ = wearing(material, rain)
        self.assertEqual(self.send()["approximate"], {})
        np.testing.assert_allclose(self.pixels(self.entry("Path")["pictures"]["base"]), before, atol=1e-6)
        rain.nodes["Mix Shader"].inputs[0].default_value = 0.9  # it rains harder
        result = self.send()
        self.assertEqual((result["changed"], result["drawn"]), (False, []))

    def test_a_material_that_no_face_wears(self) -> None:
        _ = halved("Paint")
        _ = halved("Spare", values=((*BLUE, 1.0), (*RED, 1.0)))
        mesh = stacked("Post", "Paint", "Spare")
        for face in mesh.polygons:
            face.material_index = 0
        _ = put("Post", mesh, 0.0, 0.0, 0.0)
        self.assertEqual(self.send()["drawn"], ["Post"])
        for middle, colour in self.shown("Post", "base"):
            np.testing.assert_allclose(colour[:3], BLUE if middle[2] > 0.0 else RED, atol=0.02, err_msg=str(middle))

    def test_not_asked_for(self) -> None:
        material = noisy("Marble")
        _ = put("Bust", stacked("Bust", "Marble"), 0.0, 0.0, 0.0)
        result = self.send(detail="none")
        self.assertEqual((result["drawn"], result["approximate"], result["sent"]["pictures"]),
                         ([], {"Marble": ["Base Color"]}, []))
        self.assertEqual(self.send()["drawn"], [])  # it is remembered
        self.assertEqual(self.send(detail="LOW")["drawn"], ["Bust"])
        self.assertEqual(self.send(detail="LOW")["drawn"], [])
        self.assertIn("Marble", material.name)
        for bad in ("FINE", 3):
            with self.assertRaisesRegex(ValueError, "detail must be one of LOW"):
                _ = self.send(detail=bad)
        with self.assertRaisesRegex(ValueError, "detail is not for Unreal"):
            _ = sync.send(engine="UNREAL", folder=str(self.kept / "unreal"), detail="LOW")
        with self.assertRaisesRegex(ValueError, "patience"):
            _ = self.send(patience=-1.0)

    def test_without_cycles(self) -> None:
        _ = noisy("Marble")
        _ = put("Bust", stacked("Bust", "Marble"), 0.0, 0.0, 0.0)
        with mock.patch("agent.export._project.able", return_value=False):
            result = self.send()
        self.assertEqual((result["drawn"], list(result["approximate"])), ([], ["Marble"]))

    def test_waits_its_turn(self) -> None:
        for name in "ABC":
            _ = put(name, stacked(name, noisy(f"Marble {name}").name), ord(name), 0.0, 0.0)
        result = self.send(patience=0.0)  # the shapes first
        self.assertEqual((result["drawn"], result["waiting"]), ([], ["A", "B", "C"]))
        self.assertEqual(sorted(result["approximate"]), ["Marble A", "Marble B", "Marble C"])
        self.assertEqual(self.status()["waiting"], ["A", "B", "C"])
        done: list[str] = []
        while result["waiting"]:
            result = self.send(patience=1e-6)
            self.assertEqual(len(result["drawn"]), 1)
            done += result["drawn"]
        self.assertEqual((done, result["approximate"], self.status()["waiting"]), (["A", "B", "C"], {}, []))
        self.assertFalse(self.send()["changed"])
        # One that was drawn stays as it was until its turn comes, whatever else is sent.
        before = files(self.out / "pictures"), files(self.out / "models"), files(self.out / "materials")
        bpy.data.materials["Marble B"].node_tree.nodes["Noise Texture"].inputs["Scale"].default_value = 9.0
        bpy.data.objects["B"].data.vertices[0].co.x -= 0.2
        bpy.data.objects["C"].location.z += 1.0
        bpy.context.view_layer.update()
        result = self.send(patience=0.0)
        self.assertEqual((result["waiting"], result["approximate"], result["sent"]["things"]), (["B"], {}, ["C"]))
        self.assertEqual((files(self.out / "pictures"), files(self.out / "models"), files(self.out / "materials")),
                         before)
        result = self.send(patience=1e-6)
        self.assertEqual((result["drawn"], result["sent"]["pictures"], result["sent"]["models"]),
                         (["B"], ["B_base"], ["B"]))

    def test_cannot_be_drawn(self) -> None:
        for name in "AB":
            _ = put(name, stacked(name, noisy(f"Marble {name}").name), ord(name), 0.0, 0.0)
        made: Callable[..., Any] = _drawn.wrap_pictures

        def broken(wrap: Any, *more: Any) -> Any:
            if wrap.source.endswith("A"):
                raise RuntimeError("no more memory")
            return made(wrap, *more)

        with mock.patch("agent.export._painter.wrap_pictures", broken):
            result = sync.send(engine="GODOT", folder=str(self.project), name="Harbour")
        self.assertEqual((result["failed"], result["drawn"]), ({"the look of A": "no more memory"}, ["B"]))
        self.assertEqual(result["sent"]["models"], ["A", "B"])
        self.assertEqual(self.send()["drawn"], ["A"])

    def test_how_it_stands_shows(self) -> None:
        material = halved("Snow", source="Object")
        tree = material.node_tree
        there = tree.nodes.new("ShaderNodeNewGeometry")
        _ = tree.links.new(there.outputs["Normal"], tree.nodes["Separate XYZ"].inputs[0])
        turned = put("Turned", stacked("Turned", "Snow"), 0.0, 0.0, 0.0)
        turned.rotation_euler.x = np.pi
        self.assertEqual(self.send()["drawn"], ["Turned"])
        shown = {round(float(middle[2]), 2): colour for middle, colour in self.shown("Turned", "base")}
        np.testing.assert_allclose(shown[-0.5][:3], BLUE, atol=0.02)  # what looks down in the model looks up there
        turned.rotation_euler.x = 0.0
        self.assertEqual(self.send()["drawn"], ["Turned"])

    def test_own_values_of_an_object(self) -> None:
        material = surface("Rug")
        tree = material.node_tree
        colour = tree.nodes.new("ShaderNodeAttribute")
        colour.attribute_type, colour.attribute_name = 'OBJECT', "dye"
        _ = tree.links.new(colour.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
        rug = put("Rug", stacked("Rug", "Rug"), 0.0, 0.0, 0.0)
        rug["dye"] = list(BLUE)
        _ = self.send()
        for middle, shown in self.shown("Rug", "base"):
            np.testing.assert_allclose(shown[:3], BLUE, atol=0.02, err_msg=str(middle))
        rug["dye"] = list(RED)
        rug.update_tag()
        bpy.context.view_layer.update()
        self.assertEqual(self.send()["drawn"], ["Rug"])

    def test_each_has_the_chance_its_name_gives_it(self) -> None:
        material = surface("Print")
        tree = material.node_tree
        about = tree.nodes.new("ShaderNodeObjectInfo")
        _ = tree.links.new(about.outputs["Random"], tree.nodes["Principled BSDF"].inputs["Base Color"])
        names = ["Picture", "Picture.001", "Gemälde", "A picture with a name that is rather a lot longer than most"]
        for index, name in enumerate(names):
            _ = put(name, stacked(name, "Print", size=1.0 + 0.1 * index), 3.0 * index + 2.0, 0.0, 0.0)
        _ = self.send()
        things = sorted(self.read("Harbour.blenderlevel")["things"], key=lambda thing: max(thing["place"]))
        found = [float(self.pixels(self.entry(thing["of"])["pictures"]["base"])[2, 2, 0]) for thing in things]
        # What Cycles itself shows there.
        scene = bpy.context.scene
        scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising = 'CYCLES', 1, False
        light = tree.nodes.new("ShaderNodeEmission")
        _ = tree.links.new(about.outputs["Random"], light.inputs["Color"])
        _ = tree.links.new(light.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
        expected: list[float] = []
        for name in names:
            image = bpy.data.images.new("Shown", 8, 8, is_data=True)
            node = tree.nodes.new("ShaderNodeTexImage")
            node.image, tree.nodes.active = image, node
            obj = bpy.data.objects[name]
            if not obj.data.uv_layers:
                _ = obj.data.uv_layers.new()
            with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
                _ = bpy.ops.object.bake(type='EMIT')
            expected.append(float(np.array(image.pixels).reshape(-1, 4)[:, 0].max()))
        np.testing.assert_allclose(found, expected, atol=0.02)
        self.assertGreater(float(np.ptp(found)), 0.1)

    def test_what_scatters_it_gives_it_a_value(self) -> None:
        material = surface("Leaf")
        tree = material.node_tree
        dye = tree.nodes.new("ShaderNodeAttribute")
        dye.attribute_type, dye.attribute_name = 'INSTANCER', "dye"
        _ = tree.links.new(dye.outputs["Fac"], tree.nodes["Principled BSDF"].inputs["Base Color"])
        bush = put("Bush", stacked("Bush", "Leaf"), 0.0, 9.0, 0.0)
        bush.hide_viewport = True
        field = put("Field", box("Field", 1.0), 0.0, 0.0, 0.0)
        group = bpy.data.node_groups.new("Scatter", "GeometryNodeTree")
        _ = group.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        nodes = group.nodes
        points, on, store, index, half = (nodes.new(f"GeometryNode{kind}") if not kind.startswith("Shader") else nodes.new(kind)
                                          for kind in ("MeshLine", "InstanceOnPoints", "StoreNamedAttribute", "InputIndex",
                                                       "ShaderNodeMath"))
        points.inputs["Count"].default_value = 2
        shape = nodes.new("GeometryNodeObjectInfo")
        shape.inputs["Object"].default_value = bush
        store.domain = 'INSTANCE'
        store.inputs["Name"].default_value = "dye"
        half.operation = 'MULTIPLY'
        half.inputs[1].default_value = 0.6
        for start, end in ((points.outputs[0], on.inputs["Points"]), (shape.outputs["Geometry"], on.inputs["Instance"]),
                           (on.outputs[0], store.inputs["Geometry"]), (index.outputs[0], half.inputs[0]),
                           (half.outputs[0], store.inputs["Value"]),
                           (store.outputs[0], nodes.new("NodeGroupOutput").inputs[0])):
            _ = group.links.new(start, end)
        field.modifiers.new("Scatter", 'NODES').node_group = group
        bpy.context.view_layer.update()
        self.assertEqual(self.send()["drawn"], ["Bush"])
        for middle, shown in self.shown("Bush", "base"):  # half of the one's 0 and the other's 0.6
            np.testing.assert_allclose(shown[:3], (0.3, 0.3, 0.3), atol=0.02, err_msg=str(middle))

    def test_figure(self) -> None:
        bones, body = rig()
        _ = noisy("Cloth")
        mesh, slots = body.data, [slot.material for slot in body.material_slots]
        body.data.uv_layers.remove(body.data.uv_layers[0])
        result = self.send()
        self.assertEqual((result["drawn"], result["approximate"]), (["Guard"], {}))
        self.assertEqual((body.data, [slot.material for slot in body.material_slots]), (mesh, slots))
        self.assertFalse(mesh.uv_layers)
        entry = self.read(".link/state.json")["figures"]["Guard"]
        self.assertEqual(list(entry["slots"]), ["Guard (drawn)"])
        before = set(bpy.data.objects)
        _ = bpy.ops.import_scene.gltf(filepath=str(self.out / "figures" / "Guard.glb"))
        made = [obj for obj in bpy.data.objects if obj not in before]
        skin = next(obj for obj in made if obj.type == 'MESH' and obj.vertex_groups)
        self.assertEqual(({group.name for group in skin.vertex_groups}, len(skin.data.uv_layers)), ({"root", "tip"}, 1))
        bpy.data.batch_remove(made)
        # Another pose is no other look.
        bones.pose.bones["tip"].rotation_mode = 'XYZ'
        bones.pose.bones["tip"].rotation_euler.x = 0.4
        bpy.context.view_layer.update()
        self.assertEqual(self.send()["drawn"], [])

    def test_unity_takes_how_smooth(self) -> None:
        out = self.make("UNITY")
        _ = halved("Varnish", "Roughness", (0.2, 0.7))
        _ = put("Knob", stacked("Knob", "Varnish"), 0.0, 0.0, 0.5)
        result = sync.send(engine="UNITY", folder=str(out), name="Harbour")
        self.assertEqual((result["failed"], result["drawn"]), ({}, ["Knob"]))
        entry = self.entry("Knob")
        self.assertEqual(list(entry["pictures"]), ["mask"])
        for middle, values in self.shown("Knob", "mask", colours=False):
            np.testing.assert_allclose(values, (0.0, 1.0, 1.0, 0.3 if middle[2] > 0.0 else 0.8), atol=0.01)


class LayoutTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    def laid(self, mesh: bpy.types.Mesh, density: float = 256.0, most: int = 2048) -> _layout.Laid:
        """The mesh laid out, once each face was found to have a place of its own."""
        found = _layout.lay(mesh, {0}, (1.0, 1.0, 1.0), density, most)
        layer = mesh.uv_layers.new(name="Try", do_init=False)
        _layout.put_uvs(layer, found.uv)
        of = _agent.mesh_health(mesh, uv_map="Try", self_intersections=False)["uv"]
        self.assertEqual((of["overlapping_faces"], of["out_of_bounds_faces"]), (0, 0))
        mesh.uv_layers.remove(mesh.uv_layers["Try"])
        return found

    def test_no_face_lies_on_another(self) -> None:
        for make in (bpy.ops.mesh.primitive_ico_sphere_add, bpy.ops.mesh.primitive_torus_add,
                     bpy.ops.mesh.primitive_monkey_add, bpy.ops.mesh.primitive_cone_add):
            _ = make()
            mesh = bpy.context.object.data
            while mesh.uv_layers:
                mesh.uv_layers.remove(mesh.uv_layers[0])
            first = self.laid(mesh)
            self.assertFalse(first.own)
            np.testing.assert_array_equal(first.uv, self.laid(mesh).uv)

    def test_strips_are_wide_enough_to_be_drawn(self) -> None:
        mesh = bpy.data.meshes.new("Strips")
        points, faces = [], []
        for index in range(12):  # each a millimetre wide and two metres long, lying every way
            angle, at = index * 0.27, 4 * index
            along, across = np.array((np.cos(angle), np.sin(angle))), np.array((-np.sin(angle), np.cos(angle))) * 5e-4
            points += [(*(sign * along + side * across + (3.0 * index, 0.0)), 0.0)
                       for sign, side in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            faces.append((at, at + 1, at + 2, at + 3))
        mesh.from_pydata([tuple(map(float, each)) for each in points], [], faces)
        found = self.laid(mesh, 64.0)
        uv = found.uv.reshape(-1, 4, 2) * found.size
        width = np.linalg.norm(uv[:, 3] - uv[:, 0], axis=1)
        self.assertGreater(float(width.min()), 1.5)

    def test_small_things_get_more_and_large_ones_what_there_is(self) -> None:
        sizes = {}
        for size in (0.1, 1.0, 40.0):
            mesh = box(f"Box {size}", size)
            mesh.uv_layers.remove(mesh.uv_layers[0])
            sizes[size] = self.laid(mesh)
        self.assertEqual([each.size for each in sizes.values()], [256, 1024, 2048])
        self.assertLess(sizes[1.0].coarse, 2.0)
        self.assertGreater(sizes[40.0].coarse, 10.0)

    def test_empty_parts_take_on_what_is_near(self) -> None:
        held = np.zeros((64, 64, 4), dtype=np.float32)
        held[:16, :16] = (1.0, 0.0, 0.0, 1.0)
        held[48:, 48:] = (0.0, 0.0, 1.0, 1.0)
        out = _drawn._filled(held)
        np.testing.assert_allclose(out[18, 18], (1.0, 0.0, 0.0))
        np.testing.assert_allclose(out[46, 46], (0.0, 0.0, 1.0))
        self.assertGreater(float(out.sum(axis=2).min()), 0.9)
        empty = np.zeros((8, 8, 4), dtype=np.float32)
        self.assertEqual(float(_drawn._filled(empty).max()), 0.0)


class SurfaceTest(unittest.TestCase):
    """What shaders are read as: ``_looks.look``."""

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        self.material = bpy.data.materials.new("Try")
        self.tree = self.material.node_tree
        self.end = next(node for node in self.tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial")

    def add(self, kind: str, **values: Any) -> bpy.types.Node:
        node = self.tree.nodes.new(f"ShaderNode{kind}")
        for name, value in values.items():
            node.inputs[name.replace("_", " ")].default_value = value
        return node

    def look(self, last: bpy.types.Node) -> _looks.Look:
        _ = self.tree.links.new(last.outputs[0], self.end.inputs["Surface"])
        return _looks.look(self.material)

    def test_two_shaders_mixed(self) -> None:
        first = self.add("BsdfDiffuse", Color=(0.8, 0.2, 0.0, 1.0))
        second = self.add("BsdfAnisotropic", Color=(0.0, 0.2, 0.8, 1.0), Roughness=0.2)
        mix = self.add("MixShader", Fac=0.25)
        for index, node in enumerate((first, second)):
            _ = self.tree.links.new(node.outputs[0], mix.inputs[index + 1])
        found = self.look(mix)
        np.testing.assert_allclose(found.color, (0.6, 0.2, 0.2), atol=1e-4)
        self.assertAlmostEqual(found.metallic, 0.25, places=4)

    def test_cut_out_with_a_transparent_shader(self) -> None:
        lay(self.material, picture("Leaf", (0.2, 0.6, 0.1, 1.0)), "Base Color")
        node = self.tree.nodes["Image Texture"]
        mix = self.add("MixShader")
        _ = self.tree.links.new(node.outputs["Alpha"], mix.inputs[0])
        _ = self.tree.links.new(self.add("BsdfTransparent").outputs[0], mix.inputs[1])
        _ = self.tree.links.new(self.tree.nodes["Principled BSDF"].outputs[0], mix.inputs[2])
        found = self.look(mix)
        self.assertEqual((found.blend, set(found.pictures)), ("MASKED", {"color", "opacity"}))

    def test_cut_out_in_the_rain(self) -> None:
        """The weather lies between a leaf's shader and what cuts it out."""
        lay(self.material, picture("Leaf", (0.2, 0.6, 0.1, 1.0)), "Base Color")
        mix, rain = self.add("MixShader"), self.add("Group")
        rain.node_tree = grouped("Rain", weather=True)
        _ = self.tree.links.new(self.tree.nodes["Image Texture"].outputs["Alpha"], mix.inputs[0])
        _ = self.tree.links.new(self.add("BsdfTransparent").outputs[0], mix.inputs[1])
        _ = self.tree.links.new(self.tree.nodes["Principled BSDF"].outputs[0], rain.inputs[0])
        _ = self.tree.links.new(rain.outputs[0], mix.inputs[2])
        found = self.look(mix)
        self.assertEqual((found.blend, set(found.pictures), found.approximate), ("MASKED", {"color", "opacity"}, []))

    def test_light(self) -> None:
        found = self.look(self.add("Emission", Color=(1.0, 0.5, 0.0, 1.0), Strength=3.0))
        np.testing.assert_allclose(found.emission, (3.0, 1.5, 0.0), atol=1e-4)

    def test_shader_that_does_its_own_lighting(self) -> None:
        """A toon shader's light is no part of the surface; what it lights is, and a group that only glows does."""
        made: dict[str, _looks.Look] = {}
        for called in ("Base Color", "Color"):
            tree: Any = bpy.data.node_groups.new(called, 'ShaderNodeTree')
            _ = tree.interface.new_socket("Surface", in_out='OUTPUT', socket_type='NodeSocketShader')
            _ = tree.interface.new_socket(called, in_out='INPUT', socket_type='NodeSocketColor')
            light, out = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("NodeGroupOutput")
            _ = tree.links.new(tree.nodes.new("NodeGroupInput").outputs[0], light.inputs["Color"])
            _ = tree.links.new(light.outputs[0], out.inputs[0])
            node = self.add("Group")
            node.node_tree = tree
            node.inputs[0].default_value = (0.8, 0.4, 0.2, 1.0)
            made[called] = self.look(node)
        for found, color, emission in ((made["Base Color"], (0.8, 0.4, 0.2), (0.0, 0.0, 0.0)),
                                       (made["Color"], (0.0, 0.0, 0.0), (0.8, 0.4, 0.2))):
            np.testing.assert_allclose((found.color, found.emission), (color, emission), atol=1e-4)

    def test_back_that_is_not_there(self) -> None:
        mix, side = self.add("MixShader"), self.add("NewGeometry")
        _ = self.tree.links.new(side.outputs["Backfacing"], mix.inputs[0])
        _ = self.tree.links.new(self.tree.nodes["Principled BSDF"].outputs[0], mix.inputs[1])
        _ = self.tree.links.new(self.add("BsdfTransparent").outputs[0], mix.inputs[2])
        self.assertEqual((self.look(mix).culled, self.look(mix).blend, self.look(mix).approximate), (True, "OPAQUE", []))
        self.assertFalse(self.look(self.tree.nodes["Principled BSDF"]).culled)

    def test_glass(self) -> None:
        found = self.look(self.add("BsdfGlass", Roughness=0.1))
        self.assertEqual(found.blend, "TRANSLUCENT")
        self.assertLess(found.opacity, 1.0)

    def test_thin_glass(self) -> None:
        """What lets one through, and shines the more the more slanted one looks at it."""
        mix = self.add("MixShader")
        _ = self.tree.links.new(self.add("Fresnel").outputs[0], mix.inputs[0])
        _ = self.tree.links.new(self.add("BsdfTransparent", Color=(0.2, 0.5, 0.3, 1.0)).outputs[0], mix.inputs[1])
        _ = self.tree.links.new(self.add("BsdfAnisotropic", Roughness=0.03).outputs[0], mix.inputs[2])
        found = self.look(mix)
        self.assertEqual((found.blend, found.metallic), ("TRANSLUCENT", 0.0))
        np.testing.assert_allclose((*found.color, found.opacity), (0.12, 0.3, 0.18, 0.56), atol=1e-4)


class PanelTest(DrawnCase):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_draws_step_by_step(self) -> None:
        from agent_bridge import sync_panel

        for name in "AB":
            _ = put(name, stacked(name, noisy(f"Marble {name}").name), ord(name), 0.0, 0.0)
        scene, live = bpy.context.scene, sync_panel._live
        self.addCleanup(sync_panel._forget)
        settings = scene.agent_engine
        settings.engine, settings.project, settings.name_there = "GODOT", str(self.project), "Harbour"
        self.assertEqual(settings.detail, "NORMAL")
        settings.detail = "LOW"
        with mock.patch.object(sync_panel, "_in_steps", return_value=True), \
                mock.patch.object(sync_panel, "_PATIENCE", 0.0):
            first = sync_panel._send(scene)
            self.assertEqual((live.drawing, live.drawn, first["waiting"]), (scene.name, 0, ["A", "B"]))
            self.assertEqual(self.read(".link/state.json")["materials"]["Marble_A"]["pictures"], {})
            self.assertTrue(bpy.app.timers.is_registered(sync_panel._tick))
        with mock.patch.object(sync_panel, "_in_steps", return_value=True), \
                mock.patch.object(sync_panel, "_PATIENCE", 1e-6):
            with mock.patch.object(sync_panel, "_busy", return_value=True):
                _ = sync_panel._tick()
            self.assertEqual(live.drawn, 0)
            _ = sync_panel._tick()
            self.assertEqual((live.drawing, live.drawn), (scene.name, 1))
            self.assertEqual(sync_panel._told(sync_panel._last[scene.name]), sync_panel._told(first))
            self.assertEqual(bpy.ops.agent_bridge.sync_stop(), {'FINISHED'})
            self.assertIsNone(sync_panel._tick())
            self.assertEqual(sync_panel._held(scene)["waiting"], ["B"])
            _ = sync_panel._send(scene)
            self.assertEqual((live.drawing, sync_panel._held(scene)["waiting"]), ("", []))
        self.assertEqual(scene["agent_sync"]["GODOT"]["detail"], "LOW")

    def test_tool(self) -> None:
        _ = put("Bust", stacked("Bust", noisy("Marble").name), 0.0, 0.0, 0.0)
        given = {"engine": "GODOT", "folder": str(self.project), "name": "Harbour", "detail": "LOW"}
        told = _mcp.sync("SEND", {**given, "patience": 0.0})
        self.assertEqual((told["waiting"], _mcp.sync("STATUS")["waiting"]), (["Bust"], ["Bust"]))
        told = _mcp.sync("SEND", {"patience": 60.0})
        self.assertEqual((told["drawn"], told["waiting"]), (["Bust"], []))
        json.dumps(told)


@unittest.skipUnless(project.GODOT, "there is no Godot here (AGENT_GODOT)")
class GodotTest(DrawnCase):
    def test_godot_shows_them(self) -> None:
        _ = halved("Paint")
        _ = put("Post", stacked("Post", "Paint"), 3.0, 0.0, 0.5)
        _ = self.send()
        run: Callable[..., str] = lambda *args: project.GodotTest.run_godot(self, *args)
        self.assertNotIn("ERROR", run("--import"))
        _ = (self.project / "look.gd").write_text(LOOK)
        said = run("--script", "res://look.gd")
        self.assertTrue((self.project / "seen.json").is_file(), said)
        seen = json.loads((self.project / "seen.json").read_text())
        self.assertEqual(len(seen), 1)
        self.assertGreaterEqual(len(seen[0]["faces"]), 20)
        for height, *colour in seen[0]["faces"]:
            np.testing.assert_allclose(linear(np.array(colour)), BLUE if height > 0.5 else RED, atol=0.1)


#: Of each triangle in the level, how high its middle is and what its material's picture shows there.
LOOK = """
extends SceneTree

func _init() -> void:
	var out := []
	var level: Node = load("res://blender/Harbour/Harbour.blenderlevel").instantiate()
	for node: MeshInstance3D in level.find_children("*", "MeshInstance3D", true, false):
		var of := node.mesh.surface_get_arrays(0)
		var image: Image = (node.mesh.surface_get_material(0) as StandardMaterial3D).albedo_texture.get_image()
		if image.is_compressed():
			image.decompress()
		var faces := []
		for at in range(0, of[Mesh.ARRAY_INDEX].size(), 3):
			var high := 0.0
			var uv := Vector2.ZERO
			for corner in 3:
				var index: int = of[Mesh.ARRAY_INDEX][at + corner]
				high += of[Mesh.ARRAY_VERTEX][index].y / 3.0
				uv += of[Mesh.ARRAY_TEX_UV][index] / 3.0
			var shown := image.get_pixelv(Vector2i(uv * Vector2(image.get_size())))
			faces.append([high + 0.5, shown.r, shown.g, shown.b])
		out.append({"faces": faces})
	FileAccess.open("res://seen.json", FileAccess.WRITE).store_string(JSON.stringify(out))
	quit()
"""


if __name__ == "__main__":
    unittest.main()
