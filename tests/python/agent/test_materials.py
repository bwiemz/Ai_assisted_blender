# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false, reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

"""
``agent.materials``: every kind and ready one made and changed in place, what they look like where it can be
measured (rendered small), photos made to repeat, pictures for games, and the Materials panel.
"""

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, override

import addon_utils
import bpy
import numpy as np
from agent import _mcp, checkup, image, materials
from agent.materials import _photo


def cube(name: str = "Cube", size: float = 1.0) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_cube_add(size=size)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def shader(material: str) -> Any:
    return bpy.data.materials[material].node_tree.nodes["Principled BSDF"]


def linked(material: str) -> set[str]:
    """The nodes the shader gets something from, however far."""
    nodes, found = [shader(material)], set()
    while nodes:
        for socket in nodes.pop().inputs:
            for link in socket.links:
                if link.from_node.name not in found:
                    found.add(link.from_node.name)
                    nodes.append(link.from_node)
    return found


class Case(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True)

    def looks(self, obj: bpy.types.Object, channel: str, *, size: int = 64) -> np.ndarray:
        """What a channel of the material is like on the top of a plane or a cube, straight from above."""
        scene = bpy.context.scene
        material = obj.active_material
        tree = material.node_tree
        out = tree.nodes["Material Output"]
        before = out.inputs["Surface"].links[0].from_socket
        glow = tree.nodes.new("ShaderNodeEmission")
        source = shader(material.name).inputs[channel]
        if source.is_linked:
            _ = tree.links.new(source.links[0].from_socket, glow.inputs["Color"])
        else:
            value = source.default_value
            glow.inputs["Color"].default_value = tuple(value) if hasattr(value, "__len__") else (value, value, value,
                                                                                                 1.0)
        _ = tree.links.new(glow.outputs[0], out.inputs["Surface"])
        camera = bpy.data.objects.new("Eye", bpy.data.cameras.new("Eye"))
        scene.collection.objects.link(camera)
        camera.data.type, camera.data.ortho_scale = 'ORTHO', max(obj.dimensions.x, 0.01)
        camera.location = (*obj.location[:2], obj.location.z + 10.0 * max(obj.dimensions[:]) + 1.0)
        camera.data.clip_end = 1000.0
        scene.camera = camera
        scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising = 'CYCLES', 4, False
        scene.render.resolution_x = scene.render.resolution_y = size
        scene.view_settings.view_transform = 'Raw'
        scene.render.image_settings.file_format = 'OPEN_EXR'
        with tempfile.TemporaryDirectory() as folder:
            scene.render.filepath = str(Path(folder) / "look.exr")
            _ = bpy.ops.render.render(write_still=True)
            pixels = image.read(scene.render.filepath, origin="TOP")[1:-1, 1:-1, :3]
        _ = tree.links.new(before, out.inputs["Surface"])
        tree.nodes.remove(glow)
        bpy.data.objects.remove(camera)
        return pixels


class TestTable(Case):
    def test_labels(self) -> None:
        for kind, entry in materials.KINDS.items():
            labels = [setting.label for setting in entry.settings]
            self.assertEqual(len(set(labels)), len(labels), kind)
            for key, choices in entry.sets.items():
                setting = next(item for item in entry.settings if item.key == key)
                self.assertEqual(tuple(choices), setting.choices, kind)
                for values in choices.values():
                    self.assertLessEqual(set(values), {item.key for item in entry.settings})
            self.assertEqual(entry.laid, any(item.key == "laid" for item in entry.settings))

    def test_describe(self) -> None:
        told = materials.describe()
        self.assertEqual((set(told["kinds"]), set(told["ready"])), (set(materials.KINDS), set(materials.READY)))
        self.assertEqual(set(told["every"]), {"size", "depth", "seed", "dirt", "dust", "moss", "wet", "snow"})
        one = materials.describe("MOSSY_STONE")
        self.assertEqual((list(one["kinds"]), list(one["ready"])), (["STONE"], ["MOSSY_STONE"]))
        self.assertIn("GRANITE", one["kinds"]["STONE"]["settings"]["stone"]["choices"])

    def test_every_one(self) -> None:
        obj = cube()
        for name in (*materials.READY, *(kind for kind in materials.KINDS if kind != "PHOTO")):
            with self.subTest(name=name):
                made = materials.make(name, on=obj)
                self.assertEqual(obj.active_material.name, made["material"])
                self.assertEqual(made["settings"], materials.settings(made["material"]))
                if name in materials.READY:
                    for key, value in materials.READY[name].settings.items():
                        self.assertEqual(made["settings"][key], value)
                # No node was linked to a socket that does not take it, and each group has all its inputs.
                tree = bpy.data.materials[made["material"]].node_tree
                self.assertTrue(all(link.is_valid and not link.is_muted for link in tree.links))
        self.assertLessEqual(len(bpy.data.node_groups), len(materials.KINDS) + 8)  # one for each kind, and shared

    def test_every_one_takes_every_layer(self) -> None:
        for kind in materials.KINDS:
            if kind == "PHOTO":
                continue
            for layer in ("dirt", "dust", "moss", "wet", "snow"):  # one after the other: each is wired by itself
                with self.subTest(kind=kind, layer=layer):
                    made = materials.make(kind, {layer: 0.4})
                    self.assertIn(layer, linked(made["material"]))
                    bpy.data.materials.remove(bpy.data.materials[made["material"]])


class TestSettings(Case):
    def test_change(self) -> None:
        name = materials.make("METAL", on=cube())["material"]
        self.assertNotIn("moss", linked(name))
        self.assertNotIn("Hollows", linked(name))
        changed = materials.change(name, {"metal": "COPPER", "tarnish": 0.5, "moss": 0.4, "wet": 0.2, "worn": 0.5})
        copper = materials.KINDS["METAL"].sets["metal"]["COPPER"]
        self.assertEqual((changed["settings"]["metal"], changed["settings"]["colour"]), ("COPPER", copper["colour"]))
        self.assertLessEqual({"Look", "moss", "wet", "Hollows", "Edges", "Place"}, linked(name))
        self.assertFalse({"dirt", "dust", "snow"} & linked(name))
        self.assertEqual(shader(name).inputs["Base Color"].links[0].from_node.name, "wet")
        # What was not given stays; a colour given beside a choice wins.
        changed = materials.change(name, {"metal": "GOLD", "colour": (0.1, 0.2, 0.3)})
        self.assertEqual(changed["settings"]["colour"], (0.1, 0.2, 0.3))
        self.assertEqual((changed["settings"]["moss"], changed["settings"]["worn"]), (0.4, 0.5))
        _ = materials.change(name, {"moss": 0.0, "wet": 0.0, "worn": 0.0})
        self.assertFalse({"moss", "wet", "Hollows", "Edges"} & linked(name))

    def test_own_links_stay(self) -> None:
        material = bpy.data.materials[materials.make("STONE", on=cube())["material"]]
        nodes, links = material.node_tree.nodes, material.node_tree.links
        mine = nodes.new("ShaderNodeRGB")
        _ = links.new(mine.outputs[0], nodes["Look"].inputs["Colour"])
        _ = materials.change(material, {"snow": 0.5, "seed": 4})
        self.assertEqual(nodes["Look"].inputs["Colour"].links[0].from_node, mine)
        nodes.remove(nodes["Look"])
        self.assertFalse(materials.is_made(material))
        with self.assertRaisesRegex(ValueError, "was not made by"):
            _ = materials.settings(material)

    def test_fitted(self) -> None:
        cup, tower = cube("Cup", 0.1), cube("Tower", 1.0)
        tower.scale = (3.0, 3.0, 30.0)
        bpy.context.view_layer.update()
        small, large = materials.make("METAL", on=cup), materials.make("METAL", on="Tower")
        self.assertLess(small["settings"]["size"], 0.2)
        self.assertGreater(large["settings"]["size"], 5.0)
        self.assertLess(small["settings"]["edge"], large["settings"]["edge"])
        self.assertEqual(materials.make("BRICKS", on=cup)["settings"]["size"], 1.0)  # a brick is a brick
        self.assertEqual(materials.make("METAL", {"size": 2.0}, on=cup)["settings"]["size"], 2.0)
        self.assertEqual(materials.make("WOOD", on=tower)["settings"]["along"], "Z")

    def test_put(self) -> None:
        obj, other = cube(), cube("Other")
        first, second = (materials.make(kind)["material"] for kind in ("WOOD", "GOLD"))
        self.assertEqual(materials.put(first, [obj, "Other"]), {"material": first, "objects": ["Cube", "Other"]})
        _ = materials.put(second, obj, faces=[0, 3])
        self.assertEqual([slot.material.name for slot in obj.material_slots], [first, second])
        self.assertEqual([face.material_index for face in obj.data.polygons], [1, 0, 0, 1, 0, 0])
        _ = materials.put(first, obj, slot=1)
        self.assertEqual(obj.material_slots[1].material.name, first)
        _ = materials.put(second, obj)
        self.assertEqual((len(obj.material_slots), {face.material_index for face in obj.data.polygons}), (1, {0}))
        self.assertEqual(other.active_material.name, first)

    def test_errors(self) -> None:
        obj = cube()
        lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", 'POINT'))
        name = materials.make("METAL")["material"]
        count = len(bpy.data.materials)
        for wrong, why in ((lambda: materials.make("MOSY_STONE"), "closest: 'MOSSY_STONE'"),
                           (lambda: materials.make("PHOTO"), "from_photo"),
                           (lambda: materials.make("METAL", {"rust": 1.0}), "no setting 'rust'"),
                           (lambda: materials.make("METAL", {"tarnish": 2.0}), "tarnish"),
                           (lambda: materials.make("METAL", {"metal": "TIN"}), "one of IRON"),
                           (lambda: materials.make("METAL", {"colour": 1.0}), "must be a colour"),
                           (lambda: materials.make("METAL", on=lamp), "takes no material"),
                           (lambda: materials.make("METAL", on="Cub"), "closest: 'Cube'"),
                           (lambda: materials.make("METAL", on=[]), "no objects"),
                           (lambda: materials.make("METAL", slot=0), "give on too"),
                           (lambda: materials.make("METAL", on=obj, slot=3), "material slots"),
                           (lambda: materials.make("METAL", on=obj, faces=[6]), "from 0 to 5"),
                           (lambda: materials.change("Nothing", {}), "no material"),
                           (lambda: materials.change(name, [1]), "must be a dict"),
                           (lambda: materials.from_photo("/nowhere.png"), "is not a file"),
                           (lambda: materials.from_photo(3), "photo must be"),
                           (lambda: materials.to_pictures(obj, out_dir="/tmp"), "has no materials")):
            with self.assertRaisesRegex((TypeError, ValueError), why):
                wrong()
        self.assertEqual(len(bpy.data.materials), count)  # what failed left nothing behind


class TestLooks(Case):
    """What can be measured of how they look."""

    def ground(self) -> bpy.types.Object:
        _ = bpy.ops.mesh.primitive_plane_add(size=2.0)
        return bpy.context.active_object

    def test_amounts(self) -> None:
        # Rust, moss and snow: none at 0, more with more, all of it at 1.
        obj = self.ground()
        name = materials.make("METAL", {"scratches": 0.0}, on=obj)["material"]
        shares = []
        for amount in (0.0, 0.3, 0.6, 1.0):
            _ = materials.change(name, {"tarnish": amount})
            shares.append(1.0 - float(self.looks(obj, "Metallic").mean()))
        self.assertLess(shares[0], 0.01)
        self.assertGreater(shares[3], 0.9)
        self.assertEqual(shares, sorted(shares))
        _ = materials.change(name, {"tarnish": 0.0, "snow": 1.0})
        self.assertGreater(float(self.looks(obj, "Base Color").min()), 0.7)
        self.assertLess(float(self.looks(obj, "Metallic").max()), 0.01)

    def test_faces_up(self) -> None:
        # Snow lies on the top of a block and not under it.
        obj = cube()
        _ = materials.make("PLASTIC", {"colour": (0.0, 0.0, 0.0), "scratches": 0.0, "snow": 0.7}, on=obj)
        top = float(self.looks(obj, "Base Color").mean())
        obj.rotation_euler.x = math.pi  # in the world, so the top is another side: it is snowed on as the first was
        bpy.context.view_layer.update()
        self.assertAlmostEqual(float(self.looks(obj, "Base Color").mean()), top, delta=0.2)
        self.assertGreater(top, 0.4)

    def test_metres(self) -> None:
        # A tile is as large as it says, whatever the scale of what it is on.
        obj = self.ground()
        _ = materials.make("TILES", {"colour": (1.0, 1.0, 1.0), "second": (0.0, 0.0, 0.0), "vary": 0.0, "gap": 0.0,
                                     "width": 0.5, "height": 0.5}, on=obj)
        for scale, across in (((1.0, 1.0, 1.0), 4), ((2.0, 1.0, 1.0), 8)):
            obj.scale = scale
            bpy.context.view_layer.update()
            row = self.looks(obj, "Base Color", size=128)[70, :, 0] > 0.5
            self.assertEqual(int(np.count_nonzero(np.diff(row.astype(int)))) + 1, across)

    def test_edges(self) -> None:
        # Paint is off at the edges of a block before it is off in the middle.
        obj = cube()
        _ = materials.make("PAINTED_METAL", {"worn": 0.3, "scratches": 0.0, "tarnish": 0.0, "edge": 0.12}, on=obj)
        bare = self.looks(obj, "Metallic", size=80)[..., 0]
        rim = np.concatenate((bare[:3].ravel(), bare[-3:].ravel(), bare[:, :3].ravel(), bare[:, -3:].ravel()))
        self.assertGreater(float(rim.mean()), 0.3)
        self.assertLess(float(bare[20:60, 20:60].mean()), 0.02)


class TestPhotos(Case):
    def bricks(self, width: int = 400, height: int = 300) -> np.ndarray:
        """A wall of bricks 50 x 25 pixels, each its own shade, lit from the left."""
        rng = np.random.default_rng(3)
        shades = rng.uniform(0.35, 0.6, (64, 64))
        y, x = np.mgrid[0:height, 0:width]
        row = y // 25
        column = (x + 25 * (row % 2)) // 50
        gap = (y % 25 < 3) | ((x + 25 * (row % 2)) % 50 < 3)
        tone = np.where(gap, 0.8, shades[row % 64, column % 64]) * np.linspace(1.0, 0.5, width)
        return np.stack((tone, 0.6 * tone, 0.5 * tone), axis=2).astype(np.float32)

    def save(self, pixels: np.ndarray, folder: str) -> str:
        return str(image.write(Path(folder) / "old_wall.png", pixels, origin="TOP"))

    def test_repeats(self) -> None:
        obj = cube()
        with tempfile.TemporaryDirectory() as folder:
            made = materials.from_photo(self.save(self.bricks(), folder), width=2.0, on=obj)
        self.assertEqual((made["material"], made["kind"], made["notes"]), ("Old Wall", "PHOTO", []))
        self.assertGreater(made["repeats"], 0.9)
        wide, high = made["size"]
        self.assertLessEqual(abs(wide - 50 * round(wide / 50)), 1)  # it was cut a whole number of bricks on
        self.assertLessEqual(abs(high - 50 * round(high / 50)), 1)  # and of pairs of rows
        self.assertAlmostEqual(made["settings"]["width"], 2.0 * wide / 400, places=4)
        # Its pictures are in the file, though the photo is gone; and there is nothing wrong with it.
        for name in made["pictures"]:
            self.assertIsNotNone(bpy.data.images[name].packed_file)
        self.assertEqual({item["code"] for item in checkup.look(obj)["findings"]} - {"NO_CAMERA", "NO_LIGHT"}, set())

    def test_seams_and_light(self) -> None:
        done = _photo.prepare(self.image(self.bricks()), 1024, None, 1.0, True)
        colour = done.colour
        # Across the seam it changes no more than from brick to mortar elsewhere.
        for axis in (0, 1):
            inside = np.abs(np.diff(colour, axis=axis)).mean(axis=(1 - axis, 2))
            seam = np.abs(np.take(colour, 0, axis) - np.take(colour, -1, axis)).mean()
            self.assertLess(float(seam), 1.1 * float(inside.max()))
        left, right = (float(np.median(part)) for part in np.array_split(colour[..., 0], 2, axis=1))
        self.assertAlmostEqual(left, right, delta=0.06)  # the light from the left is gone
        self.assertTrue(0.0 <= done.height.min() and done.height.max() <= 1.0 and done.height.std() > 0.1)
        plain = _photo.prepare(self.image(self.bricks()), 1024, None, 0.0, False)
        self.assertEqual((plain.colour.shape, plain.kept, plain.repeats), ((300, 400, 3), 1.0, 0.0))
        self.assertLess(float(np.abs(plain.colour - self.bricks()).max()), 0.005)

    def image(self, pixels: np.ndarray) -> bpy.types.Image:
        with tempfile.TemporaryDirectory() as folder:
            made = bpy.data.images.load(self.save(pixels, folder))
            made.pack()
        return made

    def test_from_the_side(self) -> None:
        # A picture of a square in perspective, straightened: its cross is in the middle again.
        height, width = 240, 320
        corners = np.array(((0.2, 0.1), (0.8, 0.3), (0.8, 0.8), (0.2, 0.95)))
        pixels = np.zeros((height, width, 3), dtype=np.float32)
        middle = _photo._straight  # the map under test, read the other way below
        y, x = np.mgrid[0:height, 0:width]
        pixels[..., 0], pixels[..., 1] = x / width, y / height
        flat = middle(pixels, corners.tolist(), 256)
        for (row, column), corner in zip(((0, 0), (0, -1), (-1, -1), (-1, 0)), corners, strict=True):
            self.assertLess(float(np.abs(flat[row, column, :2] - corner).max()), 0.02)
        # The diagonals of the four corners cross where the middle of the square is.
        a, b, c, d = corners
        share = np.linalg.solve(np.stack((c - a, b - d), axis=1), b - a)[0]
        self.assertLess(float(np.abs(flat[flat.shape[0] // 2, flat.shape[1] // 2, :2] - (a + share * (c - a))).max()),
                        0.02)
        for wrong in ([(0, 0), (1, 0), (1, 1)], [(0, 0), (0, 1), (1, 1), (1, 0)], [(0, 0), (1, 0), (0.2, 0.2), (0, 1)]):
            with self.assertRaisesRegex(ValueError, "corners"):
                _ = middle(pixels, wrong, 256)

    def test_notes(self) -> None:
        pixels = self.bricks()
        pixels[:120] = 1.0
        made = materials.from_photo(self.image(pixels))
        self.assertIn("burnt out", made["notes"][0])
        self.assertEqual(made["material"], "Old Wall")
        small = materials.from_photo(self.image(self.bricks(100, 90)))
        self.assertIn("only", small["notes"][0])
        with self.assertRaisesRegex(ValueError, "too few"):
            _ = materials.from_photo(self.image(self.bricks(100, 20)))

    def test_change(self) -> None:
        made = materials.from_photo(self.image(self.bricks()), name="Mine", settings={"moss": 0.4, "inverted": True})
        self.assertEqual((made["material"], made["settings"]["inverted"], made["settings"]["moss"]),
                         ("Mine", True, 0.4))
        nodes = bpy.data.materials["Mine"].node_tree.nodes
        _ = materials.change("Mine", {"width": 3.0})
        across = nodes["Photo Place"].inputs[1].default_value
        self.assertAlmostEqual(across[1] / across[0], made["size"][1] / made["size"][0], places=4)
        self.assertEqual(across[0], 3.0)


class TestPictures(Case):
    def test_baked(self) -> None:
        obj = cube()
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
        name = materials.make("RUSTY_IRON", {"moss": 0.3}, on=obj)["material"]
        with tempfile.TemporaryDirectory() as folder:
            made = materials.to_pictures(obj, out_dir=folder, size=64)
            self.assertEqual(set(made["files"]), {"base_color", "roughness", "metallic", "normal"})
            colour = image.read(made["files"]["base_color"], origin="TOP")
            self.assertGreater(float(colour[..., :3].std()), 0.02)
            # Once more into the same files: what is shown is the new.
            _ = materials.change(name, {"moss": 0.0, "snow": 1.0})
            _ = materials.put(name, obj)
            again = materials.to_pictures(obj, out_dir=folder, size=64)
            shown = shader(again["material"]).inputs["Base Color"].links[0].from_node.image
            self.assertEqual((again["files"], shown.size[:]), (made["files"], (64, 64)))
            self.assertGreater(float(np.median(np.array(shown.pixels[:]).reshape(-1, 4)[:, 0])), 0.7)
        self.assertEqual(obj.active_material.name, again["material"])
        self.assertFalse(materials.is_made(obj.active_material))
        self.assertTrue(materials.is_made(bpy.data.materials[name]))  # its own is still in the file
        self.assertTrue(all(shader(made["material"]).inputs[socket].is_linked
                            for socket in ("Base Color", "Roughness", "Metallic", "Normal")))


class TestTools(Case):
    def test_mcp(self) -> None:
        _ = cube()
        self.assertEqual(set(_mcp.material()), {"kinds", "every", "ready"})
        made = _mcp.material(kind="WET_WOOD", settings={"moss": 0.2}, objects=["Cube"])
        self.assertEqual((made["objects"], made["settings"]["moss"]), (["Cube"], 0.2))
        changed = _mcp.material(material=made["material"], settings={"wet": 0.1})
        self.assertEqual(changed["settings"]["wet"], 0.1)
        self.assertEqual(_mcp.material(material=made["material"])["settings"], changed["settings"])
        other = _mcp.material(material=made["material"], objects=[cube("Other").name])
        self.assertEqual(other["objects"], ["Other"])
        with self.assertRaisesRegex(ValueError, "one of kind, photo and material"):
            _ = _mcp.material(kind="WOOD", material="Wood")

    def test_panel(self) -> None:
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import materials_panel

        ops, manager = bpy.ops.agent_bridge, bpy.context.window_manager
        self.assertEqual({path.stem for path in materials_panel._FOLDER.glob("*.png")}, set(materials.READY))
        obj = cube()
        self.assertEqual(ops.look_put(which="MOSSY_STONE"), {'FINISHED'})
        material = obj.active_material
        self.assertEqual(material.name, "Mossy Stone")
        sliders = material.agent_look.stone
        self.assertAlmostEqual(sliders.moss, 0.55, places=5)
        sliders.moss, sliders.wet, sliders.stone, sliders.seed = 0.25, 0.5, 'SLATE', 9
        values = materials.settings(material)
        self.assertEqual((values["moss"], values["wet"], values["stone"], values["seed"]), (0.25, 0.5, "SLATE", 9))
        self.assertIn("wet", linked(material.name))
        self.assertEqual(sliders.stone, 'SLATE')
        self.assertEqual(ops.look_seed(), {'FINISHED'})
        # On some faces only, from Edit Mode; and with a copy of its own.
        _ = bpy.ops.object.mode_set(mode='EDIT')
        _ = bpy.ops.mesh.select_all(action='DESELECT')
        with self.assertRaisesRegex(RuntimeError, "Select the faces"):
            _ = ops.look_put(which="GOLD")
        self.assertEqual(bpy.context.mode, 'EDIT_MESH')
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        obj.data.polygons[2].select = True
        _ = bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(ops.look_put(which="GOLD"), {'FINISHED'})
        self.assertEqual(bpy.context.mode, 'EDIT_MESH')
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual([face.material_index for face in obj.data.polygons], [0, 0, 1, 0, 0, 0])
        self.assertEqual(obj.active_material.name, "Gold")
        manager.agent_look_slot = True
        self.assertEqual(ops.look_put(which="LAVA"), {'FINISHED'})
        self.assertEqual([slot.name for slot in obj.material_slots], ["Mossy Stone", "Lava"])
        manager.agent_look_slot = False
        other = obj.copy()
        bpy.context.scene.collection.objects.link(other)
        self.assertEqual(ops.look_own(), {'FINISHED'})
        self.assertEqual(obj.active_material.name, "Lava.001")
        _ = bpy.ops.object.select_all(action='DESELECT')
        self.assertEqual(ops.look_put(which="ICE"), {'FINISHED'})  # nothing is selected: it is made and kept
        self.assertTrue(bpy.data.materials["Ice"].use_fake_user)


if __name__ == "__main__":
    unittest.main()
