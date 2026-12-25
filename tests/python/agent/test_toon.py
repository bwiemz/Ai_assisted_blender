# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Toon look-dev: settings, the EEVEE toon material, the outline shell and the shared light."""

import dataclasses
import importlib
import inspect
import json
import math
import os
import shutil
import tempfile
import time
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import agent
import bpy
import numpy as np
from agent import image as agent_image
from mathutils import Vector


def sphere(segments: int = 16, rings: int = 8) -> bpy.types.Object:
    """A 1 m UV sphere (it has a UV map)."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, radius=1.0)
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    return obj


def cube() -> bpy.types.Object:
    """A 2 m cube without a material."""
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    return obj


def image_material(obj: bpy.types.Object, image: bpy.types.Image) -> bpy.types.Material:
    """A Principled material whose base colour is ``image``, on ``obj``'s first slot."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    material = bpy.data.materials.new(f"{obj.name}_material")
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
    texture = tree.nodes.new("ShaderNodeTexImage")
    assert isinstance(texture, bpy.types.ShaderNodeTexImage)
    texture.image = image
    assert texture.outputs is not None
    colour, base = texture.outputs.get("Color"), shader.inputs.get("Base Color")
    assert colour is not None and base is not None
    _ = tree.links.new(colour, base)
    mesh.materials.append(material)
    return material


def evaluated(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The evaluated mesh's vertex positions, face normals and face centres (object space)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    mesh = obj_eval.to_mesh()
    assert mesh is not None
    try:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        normals = np.empty(len(mesh.polygons) * 3, dtype=np.float64)
        mesh.polygons.foreach_get("normal", normals)
        centres = np.empty(len(mesh.polygons) * 3, dtype=np.float64)
        mesh.polygons.foreach_get("center", centres)
    finally:
        obj_eval.to_mesh_clear()
    return co.reshape(-1, 3), normals.reshape(-1, 3), centres.reshape(-1, 3)


def vertex_normals(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    normals = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("normal", normals)
    return normals.reshape(-1, 3)


def light_vector() -> Vector:
    """The light direction the shared AgentToon group shades with (its driven Light node)."""
    group = bpy.data.node_groups["AgentToon"]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    node = group.evaluated_get(depsgraph).nodes["Light"]
    # default_value is defined per socket subclass, so the NodeSocket stub does not have it.
    return Vector([float(getattr(node.inputs[axis], "default_value")) for axis in ("X", "Y", "Z")])  # noqa: B009


class ToonSetupTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_setup_and_remove(self) -> None:
        obj = sphere()
        image = bpy.data.images.new("skin", 8, 8)
        material = image_material(obj, image)
        settings = agent.toon.ToonSettings(base_color="skin", shadow_softness=0.05,
                                           ramp_tints=((1.0, 0.9, 0.9, 1.0),))
        result = agent.toon.setup(obj, settings)
        self.assertIn("AgentToon", bpy.data.node_groups)
        self.assertIsNotNone(obj.modifiers.get("AgentOutline"))
        # The sphere has no OutlineNormal attribute: the shell uses smoothed normals.
        self.assertEqual(result, dataclasses.replace(settings, outline_attribute=None))
        self.assertEqual(agent.toon.settings_of(obj), result)
        toon_material = obj.material_slots[0].material
        assert toon_material is not None and toon_material.node_tree is not None
        self.assertEqual(toon_material.name, f"AgentToon_{obj.name}")
        self.assertTrue(all(link.is_valid for link in toon_material.node_tree.links))
        groups = [n for n in toon_material.node_tree.nodes if isinstance(n, bpy.types.ShaderNodeGroup)]
        self.assertEqual([g.node_tree.name for g in groups if g.node_tree], ["AgentToon"])
        for name in ("AgentToon", "AgentOutline"):
            self.assertTrue(all(link.is_valid for link in bpy.data.node_groups[name].links), name)

        # Settings are JSON: through a string and back they are equal.
        self.assertEqual(agent.toon.ToonSettings.from_dict(json.loads(json.dumps(result.to_dict()))), result)

        # Set up again with the defaults: the base colour comes from the original material's
        # image, and the original is still the one restored.
        again = agent.toon.setup(obj)
        self.assertEqual(again.base_color, "skin")
        agent.toon.remove(obj)
        self.assertIs(obj.material_slots[0].material, material)
        self.assertEqual(len(obj.material_slots), 1)
        self.assertIsNone(obj.modifiers.get("AgentOutline"))
        self.assertIsNone(obj.get("agent_toon"))
        self.assertIsNone(obj.get("agent_toon_original"))
        self.assertIsNone(agent.toon.settings_of(obj))

    def test_outline_shell(self) -> None:
        obj = sphere()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        half = obj.vertex_groups.new(name="half")
        right = [int(i) for i in np.nonzero(co[:, 0] > 1e-6)[0]]
        half.add(right, 1.0, 'REPLACE')
        _ = agent.normals.smooth_normals_to_attribute(obj)
        agent.normals.paint_attribute(obj, "OutlineNormal", {"half": 0.5})
        width = 0.01
        result = agent.toon.setup(obj, outline_width=width)
        self.assertEqual(result.outline_attribute, "OutlineNormal")

        points, normals, centres = evaluated(obj)
        count = len(mesh.vertices)
        self.assertEqual(len(normals), 2 * len(mesh.polygons))
        np.testing.assert_allclose(points[:count], co, atol=1e-6)
        alpha = np.ones(count)
        alpha[right] = 0.5
        offset = points[count:] - co
        np.testing.assert_allclose(np.linalg.norm(offset, axis=1), width * alpha, atol=1e-5)
        along = (offset * vertex_normals(obj)).sum(axis=1)
        np.testing.assert_allclose(along, width * alpha, atol=1e-5)
        # The shell's faces are flipped: on a sphere about the origin they face the centre.
        shell = slice(len(mesh.polygons), None)
        self.assertTrue(np.all((normals[shell] * centres[shell]).sum(axis=1) < 0.0))
        self.assertTrue(np.all((normals[:len(mesh.polygons)] * centres[:len(mesh.polygons)]).sum(axis=1) > 0.0))

    def test_the_shell_does_not_hide_the_object_in_cycles(self) -> None:
        """Cycles does not cull back faces, so the near side of the shell has to be see-through there."""
        obj = sphere()
        _ = agent.toon.setup(obj, base_color=(1.0, 1.0, 1.0, 1.0), outline_width=0.05)
        scene = bpy.context.scene
        assert scene is not None
        camera = bpy.data.objects.new("Eye", bpy.data.cameras.new("Eye"))
        scene.collection.objects.link(camera)
        camera.location, camera.rotation_euler = (0.0, -5.0, 0.0), (math.pi / 2.0, 0.0, 0.0)
        camera.data.type, camera.data.ortho_scale = 'ORTHO', 2.4 * max(obj.dimensions) / 2.0
        scene.camera = camera
        scene.render.engine = 'CYCLES'
        scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = 'CPU', 4, False
        scene.render.resolution_x = scene.render.resolution_y = 48
        scene.render.image_settings.file_format = 'PNG'
        scene.view_settings.view_transform = 'Standard'
        with tempfile.TemporaryDirectory() as folder:
            scene.render.filepath = str(Path(folder) / "toon.png")
            _ = bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(scene.render.filepath)
            pixels = np.empty(48 * 48 * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            bpy.data.images.remove(image)
        bright = pixels.reshape(48, 48, 4)[:, :, :3].max(axis=2)
        self.assertGreater(float(bright[18:30, 18:30].min()), 0.2)  # the sphere, lit or in its shade
        self.assertLess(float(bright[24, :6].min()), 0.1)  # and the line about it

    def test_outline_width_is_in_world_metres(self) -> None:
        obj = sphere()
        obj.scale = (2.0, 2.0, 2.0)
        _ = agent.toon.setup(obj, outline_width=0.02)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        points, _normals, _centres = evaluated(obj)
        count = len(mesh.vertices)
        # Object space: half the width, so the world shell is 0.02 m out.
        np.testing.assert_allclose(np.linalg.norm(points[count:] - points[:count], axis=1), 0.01, atol=1e-5)

    def test_setup_without_outline_attribute(self) -> None:
        obj = cube()
        result = agent.toon.setup(obj)
        self.assertIsNone(result.outline_attribute)
        self.assertEqual(result.base_color, agent.toon.ToonSettings().base_color)
        points, normals, _centres = evaluated(obj)
        self.assertEqual(len(normals), 12)
        offset = points[8:] - points[:8]
        np.testing.assert_allclose(np.linalg.norm(offset, axis=1), result.outline_width, atol=1e-6)
        # Smoothed: the corners move out along the diagonal, so the shell does not tear.
        np.testing.assert_allclose(np.abs(offset), result.outline_width / math.sqrt(3.0), atol=1e-6)
        self.assertEqual(len(obj.material_slots), 1)
        agent.toon.remove(obj)
        self.assertEqual(len(obj.material_slots), 0)

    def test_light_drives_all(self) -> None:
        first, second = sphere(), cube()
        _ = agent.toon.setup(first)
        _ = agent.toon.setup(second)
        sun = agent.toon.light((1.0, 0.0, 0.0))
        self.assertEqual(sun.name, "AgentToonLight")
        assert isinstance(sun.data, bpy.types.Light)
        self.assertEqual(sun.data.type, 'SUN')
        bpy.context.view_layer.update()
        self.assertLess((light_vector() - Vector((1.0, 0.0, 0.0))).length, 1e-5)
        sun.rotation_euler = (0.0, 0.0, 0.0)  # straight down: the light is up +Z
        bpy.context.view_layer.update()
        self.assertLess((light_vector() - Vector((0.0, 0.0, 1.0))).length, 1e-5)
        trees = set()
        for obj in (first, second):
            material = obj.material_slots[0].material
            assert material is not None and material.node_tree is not None
            trees.update(n.node_tree.name for n in material.node_tree.nodes
                         if isinstance(n, bpy.types.ShaderNodeGroup) and n.node_tree)
        self.assertEqual(trees, {"AgentToon"})

    def test_bad_settings(self) -> None:
        with self.assertRaises(ValueError) as caught:
            _ = agent.toon.ToonSettings(outline_width=-1.0)
        self.assertIn("outline_width", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            _ = agent.toon.ToonSettings(ramp_tints=((1.0, 1.0, 1.0, 1.0),) * 5)
        self.assertIn("ramp_tints", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            _ = agent.toon.ToonSettings.from_dict({"outline_widht": 0.1})
        self.assertIn("outline_width", str(caught.exception))
        with self.assertRaises(TypeError):
            _ = agent.toon.ToonSettings(shadow_softness="soft")  # pyright: ignore[reportArgumentType]

        obj = sphere()
        image = bpy.data.images.new("skin", 8, 8)
        material = image_material(obj, image)
        groups = set(bpy.data.node_groups.keys())
        materials = set(bpy.data.materials.keys())
        with self.assertRaises(ValueError) as caught:
            _ = agent.toon.setup(obj, ilm="nope")
        self.assertIn("ilm", str(caught.exception))
        # The failed call changed nothing.
        self.assertIs(obj.material_slots[0].material, material)
        self.assertEqual(len(obj.modifiers), 0)
        self.assertIsNone(obj.get("agent_toon"))
        self.assertEqual(set(bpy.data.node_groups.keys()), groups)
        self.assertEqual(set(bpy.data.materials.keys()), materials)
        with self.assertRaises(TypeError):
            _ = agent.toon.setup(sun_object())


def sun_object() -> bpy.types.Object:
    light = bpy.data.lights.new("Sun", 'SUN')
    obj = bpy.data.objects.new("Sun", light)
    bpy.context.scene.collection.objects.link(obj)
    return obj


BACKGROUND = np.array([46, 46, 46, 255], dtype=np.uint8)


def srgb8(linear: Sequence[float]) -> np.ndarray:
    """A linear colour's RGB as 8-bit sRGB (Blender's Standard view)."""
    out: list[int] = []
    for value in linear[:3]:
        c = min(max(float(value), 0.0), 1.0)
        out.append(round(255.0 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055)))
    return np.array(out, dtype=np.uint8)


def erode(mask: np.ndarray, steps: int) -> np.ndarray:
    """``mask`` shrunk by ``steps`` pixels (4-neighbourhood; outside the image counts as empty)."""
    out = mask.copy()
    for _ in range(steps):
        padded = np.pad(out, 1)
        out = out & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return out


def components(mask: np.ndarray) -> int:
    """Connected regions of ``mask`` (4-neighbourhood)."""
    seen = np.zeros_like(mask)
    count = 0
    height, width = mask.shape
    for start in zip(*np.nonzero(mask), strict=True):
        if seen[start]:
            continue
        count += 1
        stack = [start]
        seen[start] = True
        while stack:
            r, c = stack.pop()
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= nr < height and 0 <= nc < width and mask[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    stack.append((nr, nc))
    return count


def multiply(a: Sequence[float], b: Sequence[float]) -> tuple[float, ...]:
    return tuple(x * y for x, y in zip(a, b, strict=True))


class ToonViewTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_toon_sphere_two_tones(self) -> None:
        obj = sphere(32, 16)
        bpy.ops.object.shade_smooth()
        settings = agent.toon.setup(obj, shadow_softness=0.0)
        assert not isinstance(settings.base_color, str)
        px = agent.snapshot.view_pixels([obj], "front", "TOON", size=128, light=(-1.0, 0.0, 0.0))
        self.assertEqual(px.shape, (128, 128, 4))
        covered = agent.snapshot.gbuffer([obj], "front", size=128).mask(0)
        np.testing.assert_array_equal(np.any(px != BACKGROUND, axis=2), covered)

        lit = np.all(px[..., :3] == srgb8(settings.base_color), axis=2)
        shadow = np.all(px[..., :3] == srgb8(multiply(settings.base_color, settings.shadow_tint)), axis=2)
        self.assertGreater(int(lit.sum()), 1000)
        self.assertGreater(int(shadow.sum()), 1000)
        # Lit from -X, which is the left of the front view.
        self.assertGreater(lit[:, :64].sum() / lit.sum(), 0.9)
        interior = erode(covered, 2)
        self.assertLessEqual(len(np.unique(px[interior][:, :3], axis=0)), 3)
        border = covered & ~erode(covered, 1)
        np.testing.assert_array_equal(px[border][:, :3], np.broadcast_to(srgb8(settings.outline_color),
                                                                          (int(border.sum()), 3)))

    def test_shade_without_outlines(self) -> None:
        # The surface alone: what the outlines cover is shaded, the rest is unchanged.
        obj = sphere(32, 16)
        bpy.ops.object.shade_smooth()
        settings = agent.toon.setup(obj, shadow_softness=0.0)
        buffer = agent.snapshot.gbuffer([obj], "front", size=128)
        drawn = agent.toon.shade(buffer, light=(-1.0, 0.0, 0.0))
        surface = agent.toon.shade(buffer, light=(-1.0, 0.0, 0.0), outlines=False)
        covered = buffer.mask(0)
        outline = np.all(drawn[..., :3] == srgb8(settings.outline_color), axis=2) & covered
        self.assertGreater(int(outline.sum()), 100)
        self.assertFalse(np.any(np.all(surface[covered][:, :3] == srgb8(settings.outline_color), axis=1)))
        np.testing.assert_array_equal(surface[~outline], drawn[~outline])
        with self.assertRaisesRegex(TypeError, "outlines"):
            _ = agent.toon.shade(buffer, outlines=cast(Any, "no"))

    def test_toon_face_sdf(self) -> None:
        head = agent.retopo.anime_head(subdivisions=1)
        image = agent.face_sdf.bake(head, size=256, face_group="face")
        settings = agent.toon.setup(head, sdf=image.name, face_group="face", shadow_softness=0.0)
        # The template's face is projected onto the right of its UV map, not centred on u = 0.5.
        assert settings.sdf_mirror_u is not None
        self.assertGreater(settings.sdf_mirror_u, 0.6)
        self.assertLess(settings.sdf_mirror_u, 0.8)
        assert not isinstance(settings.base_color, str)
        lit_colour = srgb8(settings.base_color)
        size = 192
        gb = agent.snapshot.gbuffer([head], "front", size=size, attributes=(agent.toon.FACE_ATTRIBUTE,))
        weights = gb.attribute(0, agent.toon.FACE_ATTRIBUTE)
        assert weights is not None
        face = erode(np.nan_to_num(weights) > 0.5, 2)
        right = np.zeros_like(face)
        right[:, size // 2 + 2:] = True  # +X, the character's left, is the right of the front view
        for azimuth, side in ((45.0, right), (-45.0, np.fliplr(right))):
            a = math.radians(azimuth)
            px = agent.snapshot.view_pixels([head], "front", "TOON", size=size,
                                            light=(math.sin(a), -math.cos(a), 0.0))
            lit = np.all(px[..., :3] == lit_colour, axis=2)
            on_side = face & side
            self.assertGreater(int(on_side.sum()), 200)
            self.assertGreaterEqual(lit[on_side].sum() / on_side.sum(), 0.6, f"azimuth {azimuth}")
            self.assertLessEqual(components(face & ~lit), 2, f"azimuth {azimuth}: speckled shadow")

    def test_toon_view_defaults(self) -> None:
        no_uvs = cube()
        mesh = no_uvs.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.uv_layers.remove(mesh.uv_layers[0])
        ilm = bpy.data.images.new("ilm", 4, 4)
        _ = agent.toon.setup(no_uvs, ilm=ilm.name)
        two_uvs = sphere()
        sphere_mesh = two_uvs.data
        assert isinstance(sphere_mesh, bpy.types.Mesh)
        _ = sphere_mesh.uv_layers.new(name="Second")
        _ = agent.toon.setup(two_uvs, uv_map="Second", base_color=ilm.name)
        bpy.ops.mesh.primitive_plane_add(location=(3.0, 0.0, 0.0))
        plain = bpy.context.active_object
        assert plain is not None
        empty_mesh = bpy.data.objects.new("EmptyMesh", bpy.data.meshes.new("EmptyMesh"))
        empty = bpy.data.objects.new("Empty", None)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(empty_mesh)
        scene.collection.objects.link(empty)
        everything = [no_uvs, two_uvs, plain, empty_mesh, empty]
        for objects in [[obj] for obj in everything] + [everything]:
            outcomes: list[object] = []
            for mode in ("CLAY", "TOON"):
                try:
                    outcomes.append(agent.snapshot.view_pixels(objects, "three_quarter", mode, size=64).shape)
                except ValueError as ex:
                    outcomes.append(type(ex))
            self.assertEqual(outcomes[0], outcomes[1], [o.name for o in objects])
        folder = tempfile.mkdtemp(prefix="agent_toon_view_")
        self.addCleanup(shutil.rmtree, folder, True)
        info = agent.snapshot.multiview(everything, views=("front", "top"), modes=("TOON",), size=64,
                                        filepath=os.path.join(folder, "m.png"), light=(0.0, -1.0, 0.0))
        self.assertEqual(info["cells"], [["front", "TOON"], ["top", "TOON"]])

    def test_snapshots_skip_the_outline_shell(self) -> None:
        obj = sphere()
        before = agent.snapshot.view_pixels([obj], "front", "CLAY", size=64)
        _ = agent.toon.setup(obj, outline_width=0.1)
        np.testing.assert_array_equal(agent.snapshot.view_pixels([obj], "front", "CLAY", size=64), before)

    def test_light_sweep_sheet(self) -> None:
        obj = sphere()
        _ = agent.toon.setup(obj)
        folder = tempfile.mkdtemp(prefix="agent_toon_sweep_")
        self.addCleanup(shutil.rmtree, folder, True)
        info = agent.toon.light_sweep([obj], size=64, filepath=os.path.join(folder, "sweep.png"))
        self.assertEqual(info["panels"], ["light -90°", "light -45°", "light 0°", "light 45°", "light 90°"])
        self.assertTrue(os.path.exists(info["filepath"]))
        with self.assertRaises(ValueError):
            _ = agent.toon.light_sweep([obj], azimuths=())

    def test_render_eevee(self) -> None:
        obj = sphere()
        _ = agent.toon.setup(obj)
        scenes, objects = len(bpy.data.scenes), set(bpy.data.objects.keys())
        cameras, images = len(bpy.data.cameras), set(bpy.data.images.keys())
        px = agent.toon.render_eevee([obj], size=64)
        if px is None:
            self.skipTest("no GPU context for EEVEE here")
        self.assertEqual(px.shape, (64, 64, 4))
        self.assertEqual(int(px[32, 32, 3]), 255)
        self.assertEqual(int(px[0, 0, 3]), 0, "film is transparent")
        self.assertEqual((len(bpy.data.scenes), set(bpy.data.objects.keys())), (scenes, objects))
        self.assertEqual((len(bpy.data.cameras), set(bpy.data.images.keys())), (cameras, images))

    def test_render_eevee_filepath_as_given(self) -> None:
        obj = sphere()
        _ = agent.toon.setup(obj)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "toon_render")  # no .png
            px = agent.toon.render_eevee([obj], size=32, filepath=path)
            if px is None:
                self.skipTest("no GPU context for EEVEE here")
            self.assertEqual(sorted(os.listdir(folder)), ["toon_render"])

    def test_render_eevee_bad_input(self) -> None:
        obj = sphere()
        with self.assertRaisesRegex(TypeError, "objects"):
            _ = agent.toon.render_eevee(cast(Any, [3]))
        with self.assertRaisesRegex(TypeError, "objects"):
            _ = agent.toon.render_eevee(cast(Any, obj.name))
        with self.assertRaisesRegex(TypeError, "filepath"):
            _ = agent.toon.render_eevee([obj], filepath=cast(Any, 5))

    def test_shade_follows_the_toon_light(self) -> None:
        obj = sphere(32, 16)
        bpy.ops.object.shade_smooth()
        _ = agent.toon.setup(obj, shadow_softness=0.0)
        _ = agent.toon.light((1.0, 0.0, 0.0), name="Key")
        buffer = agent.snapshot.gbuffer([obj], "front", size=64)
        followed = agent.toon.shade(buffer)
        np.testing.assert_array_equal(followed, agent.toon.shade(buffer, light=(1.0, 0.0, 0.0)))
        self.assertFalse(np.array_equal(followed, agent.toon.shade(buffer, light=(-1.0, 0.0, 0.0))))
        # The TOON view shades the same way.
        np.testing.assert_array_equal(agent.snapshot.view_pixels([obj], "front", "TOON", size=64), followed)


class ToonSharingTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_shared_mesh_refused(self) -> None:
        first = sphere()
        material = bpy.data.materials.new("Paint")
        mesh = first.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.materials.append(material)
        second = bpy.data.objects.new("Twin", mesh)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(second)
        with self.assertRaisesRegex(ValueError, "Twin"):
            _ = agent.toon.setup(first)
        self.assertIs(second.material_slots[0].material, material)
        self.assertIsNone(agent.toon.settings_of(first))
        self.assertIsNone(first.modifiers.get("AgentOutline"))

    def test_new_group_follows_a_named_light(self) -> None:
        key = agent.toon.light((1.0, 0.0, 0.0), name="Key")
        bpy.data.node_groups.remove(bpy.data.node_groups["AgentToon"])
        obj = sphere()
        _ = agent.toon.setup(obj)
        group = bpy.data.node_groups["AgentToon"]
        assert group.animation_data is not None
        targets = {d.driver.variables[0].targets[0].id for d in group.animation_data.drivers if d.driver}
        self.assertEqual(targets, {key})


def diagonal_card() -> bpy.types.Object:
    """A 2 m square card facing the front view, turned 30 degrees about the view axis: its edges
    run across the pixels on the slant."""
    _ = bpy.ops.mesh.primitive_plane_add(size=2.0, rotation=(math.pi / 2.0, math.radians(30.0), 0.0))
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    return obj


def saved_pixels(filepath: str) -> np.ndarray:
    """The RGBA pixels of the image file at ``filepath``, rows bottom first."""
    image = bpy.data.images.load(filepath)
    try:
        size = np.zeros(2, dtype=np.int32)
        image.size.foreach_get(size)
        pixels = np.empty(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return pixels.reshape(int(size[1]), int(size[0]), 4)


def colours(px: np.ndarray) -> int:
    return len(np.unique(px.reshape(-1, px.shape[-1]), axis=0))


class ToonAntiAliasTest(unittest.TestCase):
    """``aa``: the TOON view shaded at ``aa`` times the size and box-filtered down."""

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_toon_aa_edges(self) -> None:
        """With aa=2 a pixel the card's slanted edge crosses (its 2 x 2 block part covered) comes out
        between the card's colour and the background on at least 80 % of them; with aa=1 none
        does. The view, ``multiview``, ``sheet`` and ``diagnostic_sheet`` take it too."""
        card = diagonal_card()
        _ = agent.toon.setup(card, shadow_softness=0.0)
        light = (0.0, -1.0, 0.0)
        sharp = agent.toon.shade(agent.snapshot.gbuffer([card], "front", size=128), light=light, outlines=False)
        self.assertEqual(colours(sharp), 2)  # the card, lit, and the background
        covered = np.any(sharp != BACKGROUND, axis=2)
        card_colour = sharp[covered][0]

        def between(px: np.ndarray) -> np.ndarray:
            return np.any(px != card_colour, axis=2) & np.any(px != BACKGROUND, axis=2)

        self.assertFalse(between(sharp).any())
        fine = agent.snapshot.gbuffer([card], "front", size=256)
        smooth = agent.toon.shade(fine, light=light, outlines=False, aa=2)
        self.assertEqual(smooth.shape, (128, 128, 4))
        coverage = fine.mask(0).reshape(128, 2, 128, 2).sum(axis=(1, 3))
        crossed = (coverage > 0) & (coverage < 4)
        self.assertGreater(int(crossed.sum()), 100)
        self.assertGreaterEqual(float(between(smooth)[crossed].mean()), 0.8)
        self.assertFalse(between(smooth)[(coverage == 0) | (coverage == 4)].any())  # only the edge blends

        view = agent.snapshot.view_pixels([card], "front", "TOON", size=128, light=light, aa=2)
        plain = agent.snapshot.view_pixels([card], "front", "TOON", size=128, light=light)
        self.assertEqual(view.shape, (128, 128, 4))
        self.assertGreaterEqual(colours(view), colours(plain) + 3)  # a 2 x 2 block is 1/4, 1/2 or 3/4 covered
        sheets: dict[str, Callable[[int], dict[str, Any]]] = {
            "multiview": lambda aa: agent.snapshot.multiview([card], views=["front"], modes=["TOON"], size=96,
                                                             light=light, aa=aa),
            "sheet": lambda aa: agent.snapshot.sheet([{"objects": [card], "mode": "TOON", "light": light}], size=96,
                                                     aa=aa),
            "diagnostic_sheet": lambda aa: agent.snapshot.diagnostic_sheet([card], views=["front"], passes=["TOON"],
                                                                           size=96, aa=aa),
        }
        for name, make in sheets.items():
            with self.subTest(name=name):
                one, two = make(1), make(2)
                self.assertEqual((two["width"], two["height"]), (one["width"], one["height"]))
                pixels = [saved_pixels(made["filepath"]) for made in (one, two)]
                self.assertGreater(colours(np.round(pixels[1] * 255.0)), colours(np.round(pixels[0] * 255.0)))

    def test_toon_aa_default_unchanged(self) -> None:
        """aa is 1 by default in the Python API, where it changes nothing (``style.check``'s numbers
        stay put): ``toon.shade`` and the TOON view at aa=1 draw this scene alike, and as the picture
        kept in ``data/toon_aa1.png`` within a rasteriser's noise (at most 0.5 % of the pixels off
        by over 2 levels of 255, the mean at most one level). A deliberate change to toon shading
        re-pins it after a look at the pictures: run this file with ``AGENT_REPIN_TOON=1``. The MCP
        toon snapshot defaults to 2."""
        obj = sphere(32, 16)
        bpy.ops.object.shade_smooth()
        _ = agent.toon.setup(obj, shadow_softness=0.0)
        buffer = agent.snapshot.gbuffer([obj], "three_quarter", size=96)
        shade = agent.toon.shade(buffer, aa=1)
        np.testing.assert_array_equal(
            agent.snapshot.view_pixels([obj], "three_quarter", "TOON", size=96, aa=1), shade)
        kept = Path(__file__).with_name("data") / "toon_aa1.png"
        if os.environ.get("AGENT_REPIN_TOON"):
            _ = agent_image.write(kept, shade / 255.0, origin="BOTTOM")
            self.skipTest(f"re-pinned {kept}")
        want = np.round(agent_image.read(kept, origin="BOTTOM") * 255.0)
        off = np.abs(shade.astype(np.float64) - want).max(axis=-1)  # shade is 8-bit
        self.assertEqual(off.shape, (96, 96))
        self.assertLessEqual(int((off > 2.0).sum()), int(0.005 * off.size), "pixels off by over 2 levels")
        self.assertLessEqual(float(off.mean()), 1.0)
        for function in (agent.toon.shade, agent.snapshot.view_pixels, agent.snapshot.multiview, agent.snapshot.sheet,
                         agent.snapshot.diagnostic_sheet):
            self.assertEqual(inspect.signature(function).parameters["aa"].default, 1, function.__name__)
        mcp = importlib.import_module("agent._mcp")  # the MCP layer, which defaults to 2
        self.assertEqual(inspect.signature(mcp.toon_snapshot).parameters["aa"].default, 2)

    def test_toon_aa_time(self) -> None:
        """aa=2 at 256 px costs at most 4.5 times aa=1."""
        obj = sphere(32, 16)
        bpy.ops.object.shade_smooth()
        _ = agent.toon.setup(obj)

        def took(aa: int) -> float:
            started = time.perf_counter()
            _ = agent.snapshot.view_pixels([obj], "three_quarter", "TOON", size=256, aa=aa)
            return time.perf_counter() - started

        _ = took(1), took(2)  # warm
        one = two = math.inf
        for _try in range(24):  # the best of each, turn about: other programs may take the computer for seconds on end
            one, two = min(one, took(1)), min(two, took(2))
            if _try >= 2:
                if two <= 4.5 * one:
                    break
                time.sleep(0.1 * _try)  # half a minute in all, where a dozen in a row were one second
        self.assertLessEqual(two, 4.5 * one, f"aa=1 {one:.3f} s, aa=2 {two:.3f} s")

    def test_toon_aa_keeps_outline_weight(self) -> None:
        """At aa > 1 an outline under a pixel wide still draws a pixel's worth, as at aa=1: the
        least is one output pixel, not one sub-pixel."""
        _ = bpy.ops.mesh.primitive_plane_add(size=2.0, rotation=(math.pi / 2.0, 0.0, 0.0))
        card = bpy.context.active_object
        assert card is not None
        grey = ((46.0 / 255.0 + 0.055) / 1.055) ** 2.4  # the background's own colour: blending into it shows nothing
        _ = agent.toon.setup(card, shadow_softness=0.0, base_color=(grey, grey, grey, 1.0))
        weight: list[float] = []
        for aa in (1, 2):
            px = agent.snapshot.view_pixels([card], "front", "TOON", size=64, light=(0.0, -1.0, 0.0), aa=aa)
            away = np.abs(px[..., :3].astype(np.float64).mean(axis=2) - 46.0)
            weight.append(float(np.clip(away - 3.0, 0.0, None).sum()))
        self.assertGreater(weight[0], 0.0)
        self.assertGreaterEqual(weight[1], 0.8 * weight[0], weight)

    def test_toon_aa_caps_only_toon(self) -> None:
        """size x aa is held to 4096 only where TOON is shaded at aa > 1: other modes ignore aa, and
        aa=1 adds no limit of its own."""
        card = diagonal_card()
        folder = tempfile.mkdtemp(prefix="agent_toon_aa_")
        self.addCleanup(shutil.rmtree, folder, True)
        sheet = agent.snapshot.multiview([card], views=["front"], modes=["CLAY"], size=1500, aa=4,
                                         filepath=os.path.join(folder, "clay.png"))
        self.assertEqual(sheet["width"], 1500)
        self.assertEqual(agent.snapshot._check_aa(1, 5000, True), 1)  # pyright: ignore[reportPrivateUsage] (the cap under test)
        with self.assertRaisesRegex(ValueError, "aa"):
            _ = agent.snapshot._check_aa(2, 2500, True)  # pyright: ignore[reportPrivateUsage] (the cap under test)

    def test_toon_aa_errors(self) -> None:
        card = diagonal_card()
        buffer = agent.snapshot.gbuffer([card], "front", size=101)
        with self.assertRaisesRegex(ValueError, "aa"):  # 101 px do not split into 2 x 2 blocks
            _ = agent.toon.shade(buffer, aa=2)
        for wrong in (0, 5):
            with self.subTest(aa=wrong), self.assertRaisesRegex(ValueError, "aa"):
                _ = agent.snapshot.view_pixels([card], "front", "TOON", size=64, aa=wrong)
        for wrong in ("2", True, 1.5):
            with self.subTest(aa=wrong), self.assertRaisesRegex(TypeError, "aa"):
                _ = agent.snapshot.view_pixels([card], "front", "TOON", size=64, aa=cast(Any, wrong))
        with self.assertRaisesRegex(ValueError, "aa"):  # 2048 x 4 = 8192 px a side, over 4096
            _ = agent.snapshot.view_pixels([card], "front", "TOON", size=2048, aa=4)
        with self.assertRaisesRegex(ValueError, "aa"):
            _ = agent.snapshot.multiview([card], views=["front"], modes=["TOON"], size=64, aa=7)
        for wrong in ("64", None, 64.0):  # size is checked before aa multiplies it
            with self.subTest(size=wrong), self.assertRaisesRegex(TypeError, "size"):
                _ = agent.snapshot.view_pixels([card], "front", "TOON", size=cast(Any, wrong), aa=2)
            with self.subTest(size=wrong, sheet="multiview"), self.assertRaisesRegex(TypeError, "size"):
                _ = agent.snapshot.multiview([card], views=["front"], modes=["TOON"], size=cast(Any, wrong), aa=2)


class ToonMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors in ``agent.toon`` (G25 and the Phase A review)."""

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_render_eevee_leaves_nothing_on_failure(self) -> None:
        """A render that fails before EEVEE runs turns the sun back and leaves no scene or camera."""
        obj = sphere()
        _ = agent.toon.setup(obj)
        sun = agent.toon.light((0.0, -1.0, 1.0))
        before = tuple(sun.rotation_euler[:])
        scenes, cameras, objects = set(bpy.data.scenes.keys()), set(bpy.data.cameras.keys()), set(bpy.data.objects.keys())
        with mock.patch("tempfile.mkstemp", side_effect=OSError("disk full")), self.assertRaises(OSError):
            _ = agent.toon.render_eevee([obj], size=32, light=(1.0, 0.0, 0.0))
        self.assertEqual(tuple(sun.rotation_euler[:]), before)
        self.assertEqual(set(bpy.data.scenes.keys()), scenes)
        self.assertEqual(set(bpy.data.cameras.keys()), cameras)
        self.assertEqual(set(bpy.data.objects.keys()), objects)

    def test_cpu_turns_only_back_faces(self) -> None:
        """EEVEE turns a normal toward the viewer on back faces only: on a front face whose (custom)
        normals point away, the CPU view shades the side they point to, so toward and away differ."""
        tones: list[np.ndarray] = []
        for sign in (-1.0, 1.0):  # the card faces the front view (-Y); its normals toward it, then away
            bpy.ops.wm.read_factory_settings(use_empty=True)
            _ = bpy.ops.mesh.primitive_plane_add(size=2.0, rotation=(math.pi / 2.0, 0.0, 0.0))
            card = bpy.context.active_object
            assert card is not None and isinstance(card.data, bpy.types.Mesh)
            card.data.normals_split_custom_set([(0.0, sign, 0.0)] * len(card.data.loops))
            _ = agent.toon.setup(card, shadow_softness=0.0)
            buffer = agent.snapshot.gbuffer([card], "front", size=32)
            tones.append(agent.toon.shade(buffer, light=(0.0, -1.0, 0.0), outlines=False)[16, 16].copy())
        self.assertFalse(np.array_equal(tones[0], tones[1]), f"toward and away both shade {tones[0]}")

    def test_cpu_samples_the_render_uv_map(self) -> None:
        """With no uv_map set, the CPU view samples the UV map that renders (as the material's UV
        node does in EEVEE), not the one active for editing."""
        _ = bpy.ops.mesh.primitive_plane_add(size=2.0, rotation=(math.pi / 2.0, 0.0, 0.0))
        card = bpy.context.active_object
        assert card is not None and isinstance(card.data, bpy.types.Mesh)
        mesh = card.data
        for name, u in (("Edit", 0.25), ("Render", 0.75)):
            layer = mesh.uv_layers.new(name=name)
            assert layer is not None
            layer.uv.foreach_set("vector", [u, 0.5] * len(mesh.loops))
        mesh.uv_layers.active = mesh.uv_layers["Edit"]
        mesh.uv_layers["Render"].active_render = True
        image = bpy.data.images.new("halves", 2, 1)
        image.pixels.foreach_set([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0])  # red, then blue
        _ = agent.toon.setup(card, shadow_softness=0.0, base_color="halves")
        px = agent.toon.shade(agent.snapshot.gbuffer([card], "front", size=32), light=(0.0, -1.0, 0.0), outlines=False)
        red, blue = int(px[16, 16, 0]), int(px[16, 16, 2])
        self.assertGreater(blue, red, "the CPU view sampled the edit map, not the render map")

    def test_light_leaves_nothing_on_failure(self) -> None:
        """A sun whose drivers fail is not left made, and an existing one is not left turned."""
        with mock.patch.object(agent.toon, "_drive", side_effect=RuntimeError("driver")), \
                self.assertRaises(RuntimeError):
            _ = agent.toon.light((1.0, 0.0, 0.0))
        self.assertNotIn("AgentToonLight", bpy.data.objects)
        self.assertNotIn("AgentToonLight", bpy.data.lights)
        sun = agent.toon.light((1.0, 0.0, 0.0))
        before = tuple(sun.rotation_euler[:])
        with mock.patch.object(agent.toon, "_drive", side_effect=RuntimeError("driver")), \
                self.assertRaises(RuntimeError):
            _ = agent.toon.light((0.0, 1.0, 0.0))
        self.assertEqual(tuple(sun.rotation_euler[:]), before)

    def test_remove_deletes_only_its_own_materials(self) -> None:
        """remove deletes the materials setup made, not another one whose name starts AgentToon."""
        obj = sphere()
        original = bpy.data.materials.new("Skin")
        cast(bpy.types.Mesh, obj.data).materials.append(original)
        _ = agent.toon.setup(obj)
        mine = bpy.data.materials.new("AgentToonMine")
        obj.material_slots[0].material = mine  # the user's own, named like toon's, in toon's slot
        agent.toon.remove(obj)
        self.assertIs(obj.material_slots[0].material, original)
        self.assertIn("AgentToonMine", bpy.data.materials)
        other = sphere()
        _ = agent.toon.setup(other)
        made = other.material_slots[0].material
        assert made is not None
        made_name = made.name
        agent.toon.remove(other)
        self.assertNotIn(made_name, bpy.data.materials)  # setup's own, unused: deleted

    def test_light_sweep_refuses_a_bare_name(self) -> None:
        obj = sphere()
        with self.assertRaisesRegex(TypeError, "objects"):
            _ = agent.toon.light_sweep(cast(Any, obj.name), size=32)

    def test_images_are_kept_as_float32(self) -> None:
        """A texture is held as the float32 Blender stores (half float64's memory), and samples
        decode sRGB exactly as decoding the whole texture first did."""
        image = bpy.data.images.new("tex", 4, 4)
        values = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        image.pixels.foreach_set(cast(Any, values))
        images = agent.toon._Images()  # pyright: ignore[reportPrivateUsage] (the texture cache under test)
        stored = images.pixels("tex")
        assert stored is not None
        self.assertEqual(stored.dtype, np.float32)
        uv = np.array([[0.125, 0.125], [0.3, 0.7], [0.9, 0.55], [-0.2, 1.3]])
        sampled = images.sample("tex", uv)
        assert sampled is not None
        px = stored.astype(np.float64)  # an 8-bit image keeps the values rounded to 1/255
        rgb = px[..., :3]
        px[..., :3] = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
        x, y = uv[:, 0] * 4 - 0.5, uv[:, 1] * 4 - 0.5
        x0, y0 = np.floor(x), np.floor(y)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        x0i, y0i = x0.astype(np.int64) % 4, y0.astype(np.int64) % 4
        x1i, y1i = (x0i + 1) % 4, (y0i + 1) % 4
        expected = ((px[y0i, x0i] * (1.0 - fx) + px[y0i, x1i] * fx) * (1.0 - fy)
                    + (px[y1i, x0i] * (1.0 - fx) + px[y1i, x1i] * fx) * fy)
        np.testing.assert_array_equal(sampled, expected)


class ToonCharacterMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for the toon look of characters (G30, G31, the Phase B review)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_contract_skips_a_malformed_view_ramp(self) -> None:
        """A hand-edited view corrective ramp holding a non-number is left out of the contract,
        not raised out of float()."""
        head = agent.retopo.anime_head(subdivisions=1)  # the view correctives need its painted groups
        _ = agent.rig.add_view_correctives(head)
        _ = agent.toon.setup(head)
        record = json.loads(str(head["agent_view_correctives"]))
        first = next(iter(record))
        record[first]["yaw"] = ["a", 1, 2, 3]
        head["agent_view_correctives"] = json.dumps(record)
        views = agent.toon.contract(head)["view_correctives"]
        self.assertNotIn(first, views)
        self.assertEqual(len(views), len(record) - 1)

    def test_new_group_follows_an_outdated_groups_sun(self) -> None:
        """After a version bump the new AgentToon group follows the sun the file's older group
        followed, though that sun is neither named AgentToonLight nor marked by light()."""
        first = diagonal_card()
        _ = agent.toon.setup(first)
        sun = agent.toon.light((0.0, -1.0, 1.0), name="Key")
        del sun["agent_toon_light"]
        old = next(t for t in bpy.data.node_groups if t.bl_idname == "ShaderNodeTree" and t.name.startswith("AgentToon")
                   and t.get("agent_toon") is not None)
        old["agent_toon"] = 3  # as a file from before the bump has it
        second = diagonal_card()
        _ = agent.toon.setup(second)
        new = next(t for t in bpy.data.node_groups if t.bl_idname == "ShaderNodeTree" and t.name.startswith("AgentToon")
                   and t.get("agent_toon") not in (None, 3))
        data = new.animation_data
        drivers = list(data.drivers) if data is not None else []
        targets = {curve.driver.variables[0].targets[0].id for curve in drivers if curve.driver is not None}
        self.assertEqual(targets, {sun})

    def test_setup_keeps_the_materials_it_replaces(self) -> None:
        """The materials setup replaces stay in the file (a fake user) while it is set up, so
        remove can bring them back after a save; remove lets them go again, and a fake user the
        material had already stays."""
        card, other = diagonal_card(), diagonal_card()
        original = image_material(card, bpy.data.images.new("Skin", 4, 4))
        kept = image_material(other, bpy.data.images.new("Cloth", 4, 4))
        kept.use_fake_user = True
        for obj in (card, other):
            _ = agent.toon.setup(obj)
        self.assertTrue(original.use_fake_user)
        for obj in (card, other):
            agent.toon.remove(obj)
        self.assertIs(card.material_slots[0].material, original)
        self.assertFalse(original.use_fake_user)
        self.assertTrue(kept.use_fake_user)

    def test_shared_original_kept_until_its_last_object_is_removed(self) -> None:
        """A material two set-up objects replaced keeps its fake user while either is set up: the
        first removed and deleted and the file purged (as a save would), the second's remove still
        brings it back, and only then does the fake user go."""
        first, second = diagonal_card(), diagonal_card()
        shared = image_material(first, bpy.data.images.new("Skin", 4, 4))
        cast(bpy.types.Mesh, second.data).materials.append(shared)
        name = shared.name
        for obj in (first, second):
            _ = agent.toon.setup(obj)
        agent.toon.remove(first)
        self.assertTrue(shared.use_fake_user)
        bpy.data.objects.remove(first)
        _ = bpy.data.orphans_purge(do_recursive=True)
        self.assertIn(name, bpy.data.materials)
        agent.toon.remove(second)
        self.assertIs(second.material_slots[0].material, bpy.data.materials[name])
        self.assertFalse(bpy.data.materials[name].use_fake_user)

    def test_shared_original_of_an_older_file_kept_for_its_last_object(self) -> None:
        """A file saved before the fake user was counted marks a material two set-up objects
        replaced with True (one): the first remove still leaves its fake user for the second, and
        only the second's takes it away."""
        first, second = diagonal_card(), diagonal_card()
        shared = image_material(first, bpy.data.images.new("Skin", 4, 4))
        cast(bpy.types.Mesh, second.data).materials.append(shared)
        for obj in (first, second):
            _ = agent.toon.setup(obj)
        shared["agent_toon_kept"] = True  # as an older build wrote it
        agent.toon.remove(first)
        self.assertTrue(shared.use_fake_user)
        agent.toon.remove(second)
        self.assertFalse(shared.use_fake_user)
        self.assertIsNone(shared.get("agent_toon_kept"))

    def test_setup_keeps_a_data_map_painted_in_memory(self) -> None:
        """An ILM map made and painted in this session, never saved, keeps its pixels when it is
        set to Non-Color (Blender would otherwise make the generated image again, blank)."""
        card = diagonal_card()
        ilm = bpy.data.images.new("ILM", 4, 4)
        ilm.pixels.foreach_set(np.linspace(0.0, 1.0, 64, dtype=np.float32))  # pyright: ignore[reportArgumentType] (takes any buffer)
        before = np.empty(64, dtype=np.float32)
        ilm.pixels.foreach_get(before)
        _ = agent.toon.setup(card, ilm=ilm.name)
        after = np.empty(64, dtype=np.float32)
        ilm.pixels.foreach_get(after)
        settings = ilm.colorspace_settings
        assert settings is not None
        self.assertEqual(settings.name, "Non-Color")
        np.testing.assert_allclose(after, before, atol=1e-6)

    def test_setup_reads_data_maps_as_data(self) -> None:
        """ILM and highlight images loaded as sRGB colour are set to Non-Color: they are data, as
        the engine reads them (the contract marks them linear)."""
        card = diagonal_card()
        _ = cast(bpy.types.Mesh, card.data).uv_layers.new(name="HighlightUV")
        ilm, ring = bpy.data.images.new("ILM", 4, 4), bpy.data.images.new("Ring", 4, 4)
        _ = agent.toon.setup(card, ilm=ilm.name, highlight=ring.name)
        for image in (ilm, ring):
            settings = image.colorspace_settings
            assert settings is not None
            self.assertEqual(settings.name, "Non-Color", image.name)
