# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Toon look-dev: settings, the EEVEE toon material, the outline shell and the shared light."""

import dataclasses
import json
import math
import unittest
from typing import override

import agent
import bpy
import numpy as np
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

