# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Bake groups: several low/high pairs into one texture set, name matching, previews, cage views."""

import colorsys
import math
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import override

import agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt

Pixels = npt.NDArray[np.float32]
SIZE = 128


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def link(name: str, data: bpy.types.ID) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, data)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


def plane(name: str, *, u_start: float = 0.0, u_width: float = 1.0, cuts: int = 1) -> bpy.types.Object:
    """A 2 x 2 grid in XY whose UVs map x in -1..1 to u_start..u_start + u_width, y to v 0..1."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=2.0)
    obj = bpy.context.active_object
    assert obj is not None
    obj.name = name
    uvs = mesh_of(obj).uv_layers["UVMap"].uv
    values = np.zeros(len(uvs) * 2)
    uvs.foreach_get("vector", values)
    values = values.reshape(-1, 2)
    values[:, 0] = u_start + values[:, 0] * u_width
    uvs.foreach_set("vector", values.reshape(-1))
    return obj


def boxes(name: str, lo: Sequence[float], hi: Sequence[float]) -> bpy.types.Object:
    """A 2 x 2 ground quad at z = 0 (face 0) and a closed box from ``lo`` to ``hi`` (faces 1-6)."""
    bm = bmesh.new()
    _ = bm.faces.new([bm.verts.new((x, y, 0.0)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    v = [bm.verts.new((hi[0] if i & 1 else lo[0], hi[1] if i & 2 else lo[1], hi[2] if i & 4 else lo[2]))
         for i in range(8)]
    for quad in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
        _ = bm.faces.new([v[i] for i in quad])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return link(name, mesh)


def material(obj: bpy.types.Object, name: str) -> None:
    mesh_of(obj).materials.append(bpy.data.materials.get(name) or bpy.data.materials.new(name))


def id_color(face_id: int) -> tuple[float, float, float]:
    hue = face_id * 0.6180339887498949
    return colorsys.hsv_to_rgb(hue - math.floor(hue), 0.7, 0.95)


def image_size(image: bpy.types.Image) -> tuple[int, int]:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return int(size[0]), int(size[1])


def pixels(image: bpy.types.Image) -> Pixels:
    width, height = image_size(image)
    values = np.zeros(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(height, width, 4)


def at(values: Pixels, u: float, v: float) -> Pixels:
    height, width = values.shape[:2]
    return values[min(int(v * height), height - 1), min(int(u * width), width - 1), :3]


def tent(name: str, peak: float) -> tuple[bpy.types.Object, int]:
    """A 2 x 2 grid of 8 x 8 cells whose middle vertex rises to ``peak``, and that vertex."""
    obj = plane(name, cuts=8)
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    middle = int(np.argmin(np.hypot(co[:, 0], co[:, 1])))
    co[middle, 2] = peak
    mesh.vertices.foreach_set("co", co.reshape(-1))
    mesh.update()
    return obj, middle


class BakeGroupsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def plate_and_strap(self) -> dict[str, agent.texture.BakeGroup]:
        """
        Two groups in the same place: a plate (UVs on the left of the square) whose high mesh has
        a box rising 0.3 in the middle, and a strap (UVs on the right) whose high mesh is flat.
        """
        _ = plane("Plate_low", u_start=0.0, u_width=0.45)
        plate = boxes("Plate_high", (-0.3, -0.3, 0.0), (0.3, 0.3, 0.3))
        material(plate, "Rubber")
        material(plate, "Steel")
        index = np.array([0] + [1] * 6, dtype=np.int32)  # rubber ground, steel box
        mesh_of(plate).polygons.foreach_set("material_index", index)
        _ = plane("Strap_low", u_start=0.55, u_width=0.45)
        strap = plane("Strap_high")
        material(strap, "Leather")
        red = mesh_of(strap).color_attributes.new("paint", 'FLOAT_COLOR', 'POINT')
        assert isinstance(red, bpy.types.FloatColorAttribute)
        red.data.foreach_set("color", [1.0, 0.0, 0.0, 1.0] * len(mesh_of(strap).vertices))
        mesh_of(strap).color_attributes.active_color = red
        return agent.texture.match_groups(bpy.data.objects)

    def test_groups_do_not_bleed(self) -> None:
        groups = self.plate_and_strap()
        self.assertEqual(list(groups), ["Plate", "Strap"])
        meshes = len(bpy.data.meshes)
        images = agent.texture.bake_groups(groups, size=SIZE, maps=["HEIGHT", "POSITION", "ID", "COLOR", "MISSED"],
                                           cage_extrusion=0.5, samples=4)
        self.assertEqual(len(bpy.data.meshes), meshes, "evaluated and temporary meshes are gone")
        self.assertEqual(sorted(i.name for i in images.values()),
                         ["bake_color", "bake_height", "bake_id", "bake_missed", "bake_position"])
        plate_middle, plate_edge, strap_middle = (0.225, 0.5), (0.02, 0.5), (0.775, 0.5)

        height = pixels(images["HEIGHT"])
        info = images["HEIGHT"]["agent_mesh_map"]
        self.assertAlmostEqual(info["range"], 0.3, delta=1e-4)
        self.assertAlmostEqual(float(at(height, *plate_middle)[0]), 1.0, delta=1e-3)  # 0.3 up
        # The strap's rays meet only the strap's high mesh: the plate's box is not in its bake.
        strap = (height[:, int(0.56 * SIZE):int(0.99 * SIZE), 0])
        np.testing.assert_allclose(strap, 0.5, atol=1e-4)

        position = pixels(images["POSITION"])
        lo, hi = (np.array(b) for b in images["POSITION"]["agent_mesh_map"]["bounds"])
        np.testing.assert_allclose(lo, (-1.0, -1.0, 0.0), atol=1e-5)
        np.testing.assert_allclose(hi, (1.0, 1.0, 0.3), atol=1e-5)
        world = lo + position[..., :3] * (hi - lo)
        np.testing.assert_allclose(at(world, *plate_middle), (0.0, 0.0, 0.3), atol=0.02)
        np.testing.assert_allclose(at(world, *strap_middle), (0.0, 0.0, 0.0), atol=0.02)

        ids = images["ID"]["agent_mesh_map"]["ids"]
        self.assertEqual(dict(ids), {"": 0, "Leather": 1, "Rubber": 2, "Steel": 3})
        id_map = pixels(images["ID"])
        np.testing.assert_allclose(at(id_map, *plate_middle), id_color(3), atol=1e-5)
        np.testing.assert_allclose(at(id_map, *plate_edge), id_color(2), atol=1e-5)
        np.testing.assert_allclose(at(id_map, *strap_middle), id_color(1), atol=1e-5)

        color = pixels(images["COLOR"])
        np.testing.assert_allclose(at(color, *strap_middle), (1.0, 0.0, 0.0), atol=1e-5)
        np.testing.assert_allclose(at(color, *plate_middle), (1.0, 1.0, 1.0), atol=1e-5)  # no colours: white
        np.testing.assert_array_equal(pixels(images["MISSED"])[..., 0], 0.0)

        # Padding goes on once, after both: the gap between the layouts takes their edges' values
        # (an empty texel would decode to the box's corner, y = -1).
        self.assertAlmostEqual(float(at(world, 0.5, 0.5)[1]), 0.0, delta=0.02)
        self.assertTrue(np.isfinite(height).all())
        info = images["ID"]["agent_mesh_map"]
        self.assertEqual(info["groups"], ["Plate", "Strap"])
        self.assertEqual(sorted(info["lows"]), ["Plate_low", "Strap_low"])
        self.assertEqual(info["lows"]["Strap_low"]["group"], "Strap")
        self.assertAlmostEqual(info["lows"]["Strap_low"]["cage_extrusion"], 0.5)
        self.assertFalse(info["preview"])

        # The strap alone bakes the same strap.
        alone = agent.texture.bake_groups([groups["Strap"]], size=SIZE, maps=["HEIGHT"], cage_extrusion=0.5,
                                          name="alone")
        np.testing.assert_array_equal(pixels(alone["HEIGHT"])[:, int(0.56 * SIZE):], height[:, int(0.56 * SIZE):])

    def test_match_by_name(self) -> None:
        for name in ("Sword_low", "Sword_high", "sword_HI", "Shield_lo", "Shield.high", "Shield_cage", "Lamp"):
            _ = link(name, bpy.data.meshes.new(name))
        _ = link("Sword_high.001", bpy.data.meshes.new("extra"))
        _ = link("Camera_low", bpy.data.cameras.new("Camera_low"))  # not a mesh: left out
        groups = agent.texture.match_groups(bpy.data.objects)
        self.assertEqual(list(groups), ["Shield", "Sword"])
        sword, shield = groups["Sword"], groups["Shield"]
        self.assertEqual([o.name for o in sword.lows], ["Sword_low"])
        self.assertEqual(sorted(o.name for o in sword.highs), ["Sword_high", "Sword_high.001", "sword_HI"])
        self.assertIsNone(sword.cage)
        self.assertEqual([o.name for o in shield.lows], ["Shield_lo"])
        self.assertEqual([o.name for o in shield.highs], ["Shield.high"])
        assert shield.cage is not None
        self.assertEqual(shield.cage.name, "Shield_cage")
        # Names work as well as objects, and other suffixes can be given.
        _ = link("Helm-LP", bpy.data.meshes.new("a"))
        _ = link("Helm-HP", bpy.data.meshes.new("b"))
        helm = agent.texture.match_groups(["Helm-LP", "Helm-HP"], low_suffixes=["-LP"], high_suffixes=["-HP"])
        self.assertEqual(list(helm), ["Helm"])

        def problem(*names: str) -> str:
            for name in names:
                if name not in bpy.data.objects:
                    _ = link(name, bpy.data.meshes.new(name))
            with self.assertRaises(ValueError) as caught:
                _ = agent.texture.match_groups(names)
            return str(caught.exception)

        self.assertIn("Axe_high", problem("Axe_high"))
        self.assertIn("Bow_low", problem("Bow_low"))
        message = problem("Gun_low", "Gun_low.001", "Gun_high", "Gun_cage")
        self.assertIn("Gun_cage", message)
        message = problem("Shield_lo", "Shield.high", "Shield_cage", "Shield.cage")
        self.assertIn("two cages", message)
        both = problem("Axe_high", "Bow_low")  # every problem at once
        self.assertIn("Axe_high", both)
        self.assertIn("Bow_low", both)
        with self.assertRaises(ValueError):
            _ = agent.texture.match_groups(["Nothing"])

    def test_preview_is_quick_and_consistent(self) -> None:
        _ = plane("Dome_low")
        dome = plane("Dome_high", cuts=96)
        mesh = mesh_of(dome)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co[:, 2] = np.sqrt(np.maximum(0.5 ** 2 - co[:, 0] ** 2 - co[:, 1] ** 2, 0.0))
        mesh.vertices.foreach_set("co", co.reshape(-1))
        mesh.update()
        mesh.shade_smooth()
        groups = agent.texture.match_groups(bpy.data.objects)
        maps = ["TANGENT_NORMAL", "AO"]
        full = agent.texture.bake_groups(groups, size=SIZE, maps=maps, samples=64, name="dome")
        quick = agent.texture.bake_groups(groups, size=SIZE, maps=maps, samples=64, name="dome", preview=True)
        self.assertEqual(quick["AO"].name, "dome_preview_ao")
        self.assertEqual(full["AO"].name, "dome_ao")
        self.assertIn("dome_ao", bpy.data.images, "a preview leaves the full bake alone")
        info = quick["AO"]["agent_mesh_map"]
        self.assertTrue(info["preview"])
        self.assertEqual(info["size"], SIZE // 4)
        self.assertEqual(info["samples"], 4)
        self.assertEqual(image_size(quick["AO"]), (SIZE // 4, SIZE // 4))
        # Both take a tenth of a second, so one hiccup of the computer is longer: the best of some.
        again = [agent.texture.bake_groups(groups, size=SIZE, maps=maps, samples=64, name="dome", preview=True)
                 ["AO"]["agent_mesh_map"]["seconds"] for _ in range(4)]
        self.assertLess(min(again), full["AO"]["agent_mesh_map"]["seconds"])
        # The same picture, coarser: compare with the full bake averaged over 4 x 4 blocks.
        small = pixels(quick["TANGENT_NORMAL"])[..., :3]
        big = pixels(full["TANGENT_NORMAL"])[..., :3].reshape(SIZE // 4, 4, SIZE // 4, 4, 3).mean(axis=(1, 3))
        difference = float(np.abs(small - big).mean())
        print(f"preview vs full tangent normals: mean difference {difference:.4f}")
        self.assertLess(difference, 0.03)

    def test_skew_from_a_vertex_group_or_attribute(self) -> None:
        low = plane("Pillar_low", cuts=1)
        mesh = mesh_of(low)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        tilted = [(x, y, 1.0) for x, y, _ in co.reshape(-1, 3)]
        mesh.normals_split_custom_set_from_vertices([tuple(np.divide(n, np.linalg.norm(n))) for n in tilted])
        _ = boxes("Pillar_high", (0.44, 0.44, 0.0), (0.56, 0.56, 1.0))
        groups = agent.texture.match_groups(bpy.data.objects)

        def bake(skew: float | str) -> Pixels:
            images = agent.texture.bake_groups(groups, size=64, maps=["HEIGHT"], cage_extrusion=2.0, skew=skew,
                                               padding=0)
            return pixels(images["HEIGHT"])

        straight, bent = bake(1.0), bake(0.0)
        self.assertGreater(float(np.abs(straight - bent).max()), 0.1, "skew moves the pillar")
        weights = low.vertex_groups.new(name="skew")
        weights.add(list(range(len(mesh.vertices))), 1.0, 'REPLACE')
        np.testing.assert_array_equal(bake("skew"), straight)
        attribute = mesh.attributes.new("skew_attr", 'FLOAT', 'POINT')
        assert isinstance(attribute, bpy.types.FloatAttribute)
        attribute.data.foreach_set("value", [1.0] * len(mesh.vertices))
        np.testing.assert_array_equal(bake("skew_attr"), straight)
        attribute.data.foreach_set("value", [0.0] * len(mesh.vertices))
        np.testing.assert_array_equal(bake("skew_attr"), bent)
        with self.assertRaises(ValueError):
            _ = bake("nope")
        with self.assertRaises(ValueError):
            _ = bake(1.5)
        # Vertex groups and attributes come through the low's modifiers.
        _ = low.modifiers.new("smooth", 'SUBSURF')
        np.testing.assert_array_equal(bake("skew"), bake(1.0))

    def test_cage_object(self) -> None:
        low, middle = tent("Tent_low", 0.0)
        _ = tent("Tent_high", 1.5)
        cage = low.copy()
        assert cage is not None
        cage.data = mesh_of(low).copy()
        cage.name = "Tent_cage"
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(cage)
        co = np.zeros(len(mesh_of(cage).vertices) * 3)
        mesh_of(cage).vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co[:, 2] = 0.2
        co[middle, 2] = 2.0  # pulled up over the peak
        mesh_of(cage).vertices.foreach_set("co", co.reshape(-1))
        mesh_of(cage).update()
        groups = agent.texture.match_groups(bpy.data.objects)
        self.assertIs(groups["Tent"].cage, cage)
        images = agent.texture.bake_groups(groups, size=64, maps=["MISSED", "HEIGHT"])
        np.testing.assert_array_equal(pixels(images["MISSED"])[..., 0], 0.0)
        info = images["MISSED"]["agent_mesh_map"]["lows"]["Tent_low"]
        self.assertEqual(info["cage"], "Tent_cage")
        self.assertAlmostEqual(info["max_distance"], 4.0, delta=1e-4)  # twice the largest offset
        with self.assertRaises(ValueError):
            _ = agent.texture.bake_groups(groups, size=16, maps=["HEIGHT"], cage_extrusion=0.3)
        bm = bmesh.new()
        bm.from_mesh(mesh_of(cage))
        bm.verts.ensure_lookup_table()
        doomed: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [bm.verts[0]]
        bmesh.ops.delete(bm, geom=doomed, context='VERTS')
        bm.to_mesh(mesh_of(cage))
        bm.free()
        with self.assertRaises(ValueError) as caught:
            _ = agent.texture.bake_groups(groups, size=16, maps=["HEIGHT"])
        self.assertIn("Tent_cage", str(caught.exception))

    def test_objects_the_scene_does_not_evaluate(self) -> None:
        groups = self.plate_and_strap()
        plate = bpy.data.objects["Plate_high"]
        _ = plate.modifiers.new("smooth", 'SUBSURF')
        plate.hide_viewport = True  # out of the depsgraph: its modifier would not apply
        with self.assertRaises(ValueError) as caught:
            _ = agent.texture.bake_groups(groups, size=8, maps=["HEIGHT"])
        self.assertIn("Plate_high", str(caught.exception))
        plate.hide_viewport = False
        plate.hide_set(True)  # hidden with the eye icon: still evaluated
        images = agent.texture.bake_groups(groups, size=8, maps=["HEIGHT"])
        self.assertEqual(list(images), ["HEIGHT"])

    def test_cage_view_written(self) -> None:
        low, _middle = tent("Tent_low", 0.0)
        _ = tent("Tent_high", 1.5)
        group = agent.texture.match_groups(bpy.data.objects)["Tent"]
        meshes, objects = len(bpy.data.meshes), len(bpy.data.objects)

        def red_and_yellow(path: Path) -> tuple[int, int]:
            image = bpy.data.images.load(str(path))
            try:
                self.assertEqual(image_size(image), (3 * 96, 96))
                values = pixels(image)
            finally:
                bpy.data.images.remove(image)
            r, g, b = values[..., 0], values[..., 1], values[..., 2]
            red = (r - g > 0.25) & (r - b > 0.25)  # partly missed faces are pink to red
            yellow = (r > 0.99) & (g > 0.99) & (b < 0.01)
            return int(red.sum()), int(yellow.sum())

        with tempfile.TemporaryDirectory() as tmp:
            tight = agent.texture.cage_view(group, size=96, cage_extrusion=0.2, filepath=Path(tmp) / "tight.png")
            self.assertTrue(tight.is_file())
            red, yellow = red_and_yellow(tight)
            self.assertGreater(red, 50, "faces under the tent's peak miss")
            self.assertGreater(yellow, 50, "the cage is drawn")
            clear = agent.texture.cage_view(group, size=96, filepath=Path(tmp) / "auto.png")
            red, yellow = red_and_yellow(clear)
            self.assertEqual(red, 0, "the automatic cage clears the peak")
            self.assertGreater(yellow, 50)
        default = agent.texture.cage_view(group, size=32, views=["top"], skew=0.5)
        self.assertEqual(default.name, "agent_cage_Tent.png")
        default.unlink()
        self.assertEqual((len(bpy.data.meshes), len(bpy.data.objects)), (meshes, objects))
        self.assertEqual(mesh_of(low).color_attributes.get("agent_missed"), None)
        with self.assertRaises(ValueError):
            _ = agent.texture.cage_view(group, views=["sideways"])

    def test_bad_input(self) -> None:
        groups = self.plate_and_strap()
        bake = agent.texture.bake_groups
        with self.assertRaises(ValueError):
            _ = bake({})
        with self.assertRaises(ValueError):
            _ = bake(groups, maps=["SHINY"])
        with self.assertRaises(TypeError):
            _ = bake(groups, maps="HEIGHT")
        with self.assertRaises(ValueError):
            _ = bake(groups, size=0)
        with self.assertRaises(ValueError):
            _ = bake(groups, skew=-0.1)
        with self.assertRaises(ValueError):
            _ = bake(groups, uv_map="Missing", size=8)
        twice = agent.texture.BakeGroup("Twice", groups["Plate"].lows, groups["Strap"].highs)
        with self.assertRaises(ValueError) as caught:  # Strap_high in two groups
            _ = bake([groups["Strap"], twice], size=8)
        self.assertIn("Strap_high", str(caught.exception))
        with self.assertRaises(ValueError):
            _ = bake([agent.texture.BakeGroup("Empty")], size=8)
        lamp = link("Lamp", bpy.data.lights.new("Lamp", 'POINT'))
        with self.assertRaises(TypeError):
            _ = bake([agent.texture.BakeGroup("Lit", groups["Plate"].lows, [lamp])], size=8)
        self.assertEqual(len(bpy.data.images), 0)


if __name__ == "__main__":
    unittest.main()
