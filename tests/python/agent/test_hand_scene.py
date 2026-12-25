# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""
``agent.hand`` where it makes a game's picture: ground, rock, water, clouds and light; what things are made of; trims; and
figures that are posed.
"""

import math
import unittest
from typing import Any, ClassVar, override

import bpy
import numpy as np
from agent import hand, hero, image, toon
from agent.hand import _eyes
from agent.hand._work import LAID_OUT, history
from mathutils.bvhtree import BVHTree

SIZE = 400


def empty() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for group in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.armatures, bpy.data.worlds):
        for entry in list(group):
            group.remove(entry)
    for key in [key for key in dict(bpy.context.scene.items()) if key.startswith("agent_hand")]:
        del bpy.context.scene[key]
    bpy.context.scene.compositing_node_group = None
    history.clear()
    _eyes.forget()


def ball(name: str = "Ball", at: tuple[float, float, float] = (0.0, 0.0, 0.0), radius: float = 1.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=at)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def plane(name: str = "Ground", size: float = 20.0, cuts: int = 80) -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=size)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def places(obj: bpy.types.Object) -> Any:
    """The vertices in the world."""
    mesh = obj.data
    flat = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", flat)
    matrix = np.array(obj.matrix_world)
    return flat.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def shown(told: dict[str, Any]) -> Any:
    """The picture of an answer, rows from the top."""
    return image.read(told["picture"], origin="TOP")


class Case(unittest.TestCase):
    @override
    def setUp(self) -> None:
        empty()

    def do(self, *steps: dict[str, Any], **options: Any) -> dict[str, Any]:
        options.setdefault("draw", False)
        return hand.do(list(steps), **options)

    def canvas(self, across: float = 4.0, view: str = "front", at: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> str:
        return str(hand.look(view=view, at=at, across=across, size=SIZE)["view"])

    def seen(self, view: str | None = None, mode: str = "LIT", **options: Any) -> Any:
        if view is not None:
            options["view"] = view
        return shown(hand.look(mode=mode, grid=False, **options))[..., :3]


class Lit(Case):
    """The step light and the mode LIT."""

    def test_the_sun_stands_where_it_is_put(self) -> None:
        _ = ball()
        view = self.canvas()
        for side, brighter in ((80, slice(260, 285)), (-80, slice(115, 140))):
            with self.subTest(side=side):
                told = self.do({"do": "light", "side": side, "height": 20}, view=view)["steps"][0]
                self.assertEqual(np.sign(told["sun"][0]), np.sign(side))
                seen = self.seen(view)
                darker = slice(400 - brighter.stop, 400 - brighter.start)
                self.assertGreater(seen[195:205, brighter].mean(), seen[195:205, darker].mean() + 0.1)

    def test_a_thing_casts_a_shadow(self) -> None:
        _, _ = plane(size=10.0), ball(at=(0.0, 0.0, 1.5), radius=0.5)
        view = self.canvas(view="top", across=8.0)
        before = self.seen(view)[200, 240:330].mean(axis=-1)
        self.assertLess(np.ptp(before), 0.12)
        _ = self.do({"do": "light", "side": -90, "height": 45}, view=view)  # from the left: the shadow lies to the right
        row = self.seen(view)[200].mean(axis=-1)
        self.assertLess(row[270], row[370] - 0.15)
        self.assertAlmostEqual(row[30], row[370], delta=0.06)

    def test_air_takes_what_is_far(self) -> None:
        _, _ = ball("Near", at=(-1.5, 10.0, 0.0)), ball("Far", at=(30.0, 200.0, 0.0), radius=20.0)
        for name in ("Near", "Far"):
            _ = self.do({"do": "paint", "all": True, "on": name, "colour": "#402010"}, view=self.canvas())
        eye = {"stand": (0, 0, 0), "toward": (0, 10, 0), "lens": 35, "size": SIZE}
        view = str(hand.look(**eye)["view"])
        _ = self.do({"do": "sky", "colours": ["#ffffff", "#80a0ff"], "texture": 512}, {"do": "light", "side": 20, "height": 30, "glow": 0}, view=view)
        clear = self.seen(view)
        told = self.do({"do": "light", "haze": 100, "haze_colour": "#c0d0ff"}, view=view)
        self.assertEqual(told["steps"][0]["haze"], 100)
        hazy = self.seen(view)
        near = hand._eyes.held(view).view.project(np.array([[-1.5, 9.0, 0.0], [30.0, 180.0, 0.0]]))[0].astype(int)
        change = [float(np.abs(hazy[y - 3:y + 3, x - 3:x + 3] - clear[y - 3:y + 3, x - 3:x + 3]).mean()) for x, y in near]
        self.assertGreater(change[1], 4 * change[0])
        self.assertGreater(hazy[near[1][1], near[1][0], 2], 0.5)

    def test_what_is_left_out_stays(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "light", "side": 30, "height": 20, "glow": 0.7, "vivid": 0.3}, view=view)
        first = self.do({"do": "light", "colour": "#ffd0a0"}, view=view)["steps"][0]
        self.assertEqual((first["glow"], first["vivid"]), (0.7, 0.3))
        sun = first["sun"]
        self.assertEqual(self.do({"do": "light", "haze": 0}, view=view)["steps"][0]["sun"], sun)

    def test_it_is_in_the_file_and_goes_again(self) -> None:
        scene = bpy.context.scene
        before = scene.view_settings.view_transform, scene.world, len(bpy.data.lights)
        view = self.canvas()
        told = self.do({"do": "light", "side": 30, "height": 20, "glow": 0.5}, view=view)["steps"][0]
        suns = [obj for obj in scene.objects if obj.type == 'LIGHT']
        self.assertEqual(len(suns), 1)
        bpy.context.view_layer.update()
        toward = np.array(suns[0].matrix_world)[:3, 2]
        np.testing.assert_allclose(toward, told["sun"], atol=0.01)
        self.assertIsNotNone(scene.compositing_node_group)
        _ = self.do({"do": "light", "off": True}, view=view)
        self.assertEqual((scene.view_settings.view_transform, len(bpy.data.lights)), (before[0], before[2]))
        self.assertIsNone(scene.compositing_node_group)
        _ = hand.undo(2)
        self.assertEqual((scene.view_settings.view_transform, scene.world, len(bpy.data.lights)), before)
        with self.assertRaisesRegex(ValueError, "no light"):
            _ = self.do({"do": "light", "off": True}, view=view)

    def test_wrong_words(self) -> None:
        view = self.canvas()
        for step, words in (({"at": [10, 10]}, "perspective"), ({"at": [10, 10], "side": 5}, "side"), ({"vivid": 2}, "vivid"), ({"haze": -1}, "haze")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, words):
                _ = self.do({"do": "light", **step}, view=view)


class Ground(Case):
    """Land, rock, water, falls and clouds."""

    def test_land_goes_up_and_down_where_it_is_told(self) -> None:
        obj = plane()
        view = self.canvas(across=20.0, view="top")
        square = [[100, 100], [300, 100], [300, 300], [100, 300]]
        told = self.do({"do": "land", "area": square, "by": -2, "soft": 20, "on": "Ground"}, view=view)["steps"][0]
        self.assertAlmostEqual(told["height"][0], -2.0, delta=0.02)
        here = places(obj)
        inside, outside = np.abs(here[:, :2]).max(axis=1) < 3.5, np.abs(here[:, :2]).max(axis=1) > 6.5
        np.testing.assert_allclose(here[inside, 2], -2.0, atol=0.05)
        np.testing.assert_allclose(here[outside, 2], 0.0, atol=1e-6)
        _ = self.do({"do": "land", "path": [[200, 0], [200, 400]], "width": 60, "to": [20, 20], "soft": 10, "on": "Ground"}, view=view)
        here = places(obj)
        np.testing.assert_allclose(here[np.abs(here[:, 0]) < 1.0, 2], 0.0, atol=0.05)  # as level as at that pixel, through the hollow too

    def test_land_wants_a_height(self) -> None:
        _ = plane()
        view = self.canvas(across=20.0, view="top")
        for step in ({"path": [[10, 10], [90, 90]]}, {"path": [[10, 10], [90, 90]], "by": 1, "to": [9, 9]}):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "by"):
                _ = self.do({"do": "land", "on": "Ground", **step}, view=view)

    def hewn(self, **options: Any) -> bpy.types.Object:
        view = self.canvas(across=40.0)
        _ = self.do({"do": "form", "profile": "FLAT", "outline": [[100, 300], [110, 120], [180, 90], [300, 110], [310, 300]], "thick": 120, "smooth": False, "name": "Cliff"},
                    {"do": "rock", "on": "Cliff", "size": 60, **options}, view=view)
        return bpy.data.objects["Cliff"]

    def test_rock_is_whole_and_has_sharp_edges(self) -> None:
        obj = self.hewn()
        mesh = obj.data
        starts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", starts)
        uses = np.bincount(starts, minlength=len(mesh.edges))
        self.assertEqual(int((uses % 2).sum()), 0)  # closed
        self.assertGreater(float((uses == 2).mean()), 0.95)  # and simple, but where two blocks only touch
        volume = sum(tri.area * float(tri.center.dot(tri.normal)) / 3.0 for tri in self.triangles(mesh))
        self.assertGreater(volume, 0.0)
        # Which way each face looks, and how much two that meet turn.
        normals = np.empty(3 * len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("normal", normals)
        pairs = np.full((len(mesh.edges), 2), -1)
        owners = np.repeat(np.arange(len(mesh.polygons)), [len(poly.vertices) for poly in mesh.polygons])
        order = np.argsort(starts, kind="stable")
        first = np.concatenate([[0], np.cumsum(uses)])[:-1]
        good = uses == 2
        pairs[good, 0], pairs[good, 1] = owners[order][first[good]], owners[order][first[good] + 1]
        turned = np.einsum("ij,ij->i", normals.reshape(-1, 3)[pairs[good, 0]], normals.reshape(-1, 3)[pairs[good, 1]])
        # Edges are flat or sharp, and few are in between, of which a melted lump would be full.
        between = (turned < math.cos(math.radians(4))) & (turned > math.cos(math.radians(16)))
        sharp = turned < math.cos(math.radians(30))
        self.assertLess(float(between.mean()), 0.25)
        self.assertGreater(float(sharp.mean()), 0.25)

    def triangles(self, mesh: bpy.types.Mesh) -> Any:
        mesh.calc_loop_triangles()
        return mesh.loop_triangles

    def test_rock_keeps_its_outline_and_is_the_same_again(self) -> None:
        first = places(self.hewn(seed=3))
        for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):  # to about half a block, which is 6 metres
            self.assertAlmostEqual(first[:, axis].min(), wanted[0], delta=4.0)
            self.assertAlmostEqual(first[:, axis].max(), wanted[1], delta=4.0)
        empty()
        np.testing.assert_allclose(places(self.hewn(seed=3)), first, atol=1e-5)
        empty()
        other = places(self.hewn(seed=4))
        self.assertFalse(len(other) == len(first) and np.allclose(other, first, atol=0.1))

    def test_rock_is_not_hewn_from_a_sheet(self) -> None:
        _ = plane()
        with self.assertRaisesRegex(ValueError, "sheet"):
            _ = self.do({"do": "rock", "on": "Ground"}, view=self.canvas(across=20.0, view="top"))

    def lake(self) -> tuple[str, dict[str, Any]]:
        """A ground with a round hollow, two metres deep, looked at from its shore."""
        obj = plane(cuts=120)
        for vertex in obj.data.vertices:
            away = math.hypot(vertex.co.x, vertex.co.y - 2.0)
            vertex.co.z = -2.0 * max(1.0 - (away / 5.0) ** 2, 0.0) + 0.02 * away
        top = self.canvas(across=20.0, view="top")
        told = self.do({"do": "water", "at": [200, 262], "rise": -0.05, "on": "Ground", "texture": 512}, view=top)["steps"][0]
        return top, told

    def test_water_fills_a_hollow(self) -> None:
        _top, told = self.lake()
        self.assertGreater(told["deepest"], 1.5)
        for span in told["metres"]:
            self.assertTrue(8.0 < span < 11.5, told)
        water = places(bpy.data.objects["Water"])
        self.assertLess(np.ptp(water[:, 2]), 1e-5)
        self.assertAlmostEqual(float(water[0, 2]), told["level"], places=3)

    def test_water_mirrors_what_stands_behind_it(self) -> None:
        _ = self.lake()
        _ = ball("Post", at=(0.0, 9.0, 1.0), radius=1.2)
        view = str(hand.look(stand=(0, -7, 1.6), toward=(0, 9, 0.0), lens=35, size=SIZE)["view"])
        _ = self.do({"do": "sky", "colours": ["#e0f0ff", "#4080d0"], "texture": 512}, {"do": "paint", "all": True, "on": "Post", "colour": "#ff0000"},
                    {"do": "light", "side": 20, "height": 40, "glow": 0}, view=view)
        eye = hand._eyes.held(view).view
        level = bpy.data.objects["Water"].location.z + float(bpy.data.objects["Water"].data.vertices[0].co.z)
        x, y = (int(v) for v in eye.project(np.array([[0.0, 9.0, 2.0 * level - 1.0]]))[0][0])  # the post, turned over in the water
        seen = self.seen(view)
        there, beside = seen[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3).mean(axis=0), seen[y - 2:y + 3, x - 150:x - 145].reshape(-1, 3).mean(axis=0)
        self.assertGreater(there[0] - there[2], beside[0] - beside[2] + 0.1)

    def test_a_shallow_place_is_told_of(self) -> None:
        _ = plane()
        top = self.canvas(across=20.0, view="top")
        _ = self.do({"do": "land", "area": [[100, 100], [300, 100], [300, 300], [100, 300]], "by": -1, "on": "Ground"}, view=top)
        told = self.do({"do": "water", "at": [200, 200], "rise": 0.02, "on": "Ground", "texture": 256}, view=top)
        self.assertIn("shore", " ".join(told["notes"]))

    def test_water_falls_down_the_cliff(self) -> None:
        cliff = self.hewn()
        view = self.canvas(across=40.0)
        told = self.do({"do": "fall", "path": [[200, 108], [205, 200], [200, 296]], "width": [20, 34], "on": "Cliff"}, view=view)["steps"][0]
        self.assertEqual(told["on"], "Cliff")
        fall = places(bpy.data.objects["Fall"])
        self.assertAlmostEqual(np.ptp(fall[:, 2]), 19.0, delta=2.5)
        # In front of the rock everywhere, and not far off it.
        ahead = places(cliff)[:, 1].min()
        self.assertLess(fall[:, 1].min(), ahead + 1.5)
        self.assertTrue(toon.settings_of(bpy.data.objects["Fall"]))
        _ = hand.undo()
        self.assertNotIn("Fall", bpy.data.objects)
        with self.assertRaisesRegex(ValueError, "path"):
            _ = self.do({"do": "fall", "path": [[200, 108], [201, 109]], "on": "Cliff"}, view=view)

    def test_a_cloud_stands_on_its_line(self) -> None:
        eye = {"stand": (0, 0, 1.6), "toward": (0, 10, 4.0), "lens": 24, "size": (480, 270)}
        _ = plane(size=4.0)
        view = str(hand.look(**eye)["view"])
        with self.assertRaisesRegex(ValueError, "sky"):
            _ = self.do({"do": "cloud", "path": [[100, 120], [300, 120]]}, view=view)
        _ = self.do({"do": "sky", "colours": ["#4080d0"], "texture": 2048}, view=view)
        before = self.seen(view, mode="FLAT")
        for kind, high in (("BILLOW", 70), ("WISP", 30)):
            with self.subTest(kind=kind):
                _ = self.do({"do": "cloud", "path": [[100, 120], [300, 120]], "high": high, "kind": kind}, view=view)
                changed = np.abs(self.seen(view, mode="FLAT") - before).max(axis=-1) > 0.1
                self.assertGreater(int(changed.sum()), 600)
                rows, columns = np.nonzero(changed)
                self.assertGreater(int(rows.min()), 120 - 1.5 * high - 6)
                self.assertLess(int(np.percentile(rows, 98)), 134)
                self.assertTrue(70 < columns.min() and columns.max() < 330, (columns.min(), columns.max()))
                _ = hand.undo()
                np.testing.assert_array_equal(self.seen(view, mode="FLAT"), before)


class Finished(Case):
    """What things are made of, and the trims on them."""

    def test_each_kind_has_its_own_look(self) -> None:
        from agent.hand._finish import KINDS
        view = self.canvas()
        for kind in KINDS:
            with self.subTest(kind=kind):
                _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 200, "name": kind, "colour": "#a06040"}, {"do": "finish", "on": kind, "kind": kind}, view=view)
                settings = toon.settings_of(bpy.data.objects[kind])
                assert settings is not None
                self.assertIsInstance(settings.base_color, str)
                shadow = np.array(settings.shadow_tint[:3])
                if kind == "GLOW":
                    np.testing.assert_allclose(shadow, 1.0)
                else:
                    self.assertLess(float(shadow.min()), 0.9)
                    self.assertGreater(float(np.ptp(shadow)), 0.02)  # a shade has a hue of its own
                _ = self.do({"do": "remove", "on": kind}, view=view)

    def test_metal_shines_and_cloth_does_not(self) -> None:
        view = self.canvas()
        light: dict[str, Any] = {"do": "light", "side": 20, "height": 40, "glow": 0}
        found = {}
        for kind in ("METAL", "CLOTH"):
            _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 200, "name": kind, "colour": "#a07830"}, {"do": "finish", "on": kind, "kind": kind}, light, view=view)
            found[kind] = float(np.percentile(self.seen(view)[120:280, 120:280].min(axis=-1), 99.5))
            _ = self.do({"do": "remove", "on": kind}, view=view)
        self.assertGreater(found["METAL"], found["CLOTH"] + 0.15, found)

    def test_only_the_part_of_a_colour(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 300, "name": "Two", "colour": "#3040a0"},
                    {"do": "paint", "area": [[0, 0], [200, 0], [200, 400], [0, 400]], "colour": "#c8a040", "on": "Two", "through": True, "softness": 0.5}, view=view)
        before = self.seen(view, mode="FLAT")
        _ = self.do({"do": "finish", "on": "Two", "kind": "METAL", "part": "#c8a040", "corners": 1, "edges": 1}, view=view)
        after = self.seen(view, mode="FLAT")
        self.assertLess(float(np.abs(after - before)[100:300, 240:320].mean()), 0.01)

    def test_a_joined_mesh_is_not_changed_for_others(self) -> None:
        obj = ball()
        other = obj.copy()
        bpy.context.scene.collection.objects.link(other)
        bpy.context.view_layer.update()
        with self.assertRaisesRegex(ValueError, "shares"):
            _ = self.do({"do": "finish", "on": "Ball"}, view=self.canvas())

    def test_a_trim_runs_along_the_edge_of_a_cloth(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[200, 100], [260, 100], [320, 300]], "close": False, "name": "Skirt"}, view=view)
        told = self.do({"do": "trim", "path": [[200, 300]], "width": 10, "on": "Skirt", "name": "Hem"}, view=view)["steps"][0]
        self.assertEqual(told["along"], "Skirt")
        hem, skirt = places(bpy.data.objects["Hem"]), places(bpy.data.objects["Skirt"])
        self.assertAlmostEqual(hem[:, 2].min(), skirt[:, 2].min(), delta=0.06)
        self.assertLess(np.ptp(hem[:, 2]), 0.2)
        self.assertGreater(hem[:, 1].max(), 0.9 * skirt[:, 1].max())  # right round, behind too
        self.assertLess(hem[:, 1].min(), 0.9 * skirt[:, 1].min())
        _ = self.do({"do": "trim", "path": [[120, 300], [200, 300], [280, 300]], "width": 10, "on": "Skirt", "name": "Front"}, view=view)
        front = places(bpy.data.objects["Front"])
        self.assertLess(front[:, 1].max(), 0.0)  # only as far as the line runs
        self.assertAlmostEqual(np.ptp(front[:, 0]), 1.6, delta=0.15)

    def test_a_row_of_buttons(self) -> None:
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BALL", "at": [30, 30], "size": 10, "name": "Button", "colour": "#ffd700"}, view=view)
        told = self.do({"do": "trim", "rim": False, "path": [[200, 130], [200, 270]], "what": "Button", "count": 5, "on": "Ball", "name": "Row"}, view=view)["steps"][0]
        self.assertEqual(told["copies"], 5)
        away = np.linalg.norm(places(bpy.data.objects["Row"]), axis=1)
        self.assertTrue(0.9 < away.min() and away.max() < 1.15, (away.min(), away.max()))
        with self.assertRaisesRegex(ValueError, "what"):
            _ = self.do({"do": "trim", "rim": False, "path": [[200, 130], [200, 270]], "count": 5, "on": "Ball"}, view=view)

    def test_a_piece_cut_out_is_painted_sharp(self) -> None:
        """A meadow cut out of a great ground gets a picture of its own size, not its scrap of the great one."""
        top = self.canvas(across=200.0, view="top")
        _ = self.do({"do": "add", "kind": "PLANE", "at": [200, 200], "metres": 200, "cells": 200, "name": "Ground"}, view=top)
        square = [[190, 190], [210, 190], [210, 210], [190, 210]]
        _ = self.do({"do": "paint", "all": True, "on": "Ground", "colour": "#306030"}, {"do": "faces", "op": "SEPARATE", "area": square, "name": "Meadow", "on": "Ground"},
                    {"do": "detail", "how": "SUBDIVIDE", "times": 2, "on": "Meadow"}, view=top)
        near = str(hand.look(view="top", objects=["Meadow"], size=800)["view"])
        _ = self.do({"do": "paint", "path": [[400, 100], [400, 700]], "width": 12, "hardness": 1, "colour": "#ffffff", "on": "Meadow"}, view=near)
        mesh = bpy.data.objects["Meadow"].data
        self.assertNotEqual(mesh.get(LAID_OUT, 0), -1)
        row = self.seen(near, mode="FLAT")[400, 360:440].min(axis=-1)
        self.assertAlmostEqual(int((row > 0.7).sum()), 12, delta=4)


class Shaped(Case):
    """Lines that are moved, cloth drawn taut, thin locks."""

    def test_a_line_is_moved_to_a_line(self) -> None:
        obj = ball()
        view = self.canvas()
        before = places(obj)
        line = [[160, 200], [200, 200], [240, 200]]
        _ = self.do({"do": "move", "from": line, "to": [[x, y - 14] for x, y in line], "width": 60, "on": "Ball"}, view=view)
        step = places(obj) - before
        front = before[:, 1] < -0.5
        on_line = front & (np.abs(before[:, 2]) < 0.03) & (np.abs(before[:, 0]) < 0.35)
        np.testing.assert_allclose(step[on_line, 2], 0.14, atol=0.025)
        self.assertLess(float(np.abs(step[np.abs(before[:, 2]) > 0.6]).max()), 0.01)
        with self.assertRaisesRegex(ValueError, "line"):
            _ = self.do({"do": "move", "from": [200, 200], "to": line, "on": "Ball"}, view=view)

    def test_a_cloth_drawn_taut_spans_what_is_under_it(self) -> None:
        body = ball()
        here = places(body)
        dent = np.exp(-((here[:, 0] ** 2 + here[:, 2] ** 2) / 0.02))
        flat = here - here * (0.15 * dent * (here[:, 1] < 0))[:, None]
        body.data.vertices.foreach_set("co", flat.astype(np.float32).ravel())
        body.data.update()
        view = self.canvas()
        area = [[140, 140], [260, 140], [260, 260], [140, 260]]
        deep = []
        for name, taut in (("Loose", 0.0), ("Taut", 1.0)):
            _ = self.do({"do": "faces", "op": "COVER", "area": area, "by": 3, "taut": taut, "name": name, "on": "Ball"}, view=view)
            cloth = places(bpy.data.objects[name])
            middle = np.hypot(cloth[:, 0], cloth[:, 2]) < 0.06
            deep.append(float(np.linalg.norm(cloth[middle], axis=1).mean()))
        self.assertGreater(deep[1], deep[0] + 0.03, deep)

    def test_thin_locks_beside_one(self) -> None:
        _ = ball("Cap")
        view = self.canvas()
        step = {"do": "draw", "section": "LOCK", "path": [[200, 90], [205, 150], [200, 260]], "width": [20, 40, 4], "ends": ["ROUND", "POINT"], "onto": "Cap"}
        _ = self.do({**step, "name": "Plain"}, {**step, "strands": 2, "name": "Rich"}, view=view)
        plain, rich = (len(bpy.data.objects[name].data.vertices) for name in ("Plain", "Rich"))
        self.assertGreater(rich, 1.5 * plain)
        with self.assertRaisesRegex(ValueError, "LOCK"):
            _ = self.do({**step, "section": "ROUND", "strands": 2}, view=view)


class Hair(Case):
    """Locks that share their borders, so that the head does not show between them."""

    TIPS: ClassVar[list[list[int]]] = [[130, 220], [165, 250], [200, 235], [235, 250], [270, 220]]

    view: str = ""

    def fringe(self, **options: Any) -> dict[str, Any]:
        _ = ball("Head")
        self.view = self.canvas()
        return self.do({"do": "hair", "from": [[180, 104], [220, 104]], "tips": self.TIPS, "onto": "Head", "name": "Fringe", "colour": "#ff0000", **options},
                       view=self.view)["steps"][0]

    def test_a_lock_to_each_tip_in_one_piece(self) -> None:
        told = self.fringe(under=False)
        self.assertEqual((told["made"], told["locks"]), ("Fringe", 5))
        self.assertEqual(sorted(obj.name for obj in bpy.context.view_layer.objects), ["Fringe", "Head"])
        spots = hand._eyes.held(self.view).view.project(places(bpy.data.objects["Fringe"]))[0]
        for tip in self.TIPS:
            self.assertLess(float(np.linalg.norm(spots - tip, axis=1).min()), 6.0, tip)
        self.assertEqual(self.do({"do": "hair", "from": [200, 104], "tips": self.TIPS[:3], "onto": "Head"}, view=self.view)["steps"][0]["locks"], 5)  # and two under them

    def test_nothing_shows_between_them_to_where_they_part(self) -> None:
        _ = self.fringe(part=0.7)
        seen = self.seen(self.view, mode="FLAT")
        for y in (125, 145, 165):  # the tips are at 220 and below, so they part at some 185
            half = 0.8 * (18 + 0.55 * (y - 104))
            row = seen[y, round(200 - half):round(200 + half)]
            self.assertGreater(float((row[:, 0] - row[:, 1] > 0.5).mean()), 0.97, y)
        below = seen[215, 130:270]
        self.assertLess(float((below[:, 0] - below[:, 1] > 0.5).mean()), 0.9)  # and further down there are gaps

    def test_it_lies_on_the_head(self) -> None:
        _ = self.fringe()
        away = np.linalg.norm(places(bpy.data.objects["Fringe"]), axis=1)
        self.assertLess(away.max(), 1.35)
        self.assertGreater(away.min(), 0.85)

    def test_light_falls_on_it_as_on_the_head(self) -> None:
        """Its shading is nearer to the head's roundness than its own form is."""
        _ = self.fringe()
        mesh = bpy.data.objects["Fringe"].data
        spots = places(bpy.data.objects["Fringe"])
        out = spots / np.linalg.norm(spots, axis=1, keepdims=True)
        corners = np.array([loop.vertex_index for loop in mesh.loops])
        shaded = np.array([entry.vector[:] for entry in mesh.corner_normals])
        mesh.attributes.remove(mesh.attributes["custom_normal"])
        plain = np.array([entry.vector[:] for entry in mesh.corner_normals])
        front = ((plain * out[corners]).sum(axis=1) > 0.2) & (out[corners, 2] > 0.1)  # below its middle they look aside, away from the neck
        self.assertGreater(float((shaded * out[corners]).sum(axis=1)[front].mean()), float((plain * out[corners]).sum(axis=1)[front].mean()) + 0.02)

    def test_wrong_words(self) -> None:
        for options, words in (({"tips": [[200, 200]] * 61}, "tips"), ({"part": 2}, "part"), ({"bend": 9}, "bend"), ({"vary": 4}, "vary"), ({"name": 3}, "name")):
            with self.subTest(words=words), self.assertRaisesRegex((ValueError, TypeError), words):
                _ = self.fringe(**options)


class Posed(unittest.TestCase):
    """A figure with a skeleton, made once and put back after each test."""

    figure: ClassVar[bpy.types.Object]
    body: ClassVar[bpy.types.Object]
    tall: ClassVar[float]
    view: str = ""

    @classmethod
    @override
    def setUpClass(cls) -> None:
        empty()
        _ = hero.base_character()
        cls.figure = next(obj for obj in bpy.data.objects if obj.type == 'ARMATURE')
        cls.body = max((obj for obj in bpy.data.objects if obj.type == 'MESH' and obj.find_armature() == cls.figure), key=lambda obj: len(obj.data.vertices))
        cls.tall = float(cls.body.dimensions.z)

    @override
    def setUp(self) -> None:
        history.clear()
        self.view = str(hand.look(view="front", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])

    @override
    def tearDown(self) -> None:
        while history:
            _ = hand.undo(force=True)

    def do(self, *steps: dict[str, Any]) -> dict[str, Any]:
        return hand.do(list(steps), view=self.view, draw=False)

    def bases(self) -> Any:
        return np.array([bone.matrix_basis[:] for bone in self.figure.pose.bones]).reshape(-1, 4, 4)

    def test_every_stance_stands_and_goes_again(self) -> None:
        before = self.bases()
        for stance in hand._pose.STANCES:
            with self.subTest(stance=stance):
                told = self.do({"do": "pose", "stance": stance, "on": self.figure.name})["steps"][0]
                self.assertGreater(float(np.abs(self.bases() - before).max()), 0.05)
                self.assertTrue({"head", "hand_l", "hand_r", "foot_l", "foot_r"} <= set(told["joints"]))
                if stance not in {"LEAP", "SIT", "KNEEL"}:  # both feet near the ground, the head above everything
                    ys = {part: at[1] for part, at in told["joints"].items()}
                    self.assertEqual(min(ys, key=lambda part: ys[part]) in {"head", "hand_l", "hand_r"}, True, ys)
                    self.assertGreater(min(ys["foot_l"], ys["foot_r"]), max(ys["knee_l"], ys["knee_r"]))
                _ = hand.undo()
                np.testing.assert_allclose(self.bases(), before, atol=1e-6)

    def test_a_hand_goes_to_the_pixel(self) -> None:
        told = self.do({"do": "pose", "stance": "STAND", "on": self.figure.name})["steps"][0]
        x, y = told["joints"]["hand_l"]
        goal = [x + 20, y - 110]
        told = self.do({"do": "pose", "at": [x, y], "to": goal, "on": self.figure.name})["steps"][0]
        np.testing.assert_allclose(told["joints"]["hand_l"], goal, atol=14)  # the skin there is, its joint is a little behind

    def test_what_is_worn_comes_along(self) -> None:
        told = self.do({"do": "pose", "stance": "STAND", "on": self.figure.name})["steps"][0]
        _ = hand.undo()
        start = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": self.figure.name})["steps"][0]["joints"]["head"]
        _ = hand.undo()
        _ = self.do({"do": "add", "kind": "BOX", "at": [start[0], start[1] - 60], "size": 30, "name": "Hat"})
        hat = bpy.data.objects["Hat"]
        before = np.array(hat.matrix_world)[:3, 3]
        told = self.do({"do": "pose", "stance": "CAST", "wear": "Hat", "on": self.figure.name})["steps"][0]
        self.assertEqual(told["tied"], ["Hat"])
        self.assertEqual(hat.find_armature(), self.figure)
        sight = hat.evaluated_get(bpy.context.evaluated_depsgraph_get())
        corners = np.array([(sight.matrix_world @ vertex.co)[:] for vertex in sight.data.vertices])
        rest = np.array([(hat.matrix_world @ vertex.co)[:] for vertex in hat.data.vertices])
        self.assertGreater(float(np.linalg.norm(corners.mean(axis=0) - rest.mean(axis=0))), 0.02)
        # Hard: a box stays a box.
        for places_ in (corners, rest):
            places_ -= places_.mean(axis=0)
        np.testing.assert_allclose(np.linalg.norm(corners, axis=1), np.linalg.norm(rest, axis=1), rtol=0.02)
        _ = hand.undo()
        self.assertIsNone(hat.find_armature())
        np.testing.assert_allclose(np.array(hat.matrix_world)[:3, 3], before, atol=1e-6)

    def test_a_glove_stays_on_the_skin_of_a_bent_arm(self) -> None:
        """What lies on the skin bends just as it does, and swells with it: no skin comes through."""
        joints = self.do({"do": "pose", "stance": "STAND", "rest": True, "on": self.figure.name})["steps"][0]["joints"]
        _ = hand.undo()
        joints = self.do({"do": "pose", "rest": True, "on": self.figure.name})["steps"][0]["joints"]
        a, b = np.array(joints["shoulder_l"], dtype=float), np.array(joints["hand_l"], dtype=float)
        along = (b - a) / np.linalg.norm(b - a)
        aside = np.array([-along[1], along[0]]) * 45.0
        from_, to = a + 0.3 * (b - a), a + 0.9 * (b - a)
        area = [(from_ + aside).tolist(), (to + aside).tolist(), (to - aside).tolist(), (from_ - aside).tolist()]
        _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": area, "through": True, "by": 0.5, "name": "Glove"})
        glove = bpy.data.objects["Glove"]
        self.assertGreater(len(glove.data.vertices), 50)
        _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 75]}, "on": self.figure.name})
        self.assertEqual(glove.find_armature(), self.figure)
        graph = bpy.context.evaluated_depsgraph_get()
        for modifier in self.body.modifiers:  # the skin alone, without the hull that its line is drawn with
            modifier.show_viewport = modifier.type == 'ARMATURE'
        graph.update()
        skin = self.body.evaluated_get(graph)
        tree = BVHTree.FromPolygons([skin.matrix_world @ vertex.co for vertex in skin.data.vertices], [face.vertices[:] for face in skin.data.polygons])
        worn = glove.evaluated_get(graph)
        over = []
        for vertex in worn.data.vertices:
            spot = worn.matrix_world @ vertex.co
            near, normal, _index, _far = tree.find_nearest(spot)
            assert near is not None
            over.append((spot - near).dot(normal))
        for modifier in self.body.modifiers:
            modifier.show_viewport = True
        self.assertGreater(float((np.array(over) > 0.0).mean()), 0.985)

    def test_nothing_is_left_of_a_pose_that_fails(self) -> None:
        before = self.bases()
        with self.assertRaisesRegex(ValueError, "step 2 of 2"):
            _ = self.do({"do": "pose", "stance": "CAST", "on": self.figure.name}, {"do": "remove", "on": "Nobody"})
        np.testing.assert_allclose(self.bases(), before, atol=1e-6)

    def test_hands_and_turns(self) -> None:
        before = self.bases()
        _ = self.do({"do": "pose", "hands": {"L": "FIST"}, "on": self.figure.name})
        moved = np.abs(self.bases() - before).max(axis=(1, 2)) > 0.01
        names = [bone.name for bone, yes in zip(self.figure.pose.bones, moved, strict=True) if yes]
        self.assertGreaterEqual(len(names), 12)
        told = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 60]}, "on": self.figure.name})["steps"][0]
        self.assertEqual(told["figure"], self.figure.name)
        for step, words in (({"turn": {"forearm_l": ["wave", 9]}}, "motion"), ({"turn": {"wing": ["flex", 9]}}, "wing"), ({"stance": "STANT"}, "STAND"),
                            ({"hands": "CLAW"}, "hands"), ({"to": [9, 9]}, "at"), ({}, "stance")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, words):
                _ = self.do({"do": "pose", "on": self.figure.name, **step})


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
