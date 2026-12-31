# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""
``agent.hand``: a view's pixels mean the places they show, every step does what it says at the pixels it is
given, a call that fails leaves nothing behind, and undo gives back exactly what was there.
"""

import math
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast, override

import _agent
import bmesh
import bpy
import numpy as np
from agent import hand, image, toon, uv
from agent._links import components
from agent.hand import _eyes, _layout
from agent.hand._work import history
from mathutils import Matrix, Vector

SIZE = 400


def empty() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for group in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for entry in list(group):
            group.remove(entry)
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


def state() -> dict[str, Any]:
    """Everything of the file that a step may change."""
    return {
        "objects": {obj.name: (tuple(round(v, 6) for row in obj.matrix_world for v in row), [m.type for m in obj.modifiers],
                               [s.material.name if s.material else None for s in obj.material_slots])
                    for obj in bpy.data.objects},
        "meshes": {mesh.name: _agent.attribute_hashes(mesh) for mesh in bpy.data.meshes if mesh.users},
        "world": bpy.context.scene.world.name if bpy.context.scene.world else None,
        "light": bpy.context.scene.get("agent_hand_light"),
        "images": {entry.name: hash(np.array(entry.pixels).tobytes()) for entry in bpy.data.images if entry.source == 'GENERATED'}}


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


class Looking(Case):
    def test_pixels_are_places(self) -> None:
        """A pixel of a front view is as many metres from the middle as the picture's scale says."""
        _ = ball(at=(0.5, 0.0, 0.25), radius=0.25)
        told = hand.look(view="front", at=(0, 0, 0), across=2.0, size=SIZE)
        self.assertAlmostEqual(told["metres_across"], 2.0, places=2)
        self.assertEqual([entry["name"] for entry in told["shows"]], ["Ball"])
        left, top, right, bottom = told["shows"][0]["box"]
        scale = SIZE / 2.0
        for got, wanted in ((left, SIZE / 2 + 0.25 * scale), (right, SIZE / 2 + 0.75 * scale), (top, SIZE / 2 - 0.5 * scale), (bottom, SIZE / 2)):
            self.assertLessEqual(abs(got - wanted), 2.0, told["shows"])

    def test_modes_draw(self) -> None:
        obj = ball()
        obj.data.materials.append(bpy.data.materials.new("Red"))
        obj.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1.0, 0.0, 0.0, 1.0)
        for mode in ("COLOUR", "CLAY", "FLAT", "TOON", "LIT", "NORMAL", "SILHOUETTE"):
            with self.subTest(mode=mode):
                pixels = shown(hand.look(view="front", size=SIZE, mode=mode, grid=False))
                middle, corner = pixels[SIZE // 2, SIZE // 2, :3], pixels[5, 5, :3]
                self.assertGreater(float(np.abs(middle - corner).max()), 0.1)
        flat = shown(hand.look(view="front", size=SIZE, mode="FLAT", grid=False))
        np.testing.assert_allclose(flat[SIZE // 2, SIZE // 2, :3], (1.0, 0.0, 0.0), atol=0.02)

    def test_toon_shows_every_colour_of_a_thing(self) -> None:
        """Two forms of two colours joined into one object keep both, shaded in steps as ``agent.toon`` shades."""
        for name, x, colour in (("Left", -0.5, "#d02020"), ("Right", 0.5, "#2040d0")):
            obj = ball(name, at=(x, 0, 0))
            _ = hand.look(view="front", at=(0, 0, 0), across=3.0, size=SIZE)
            _ = hand.do([{"do": "paint", "on": obj.name, "all": True, "colour": colour, "into": "VERTICES"}])
        _ = hand.do([{"do": "merge", "op": "JOIN", "on": "Left", "with": "Right"}])
        pixels = shown(hand.look(view="front", at=(0, 0, 0), across=3.0, size=SIZE, mode="TOON", grid=False))[..., :3]
        left, right = pixels[SIZE // 2 - 12, SIZE // 2 - SIZE // 6 - 12], pixels[SIZE // 2 - 12, SIZE // 2 + SIZE // 6 - 12]
        self.assertGreater(float(left[0] - left[2]), 0.4)
        self.assertGreater(float(right[2] - right[0]), 0.4)
        reds = pixels[SIZE // 2 - SIZE // 5:SIZE // 2 + SIZE // 5, SIZE // 2 - SIZE // 4:SIZE // 2 - SIZE // 12].reshape(-1, 3)
        steps = np.unique(np.round(reds[reds[:, 0] - reds[:, 2] > 0.2] * 20.0), axis=0)
        self.assertLess(len(steps), 16)  # a few flat steps and the soft line between, not a run of shades

    def test_other_views_beside(self) -> None:
        """``also`` draws more views at its right, each kept under a name whose pixels are those of its own small picture."""
        _ = ball()
        told = hand.look(view="front", at=(0, 0, 0), across=2.0, size=SIZE, also=["left", "top", "back"])
        pixels = shown(told)
        half = (SIZE - 4) // 2
        self.assertEqual(pixels.shape[:2], (SIZE, SIZE + 2 * (half + 4)))
        self.assertEqual([entry["box"] for entry in told["also"]], [[SIZE + 4, 0, SIZE + 4 + half, half], [SIZE + 4, half + 4, SIZE + 4 + half, 2 * half + 4],
                                                                   [SIZE + 8 + half, 0, SIZE + 8 + 2 * half, half]])
        self.assertEqual(_eyes.held(None).name, told["view"])  # a step without a view works in the first
        side = _eyes.held(told["also"][0]["view"]).view
        self.assertEqual((side.width, side.height), (half, half))
        self.assertGreater(float(side.direction[0]), 0.99)
        again = hand.do([{"do": "add", "kind": "BALL", "at": [50, 50], "size": 20}], view=told["view"], also=["left", "top", "back"])
        self.assertEqual([entry["view"] for entry in again["also"]], [entry["view"] for entry in told["also"]])
        for wrong in ([], ["left"] * 5, 3):
            with self.assertRaisesRegex(ValueError, "also"):
                _ = hand.look(view="front", also=wrong)
        was, small = state(), hand.look(view="left", size=128, mode="CLAY", grid=False)["view"]
        with self.assertRaises(ValueError):  # and nothing is done
            _ = hand.do([{"do": "add", "kind": "BALL", "at": [50, 50], "size": 20}], view=told["view"], also=["lefty"])
        self.assertEqual(state(), was)
        beside = hand.look(view=told["view"], also=[small])["also"][0]["view"]
        self.assertNotEqual(beside, small)
        self.assertEqual(_eyes.held(small).drawn["mode"], "CLAY")

    def test_copies_are_named_together(self) -> None:
        first = ball("Tuft", at=(-1, 0, 0), radius=0.1)
        for k in range(5):
            other = bpy.data.objects.new("Tuft", first.data)
            other.location = (-0.6 + 0.4 * k, 0, 0)
            bpy.context.collection.objects.link(other)
        _ = ball("Alone", at=(0, 0, 1), radius=0.1)
        told = hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE)["shows"]
        self.assertEqual([(entry["name"], entry.get("copies")) for entry in told], [("Tuft", 6), ("Alone", None)])

    def test_a_view_level_with_it_needs_no_height(self) -> None:
        _ = ball()
        level, short = (shown(hand.look(view=view, size=128, grid=False)) for view in ("az30el0", "az30"))
        np.testing.assert_array_equal(level, short)

    def test_only_named_things_show(self) -> None:
        _ = ball("A"), ball("B", at=(3, 0, 0))
        self.assertEqual([entry["name"] for entry in hand.look("A", "front")["shows"]], ["A"])

    def test_closer_look_keeps_the_place(self) -> None:
        """A point's pixel in a view and in a closer look at part of it stand for the same place."""
        _ = ball()
        wide = hand.look(view="front", size=SIZE)
        near = hand.look(view=wide["view"], box=(50, 100, 150, 200), size=SIZE)
        a, b = _eyes.held(wide["view"]).view, _eyes.held(near["view"]).view
        place = _eyes.place_at(a, np.array([[100.0, 150.0]]), _eyes.held(wide["view"]).focus_depth)
        np.testing.assert_allclose(b.project(place)[0][0], (SIZE / 2, SIZE / 2), atol=0.6)

    def test_perspective(self) -> None:
        _ = ball()
        told = hand.look(stand=(0, -6, 0), toward="Ball", size=(640, 360))
        self.assertEqual(told["size"], [640, 360])
        left, top, right, bottom = told["shows"][0]["box"]
        self.assertLess(abs(0.5 * (left + right) - 320), 3)
        self.assertLess(abs(0.5 * (top + bottom) - 180), 3)

    def test_empty_canvas(self) -> None:
        told = hand.look(view="front", at=(0, 0, 0), across=2.0, size=SIZE)
        self.assertEqual(told["shows"], [])
        self.assertIn("empty canvas", " ".join(told["notes"]))

    def test_wrong_words_are_named(self) -> None:
        _ = ball()
        with self.assertRaisesRegex(ValueError, "CLAY"):
            _ = hand.look(mode="CLAI")
        with self.assertRaisesRegex(ValueError, "Ball"):
            _ = hand.look("Bal")
        with self.assertRaisesRegex(ValueError, "v99"):
            _ = hand.do([{"do": "add", "kind": "BALL"}], view="v99")

    def test_looking_changes_nothing(self) -> None:
        _ = ball()
        before = state()
        for mode in ("COLOUR", "TOON"):
            _ = hand.look(mode=mode, wire=True)
        self.assertEqual(state(), before)


    def test_lines_are_where_things_end(self) -> None:
        """A sheet that lies on the ground has no line round it; one held over it has."""
        ground = plane()
        for height, lines in ((0.01, False), (0.4, True)):
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, height))
            sheet = bpy.context.object
            sheet.data.materials.append(ground.data.materials[0] if len(ground.data.materials) else None)
            seen = shown(hand.look(view="az0el35", at=(0, 0, 0), across=3.0, size=SIZE, grid=False))[..., 0]
            middle = seen[SIZE // 2 - 60:SIZE // 2 + 60, SIZE // 2 - 90:SIZE // 2 + 90]
            self.assertEqual(bool(middle.min() < 0.8 * np.median(middle)), lines, height)
            _ = bpy.data.objects.remove(sheet)


class Reference(Case):
    def picture(self, radius: float, folder: str) -> str:
        """A dark disc on white, in the middle."""
        rows, columns = np.mgrid[0:SIZE, 0:SIZE]
        pixels = np.ones((SIZE, SIZE, 4), dtype=np.float32)
        pixels[np.hypot(columns + 0.5 - SIZE / 2, rows + 0.5 - SIZE / 2) < radius, :3] = 0.1
        path = str(Path(folder) / "disc.png")
        _ = image.write(path, pixels, origin="TOP")
        return path

    def test_gap_to_a_reference(self) -> None:
        """A ball 100 pixels in radius against a drawn disc of 120: the outlines are 20 pixels apart."""
        _ = ball()
        with tempfile.TemporaryDirectory() as folder:
            path = self.picture(120.0, folder)
            for how in ("OVER", "OUTLINE", "BESIDE"):
                told = hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE, reference={"path": path, "how": how})
                self.assertAlmostEqual(told["reference"]["mean_px"], 20.0, delta=2.5)
                self.assertAlmostEqual(told["reference"]["overlap"], (100 / 120) ** 2, delta=0.03)
            fitted = hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE, reference={"path": path, "fit": "SUBJECT"})
            self.assertGreater(fitted["reference"]["overlap"], 0.97)


class Forming(Case):
    def test_sculpt_builds_up_where_it_is_told(self) -> None:
        obj = ball()
        view = self.canvas()
        before = places(obj)
        told = self.do({"do": "sculpt", "path": [[180, 200], [220, 200]], "width": 60, "strength": 1.0, "brush": "DRAW"}, view=view)
        moved = np.linalg.norm(places(obj) - before, axis=1)
        touched = before[moved > 1e-5]
        self.assertGreater(len(touched), 20)
        self.assertLess(float(touched[:, 1].max()), 0.0)  # the front alone
        self.assertLess(float(np.abs(touched[:, 2]).max()), 0.45)
        self.assertLess(float((places(obj) - before)[moved.argmax(), 1]), 0.0)  # outwards, to the viewer
        self.assertEqual(told["changed"], ["Ball"])

    def test_sculpt_mirrors(self) -> None:
        obj = ball()
        view = self.canvas()
        before = places(obj)
        _ = self.do({"do": "sculpt", "path": [[260, 180]], "width": 40, "strength": 1.0, "brush": "DRAW", "mirror": "X"}, view=view)
        moved = before[np.linalg.norm(places(obj) - before, axis=1) > 1e-4]
        self.assertGreater(int((moved[:, 0] > 0.3).sum()), 3)
        self.assertAlmostEqual(int((moved[:, 0] > 0).sum()), int((moved[:, 0] < 0).sum()), delta=2)

    def test_move_pulls_to_the_pixel(self) -> None:
        """What is taken hold of ends at the pixel it is pulled to; the far side stays."""
        obj = ball()
        view = self.canvas()
        before = places(obj)
        _ = self.do({"do": "move", "from": [200, 101], "to": [200, 61], "width": 120}, view=view)
        after = places(obj)
        self.assertAlmostEqual(float(after[:, 2].max()), 1.4, delta=0.06)
        self.assertLess(float(np.abs(after - before)[before[:, 2] < 0.0].max()), 1e-5)

    def test_a_steep_pull_is_told_of(self) -> None:
        _ = ball()
        view = self.canvas()
        told = self.do({"do": "move", "from": [200, 200], "to": [203, 200], "nearer": 4, "width": 80}, view=view)
        self.assertEqual(told["steps"][0]["moved_px"], 5.0)
        self.assertFalse(told["notes"])
        told = self.do({"do": "move", "from": [200, 200], "to": [200, 200], "nearer": 30, "width": 80}, view=view)
        self.assertTrue(any("knob" in note for note in told["notes"]), told["notes"])

    def test_outline_brings_the_edge_to_the_line(self) -> None:
        """The right half of a ball's edge brought out to a circle 20 pixels larger."""
        obj = ball()
        view = self.canvas()
        turns = np.linspace(-1.0, 1.0, 30)
        line = [[200 + 120 * math.cos(t), 200 + 120 * math.sin(t)] for t in turns]
        told = self.do({"do": "outline", "path": line, "width": 100}, view=view)["steps"][0]
        self.assertGreater(told["off_before_px"], 15.0)
        self.assertLess(told["off_after_px"], 3.0)
        self.assertAlmostEqual(float(places(obj)[:, 0].max()), 1.2, delta=0.04)
        self.assertAlmostEqual(float(places(obj)[:, 0].min()), -1.0, delta=0.02)

    def test_reshape_meets_all_lines_and_leaves_no_dent_between(self) -> None:
        """A ball pulled out in front and at one side: both lines are where they were drawn, and between them it bulges as well."""
        obj = ball()
        before = places(obj)
        turns = np.linspace(-0.7, 0.7, 15)
        _ = self.do({"do": "reshape", "width": 260, "lines": [
            {"to": [[200 + 112 * math.cos(t), 200 + 112 * math.sin(t)] for t in turns]},
            {"from": [[200, 160], [200, 200], [200, 240]], "nearer": 12}]}, view=self.canvas())
        after = places(obj)
        low, high = after.min(axis=0), after.max(axis=0)
        self.assertAlmostEqual(float(high[0]), 1.12, delta=0.01)
        self.assertAlmostEqual(float(low[1]), -1.12, delta=0.01)
        level = np.abs(before[:, 2]) < 0.01
        turn = np.degrees(np.arctan2(-before[level, 1], before[level, 0]))
        out = np.linalg.norm(after[level, :2], axis=1)
        between = (turn > 0.0) & (turn < 90.0)
        self.assertGreater(int(between.sum()), 10)
        self.assertGreater(float(out[between].min()), 1.09)
        far = np.linalg.norm(before - np.array((-0.7, 0.7, 0.0)), axis=1) < 0.4
        np.testing.assert_allclose(after[far], before[far], atol=1e-5)
        with self.assertRaisesRegex(ValueError, "from"):
            _ = self.do({"do": "reshape", "lines": [{"nearer": 5}]}, view=self.canvas())

    def test_reshape_keeps_what_is_to_stay_and_takes_things_along(self) -> None:
        """A line drawn under 'stay' holds; what 'with' names goes the same way as the surface under it; 'mirror' does both sides."""
        obj = ball()
        stud = ball("Stud", at=(0.4, -0.92, 0.0), radius=0.05)
        ground = places(obj)
        first = float(places(stud)[:, 1].mean())
        _ = self.do({"do": "reshape", "on": "Ball", "with": "Stud", "mirror": "X", "width": 120, "lines": [{"from": [[240, 180], [240, 220]], "nearer": 15}],
                     "stay": [[[200, 170], [200, 200], [200, 230]]]}, view=self.canvas())
        after = places(obj)
        self.assertAlmostEqual(float(places(stud)[:, 1].mean()), first - 0.15, delta=0.03)
        for x, gone in ((0.4, 0.15), (-0.4, 0.15), (0.0, 0.0)):
            with self.subTest(x=x):
                here = np.argmin(np.linalg.norm(ground - np.array((x, -math.sqrt(1.0 - x * x), 0.0)), axis=1))
                self.assertAlmostEqual(float(ground[here, 1] - after[here, 1]), gone, delta=0.02)

    def test_reshape_finds_an_edge_before_the_thing_itself(self) -> None:
        """A chin stands before its neck, so it is on no outline of the figure; the line under it brings it down all the same, and the neck stays."""
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.25, depth=1.6, location=(0.0, 0.1, -0.3))
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.subdivide(number_cuts=6)
        bpy.ops.object.mode_set(mode='OBJECT')
        neck = bpy.context.object
        head = ball("Head", at=(0.0, -0.25, 0.5), radius=0.5)
        neck.select_set(True)
        bpy.ops.object.join()  # into the head
        before = places(head)
        _ = self.do({"do": "reshape", "width": 70, "lines": [{"to": [[184, 207], [192, 209], [200, 210], [208, 209], [216, 207]]}]}, view=self.canvas())
        after = places(head)
        chin = before[:, 1] < -0.2
        chin &= np.linalg.norm(before - np.array((0.0, -0.25, 0.5)), axis=1) < 0.51
        self.assertAlmostEqual(float(before[chin, 2].min()), 0.0, delta=0.01)
        self.assertAlmostEqual(float(after[chin, 2].min()), -0.1, delta=0.02)
        below = before[:, 2] < -0.6
        np.testing.assert_allclose(after[below], before[below], atol=1e-5)

    def test_detail(self) -> None:
        obj = ball()
        view = self.canvas()
        many = len(obj.data.polygons)
        _ = self.do({"do": "detail", "how": "SUBDIVIDE", "on": "Ball"}, view=view)
        self.assertGreater(len(obj.data.polygons), 3.5 * many)
        _ = self.do({"do": "detail", "how": "REMESH", "size": 8, "on": "Ball"}, view=view)
        self.assertAlmostEqual(float(places(obj)[:, 2].max()), 1.0, delta=0.05)
        before = len(obj.data.vertices)
        _ = self.do({"do": "detail", "how": "LOCAL", "at": [200, 200], "width": 60, "size": 3}, view=view)
        self.assertGreater(len(obj.data.vertices), before)

    def test_a_finer_mesh_keeps_its_shape_keys(self) -> None:
        """Any mix of its shapes is what the coarse one in that mix becomes; what drives it, and what it drives, goes on."""
        body = self.shaped()
        mixed = ball("Mixed")
        mixed.data.vertices.foreach_set("co", (places(ball("Round")) + 0.5 * self.push(body)).ravel())
        view = self.canvas()
        for name in ("Body", "Mixed"):
            _ = self.do({"do": "detail", "how": "SUBDIVIDE", "on": name}, view=view)
        keys = body.data.shape_keys
        self.assertEqual([(block.name, block.relative_key.name, block.slider_max) for block in keys.key_blocks],
                         [("Basis", "Basis", 1.0), ("Bulge", "Basis", 2.0)])
        self.assertEqual(len(keys.key_blocks["Bulge"].points), len(body.data.vertices))
        self.drives(0.5)
        np.testing.assert_allclose(self.worn(body), places(mixed), atol=1e-5)
        self.drives(0.0)
        _ = hand.undo()
        _ = hand.undo()
        self.drives(0.5)
        with self.assertRaisesRegex(ValueError, "SUBDIVIDE keeps them"):
            _ = self.do({"do": "detail", "how": "REMESH", "on": "Body"}, view=view)

    def test_clothes_follow_a_body_that_is_put_back(self) -> None:
        """The shapes of clothes are driven by those of the body: they still are after ``undo``, after a step that failed, and in the saved file."""
        _ = self.shaped()
        view = self.canvas()
        push = {"do": "move", "on": "Body", "from": [200, 200], "to": [206, 200], "width": 80}
        _ = self.do(push, view=view)
        self.drives(0.5)
        _ = hand.undo()
        self.drives(0.25)
        with self.assertRaises(ValueError):
            _ = self.do([push, {"do": "move", "on": "Body", "from": [1, 1], "to": [6, 1], "width": 2}], view=view)
        self.drives(0.5)
        with tempfile.TemporaryDirectory() as folder:
            file = str(Path(folder) / "figure.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=file)
            _ = bpy.ops.wm.open_mainfile(filepath=file)
        self.drives(0.25)

    @staticmethod
    def push(obj: bpy.types.Object) -> Any:
        """How far the shape of :meth:`shaped` moves each vertex."""
        base = np.array([point.co[:] for point in obj.data.shape_keys.key_blocks["Basis"].points])
        return np.where(base[:, 2:] > 0.0, 0.4, 0.0) * base

    def shaped(self) -> bpy.types.Object:
        """A body whose shape a property of its keys drives, and a coat that takes its own from the body."""
        body, coat = ball("Body"), ball("Coat", radius=1.1)
        for obj in (body, coat):
            _ = obj.shape_key_add(name="Basis")
            bulge = obj.shape_key_add(name="Bulge")
            bulge.points.foreach_set("co", (places(obj) + self.push(obj)).ravel())
            bulge.slider_max = 2.0
        coat.hide_set(True)
        keys = cast(Any, body.data.shape_keys)
        keys["lifted"] = 0.0
        for obj, path in ((body, '["lifted"]'), (coat, 'key_blocks["Bulge"].value')):
            driver = obj.data.shape_keys.driver_add('key_blocks["Bulge"].value').driver
            driver.type = 'SUM'
            target = driver.variables.new().targets[0]
            target.id_type = 'KEY'
            target.id, target.data_path = keys, path
        self.drives(0.5)
        return body

    def drives(self, value: float) -> None:
        """The property still sets the shape of both."""
        keys = cast(Any, bpy.data.objects["Body"].data.shape_keys)
        keys["lifted"] = value
        keys.update_tag()
        bpy.context.view_layer.update()
        for name in ("Body", "Coat"):
            curve = bpy.data.objects[name].data.shape_keys.animation_data.drivers[0]
            self.assertEqual(curve.driver.variables[0].targets[0].id, keys, name)
            self.assertAlmostEqual(bpy.data.objects[name].data.shape_keys.key_blocks["Bulge"].value, value, delta=1e-6, msg=name)

    @staticmethod
    def worn(obj: bpy.types.Object) -> Any:
        """Where the vertices are in the present mix of the shapes."""
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return np.array([vert.co[:] for vert in mesh.vertices])


class Making(Case):
    def test_half_of_a_form_gets_its_other_half(self) -> None:
        """Drawn up to the middle, or a little over it, as one draws the loop of a bow; one that lies across it is whole already."""
        for start, sides in ((230, 2), (200, 2), (196, 2), (120, 1)):
            for profile in ("ROUND", "FLAT"):
                with self.subTest(start=start, profile=profile):
                    outline = [[start, 190], [260, 150], [300, 170], [300, 240], [260, 260], [start, 210]]
                    _ = self.do({"do": "form", "outline": outline, "profile": profile, "smooth": False, "name": "Loop", "mirror": "X"}, view=self.canvas())
                    across = [corner[0] for corner in bpy.data.objects["Loop"].bound_box]
                    low = min(across) + bpy.data.objects["Loop"].location.x
                    self.assertAlmostEqual(low, -1.0 if sides == 2 else -0.8, delta=0.06)
                    _ = hand.undo()

    def test_the_rim_of_a_plate_is_even_all_round(self) -> None:
        """A bevel that runs along the outline, not one that is cut out of a grid: it is what a shine shows."""
        view = self.canvas()
        turns = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        for width, height in ((120, 120), (150, 60)):
            with self.subTest(width=width, height=height):
                outline = np.column_stack([200 + width * np.cos(turns), 200 + height * np.sin(turns)])
                _ = self.do({"do": "form", "outline": outline.tolist(), "thick": 20, "profile": "FLAT", "rim": 12, "name": "Plate"}, view=view)
                plate = bpy.data.objects["Plate"]
                pixel = 4.0 / SIZE
                tilts = []
                for turn in np.linspace(0.0, 2.0 * math.pi, 200, endpoint=False):
                    inward = -np.array((math.cos(turn) / width, math.sin(turn) / height))
                    at = np.array((width * math.cos(turn), height * math.sin(turn))) + 5.0 * inward / np.linalg.norm(inward)
                    hit, _place, normal, _face = plate.ray_cast(plate.matrix_world.inverted() @ Vector((at[0] * pixel, -5.0, -at[1] * pixel)), Vector((0.0, 1.0, 0.0)))
                    self.assertTrue(hit)
                    tilts.append(math.degrees(math.acos(min(-normal.y, 1.0))))
                self.assertGreater(float(np.median(tilts)), 15.0)
                self.assertLess(float(np.std(tilts)), 5.0)
                _ = hand.undo()

    def test_a_form_that_is_small_in_the_picture_is_whole(self) -> None:
        """A sill or a stone of a ruin far off is a few pixels wide, or half a pixel: it has the form it has when it is drawn large."""
        view = self.canvas()  # a pixel is 0.01
        for profile in ("ROUND", "FLAT"):
            for wide, high in ((40.0, 20.0), (5.0, 3.0), (30.0, 0.8), (0.5, 0.4)):
                with self.subTest(profile=profile, wide=wide, high=high):
                    outline = [[200 + x * wide, 200 + y * high] for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
                    _ = self.do({"do": "form", "outline": outline, "smooth": False, "profile": profile, "rim": 0.2 * high, "thick": high, "name": "Stone"}, view=view)
                    stone = bpy.data.objects["Stone"]
                    np.testing.assert_allclose(np.array(stone.dimensions[:]), (0.01 * wide, 0.01 * high, 0.01 * high), rtol=0.1)
                    self.assertTrue(12 <= len(stone.data.polygons) < 12_000, len(stone.data.polygons))
                    _ = hand.undo()
        for wide in (3.0, 0.8, 0.3):  # a rib that runs aslant, 60 long
            with self.subTest(aslant=wide):
                along, across = np.array((math.cos(0.7), math.sin(0.7))), np.array((-math.sin(0.7), math.cos(0.7)))
                outline = [(200 + 60 * a * along + wide * b * across).tolist() for a, b in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
                _ = self.do({"do": "form", "outline": outline, "smooth": False, "profile": "FLAT", "rim": 0.1 * wide, "thick": wide, "name": "Rib"}, view=view)
                spots = (places(bpy.data.objects["Rib"]) * 100.0)[:, [0, 2]] * (1.0, -1.0)
                np.testing.assert_allclose([np.ptp(spots @ along), np.ptp(spots @ across)], [60.0, wide], rtol=0.02)
                shown_ = sum(face.area * max(-face.normal.y, 0.0) for face in bpy.data.objects["Rib"].data.polygons) * 1e4
                self.assertAlmostEqual(shown_ / (60.0 * wide), 1.0, delta=0.03)  # and no notches in it
                _ = hand.undo()
        with self.assertRaisesRegex(ValueError, "under 0.05 pixels across"):
            _ = self.do({"do": "form", "outline": [[100, 100], [200, 100], [200, 100.01]], "name": "Hair"}, view=view)

    def test_the_step_that_fails_is_named(self) -> None:
        """Of a hundred forms in one call, which."""
        good = [[40, 40], [120, 40], [80, 110]]
        with self.assertRaisesRegex(ValueError, r"step 2 of 3 \(form 'Rib 7'\): .*; nothing was changed"):
            _ = self.do({"do": "form", "outline": good, "name": "Rib 6"}, {"do": "form", "outline": [[1, 1], [9, 1], [5, 1]], "name": "Rib 7"},
                        {"do": "form", "outline": good, "name": "Rib 8"}, view=self.canvas())
        self.assertEqual(len(_eyes.visible()), 0)

    def test_draw_follows_the_line(self) -> None:
        """A limb of 40 pixels, 0.4 m, along a vertical line of 200."""
        view = self.canvas()
        told = self.do({"do": "draw", "path": [[200, 100], [200, 300]], "width": 40, "ends": "FLAT", "name": "Limb"}, view=view)["steps"][0]
        self.assertEqual(told["made"], "Limb")
        obj = bpy.data.objects["Limb"]
        low, high = places(obj).min(axis=0), places(obj).max(axis=0)
        np.testing.assert_allclose(high - low, (0.4, 0.4, 2.0), atol=0.03)
        np.testing.assert_allclose(0.5 * (high + low), (0.0, 0.0, 0.0), atol=0.02)
        uv = np.empty(2 * len(obj.data.loops), dtype=np.float32)
        obj.data.uv_layers[0].uv.foreach_get("vector", uv)
        self.assertGreaterEqual(float(uv.min()), 0.0)
        self.assertLessEqual(float(uv.max()), 1.0)

    def closed(self, name: str) -> None:
        """Nothing open, and the faces look outwards."""
        import bmesh
        graph = bmesh.new()
        graph.from_mesh(bpy.data.objects[name].data)
        open_ = [edge for edge in graph.edges if len(edge.link_faces) != 2]
        volume = graph.calc_volume(signed=True)
        graph.free()
        self.assertEqual(len(open_), 0, name)
        self.assertGreater(volume, 0.0, name)

    def test_solids_are_closed_and_face_out(self) -> None:
        view = self.canvas()
        square = [[120, 120], [280, 120], [280, 280], [120, 280]]
        _ = self.do(
            {"do": "draw", "path": [[60, 100], [100, 200], [60, 300]], "width": [20, 40, 6], "name": "Round"},
            {"do": "draw", "path": [[60, 100], [100, 200], [60, 300]], "width": [20, 40, 2], "section": "LOCK", "ends": ["ROUND", "POINT"], "name": "Lock"},
            {"do": "draw", "path": [[60, 100], [100, 200], [60, 300]], "width": 30, "section": "FLAT", "ends": "FLAT", "name": "Strap"},
            {"do": "draw", "path": [[60, 100], [100, 200], [60, 300]], "width": [30, 2], "section": "BLADE", "ends": ["FLAT", "POINT"], "name": "Blade"},
            {"do": "form", "outline": square, "name": "Pillow"},
            {"do": "form", "outline": square, "profile": "FLAT", "thick": 20, "name": "Plate", "smooth": False},
            {"do": "surface", "op": "RELAX", "on": "Pillow"},
            {"do": "revolve", "profile": [[200, 100], [260, 160], [230, 300], [200, 300]], "name": "Vase"},
            *({"do": "add", "kind": kind, "at": [200, 200], "size": 80, "name": kind.title()} for kind in ("BALL", "BOX", "CYLINDER", "CONE", "RING")),
            view=view)
        for name in ("Round", "Lock", "Strap", "Blade", "Pillow", "Plate", "Vase", "Ball", "Box", "Cylinder", "Cone", "Ring"):
            with self.subTest(name=name):
                self.closed(name)

    def test_block_matches_both_outlines(self) -> None:
        """An egg 2 m wide, 1 m deep and 2.4 m high, by its outlines from the front and the right."""
        def oval(wide: float, high: float, x: float = 200.0) -> list[list[float]]:
            return [[x + wide * math.cos(t), 200 + high * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 32, endpoint=False)]

        for name, side_from, at in (("Right", "right", 0.2), ("Left", "left", -0.2)):
            front, side = self.canvas(), self.canvas(view=side_from)
            _ = self.do({"do": "block", "outline": oval(100, 120), "side": oval(50, 120, 220.0), "side_view": side, "name": name}, view=front)
            low, high = places(bpy.data.objects[name]).min(axis=0), places(bpy.data.objects[name]).max(axis=0)
            np.testing.assert_allclose(high - low, (2.0, 1.0, 2.4), atol=0.05)
            np.testing.assert_allclose(0.5 * (high + low), (0.0, at, 0.0), atol=0.02)
            self.closed(name)
        # Half of it, from the middle to the middle and with or without the way back along it, mirrored: the whole.
        half = [[200 + 100 * math.sin(t), 200 - 120 * math.cos(t)] for t in np.linspace(0, math.pi, 16)]
        for name, outline in (("Half", half), ("Closed", [*half, [200.0, 250.0], [200.0, 150.0]]), ("Back", half[::-1])):
            front, side = self.canvas(), self.canvas(view="right")
            _ = self.do({"do": "block", "outline": outline, "side": oval(50, 120), "side_view": side, "mirror": "X", "name": name}, view=front)
            low, high = places(bpy.data.objects[name]).min(axis=0), places(bpy.data.objects[name]).max(axis=0)
            np.testing.assert_allclose((*low, *high), (-1.0, -0.5, -1.2, 1.0, 0.5, 1.2), atol=0.05)
            self.closed(name)
        with self.assertRaisesRegex(ValueError, "square to each other"):
            _ = self.do({"do": "block", "outline": oval(100, 120), "side": oval(50, 120), "side_view": self.canvas(view="back")}, view=self.canvas())

    def test_block_from_above(self) -> None:
        """A foot: its sole from the top, its side from the right; what runs up in the one runs across in the other."""
        side = self.canvas(view="right")
        top = self.canvas(view="top")
        # 2 m long from y -1.5 to 0.5, 0.8 m wide; 0.6 m high at the heel, 0.2 m at the toe.
        sole = [[160, 350], [160, 150], [240, 150], [240, 350]]
        shape = [[50, 200], [250, 200], [250, 140], [50, 180]]
        _ = self.do({"do": "block", "outline": sole, "side": shape, "side_view": side, "smooth": False, "square": 1, "name": "Foot"}, view=top)
        here = places(bpy.data.objects["Foot"])
        np.testing.assert_allclose(here.min(axis=0), (-0.4, -1.5, 0.0), atol=0.03)
        np.testing.assert_allclose(here.max(axis=0)[:2], (0.4, 0.5), atol=0.03)
        self.assertGreater(float(here[here[:, 1] > 0.2][:, 2].max()), 0.5)
        self.assertLess(float(here[here[:, 1] < -1.2][:, 2].max()), 0.32)

    def test_turned_forms_go_round_what_is_there(self) -> None:
        """Not round its front: a belt and a wider ring on a ball behind the view's middle share its axis."""
        _ = ball(at=(0.0, 3.0, 0.0), radius=0.8)
        view = self.canvas()
        for name, x in (("Belt", 285), ("Ring", 310)):
            _ = self.do({"do": "revolve", "profile": [[x, 190], [x, 210]], "axis": [[200, 100], [200, 300]], "close": False, "name": name}, view=view)
            found = places(bpy.data.objects[name])
            np.testing.assert_allclose(0.5 * (found.min(axis=0) + found.max(axis=0)), (0.0, 3.0, 0.0), atol=0.02)

    def test_a_long_thin_turned_form_is_as_thick_as_drawn(self) -> None:
        """A pole with a point: the soft line past the short step at its point does not swing out over the long one."""
        _ = self.do({"do": "revolve", "profile": [[200, 380], [203, 373], [203.4, 100], [203.4, 20]], "axis": [[200, 20], [200, 380]], "name": "Pole"}, view=self.canvas())
        spots = places(bpy.data.objects["Pole"])
        self.assertLess(float(np.linalg.norm(spots[:, :2], axis=1).max()), 0.034 * 1.15)
        self.closed("Pole")

    def test_a_sleeve_hangs(self) -> None:
        """What is under a limb falls straight down, the farther from where it is held the more; a skirt has no under side."""
        view = self.canvas()
        for name, hang, turned in (("Plain", 0, False), ("Sleeve", 50, False), ("Skirt", 50, True)):
            profile = [[100, 180], [200, 160], [300, 150]]
            axis = [[100, 200], [300, 200]]
            if turned:
                profile, axis = [[y, x] for x, y in profile], [[y, x] for x, y in axis]
            _ = self.do({"do": "revolve", "profile": profile, "axis": axis, "close": False, "smooth": False, "sides": 32, "hang": hang, "name": name}, view=view)
        found = {name: hand._eyes.held(view).view.project(places(bpy.data.objects[name]))[0] for name in ("Plain", "Sleeve", "Skirt")}
        plain, sleeve = found["Plain"], found["Sleeve"]
        end, start = plain[:, 0] > 299, plain[:, 0] < 101
        top, low = end & (plain[:, 1] < 151), end & (plain[:, 1] > 249)
        fell = sleeve - plain
        np.testing.assert_allclose(fell[start], 0.0, atol=0.1)
        np.testing.assert_allclose(fell[top], 0.0, atol=0.5)
        np.testing.assert_allclose(fell[low], [[0.0, 50.0]] * int(low.sum()), atol=1.5)
        half = np.abs(plain[:, 0] - 200.0) < 1.0
        self.assertLess(float(fell[half, 1].max()), 25.0)
        self.assertGreater(float(fell[half, 1].max()), 10.0)
        self.assertAlmostEqual(float(np.ptp(found["Skirt"][:, 1])), 200.0, delta=1.0)  # it goes straight down as it is

    def test_a_pleated_skirt(self) -> None:
        """As many folds as asked for, none at the waist and as deep as asked at the hem."""
        _ = self.do({"do": "revolve", "profile": [[240, 120], [270, 200], [300, 280]], "axis": [[200, 100], [200, 300]],
                     "pleats": 12, "fold": 20, "smooth": False, "name": "Skirt"}, view=self.canvas())
        spots = places(bpy.data.objects["Skirt"])
        away = np.linalg.norm(spots[:, :2], axis=1)
        waist, hem = spots[:, 2] > 0.79, spots[:, 2] < -0.79
        np.testing.assert_allclose(away[waist], 0.4, atol=0.01)
        self.assertAlmostEqual(float(away[hem].max()), 1.0, delta=0.01)
        self.assertAlmostEqual(float(away[hem].min()), 0.8, delta=0.01)
        ring = away[hem][np.argsort(np.arctan2(spots[hem, 1], spots[hem, 0]))]
        self.assertEqual(int(((ring > np.roll(ring, 1)) & (ring > np.roll(ring, -1))).sum()), 12)
        self.assertEqual(max(len(face.vertices) for face in bpy.data.objects["Skirt"].data.polygons), 4)  # no lid under it

    def test_a_skirt_cut_in_petals(self) -> None:
        """Its end comes to as many points as asked for, one of them before the viewer, and its edge is one row of faces however deep the cut."""
        skirt = {"do": "revolve", "profile": [[240, 120], [270, 200], [300, 280]], "axis": [[200, 100], [200, 300]], "sides": 120, "smooth": False,
                 "petals": 6, "cut": 60, "name": "Skirt"}
        for options, before in (({}, True), ({"shift": 0.5}, False), ({"pleats": 12, "fold": 10}, True)):
            with self.subTest(**options):
                _ = self.do({**skirt, **options}, view=self.canvas())
                obj = bpy.data.objects["Skirt"]
                spots = places(obj)
                used = np.zeros(len(obj.data.edges), dtype=int)
                for face in obj.data.polygons:
                    np.add.at(used, [obj.data.loops[k].edge_index for k in face.loop_indices], 1)
                open_ = np.array([edge.vertices[:] for edge in obj.data.edges])[used == 1]
                edge = np.unique(open_[spots[open_].mean(axis=1)[:, 2] < 0.6])
                ring = spots[edge][np.argsort(np.arctan2(spots[edge, 1], spots[edge, 0]))]
                low = (ring[:, 2] < np.roll(ring[:, 2], 1)) & (ring[:, 2] < np.roll(ring[:, 2], -1))
                self.assertEqual(int(low.sum()), 6)
                self.assertAlmostEqual(float(ring[low, 2].mean()), -0.8, delta=0.01)
                self.assertAlmostEqual(float(ring[:, 2].max()), -0.8 + 0.6 * 1.6 / np.hypot(0.6, 1.6), delta=0.04)  # as deep as asked, along the cloth
                front = ring[np.argmin(np.abs(np.arctan2(ring[:, 0], -ring[:, 1])))]
                self.assertEqual(bool(front[2] < -0.7), before)
                self.assertEqual(len(edge), 120)
                _ = hand.undo()
        for wrong in ({"petals": 1}, {"cut": 400}):
            with self.assertRaises(ValueError):
                _ = self.do({**skirt, **wrong}, view=self.canvas())

    def test_finished_cloth_laid_in_folds(self) -> None:
        """A smooth skirt comes to what ``revolve`` makes with pleats at once, but what was cut and painted on it is as it was, and its trim lies on its edge."""
        view = self.canvas()
        cone = {"do": "revolve", "profile": [[240, 120], [300, 280]], "axis": [[200, 100], [200, 300]], "smooth": False, "sides": 360, "close": False}
        folds = {"pleats": 9, "fold": 24, "vary": 0.6, "seed": 3}

        def hem(name: str) -> tuple[Any, Any]:
            spots = places(bpy.data.objects[name])
            ring = spots[spots[:, 2] < spots[:, 2].min() + 1e-4]
            turn = np.arctan2(ring[:, 1], ring[:, 0])
            order = np.argsort(turn)
            return turn[order], np.linalg.norm(ring[order, :2], axis=1)

        _ = self.do({**cone, **folds, "name": "Sewn"}, view=view)
        sewn = hem("Sewn")
        _ = self.do({"do": "remove", "on": "Sewn"}, view=view)
        _ = self.do({**cone, "name": "Laid"}, {"do": "trim", "path": [[300, 280]], "on": "Laid", "width": 4, "name": "Hem"},
                    {"do": "paint", "path": [[140, 200], [260, 200]], "on": "Laid", "width": 8, "colour": "#ff0000"}, view=view)
        laid = bpy.data.objects["Laid"]
        image = next(node.image for slot in laid.material_slots for node in slot.material.node_tree.nodes if node.type == 'TEX_IMAGE' and node.image)
        paint = np.array(image.pixels[:])
        told = self.do({"do": "pleat", "on": "Laid", "axis": cone["axis"], **folds}, view=view)["steps"][0]
        self.assertEqual((told["with"], told["folds"]), (["Hem"], 9.0))
        self.assertTrue(np.array_equal(paint, np.array(image.pixels[:])))
        turn, reach = hem("Laid")
        self.assertGreater(float(np.ptp(reach)), 0.2)
        self.assertLess(float(np.abs(reach - np.interp(turn, *sewn, period=2.0 * np.pi)).max()), 0.02)
        cloth = places(laid)
        self.assertLess(max(float(np.linalg.norm(cloth - spot, axis=1).min()) for spot in places(bpy.data.objects["Hem"])[::7]), 0.05)

    def test_what_cannot_be_laid_in_folds(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[240, 120], [300, 280]], "axis": [[200, 100], [200, 300]], "smooth": False, "sides": 12, "close": False, "name": "Coarse"}, view=view)
        told = self.do({"do": "pleat", "on": "Coarse"}, view=view)
        self.assertTrue(any("detail" in note for note in told["notes"]), told["notes"])
        for wrong in ({"axis": [[200, 100], [200, 100]]}, {"pleats": 1}, {"with": "Coarse"}):
            with self.assertRaises(ValueError):
                _ = self.do({"do": "pleat", "on": "Coarse", **wrong}, view=view)

    def test_uneven_pleats(self) -> None:
        """As many as asked for, but no two alike; and without ``vary`` just as they were."""
        made = {}
        for name, options in (("Even", {}), ("Zero", {"vary": 0, "seed": 5}), ("Uneven", {"vary": 0.8, "seed": 2}), ("Again", {"vary": 0.8, "seed": 2}), ("Other", {"vary": 0.8, "seed": 3})):
            _ = self.do({"do": "revolve", "profile": [[240, 120], [270, 200], [300, 280]], "axis": [[200, 100], [200, 300]], "sides": 240,
                         "pleats": 10, "fold": 20, "smooth": False, "name": name, **options}, view=self.canvas())
            made[name] = places(bpy.data.objects[name])
            _ = hand.undo()  # or the next would go round this one
        np.testing.assert_array_equal(made["Even"], made["Zero"])
        np.testing.assert_array_equal(made["Uneven"], made["Again"])
        self.assertGreater(float(np.abs(made["Uneven"] - made["Other"]).max()), 0.02)
        found = {}
        for name in ("Even", "Uneven"):
            hem = made[name][made[name][:, 2] < -0.79]
            turn = np.arctan2(hem[:, 1], hem[:, 0])
            order = np.argsort(turn)
            ring, turn = np.linalg.norm(hem[:, :2], axis=1)[order], turn[order]
            valleys = (ring < np.roll(ring, 1) - 1e-6) & (ring < np.roll(ring, -1) - 1e-6)
            self.assertEqual(int(valleys.sum()), 10)
            self.assertAlmostEqual(float(ring.max()), 1.0, delta=0.01)
            self.assertGreater(float(ring.min()), 0.79)
            found[name] = float(np.ptp(np.diff(turn[valleys]))), float(np.ptp(ring[valleys]))
        for even, uneven in zip(found["Even"], found["Uneven"], strict=True):
            self.assertLess(even, 0.03)
            self.assertGreater(uneven, 0.05)

    def test_what_is_named_is_not_hidden(self) -> None:
        """A line laid onto a named thing follows it where something else is in front."""
        _ = ball("Skull")
        _ = ball("Cap", at=(0.0, -0.5, 0.6), radius=0.7)
        _ = self.do({"do": "draw", "path": [[200, 130], [200, 270]], "width": 6, "onto": "Skull", "lift": 0, "name": "Lock"}, view=self.canvas())
        away = np.linalg.norm(places(bpy.data.objects["Lock"]), axis=1)
        self.assertLess(float(np.abs(away - 1.0).max()), 0.06)

    def test_a_ribbon_faces_the_viewer(self) -> None:
        view = self.canvas()
        for way in ([[60, 100], [60, 300]], [[300, 300], [100, 200]]):
            _ = self.do({"do": "draw", "path": way, "width": 30, "section": "RIBBON", "name": "Ribbon"}, view=view)
            obj = bpy.context.object
            for face in obj.data.polygons:
                self.assertLess(face.normal.y, -0.9)

    def test_form_fills_its_outline(self) -> None:
        view = self.canvas()
        outline = [[200 + 100 * math.cos(t), 200 + 60 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
        _ = self.do({"do": "form", "outline": outline, "thick": 80, "name": "Egg"}, view=view)
        box = np.ptp(places(bpy.data.objects["Egg"]), axis=0)
        np.testing.assert_allclose(box, (2.0, 0.8, 1.2), atol=0.06)

    def test_add_rests_on_what_shows(self) -> None:
        _ = plane()
        view = str(hand.look(view="az0el30", at=(0, 0, 0), across=6.0, size=SIZE)["view"])
        _ = self.do({"do": "add", "kind": "BOX", "at": [250, 220], "metres": 1.0, "rest": True, "name": "Crate"}, view=view)
        self.assertAlmostEqual(float(places(bpy.data.objects["Crate"])[:, 2].min()), 0.0, places=3)

    def test_mirror_makes_both_sides(self) -> None:
        obj = ball("Head")
        _ = obj
        view = self.canvas()
        _ = self.do({"do": "draw", "path": [[260, 130], [320, 60]], "width": [30, 4], "name": "Horn", "mirror": "X", "onto": "Head"}, view=view)
        horn = places(bpy.data.objects["Horn"])
        self.assertAlmostEqual(float(horn[:, 0].max()), -float(horn[:, 0].min()), places=3)
        self.assertGreater(float(horn[:, 0].max()), 1.0)

    def test_mirror_leaves_no_hole_where_the_sides_differ(self) -> None:
        """Faces as small as the two sides differ: each is asked for itself, so none is forgotten between two others."""
        # The same patch of small faces on both sides, in eleven columns on the left and in seven on the right.
        sides = [np.concatenate([np.linspace(0.05, 0.49, 12), np.linspace(0.5, 0.521, many), np.linspace(0.54, 1.0, 10)]) for many in (12, 8)]
        across = np.concatenate([-sides[0][::-1], sides[1]])
        up = np.concatenate([np.linspace(-1.0, -0.02, 12), 0.003 * np.arange(8), np.linspace(0.04, 1.0, 12)])
        wide = len(across)
        mesh = bpy.data.meshes.new("Sheet")
        mesh.from_pydata([(x, 0.0, z) for z in up for x in across], [],
                         [(row * wide + k, row * wide + k + 1, (row + 1) * wide + k + 1, (row + 1) * wide + k) for row in range(len(up) - 1) for k in range(wide - 1)])
        obj = bpy.data.objects.new("Sheet", mesh)
        bpy.context.collection.objects.link(obj)
        view = self.canvas()
        for op, area in (("left", [[120, 170], [185, 170], [185, 230], [120, 230]]), ("right", [[215, 170], [280, 170], [280, 230], [215, 230]])):
            with self.subTest(side=op):
                _ = self.do({"do": "faces", "op": "COVER", "area": area, "through": True, "by": 2, "on": "Sheet", "name": op, "mirror": "X"}, view=view)
                graph = bmesh.new()
                graph.from_mesh(bpy.data.objects[op].data)
                rim = [np.array(vert.co) for vert in graph.verts if vert.is_boundary]
                graph.free()
                inside = [place for place in rim if 0.2 < abs(place[0]) < 0.75 and abs(place[2]) < 0.25]
                self.assertEqual(inside, [])

    def test_a_mirrored_cover_is_whole_where_the_sides_are_cut_otherwise(self) -> None:
        """Large faces on one side and small ones on the other: the cover ends at the outline on both."""
        across = np.concatenate([np.linspace(-1.0, 0.0, 9)[:-1], np.linspace(0.0, 1.0, 24)])
        up = np.linspace(-1.0, 1.0, 12)
        wide = len(across)
        mesh = bpy.data.meshes.new("Sheet")
        mesh.from_pydata([(x, 0.0, z) for z in up for x in across], [],
                         [(row * wide + k, row * wide + k + 1, (row + 1) * wide + k + 1, (row + 1) * wide + k) for row in range(len(up) - 1) for k in range(wide - 1)])
        bpy.context.collection.objects.link(bpy.data.objects.new("Sheet", mesh))
        view = self.canvas()
        for name, area in (("left", [[118, 150], [186, 166], [170, 262]]), ("right", [[282, 150], [214, 166], [230, 262]])):
            with self.subTest(drawn_on=name):
                _ = self.do({"do": "faces", "op": "COVER", "area": area, "through": True, "by": 2, "on": "Sheet", "name": name, "mirror": "X"}, view=view)
                faces = bpy.data.objects[name].data.polygons
                sides = [sum(face.area for face in faces if (face.center[0] < 0.0) == left) for left in (True, False)]
                self.assertGreater(min(sides), 0.05)
                self.assertAlmostEqual(sides[0] / sides[1], 1.0, delta=0.02)

    def test_a_cut_turns_no_face_over(self) -> None:
        """A point beside a cut goes onto it only where that leaves the faces round it as they lie: one turned over makes a trim turn over there."""
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[240, 120], [262, 180], [300, 280]], "axis": [[200, 100], [200, 300]], "sides": 144, "close": False, "name": "Cone"}, view=view)
        for seed in (71, 136, 156, 160, 165):
            chance = np.random.default_rng(seed)
            across = np.linspace(140, 260, int(chance.integers(12, 70)))
            down = 230 + chance.uniform(5, 25) * np.sin(across / (6 + 14 * chance.random()) + chance.random() * 6) + chance.uniform(-0.5, 0.5) * (across - 200)
            _ = self.do({"do": "faces", "op": "COVER", "on": "Cone", "area": [*np.column_stack([across, down]).tolist(), [250, 140], [150, 140]], "by": 0,
                         "through": bool(seed % 2), "name": "Cut"}, view=view)
            graph = bmesh.new()
            graph.from_mesh(bpy.data.objects["Cut"].data)
            graph.normal_update()
            turned = [edge.index for edge in graph.edges if len(edge.link_faces) == 2 and edge.link_faces[0].normal.dot(edge.link_faces[1].normal) < 0.0]
            graph.free()
            with self.subTest(seed=seed):
                self.assertEqual(turned, [])
            _ = self.do({"do": "remove", "on": "Cut"}, view=view)

    def test_a_cover_reaches_its_outline_everywhere(self) -> None:
        """What the outline only clips belongs to it too, and what shows of a thick sheet lies off its own faces: else its edge has notches."""
        across, up = np.linspace(-1.0, 1.0, 60), np.linspace(-1.0, 1.0, 50)
        mesh = bpy.data.meshes.new("Sheet")
        mesh.from_pydata([(x, -0.8 * z, z) for z in up for x in across], [],
                         [(row * 60 + k, row * 60 + k + 1, (row + 1) * 60 + k + 1, (row + 1) * 60 + k) for row in range(49) for k in range(59)])
        obj = bpy.data.objects.new("Sheet", mesh)
        bpy.context.collection.objects.link(obj)
        shell = cast(bpy.types.SolidifyModifier, obj.modifiers.new("Shell", 'SOLIDIFY'))
        shell.thickness, shell.offset = 0.08, 1.0
        area = np.array([[150.0, 132.0], [207.0, 120.0], [262.0, 231.0], [214.0, 279.0], [161.0, 214.0]])
        view = self.canvas()
        _ = self.do({"do": "faces", "op": "COVER", "area": area.tolist(), "by": 0, "on": "Sheet", "name": "Panel"}, view=view)
        graph = bmesh.new()
        graph.from_mesh(bpy.data.objects["Panel"].data)
        spots = _eyes.held(view).view.project(np.array([vert.co[:] for vert in graph.verts if vert.is_boundary]))[0]
        usual = float(np.median([edge.calc_length() for edge in graph.edges]))
        nearest = min(edge.calc_length() for vert in graph.verts if not vert.is_boundary for edge in vert.link_edges)
        self.assertGreater(nearest, 0.3 * usual)  # and no splinters beside it
        self.assertFalse([vert for vert in graph.verts if not vert.link_faces])
        graph.free()
        far = np.full(len(spots), np.inf)
        for a, b in zip(np.roll(area, 1, axis=0), area, strict=True):
            along = np.clip((spots - a) @ (b - a) / float((b - a) @ (b - a)), 0.0, 1.0)
            far = np.minimum(far, np.linalg.norm(spots - a - along[:, None] * (b - a), axis=1))
        self.assertLess(float(far.max()), 0.2)

    def test_poly_and_weld(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "poly", "points": [[100, 100], [200, 100], [200, 200], [100, 200]], "name": "Quad"}, view=view)
        obj = bpy.data.objects["Quad"]
        self.assertEqual((len(obj.data.vertices), len(obj.data.polygons)), (4, 1))
        _ = self.do({"do": "poly", "points": [[200, 100], [300, 100], [300, 200], [200, 200]], "on": "Quad"}, view=view)
        self.assertEqual((len(obj.data.vertices), len(obj.data.polygons)), (6, 2))

    def test_all_sides_of_a_form_look_out(self) -> None:
        """The rim of a plate too, or its shade is wrong there, and what asks for the inside of it gets the outside."""
        for profile in ("ROUND", "FLAT"):
            empty()
            _ = self.do({"do": "form", "profile": profile, "outline": [[100, 300], [110, 120], [180, 90], [300, 110], [310, 300]], "thick": 60, "name": "Plate"}, view=self.canvas())
            mesh = bpy.data.objects["Plate"].data
            ways = {(polygon.vertices[k - 1], polygon.vertices[k]) for polygon in mesh.polygons for k in range(len(polygon.vertices))}
            self.assertEqual(len(ways), sum(len(polygon.vertices) for polygon in mesh.polygons), profile)
            self.assertTrue(all((b, a) in ways for a, b in ways), profile)
            here = np.array([vertex.co[:] for vertex in mesh.vertices]) - np.mean([vertex.co[:] for vertex in mesh.vertices], axis=0)
            corners = np.array([[here[polygon.vertices[0]], here[polygon.vertices[k]], here[polygon.vertices[k + 1]]]
                                for polygon in mesh.polygons for k in range(1, len(polygon.vertices) - 1)])
            self.assertGreater(float(np.linalg.det(corners).sum()), 0.0, profile)

    def test_poly_makes_a_solid_round_points(self) -> None:
        view = self.canvas()  # 100 pixels are a metre
        corners = [[100, 150, 50], [300, 150, 50], [300, 150, -50], [100, 150, -50], [200, 150, 0]]
        _ = self.do({"do": "poly", "points": corners, "faces": "HULL", "foot": -1.0, "spread": 0.5, "name": "Rock"}, view=view)
        obj = bpy.data.objects["Rock"]
        graph = bmesh.new()
        graph.from_mesh(obj.data)
        self.assertEqual(len(graph.verts), 8)  # the four of its top and four at its foot: what lies between those is no corner
        self.assertTrue(all(edge.is_manifold for edge in graph.edges))
        self.assertTrue(2.0 * 1.5 < graph.calc_volume(signed=True) < 3.0 * 2.0 * 1.5, graph.calc_volume(signed=True))
        graph.free()
        here = places(obj)
        np.testing.assert_allclose((here[:, 2].min(), here[:, 2].max()), (-1.0, 0.5), atol=1e-5)
        self.assertGreater(np.ptp(here[here[:, 2] < 0.0, 0]), np.ptp(here[here[:, 2] > 0.0, 0]) + 0.5)
        faces = len(obj.data.polygons)
        _ = self.do({"do": "poly", "points": [[300, 150, 0], [350, 150, 0], [350, 200, 0], [320, 170, 60]], "faces": "HULL", "on": "Rock"}, view=view)
        self.assertEqual((len(obj.data.vertices), len(obj.data.polygons)), (12, faces + 4))  # one that touches it stays a solid of its own
        for step, wrong in (({"points": [[100, 100], [200, 100], [200, 200]], "faces": "HULL"}, "one plane"), ({"points": corners, "faces": "ROUND"}, "HULL"),
                            ({"points": corners, "faces": "HULL", "foot": 9.0}, "below"), ({"points": [[100, 100], [200, 100], [200, 200]], "foot": -1.0}, "HULL")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, wrong):
                _ = self.do({"do": "poly", **step}, view=view)

    def test_ridge_meets_its_skyline(self) -> None:
        ground = plane(size=60.0, cuts=200)
        told = hand.look(stand=(0, -20, 4), toward=(0, 0, 3), size=(640, 360))
        view = _eyes.held(told["view"]).view
        line = [[80, 190], [250, 120], [400, 150], [560, 190]]
        _ = self.do({"do": "ridge", "skyline": line, "away": 25, "rough": 0.0, "on": "Ground"}, view=told["view"])
        spots, _depths = view.project(places(ground))
        near = np.abs(spots[:, 0] - 250) < 4
        self.assertAlmostEqual(float(spots[near, 1].min()), 120.0, delta=8.0)

    def test_what_a_landscape_made_is_left_to_it(self) -> None:
        """It would be made anew at the landscape's next change, and the work on it lost."""
        ground = plane(size=60.0, cuts=20)
        view = self.canvas()
        home = bpy.data.collections.new("Landscape")
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.children.link(home)
        home.objects.link(ground)
        home["agent_landscape"] = {"name": "Landscape", "parts": [{"part": ground}]}
        before = places(ground)
        for step in ({"do": "sculpt", "path": [[180, 200], [220, 200]]}, {"do": "paint", "all": True, "colour": "#ff0000"},
                     {"do": "ridge", "skyline": [[80, 190], [250, 120]], "away": 5}):
            with self.subTest(step=step["do"]), self.assertRaisesRegex(ValueError, "part of a landscape"):
                _ = self.do({**step, "on": "Ground"}, view=view)
        np.testing.assert_array_equal(places(ground), before)
        ball()  # one's own thing beside it can be worked on
        _ = self.do({"do": "sculpt", "path": [[180, 200], [220, 200]], "on": "Ball"}, view=view)


class Faces(Case):
    def test_extrude_what_is_pointed_at(self) -> None:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        view = self.canvas()
        _ = self.do({"do": "faces", "op": "EXTRUDE", "at": [[200, 200]], "by": 50, "on": "Cube"}, view=view)
        obj = bpy.data.objects["Cube"]
        self.assertAlmostEqual(float(places(obj)[:, 1].min()), -1.0, places=2)
        self.assertEqual(len(obj.data.polygons), 10)

    def test_cover_and_separate(self) -> None:
        """A sheet laid over a band of a ball keeps its distance all round, and what is below stays."""
        obj = ball()
        view = self.canvas()  # 100 pixels to the metre
        before, count = places(obj), len(obj.data.polygons)
        band = [[80, 160], [320, 160], [320, 240], [80, 240]]
        told = self.do({"do": "faces", "op": "COVER", "area": band, "through": True, "by": 5, "on": "Ball", "name": "Belt", "colour": "#203060"},
                       view=view)
        self.assertIn("Belt", told["changed"])
        belt = bpy.data.objects["Belt"]
        away = np.linalg.norm(places(belt), axis=1)
        np.testing.assert_allclose(away, 1.05, atol=0.004)
        self.assertLess(float(places(belt)[:, 1].min()), -1.0)
        self.assertGreater(float(places(belt)[:, 1].max()), 1.0)
        np.testing.assert_array_equal(places(obj), before)
        self.assertEqual([entry.name for entry in belt.data.materials], ["Belt"])
        _ = hand.undo()
        self.assertNotIn("Belt", bpy.data.objects)

        _ = self.do({"do": "faces", "op": "SEPARATE", "area": band, "through": True, "on": "Ball", "name": "Middle"}, view=view)
        middle = bpy.data.objects["Middle"]
        self.assertEqual(len(middle.data.polygons) + len(obj.data.polygons), count)
        self.assertLess(float(np.abs(places(middle)[:, 2]).max()), 0.5)
        _ = hand.undo()
        np.testing.assert_array_equal(places(obj), before)

    def test_a_sheet_with_an_opening(self) -> None:
        """A coat is one sheet: what is left open is cut just where it is drawn, and only on the side turned to the viewer."""
        _ = ball()
        view = self.canvas()  # 100 pixels to the metre
        band = {"do": "faces", "op": "COVER", "area": [[80, 140], [320, 140], [320, 260], [80, 260]], "through": True, "by": 5, "on": "Ball"}
        front = [[180, 120], [220, 120], [240, 280], [160, 280]]
        slit = [[250, 180], [270, 180], [270, 220], [250, 220]]
        _ = self.do({**band, "name": "Whole"}, {**band, "open": front, "name": "Coat"}, {**band, "open": [front, slit], "mirror": "X", "name": "Slits"}, view=view)

        def shown(name: str, spot: Sequence[float], side: int) -> bool:
            """Whether the sheet is there at a pixel, before (-1) or behind (1) the middle."""
            obj = bpy.data.objects[name]
            hit, at, _normal, _index = obj.ray_cast(((spot[0] - 200) / 100, 2.0 * side, (200 - spot[1]) / 100), (0.0, -side, 0.0))
            return bool(hit) and at[1] * side > 0.0

        for name in ("Coat", "Slits"):
            for row in (150, 200, 250):
                edge = 220 + 20 * (row - 120) / 160
                self.assertFalse(shown(name, (200, row), -1), (name, row))
                self.assertFalse(shown(name, (edge - 1.0, row), -1), (name, row))
                self.assertTrue(shown(name, (edge + 1.0, row), -1), (name, row))
                self.assertTrue(shown(name, (200, row), 1), (name, row))
        for column in (260, 140):
            self.assertTrue(shown("Coat", (column, 200), -1))
            self.assertFalse(shown("Slits", (column, 200), -1))
            self.assertTrue(shown("Slits", (column, 200), 1))
        np.testing.assert_allclose(np.linalg.norm(places(bpy.data.objects["Coat"]), axis=1), 1.05, atol=0.006)
        for wrong, why in (({"open": [[1, 2], [3, 4]]}, "open"), ({"op": "INSET", "open": front}, "open goes with op COVER")):
            with self.subTest(why=why), self.assertRaisesRegex((TypeError, ValueError), why):
                _ = self.do({**band, **wrong}, view=view)

    def test_faces_go_from_a_thing_with_shape_keys(self) -> None:
        """What is left of a figure when its feet are taken out of its boots still has every expression."""
        obj = ball("Head", radius=1.0)
        _ = obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Smile")
        for index, vert in enumerate(obj.data.vertices):
            key.data[index].co = vert.co * 1.5
        view = self.canvas()
        before = len(obj.data.vertices)
        _ = self.do({"do": "faces", "op": "DELETE", "on": "Head", "area": [[50, 210], [350, 210], [350, 350], [50, 350]], "through": True}, view=view)
        obj = bpy.data.objects["Head"]
        self.assertLess(len(obj.data.vertices), 0.7 * before)
        keys = obj.data.shape_keys.key_blocks
        self.assertEqual([entry.name for entry in keys], ["Basis", "Smile"])
        base, smile = (np.array([entry.co[:] for entry in keys[name].data]) for name in ("Basis", "Smile"))
        self.assertEqual(len(base), len(obj.data.vertices))
        self.assertLess(np.abs(smile - 1.5 * base).max(), 1e-5)
        with self.assertRaisesRegex(ValueError, "has shape keys"):
            _ = self.do({"do": "faces", "op": "EXTRUDE", "on": "Head", "at": [[200, 150]]}, view=view)
        _ = hand.undo()
        self.assertEqual(len(bpy.data.objects["Head"].data.vertices), before)
        self.assertEqual(len(bpy.data.objects["Head"].data.shape_keys.key_blocks["Smile"].data), before)

    def test_cover_ends_where_it_is_drawn(self) -> None:
        """A sheet over coarse faces has the drawn outline, here a circle, on both sides, and a texture of its own to itself."""
        _ = plane()
        view = hand.look(view="top", at=(0, 0, 0), across=4.0, size=SIZE)["view"]
        turn = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
        ring = np.column_stack([290 + 50 * np.cos(turn), 200 + 50 * np.sin(turn)])
        _ = self.do({"do": "faces", "op": "COVER", "area": ring.tolist(), "by": 2, "on": "Ground", "name": "Sheet", "colour": "#808080",
                     "mirror": "X"}, view=view)
        obj = bpy.data.objects["Sheet"]
        places = np.array([obj.matrix_world @ vertex.co for vertex in obj.data.vertices])
        away = np.hypot(np.abs(places[:, 0]) - 0.9, places[:, 1])
        self.assertLess(float(away.max()), 0.502)
        counts = np.bincount([loop.edge_index for loop in obj.data.loops])
        rim = np.array([key for k in np.flatnonzero(counts == 1).tolist() for key in obj.data.edges[k].vertices[:]], dtype=np.int64)
        self.assertGreater(float(away[rim].min()), 0.495)
        self.assertAlmostEqual(sum(polygon.area for polygon in obj.data.polygons), 2 * np.pi * 0.25, delta=0.02)
        _ = self.do({"do": "paint", "all": True, "colour": "#ff0000", "on": "Sheet"}, view=view)
        spots = np.empty(2 * len(obj.data.loops), dtype=np.float32)
        obj.data.uv_layers[0].uv.foreach_get("vector", spots)
        self.assertGreater(float(np.ptp(spots.reshape(-1, 2), axis=0).max()), 0.8)

    def test_a_tiny_edge_does_not_take_the_bevel_away(self) -> None:
        view = hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE)["view"]
        _ = self.do({"do": "add", "kind": "BOX", "metres": 2.0, "name": "Crate"},
                    {"do": "slice", "on": "Crate", "path": [[98, 104], [106, 96]], "keep": "RIGHT", "close": True}, view=view)
        told = self.do({"do": "edges", "on": "Crate", "op": "BEVEL", "sharp": 20, "by": 12, "pieces": 1}, view=view)
        self.assertIn("closed up", " ".join(told["notes"]))
        mesh = bpy.data.objects["Crate"].data
        self.assertAlmostEqual(min(vertex.co.x for vertex in mesh.vertices if abs(vertex.co.z) > 0.999), -0.88, delta=0.03)

    def test_joined_parts_share_a_texture(self) -> None:
        """Plain parts that become one object need one texture, not one each, and a stroke on one is on no other."""
        view = self.canvas()
        for k, (x, colour) in enumerate(((100, "#ff0000"), (200, "#ff0000"), (300, "#0000ff"))):
            _ = self.do({"do": "draw", "path": [[x, 100], [x, 300]], "width": 50, "name": f"Lock{k}", "colour": colour}, view=view)
        _ = self.do({"do": "merge", "op": "JOIN", "on": "Lock0", "with": ["Lock1", "Lock2"]}, view=view)
        obj = bpy.data.objects["Lock0"]
        self.assertEqual(len(obj.data.materials), 2)  # the two red ones are one
        before = len(bpy.data.images)
        _ = self.do({"do": "paint", "path": [[200, 180], [200, 220]], "width": 30, "hardness": 1, "colour": "#00ff00", "texture": 1024,
                     "on": "Lock0"}, view=view)
        self.assertEqual(len(bpy.data.images), before + 1)
        top = shown(hand.look(view=view, mode="FLAT", grid=False))
        for x, y, wanted in ((100, 200, (1, 0, 0)), (200, 200, (0, 1, 0)), (200, 120, (1, 0, 0)), (300, 200, (0, 0, 1))):
            np.testing.assert_allclose(top[y, x, :3], wanted, atol=0.03, err_msg=f"at {x}, {y}")

    def test_smoothing_works_on_a_fine_mesh_too(self) -> None:
        """The same stroke takes as much off a bump of a ball of 60,000 faces as off one of 4,000."""
        left: list[float] = []
        for levels in (1, 3):
            empty()
            obj = ball()
            with bpy.context.temp_override(object=obj, active_object=obj):
                bpy.ops.object.shade_smooth()
            obj.modifiers.new("S", 'SUBSURF').levels = levels
            view = self.canvas()
            _ = self.do({"do": "surface", "op": "APPLY", "on": "Ball"},
                        {"do": "sculpt", "brush": "DRAW", "path": [[200, 200]], "width": 30, "strength": 1}, view=view)
            was = float(-places(obj)[:, 1].min())
            _ = self.do({"do": "sculpt", "brush": "SMOOTH", "path": [[180, 200], [220, 200]], "width": 60, "strength": 1}, view=view)
            left.append((float(-places(obj)[:, 1].min()) - 1.0) / (was - 1.0))
        self.assertLess(max(left), 0.4)
        self.assertLess(abs(left[1] - left[0]), 0.25)

    def test_a_slice_says_when_it_took_most(self) -> None:
        _ = ball()
        view = self.canvas()
        notes = self.do({"do": "slice", "path": [[230, 80], [230, 320]], "keep": "LEFT", "on": "Ball"}, view=view)["notes"]
        self.assertIn("took away", " ".join(notes))
        self.assertEqual(self.do({"do": "slice", "path": [[180, 320], [180, 80]], "keep": "RIGHT", "on": "Ball"}, view=self.fresh())["notes"], [])

    def fresh(self) -> str:
        empty()
        _ = ball()
        return self.canvas()

    def test_edges_and_slice(self) -> None:
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        view = self.canvas()
        obj = bpy.data.objects["Cube"]
        _ = self.do({"do": "edges", "op": "BEVEL", "sharp": 30, "by": 10, "pieces": 2, "on": "Cube"}, view=view)
        self.assertGreater(len(obj.data.polygons), 40)
        _ = self.do({"do": "slice", "path": [[200, 10], [200, 390]], "keep": "LEFT", "close": True, "on": "Cube"}, view=view)
        across = places(obj)[:, 0]
        self.assertTrue(abs(float(across.max())) < 1e-3 or abs(float(across.min())) < 1e-3, (across.min(), across.max()))

    def test_whole_things(self) -> None:
        _ = ball("A"), ball("B", at=(0.8, 0, 0))
        view = self.canvas()
        obj = bpy.data.objects["A"]
        _ = self.do({"do": "merge", "op": "FUSE", "on": "A", "with": ["B"], "cell": 6}, view=view)
        self.assertNotIn("B", bpy.data.objects)
        self.assertAlmostEqual(float(places(obj)[:, 0].max()), 1.8, delta=0.06)
        told = self.do({"do": "surface", "op": "SUBSURF", "on": "A", "levels": 1}, {"do": "surface", "op": "APPLY", "on": "A"}, view=view)
        self.assertGreater(told["steps"][1]["faces"], told["steps"][0]["faces"])
        self.assertEqual(len(obj.modifiers), 0)

    def built(self, name: str, *blocks: tuple[tuple[float, float, float], tuple[float, float, float], float], hollow: float = 0.0) -> bpy.types.Object:
        """One object of blocks that stand in each other: where, how large and how far turned; ``hollow``: with room for a cube of this size in it."""
        graph = bmesh.new()
        for at, size, turned in blocks:
            _ = bmesh.ops.create_cube(graph, size=1.0, matrix=Matrix.Translation(at) @ Matrix.Rotation(turned, 4, 'Z') @ Matrix.Diagonal((*size, 1.0)))
        if hollow:
            inner = bmesh.ops.create_cube(graph, size=hollow)["verts"]
            bmesh.ops.reverse_faces(graph, faces=list({face for vertex in inner for face in vertex.link_faces}))
        mesh = bpy.data.meshes.new(name)
        graph.to_mesh(mesh)
        graph.free()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def room(self, name: str) -> float:
        """How much a closed mesh holds, each of its pieces by itself."""
        graph = bmesh.new()
        try:
            graph.from_mesh(bpy.data.objects[name].data)
            self.assertEqual(sum(len(edge.link_faces) != 2 for edge in graph.edges), 0)
            return float(graph.calc_volume(signed=True))
        finally:
            graph.free()

    def test_a_cut_goes_through_things_of_many_pieces(self) -> None:
        """A wall is stones that stand in each other: Blender's cut takes such a thing for one solid, and leaves it whole or empties it."""
        wall, stone, tool = ((0, 0, 0), (2, 2, 2), 0.0), ((0, -1, 0), (1.5, 0.5, 1.5), 0.05), ((0, 0, 0), (0.5, 8, 0.5), 0.0)
        aslant = 0.25 * 0.5 / math.cos(0.05)  # what a stone turned a little loses to the tool
        for what, blocks, tools, hollow, taken in (
                ("one", (wall,), (tool,), 0.0, 0.5),
                ("a stone in it", (wall, stone), (tool,), 0.0, 0.5 + aslant),
                ("and one beside", (wall, stone, ((3, 0, 0), (1, 1, 1), 0.0)), (tool,), 0.0, 0.5 + aslant),
                ("two tools in one", (wall,), (tool, ((0, 0.2, 0), (0.7, 7, 0.4), 0.0)), 0.0, 2.0 * (0.25 + 0.2 * 0.4)),
                ("hollow", (wall,), (tool,), 1.6, 0.5 - 1.6 * 0.25)):
            with self.subTest(what):
                empty()
                obj = self.built("Wall", *blocks, hollow=hollow)
                _ = self.built("Tool", *tools)
                view = self.canvas()
                whole = self.room("Wall")
                _ = self.do({"do": "merge", "op": "CUT", "on": "Wall", "with": ["Tool"]}, view=view)
                self.assertAlmostEqual(self.room("Wall"), whole - taken, delta=0.003)
                there, *_rest = bpy.context.scene.ray_cast(bpy.context.evaluated_depsgraph_get(), (0.013, -9.0, 0.017), (0.0, 1.0, 0.0))
                self.assertFalse(there)
                _ = hand.undo()
                self.assertAlmostEqual(self.room("Wall"), whole, delta=1e-4)
                if len(tools) == 1:
                    _ = self.do({"do": "merge", "op": "INTERSECT", "on": "Wall", "with": ["Tool"]}, view=view)
                    self.assertAlmostEqual(self.room("Wall"), taken, delta=0.003)
                self.assertEqual(obj.name, "Wall")

    def test_a_cut_leaves_no_face_without_a_material(self) -> None:
        red, blue, green = (bpy.data.materials.new(name) for name in ("Red", "Blue", "Green"))
        for own, tools, wanted in (((red, red, red), (), {"Red"}), ((red, blue, red), (), {"Red", "Blue"}), ((red, blue), (green,), {"Red", "Blue"})):
            with self.subTest(own=[entry.name for entry in own], tools=len(tools)):
                for obj in list(bpy.data.objects):
                    bpy.data.objects.remove(obj)
                wall = self.built("Wall", ((0, 0, 0), (2, 2, 2), 0.0))
                tool = self.built("Tool", ((0, 0, 0), (0.5, 8, 0.5), 0.0))
                for entry in own:
                    wall.data.materials.append(entry)
                for entry in tools:
                    tool.data.materials.append(entry)
                wall.data.polygons.foreach_set("material_index", np.arange(6) % len(own))
                _ = self.do({"do": "merge", "op": "CUT", "on": "Wall", "with": ["Tool"]}, view=self.canvas())
                self.assertEqual({getattr(wall.data.materials[face.material_index], "name", None) for face in wall.data.polygons}, wanted)


class Painting(Case):
    def test_mirrored_paint(self) -> None:
        """A stroke is on both sides, and one across the middle goes on once."""
        for into in ("TEXTURE", "VERTICES"):
            with self.subTest(into=into):
                empty()
                _ = ball()
                view = self.canvas()
                _ = self.do({"do": "paint", "all": True, "colour": "#ffffff", "into": into},
                            {"do": "paint", "path": [[250, 170], [260, 190]], "width": 24, "colour": "#ff0000"},
                            {"do": "paint", "area": [[180, 230], [220, 230], [220, 260], [180, 260]], "colour": "#000000", "opacity": 0.5},
                            on="Ball", mirror="X", view=view)
                pixels = shown(hand.look(view=view, mode="FLAT", grid=False))
                np.testing.assert_allclose(pixels[180, 255, :3], (1, 0, 0), atol=0.1)
                np.testing.assert_allclose(pixels[180, 145, :3], (1, 0, 0), atol=0.1)
                np.testing.assert_allclose(pixels[245, 200, :3], (0.5, 0.5, 0.5), atol=0.1)

    def test_widths_are_spread_along_the_path(self) -> None:
        _ = plane(cuts=1)
        view = self.canvas(view="top")
        _ = self.do({"do": "paint", "path": [[60, 200], [130, 200], [200, 200], [270, 200], [340, 200]], "width": [4, 60, 4], "hardness": 1,
                     "smooth": False, "colour": "#ff0000", "into": "TEXTURE"}, view=view)
        red = shown(hand.look(view=view, mode="FLAT", grid=False))
        high = [int((red[:, x, 1] < 0.4).sum()) for x in (70, 200, 330)]
        self.assertGreater(high[1], 45)
        self.assertLess(max(high[0], high[2]), 20)

    def test_a_width_for_each_pixel(self) -> None:
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "paint", "all": True, "colour": "#ffffff"},
                    {"do": "paint", "path": [[150, 200], [170, 200], [250, 200]], "width": [4, 40, 4], "hardness": 1.0, "colour": "#000000"}, on="Ball", view=view)
        dark = (shown(hand.look(view=view, mode="FLAT", grid=False))[..., :3].max(axis=2) < 0.2).sum(axis=0)
        self.assertGreater(int(dark[170]), 32)
        self.assertLess(int(dark[215]), 28)

    def colour_at(self, view: str, x: int, y: int) -> Any:
        return shown(hand.look(view=view, mode="FLAT", grid=False))[y, x, :3]

    def test_stroke_lands_on_its_pixels(self) -> None:
        for into in ("TEXTURE", "VERTICES"):
            with self.subTest(into=into):
                empty()
                obj = ball()
                if into == "VERTICES":
                    self.dense(obj)
                view = self.canvas()
                told = self.do({"do": "paint", "path": [[150, 200], [250, 200]], "width": 30, "colour": "#2060c0", "hardness": 1.0,
                                "into": into}, view=view)["steps"][0]
                self.assertEqual(told["into"], {"TEXTURE": "Ball_paint", "VERTICES": "Paint"}[into])
                np.testing.assert_allclose(self.colour_at(view, 200, 200), (0x20 / 255, 0x60 / 255, 0xc0 / 255), atol=0.03)
                self.assertGreater(float(np.abs(self.colour_at(view, 200, 240) - (0x20 / 255, 0x60 / 255, 0xc0 / 255)).max()), 0.2)

    def dense(self, obj: bpy.types.Object) -> None:
        modifier = obj.modifiers.new("S", 'SUBSURF')
        modifier.levels = 2
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.modifier_apply(modifier="S")

    def test_only_what_shows_is_painted(self) -> None:
        """The back of a ball keeps its colour under a stroke over the front, unless it is asked for."""
        _ = ball()
        view = self.canvas()
        back = str(hand.look(view="back", at=(0, 0, 0), across=4.0, size=SIZE)["view"])
        clean = self.colour_at(back, 200, 200)
        _ = self.do({"do": "paint", "path": [[200, 200]], "width": 60, "colour": "#ff0000", "hardness": 1.0}, view=view)
        np.testing.assert_allclose(self.colour_at(back, 200, 200), clean, atol=0.01)
        _ = self.do({"do": "paint", "path": [[200, 200]], "width": 60, "colour": "#ff0000", "hardness": 1.0, "through": True}, view=view)
        np.testing.assert_allclose(self.colour_at(back, 200, 200), (1.0, 0.0, 0.0), atol=0.03)

    def test_a_stroke_stays_on_the_part_it_runs_over(self) -> None:
        """Of one object, the ball in front is painted but not the one behind that the stroke's width reaches; a small part that lies
        wholly under the stroke is painted too."""
        near = {"x": 265, "y": 200}
        for spill in (False, True):
            with self.subTest(spill=spill):
                empty()
                _ = ball("Big"), ball("Front", at=(0.3, -2.5, 0), radius=0.5), ball("Bead", at=(0.84, -1.5, 0), radius=0.04)
                view = self.canvas()
                _ = self.do({"do": "merge", "op": "JOIN", "on": "Big", "with": ["Front", "Bead"]}, view=view)
                step = {"do": "paint", "path": [[near["x"], near["y"]]], "width": 60, "colour": "#ff0000", "hardness": 1.0, "on": "Big"}
                notes = self.do({**step, "spill": True} if spill else step, view=view)["notes"]
                red = shown(hand.look(view=view, mode="FLAT", grid=False))
                red = (red[..., 0] > 0.9) & (red[..., 1] < 0.2)
                self.assertTrue(red[200, 270] and red[200, 284])
                self.assertEqual(bool(red[190, 285]), spill)
                self.assertEqual(any("'spill'" in note for note in notes), not spill)

    def test_paint_only_on_what_faces_the_viewer(self) -> None:
        _ = ball()
        view = self.canvas()
        whole_ball = [[90, 90], [310, 90], [310, 310], [90, 310]]
        _ = self.do({"do": "paint", "area": whole_ball, "smooth": False, "colour": "#ff0000", "facing": 50}, view=view)
        row = shown(hand.look(view=view, mode="FLAT", grid=False))[200, :, 1]
        self.assertLess(float(row[200 + 50]), 0.05)  # 30 degrees round
        self.assertGreater(float(row[200 + 82]), 0.7)  # 55 degrees
        with self.assertRaisesRegex(ValueError, "turned away from you further than 'facing'"):
            _ = self.do({"do": "paint", "path": [[293, 190], [293, 210]], "width": 5, "colour": "#ff0000", "facing": 50}, view=view)
        for wrong in ({"all": True, "through": True}, {"path": [[200, 200]], "through": True}):
            with self.assertRaisesRegex(ValueError, "facing"):
                _ = self.do({"do": "paint", "colour": "#ff0000", "facing": 60, **wrong}, view=view)

    def test_all_that_is_turned_to_the_viewer(self) -> None:
        """'all' with 'facing' tones the walls that face the viewer, behind what stands before them too, and leaves the others."""
        for into in ("TEXTURE", "VERTICES"):
            for step in ({"do": "paint", "all": True, "colour": "#ff0000"}, {"do": "gradient", "start": [150, 200], "to": [250, 200], "colours": ["#ff0000", "#ff0000"]}):
                with self.subTest(into=into, step=step["do"]):
                    empty()
                    _ = ball("Post", at=(0.0, -3.0, 0.0), radius=0.4)
                    obj = ball()
                    _ = self.do({**step, "on": obj.name, "facing": 50, "into": into}, view=self.canvas())
                    bpy.data.objects.remove(bpy.data.objects["Post"])
                    green = {view: shown(hand.look(view=self.canvas(view=view), mode="FLAT", grid=False))[200, :, 1] for view in ("front", "back")}
                    self.assertLess(float(green["front"][200]), 0.05)  # behind the post
                    self.assertLess(float(green["front"][200 + 50]), 0.05)  # 30 degrees round
                    self.assertGreater(float(green["front"][200 + 82]), 0.7)  # 55 degrees
                    self.assertGreater(float(green["back"][120:280].min()), 0.7)

    def test_the_ink_line_is_no_part_of_the_surface(self) -> None:
        """An outline is a copy of a thing turned inside out: paint does not land on it, nothing grows on it, and copies come without it."""
        obj = ball()
        view = self.canvas()
        plain = self.do({"do": "paint", "area": [[150, 150], [250, 150], [250, 250], [150, 250]], "colour": "#ff0000", "facing": 60}, view=view)["steps"][0]
        _ = hand.undo()
        _ = self.do({"do": "toon", "on": obj.name}, view=view)
        inked = self.do({"do": "paint", "area": [[150, 150], [250, 150], [250, 250], [150, 250]], "colour": "#ff0000", "facing": 60}, view=view)["steps"][0]
        self.assertEqual(inked["texels"], plain["texels"])
        _ = self.do({"do": "add", "kind": "BALL", "at": [40, 40], "size": 8, "cells": 2, "name": "Bead"}, {"do": "toon", "on": "Bead"}, view=view)
        bead: Any = bpy.data.objects["Bead"].data
        told = self.do({"do": "coat", "what": "Bead", "on": obj.name, "count": 200, "size": 0.05, "name": "Beads"}, view=view)["steps"][0]
        self.assertEqual(told["faces"], len(bead.polygons) * told["copies"])
        beads: Any = bpy.data.objects["Beads"]
        far = np.linalg.norm(np.array([v.co[:] for v in beads.data.vertices]) + np.array(beads.location[:]), axis=1)
        self.assertGreater(float(far.min()), 0.98)

    def test_paint_drawn_out_is_told_of(self) -> None:
        """A fill of ground seen at a slant streaks from above: the answer says so. One of a ball seen from the front does not."""
        _ = plane()
        flat = str(hand.look(view="az0el8", at=(0, 0, 0), across=4.0, size=SIZE)["view"])
        fill = {"do": "paint", "area": [[100, 190], [300, 190], [300, 210], [100, 210]], "colour": "#ff0000"}
        self.assertIn("slant", " ".join(self.do(fill, view=flat)["notes"]))
        with self.assertRaisesRegex(ValueError, "facing"):
            _ = self.do({**fill, "facing": 60}, view=flat)
        self.assertEqual(self.do(fill, view=self.canvas(view="top"))["notes"], [])
        empty()
        _ = ball()
        self.assertEqual(self.do({"do": "paint", "area": [[90, 90], [310, 90], [310, 310], [90, 310]], "colour": "#ff0000"}, view=self.canvas())["notes"], [])

    def test_colour_from_a_pixel(self) -> None:
        _ = ball("A", at=(-0.8, 0, 0), radius=0.5), ball("B", at=(0.8, 0, 0), radius=0.5)
        view = self.canvas()
        _ = self.do({"do": "paint", "on": "A", "all": True, "colour": "#3366cc"},
                    {"do": "paint", "on": "B", "all": True, "colour": {"at": [120, 200]}}, view=view)
        np.testing.assert_allclose(self.colour_at(view, 280, 200), (0.2, 0.4, 0.8), atol=0.02)
        _ = self.do({"do": "gradient", "on": "B", "from": [240, 200], "to": [320, 200], "colours": [[0, "#ffffff"], [1, {"at": [120, 200]}]]}, view=view)
        np.testing.assert_allclose(self.colour_at(view, 322, 200), (0.2, 0.4, 0.8), atol=0.06)
        with self.assertRaisesRegex(ValueError, "nothing shows"):
            _ = self.do({"do": "paint", "on": "B", "all": True, "colour": {"at": [5, 5]}}, view=view)
        with self.assertRaisesRegex(ValueError, "'at'"):
            _ = self.do({"do": "paint", "on": "B", "all": True, "colour": {"pixel": [120, 200]}}, view=view)

    def test_area_and_gradient(self) -> None:
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "gradient", "from": [200, 110], "to": [200, 290], "colours": ["#ffffff", "#000000"], "on": "Ball"}, view=view)
        top, middle, low = (float(self.colour_at(view, 200, y).mean()) for y in (120, 200, 280))
        self.assertGreater(top, middle + 0.2)
        self.assertGreater(middle, low + 0.2)
        _ = self.do({"do": "paint", "area": [[180, 180], [220, 180], [220, 220], [180, 220]], "colour": "#00ff00"}, view=view)
        np.testing.assert_allclose(self.colour_at(view, 200, 200), (0.0, 1.0, 0.0), atol=0.03)
        self.assertLess(float(self.colour_at(view, 150, 200)[1]), 0.9)

    def test_a_gradient_in_an_area_goes_through_when_told(self) -> None:
        for through, back in ((None, False), (True, True), (False, False)):
            with self.subTest(through=through):
                obj = ball(f"Ball{through}")
                view = self.canvas()
                told = {} if through is None else {"through": through}
                _ = self.do({"do": "paint", "all": True, "colour": "#0000ff", "on": obj.name},
                            {"do": "gradient", "area": [[60, 150], [340, 150], [340, 250], [60, 250]], "from": [100, 200], "to": [300, 200],
                             "colours": ["#ff0000", "#ff0000"], "on": obj.name, **told}, view=view)
                self.assertGreater(self.colour_at(view, 200, 200)[0], 0.8)
                self.assertEqual(self.colour_at(self.canvas(view="back"), 200, 200)[0] > 0.8, back)
                bpy.data.objects.remove(obj)

    def test_another_things_material_is_left_alone(self) -> None:
        """Painting one of two things that share a material gives the painted one its own."""
        a, b = ball("A", at=(-1.0, 0, 0), radius=0.5), ball("B", at=(1.0, 0, 0), radius=0.5)
        shared = bpy.data.materials.new("Shared")
        a.data.materials.append(shared)
        b.data.materials.append(shared)
        view = self.canvas()
        clean = self.colour_at(view, 300, 200)
        _ = self.do({"do": "paint", "all": True, "colour": "#ff0000", "on": "A"}, view=view)
        np.testing.assert_allclose(self.colour_at(view, 100, 200), (1.0, 0.0, 0.0), atol=0.03)
        np.testing.assert_allclose(self.colour_at(view, 300, 200), clean, atol=0.01)

    def test_paint_is_saved_with_the_file(self) -> None:
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "paint", "all": True, "colour": "#ff0000", "into": "TEXTURE", "on": "Ball"}, view=view)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "painted.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=path)
            _ = bpy.ops.wm.open_mainfile(filepath=path)
            view = self.canvas()
            np.testing.assert_allclose(self.colour_at(view, 200, 200), (1.0, 0.0, 0.0), atol=0.03)
            # Painted again, the picture that the file already holds is saved anew.
            _ = self.do({"do": "paint", "path": [[200, 200]], "width": 60, "hardness": 1, "colour": "#0000ff", "on": "Ball"}, view=view)
            _ = bpy.ops.wm.save_as_mainfile(filepath=path)
            _ = bpy.ops.wm.open_mainfile(filepath=path)
            view = self.canvas()
            np.testing.assert_allclose(self.colour_at(view, 200, 200), (0.0, 0.0, 1.0), atol=0.03)
            np.testing.assert_allclose(self.colour_at(view, 200, 130), (1.0, 0.0, 0.0), atol=0.03)

    def test_a_file_that_is_painted_on_stays_as_it_is(self) -> None:
        obj = ball()
        with tempfile.TemporaryDirectory() as folder:
            path = image.write(Path(folder) / "skin.png", np.full((64, 64, 3), 0.5), origin="TOP")
            before = path.read_bytes()
            material = bpy.data.materials.new("Skin")
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(str(path))
            material.node_tree.links.new(node.outputs["Color"], material.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
            obj.data.materials.append(material)
            self.assertTrue(len(obj.data.uv_layers))
            told = self.do({"do": "paint", "all": True, "colour": "#ff0000", "on": "Ball"}, view=self.canvas())
            self.assertIn("stays as it is", " ".join(told["notes"]))
            blend = str(Path(folder) / "painted.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=blend)
            _ = bpy.ops.wm.open_mainfile(filepath=blend)
            np.testing.assert_allclose(self.colour_at(self.canvas(), 200, 200), (1.0, 0.0, 0.0), atol=0.03)
            self.assertEqual(path.read_bytes(), before)

    def test_dabs(self) -> None:
        """A scattered stroke is ragged: it leaves gaps, goes past its width, and is the same again for the same seed."""
        _ = plane()
        bpy.data.objects["Ground"].rotation_euler.x = np.pi / 2
        bpy.context.view_layer.update()
        view = self.canvas()
        stroke = {"do": "paint", "path": [[100, 200], [300, 200]], "width": 40, "hardness": 1, "colour": "#ff0000", "on": "Ground"}
        pictures = []
        for extra in ({}, {"dabs": 0.8, "seed": 3}, {"dabs": 0.8, "seed": 3}, {"dabs": 0.8, "seed": 4}):
            _ = self.do({**stroke, **extra}, view=view)
            pictures.append(shown(hand.look(view=view, mode="FLAT", grid=False))[..., 1] < 0.4)
            _ = hand.undo()
        plain, ragged, again, other = pictures
        self.assertFalse(plain[:170].any())
        self.assertTrue(ragged[:170].any())
        self.assertLess(ragged[185:215, 110:290].mean(), 0.98)
        np.testing.assert_array_equal(ragged, again)
        self.assertGreater((ragged != other).sum(), 100)


    def test_cut_faces_have_room_in_the_texture(self) -> None:
        """What cuts and bevels leave is painted like the rest: a spot on the cut is a spot, and nowhere else."""
        view = hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE)["view"]
        _ = self.do({"do": "add", "kind": "BOX", "metres": 2.0, "name": "Crate"},
                    {"do": "slice", "on": "Crate", "path": [[80, 180], [240, 80]], "keep": "RIGHT", "close": True},
                    {"do": "edges", "on": "Crate", "op": "BEVEL", "sharp": 20, "by": 6, "pieces": 1}, view=view)
        view = hand.look(view="az-90el40", at=(-0.6, 0, 0.6), across=3.0, size=SIZE)["view"]
        x, y = _eyes.held(view).view.project(np.array([[-0.6, 0.0, 0.75]]))[0][0]
        _ = self.do({"do": "paint", "all": True, "colour": "#ffffff", "on": "Crate"},
                    {"do": "paint", "path": [[float(x), float(y)]], "width": 40, "hardness": 1, "colour": "#ff0000", "on": "Crate"}, view=view)
        for other in ("az-90el40", "front", "back", "right", "top", "bottom"):
            seen = shown(hand.look("Crate", view=other, mode="FLAT", grid=False, at=(-0.6, 0, 0.6) if other.startswith("az") else (0, 0, 0),
                                   across=3.0, size=SIZE))
            red = (seen[..., 0] > 0.8) & (seen[..., 1] < 0.3)
            if other.startswith("az"):
                self.assertAlmostEqual(int(red.sum()), np.pi * 20 ** 2, delta=130)
                self.assertLess(red[:, :int(x) - 24].sum() + red[:, int(x) + 24:].sum(), 5)
            elif other in {"back", "right", "bottom"}:
                self.assertEqual(int(red.sum()), 0, other)

    def test_a_flat_face_is_painted_whole(self) -> None:
        """``where`` goes by how a face is shaded: the flat top of a box is all top, its sides are none of it."""
        view = hand.look(view="three_quarter", at=(0, 0, 0), across=3.0, size=SIZE)["view"]
        _ = self.do({"do": "add", "kind": "BOX", "metres": 1.4, "name": "Crate", "colour": "#000000"},
                    {"do": "paint", "all": True, "colour": "#ffffff", "where": "UP", "on": "Crate"}, view=view)
        seen = shown(hand.look(view=view, mode="FLAT", grid=False))[..., 0]
        sight = _eyes.held(view).view
        for place, wanted in (((0.6, -0.6, 0.7), 1.0), ((-0.6, 0.6, 0.7), 1.0), ((0.6, 0.6, 0.7), 1.0), ((0.0, 0.0, 0.7), 1.0),
                              ((0.0, -0.7, 0.6), 0.0)):
            x, y = sight.project(np.array([place]))[0][0]
            self.assertAlmostEqual(float(seen[int(y), int(x)]), wanted, delta=0.05, msg=str(place))

    def fused(self) -> str:
        """Two balls made one skin of thousands of faces, each with its own colour."""
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BALL", "at": [170, 200], "size": 180, "name": "Head", "colour": "#e08030"},
                    {"do": "add", "kind": "BALL", "at": [270, 200], "size": 100, "name": "Nose", "colour": "#ffffff"},
                    {"do": "merge", "op": "FUSE", "on": "Head", "with": ["Nose"], "cell": 3, "smooth": 2}, view=view)
        self.assertGreater(len(bpy.data.objects["Head"].data.polygons), 8000)
        return view

    def at(self, view: str, *wanted: tuple[int, int, tuple[float, float, float]]) -> None:
        """Check the colours at pixels of a view."""
        top = shown(hand.look(view=view, mode="FLAT", grid=False))
        for x, y, colour in wanted:
            np.testing.assert_allclose(top[y, x, :3], colour, atol=0.04, err_msg=f"at {x}, {y}")

    def test_a_fused_form_is_painted_where_it_is_told(self) -> None:
        """Fusing leaves UVs that lie all over each other: the form gets new ones, in few pieces that lie apart, before it is painted."""
        view = self.fused()
        _ = self.do({"do": "paint", "path": [[140, 170], [180, 170]], "width": 20, "hardness": 1, "colour": "#0000ff", "on": "Head"}, view=view)
        self.at(view, (160, 170, (0, 0, 1)), (160, 200, (0.878, 0.502, 0.188)), (290, 200, (1, 1, 1)))
        obj = bpy.data.objects["Head"]
        found = uv.islands(obj)
        self.assertLess(len(found), 40)
        mesh = obj.data
        self.assertEqual(len(_layout.overlapping(mesh, mesh.uv_layers.active.name, np.zeros(len(mesh.polygons), dtype=np.int64))), 0)
        blue = shown(hand.look(view="back", at=(0, 0, 0), across=4.0, size=SIZE, mode="FLAT", grid=False))
        self.assertEqual(int(((blue[..., 2] > 0.8) & (blue[..., 0] < 0.3)).sum()), 0)

    def test_a_needle_leaves_the_rest_its_room(self) -> None:
        """A loose sliver unfolds to next to nothing: made as dense as the rest, it would take all of the texture."""
        obj = ball("Big", radius=1.0)
        graph = bmesh.new()
        graph.from_mesh(obj.data)
        _ = bmesh.ops.subdivide_edges(graph, edges=graph.edges[:], cuts=1, use_grid_fill=True)
        for k in range(3):  # three corners all but in a line
            corners = [graph.verts.new((2.0 + 0.5 * step, 0.2 * k, 1e-7 * (step == 1))) for step in range(3)]
            _ = graph.faces.new(corners)
        graph.to_mesh(obj.data)
        graph.free()
        self.assertGreater(len(obj.data.polygons), 3000)
        _ = _layout.lay_out(obj, 1024)
        room = [island.uv_area for island in uv.islands(obj)]
        self.assertGreater(sum(room), 0.2)
        self.assertGreater(sum(room) - max(room), 0.1)
        # Laid out by looking at each piece, when there is no other way: apart, and nothing folded.
        edges, faces, normals, areas, _lengths = _layout._around(obj, obj.data)
        self.assertGreater(len(edges), 3000)
        _ = _layout._pressed(obj, np.zeros(len(normals), dtype=np.int64), faces, normals * areas[:, None], 1024)
        name = obj.data.uv_layers.active.name
        self.assertEqual(len(_layout.overlapping(obj.data, name, np.zeros(len(normals), dtype=np.int64))), 0)
        self.assertGreater(sum(island.uv_area for island in uv.islands(obj)), 0.2)

    def test_paint_outlives_fusing_and_unwrapping(self) -> None:
        view = self.fused()
        dab = {"do": "paint", "width": 20, "hardness": 1, "on": "Head"}
        _ = self.do({**dab, "path": [[140, 170], [180, 170]], "colour": "#0000ff"}, view=view)
        _ = self.do({"do": "add", "kind": "BALL", "at": [130, 120], "size": 70, "name": "Ear", "colour": "#602010"},
                    {"do": "paint", "path": [[130, 100]], "width": 16, "hardness": 1, "colour": "#00ff00", "on": "Ear"},
                    {"do": "merge", "op": "FUSE", "on": "Head", "with": ["Ear"], "cell": 3}, view=view)
        wanted: list[tuple[int, int, tuple[float, float, float]]] = [
            (160, 170, (0, 0, 1)), (130, 100, (0, 1, 0)), (160, 210, (0.878, 0.502, 0.188)), (290, 200, (1, 1, 1))]
        self.at(view, *wanted)
        was = state()
        _ = self.do({"do": "surface", "op": "UNWRAP", "on": "Head", "texture": 1024}, view=view)
        self.at(view, *wanted)
        _ = self.do({**dab, "path": [[160, 240]], "colour": "#ff0000"}, view=view)
        self.at(view, *wanted, (160, 240, (1, 0, 0)))
        _ = hand.undo(2)
        self.assertEqual(state(), was)

    def test_fewer_faces_keep_form_and_paint(self) -> None:
        for op, least, most in (("REDUCE", 1200, 1500), ("QUADS", 900, 2300)):
            with self.subTest(op=op):
                empty()
                view = self.fused()
                _ = self.do({"do": "paint", "path": [[140, 170], [180, 170]], "width": 20, "hardness": 1, "colour": "#0000ff", "on": "Head"}, view=view)
                was, before = shown(hand.look(view=view, mode="SILHOUETTE", grid=False)), state()
                told = self.do({"do": "surface", "op": op, "on": "Head", "faces": 1500}, view=view)
                self.assertTrue(least <= told["steps"][0]["faces"] <= most, told["steps"])
                self.assertEqual(sorted(obj.name for obj in bpy.data.objects if obj.users_collection), ["Head"])
                now = shown(hand.look(view=view, mode="SILHOUETTE", grid=False))
                self.assertLess(float((was[..., 0] != now[..., 0]).mean()), 0.004)
                self.at(view, (160, 170, (0, 0, 1)), (160, 210, (0.878, 0.502, 0.188)), (290, 200, (1, 1, 1)))
                with self.assertRaisesRegex(ValueError, "already"):
                    _ = self.do({"do": "surface", "op": op, "on": "Head", "faces": 500_000}, view=view)
                _ = hand.undo()
                self.assertEqual(state(), before)

    def test_a_remesh_keeps_paint(self) -> None:
        view = self.fused()
        _ = self.do({"do": "paint", "path": [[140, 170], [180, 170]], "width": 20, "hardness": 1, "colour": "#0000ff", "on": "Head"},
                    {"do": "detail", "how": "REMESH", "on": "Head", "size": 4}, view=view)
        self.at(view, (160, 170, (0, 0, 1)), (160, 210, (0.878, 0.502, 0.188)), (290, 200, (1, 1, 1)))

    def test_uvs_that_lie_over_each_other_are_told_of(self) -> None:
        """Somebody else's UV map is not replaced unasked: the message says which step does that."""
        view = self.canvas()
        obj = ball("Ball")
        layer = obj.data.uv_layers.active or obj.data.uv_layers.new(name="UVMap")
        layer.uv.foreach_set("vector", np.tile(np.array([0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9], dtype=np.float32), len(obj.data.loops))[:2 * len(obj.data.loops)])
        dab = {"do": "paint", "path": [[200, 200]], "width": 12, "colour": "#ff0000", "on": "Ball"}
        with self.assertRaisesRegex(ValueError, "'op': 'UNWRAP'"):
            _ = self.do(dab, view=view)
        _ = self.do({"do": "surface", "op": "UNWRAP", "on": "Ball"}, dab, view=view)
        self.at(view, (200, 200, (1, 0, 0)))


    def test_a_picture_two_things_share_is_said_and_can_be_parted(self) -> None:
        """Two eyes painted in one picture: a stroke on one shows on the other. It is said, and 'own' gives the one a picture of its own first."""
        for way, own in (("shared", False), ("own", True)):
            with self.subTest(way=way):
                empty()
                left, right = ball("Left", at=(-1.0, 0.0, 0.0), radius=0.6), ball("Right", at=(1.0, 0.0, 0.0), radius=0.6)
                view = self.canvas()
                _ = self.do({"do": "paint", "all": True, "colour": "#ffffff", "on": "Left"}, view=view)
                right.data.uv_layers[0].data.foreach_set("uv", [v for entry in left.data.uv_layers[0].data for v in entry.uv])
                right.data.materials.clear()
                right.data.materials.append(left.data.materials[0].copy())
                told = self.do({"do": "paint", "path": [[90, 200], [110, 200]], "width": 40, "colour": "#ff0000", "on": "Left", **({"own": True} if own else {})}, view=view)
                self.assertEqual("'Right'" in str(told["steps"][0].get("notes", "")) + str(told.get("notes", "")), not own, told)
                flat = shown(hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE, mode="FLAT", grid=False))
                self.assertLess(float(flat[200, 100, 1]), 0.1)
                self.assertEqual(float(flat[195:205, 290:310, 1].min()) < 0.1, not own)
                if own:
                    _ = hand.undo()
                    flat = shown(hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE, mode="FLAT", grid=False))
                    self.assertGreater(float(flat[200, 100, 1]), 0.9)


class Sky(Case):
    COLOURS: tuple[list[Any], ...] = ([0, "#ffffff"], [0.3, "#80c0ff"], [1, "#0040a0"])

    @override
    def setUp(self) -> None:
        super().setUp()
        _ = plane(size=4.0)

    def look(self, **options: Any) -> Any:
        options = {"stand": (0, 0, 1.6), "toward": (0, 10, 4.0), "lens": 24, "size": (480, 270), "mode": "FLAT", "grid": False, **options}
        told = hand.look(**options)
        return told["view"], shown(told)[..., :3]

    def test_colours_go_up(self) -> None:
        view, empty_ = self.look()
        before = bpy.context.scene.world
        _ = self.do({"do": "sky", "colours": self.COLOURS, "texture": 1024}, view=view)
        _view, seen = self.look()
        horizon = hand._eyes.held(view).view.project(np.array([[0.0, 1000.0, 1.6]]))[0][0]
        np.testing.assert_allclose(seen[int(horizon[1]) - 2, 240], (1.0, 1.0, 1.0), atol=0.05)
        self.assertLess(seen[0, 240, 0], 0.7)
        self.assertGreater(np.abs(seen[0] - empty_[0]).max(), 0.3)
        _ = hand.undo()
        np.testing.assert_array_equal(self.look()[1], empty_)
        self.assertEqual(bpy.context.scene.world, before)

    def test_paint_stays_where_it_is_in_the_sky(self) -> None:
        """What is painted at a pixel shows there, and at the same place of the sky from another view."""
        for way in ((0, 10, 4), (10, 0.5, 4), (-3, -10, 5), (10, 3, 12)):
            with self.subTest(toward=way):
                view, _seen = self.look(toward=way)
                _ = self.do({"do": "sky", "colours": ["#80c0ff"], "texture": 2048}, {"do": "paint", "path": [[300, 90]], "width": 40, "hardness": 1, "colour": "#ff0000"},
                            view=view)
                _view, seen = self.look(toward=way)
                red = np.argwhere((seen[..., 0] > 0.8) & (seen[..., 2] < 0.3))
                np.testing.assert_allclose(red.mean(axis=0), (90, 300), atol=1.5)
                self.assertAlmostEqual(len(red), np.pi * 20 ** 2, delta=130)
                held = hand._eyes.held(view).view
                place = hand._eyes.place_at(held, np.array([[300.0, 90.0]]), 1.0)[0]
                spot = held.eye + (place - held.eye) * 1000.0
                turned, seen = self.look(toward=tuple(float(v) for v in np.array(way) + (2.0, 1.0, 1.0)))
                at = hand._eyes.held(turned).view.project(spot[None])[0][0]
                np.testing.assert_allclose(seen[int(at[1]), int(at[0])], (1.0, 0.0, 0.0), atol=0.05)

    def test_a_first_pixel_tells_sky_from_things(self) -> None:
        view, _seen = self.look(toward=(0, 10, -3))
        _ = self.do({"do": "sky", "colours": ["#80c0ff"], "texture": 2048}, view=view)
        told = self.do({"do": "paint", "path": [[240, 10], [240, 60]], "colour": "#ff0000"},
                       {"do": "paint", "path": [[240, 260], [240, 200]], "colour": "#00ff00"},
                       {"do": "gradient", "from": [0, 0], "to": [0, 100], "colours": ["#000000", "#ffffff"], "on": "SKY"}, view=view)
        self.assertEqual([step["on"] for step in told["steps"]], ["SKY", "Ground", "SKY"])
        with self.assertRaisesRegex(ValueError, "where"):
            _ = self.do({"do": "paint", "path": [[240, 10]], "colour": "#ff0000", "where": "UP", "on": "SKY"}, view=view)

    def test_without_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "no sky"):
            _ = self.do({"do": "paint", "path": [[240, 10]], "colour": "#ff0000", "on": "SKY"}, view=self.look()[0])
        told = self.do({"do": "sky", "colours": ["#80c0ff"], "texture": 2048}, view=self.canvas())
        self.assertIn("perspective", " ".join(told["notes"]))
        with self.assertRaisesRegex(ValueError, "perspective"):
            _ = self.do({"do": "paint", "path": [[200, 10]], "colour": "#ff0000", "on": "SKY"}, view=self.canvas())

    def test_a_render_shows_the_same(self) -> None:
        """The world's shader and ``look`` find the same place of the picture for a direction."""
        scene = bpy.context.scene
        scene.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(scene.camera)
        scene.render.engine, scene.cycles.samples, scene.cycles.device = 'CYCLES', 1, 'CPU'
        scene.cycles.use_denoising = False
        scene.view_settings.view_transform = 'Standard'
        scene.render.resolution_x, scene.render.resolution_y = 128, 128
        bpy.data.objects["Ground"].hide_render = True
        bpy.data.objects["Ground"].hide_set(True)
        with tempfile.TemporaryDirectory() as folder:
            scene.render.filepath = str(Path(folder) / "sky.png")
            for turn in ((1.75, 0, 0), (1.6, 0, 1.5), (2.2, 0, 3.0), (1.5, 0.2, 4.6)):
                with self.subTest(turn=turn):
                    scene.camera.rotation_euler = turn
                    bpy.context.view_layer.update()
                    view = hand.look(view="camera", size=128)["view"]
                    _ = self.do({"do": "sky", "colours": self.COLOURS, "texture": 2048}, {"do": "paint", "on": "SKY", "path": [[30, 30], [90, 60]], "width": 24, "colour": "#ff0000"},
                                {"do": "paint", "on": "SKY", "path": [[100, 100], [20, 90]], "width": 16, "colour": "#008000"}, view=view)
                    _ = bpy.ops.render.render(write_still=True)
                    rendered = image.read(scene.render.filepath, origin="TOP")[..., :3]
                    seen = shown(hand.look(view=view, mode="FLAT", grid=False))[..., :3]
                    self.assertLess(float(np.abs(rendered - seen).mean()), 0.02)


class Placing(Case):
    def test_place(self) -> None:
        _ = ball("A", radius=0.2)
        view = self.canvas()
        _ = self.do({"do": "place", "on": "A", "to": [300, 100]}, view=view)
        np.testing.assert_allclose(bpy.data.objects["A"].matrix_world.translation[:], (1.0, 0.0, 1.0), atol=0.02)
        told = self.do({"do": "place", "on": "A", "metres": [0, 0, -1], "copy": True, "name": "Twin"}, view=view)
        np.testing.assert_allclose(bpy.data.objects["Twin"].matrix_world.translation[:], (1.0, 0.0, 0.0), atol=0.02)
        self.assertIn("Twin", told["changed"])

    def test_turning_round_a_pixel(self) -> None:
        obj = ball(radius=0.5)
        view = self.canvas()
        _ = self.do({"do": "place", "on": "Ball", "turn": 90, "about": "VIEW", "around": [200, 250], "scale": 0.5}, view=view)
        place = np.array(obj.matrix_world.translation)
        np.testing.assert_allclose(np.abs(place[[0, 2]]), (0.25, 0.5), atol=0.03)
        with self.assertRaisesRegex(ValueError, "around"):
            _ = self.do({"do": "place", "on": "Ball", "around": [200, 250], "to": [200, 200], "rest": True}, view=view)
        # Turned upright round a pixel, a thing turns about its middle there and not about its front.
        boot = ball("Boot", at=(1.0, 0.3, 0.0), radius=0.4)
        _ = self.do({"do": "place", "on": "Boot", "turn": 90, "about": "Z", "around": [300, 200]}, view=view)
        np.testing.assert_allclose(boot.matrix_world.translation[:], (1.0, 0.3, 0.0), atol=0.02)

    def coated(self, **how: Any) -> tuple[dict[str, Any], bpy.types.Object]:
        """A ball, red on its left and blue on its right, with small leaves on it."""
        view = self.canvas()
        _ = self.do({"do": "poly", "points": [[200, 40], [210, 25], [200, 10], [190, 25]], "name": "Leaf", "colour": "#00ff00"}, view=view)
        if "Ball" not in bpy.data.objects:
            _ = ball()
        _ = self.do({"do": "gradient", "on": "Ball", "from": [199, 200], "to": [201, 200], "smooth": False, "colours": ["#ff0000", "#0000ff"]}, view=view)
        told = self.do({"do": "coat", "what": "Leaf", "on": "Ball", "count": 200, "vary": 0, **how}, view=view)["steps"][0]
        return told, bpy.data.objects[told["made"]]

    def test_what_is_fused_shares_a_material(self) -> None:
        """Pieces of one colour take one, and so one picture once painted: a crown of thirty balls took thirty."""
        view = self.canvas()
        _ = self.do(*({"do": "add", "kind": "BALL", "at": [140 + 40 * k, 200], "size": [70, 70, 70], "name": f"P{k}", "colour": "#aa2211" if k == 3 else "#22aa33"} for k in range(4)),
                    {"do": "merge", "op": "FUSE", "on": "P0", "with": ["P1", "P2", "P3"], "cell": 5}, view=view)
        obj = bpy.data.objects["P0"]
        self.assertEqual(len(obj.material_slots), 2)
        _ = self.do({"do": "gradient", "on": "P0", "from": [200, 230], "to": [200, 170], "colours": ["#204020", "#a0c050"]}, view=view)
        self.assertLessEqual(len([image for image in bpy.data.images if image.size[0]]), 2)
        picture = shown(hand.look(view=view, mode="FLAT", grid=False))
        self.assertGreater(float(picture[175, 140, 1]), float(picture[225, 140, 1]) + 0.2)
        self.assertGreater(float(picture[175, 262, 1]), float(picture[225, 262, 1]) + 0.2)

    def test_flat_is_less_than_up(self) -> None:
        """Grass and its paint stay on level ground when told FLAT, where UP lets them run down slopes."""
        reach = {}
        for where in ("UP", "FLAT"):
            empty()
            _told, obj = self.coated(where=where)
            places = np.array([(obj.matrix_world @ vertex.co)[:] for vertex in obj.data.vertices])
            roots = places.reshape(-1, 4, 3)
            roots = roots[np.arange(len(roots)), np.linalg.norm(roots, axis=2).argmin(axis=1)]
            view = self.canvas()
            _ = self.do({"do": "paint", "on": "Ball", "all": True, "colour": "#000000"}, {"do": "paint", "on": "Ball", "all": True, "colour": "#ffffff", "where": where}, {"do": "remove", "on": obj.name}, view=view)
            white = shown(hand.look(view=view, mode="FLAT", grid=False))[..., 0][:, 200]
            reach[where] = (float(roots[:, 2].min()), int((white[95:300] > 0.5).sum()))
        self.assertGreater(reach["FLAT"][0], 0.75)
        self.assertLess(reach["UP"][0], 0.5)
        self.assertLess(reach["FLAT"][1], 0.7 * reach["UP"][1], reach)
        self.assertGreater(reach["FLAT"][1], 5)

    def test_coat_lies_on_the_form_and_is_lit_as_it(self) -> None:
        told, obj = self.coated(tilt=0.3)
        self.assertEqual((told["copies"], told["faces"]), (200, 200))
        mesh = obj.data
        places = np.array([obj.matrix_world @ vertex.co for vertex in mesh.vertices]).reshape(200, 4, 3)
        middle = np.array(bpy.data.objects["Ball"].matrix_world.translation)
        away = np.linalg.norm(places - middle, axis=2)
        self.assertLess(np.abs(away.min(axis=1) - 1.0).max(), 0.02)  # every one is rooted on the ball
        self.assertGreater(away.max(axis=1).min(), 1.005)  # and lifts its tip off it
        roots = places[np.arange(200), away.argmin(axis=1)] - middle
        apart = np.linalg.norm(roots[:, None] - roots[None], axis=2) + 9.0 * np.eye(200)
        self.assertGreater(apart.min(), 0.8 * told["metres_apart"])
        self.assertLess(apart.min(axis=1).max(), 0.45)  # no bare patches
        # Each corner's normal is the ball's there, not the leaf's.
        corners = np.array([tuple(entry.vector) for entry in mesh.corner_normals])
        verts = np.array([loop.vertex_index for loop in mesh.loops])
        round_ = (places.reshape(-1, 3) - middle) / np.linalg.norm(places.reshape(-1, 3) - middle, axis=1, keepdims=True)
        self.assertGreater(float(np.einsum("nk,nk->n", corners, round_[verts]).min()), 0.97)

    def test_coat_drifts(self) -> None:
        """Tall in one patch and short in the next: near by they are alike, further off they are not."""
        def sizes(**how: Any) -> tuple[Any, Any]:
            obj = self.coated(count=1500, size=[1, 1], **how)[1]
            here = np.array([vertex.co for vertex in obj.data.vertices]).reshape(-1, 4, 3)
            return np.linalg.norm(here[:, 0] - here[:, 2], axis=1), here.mean(axis=1)
        alike, _places = sizes()
        self.assertLess(float(np.ptp(alike) / alike.mean()), 0.02)
        size, middle = sizes(drifts=1.0)
        self.assertGreater(float(np.ptp(size) / size.mean()), 0.5)
        away = np.linalg.norm(middle[:, None] - middle[None], axis=2)
        unlike = np.abs(size[:, None] - size[None])
        self.assertLess(float(unlike[away < 0.08].mean()), 0.6 * float(unlike[away > 0.8].mean()))

    def test_coat_takes_the_paint_of_the_form(self) -> None:
        obj = self.coated()[1]
        _ = self.do({"do": "remove", "on": ["Ball", "Leaf"]}, view=self.canvas())
        seen = shown(hand.look(view=self.canvas(), mode="FLAT", grid=False))
        covered = seen[..., :3].max(axis=2) > 0.9
        self.assertGreater(int(covered.sum()), 5000)
        left, right = seen[:, :180][covered[:, :180]], seen[:, 220:][covered[:, 220:]]
        self.assertGreater(float(np.median(left[:, 0])), 0.9)
        self.assertLess(float(np.median(left[:, 2])), 0.1)
        self.assertGreater(float(np.median(right[:, 2])), 0.9)
        self.assertEqual(obj.data.materials[0].name, "Ball paint")

    def test_coat_turns_to_another_colour_at_its_tips(self) -> None:
        obj = self.coated(tips="#ffff00", tipped=1.0)[1]
        mesh = obj.data
        colours = np.array([tuple(entry.color_srgb)[:3] for entry in mesh.color_attributes.active_color.data]).reshape(-1, 4, 3)
        roots, tips = colours[:, 0], colours[:, 2]
        np.testing.assert_allclose(tips, np.tile((1.0, 1.0, 0.0), (len(tips), 1)), atol=0.01)
        side = np.array([(obj.matrix_world @ vertex.co).x for vertex in mesh.vertices]).reshape(-1, 4)[:, 0]
        self.assertGreater(float(roots[side > 0.1][:, 2].min()), 0.8)  # blue at the root on the right, red on the left
        self.assertGreater(float(roots[side < -0.1][:, 0].min()), 0.8)
        self.assertLess(float(roots[side < -0.1][:, 2].max()), 0.1)
        with self.assertRaisesRegex(ValueError, "tips"):
            _ = self.coated(tips="#ffff00", colours="OWN")

    def test_coat_where_and_which_way(self) -> None:
        obj = self.coated(toward="DOWN", turn=0, tilt=0, where="SIDE", colours="OWN", shade=0)[1]
        places = np.array([obj.matrix_world @ vertex.co for vertex in obj.data.vertices]).reshape(-1, 4, 3)
        away = np.linalg.norm(places, axis=2)
        roots, tips = places[:, 0], places[:, 2]
        self.assertLess(float(np.abs(away[:, 0] - 1.0).max()), 0.02)
        self.assertLess(float((tips - roots)[:, 2].max()), 0.0)
        self.assertLess(float(np.abs(roots[:, 2]).max()), 0.7)
        self.assertEqual([entry.name for entry in obj.data.materials], ["Leaf paint"])
        _ = self.do({"do": "remove", "on": [obj.name, "Leaf"]}, view=self.canvas())
        obj = self.coated(area=[[200, 100], [300, 100], [300, 300], [200, 300]])[1]
        front = np.array([obj.matrix_world @ vertex.co for vertex in obj.data.vertices]).reshape(-1, 4, 3)[:, 0]
        self.assertGreater(float(front[:, 0].min()), -0.02)
        self.assertLess(float(front[:, 1].max()), 0.1)  # only what shows

    def test_coat_points_along_a_way_of_the_picture(self) -> None:
        obj = self.coated(toward=[1, 0], turn=0, tilt=0, where="SIDE", colours="OWN", shade=0)[1]
        places = np.array([obj.matrix_world @ vertex.co for vertex in obj.data.vertices]).reshape(-1, 4, 3)
        ahead = np.linalg.norm(places[:, 0], axis=1) * np.sign(-places[:, 0, 1]) > 0.0  # on the side that is seen
        self.assertGreater(float((places[:, 2] - places[:, 0])[ahead, 0].min()), -0.02)

    def test_coat_joined_to_its_form_stays_lit_as_it(self) -> None:
        obj = self.coated()[1]
        before = np.array([tuple(entry.vector) for entry in obj.data.corner_normals])
        _ = self.do({"do": "merge", "op": "JOIN", "on": "Ball", "with": [obj.name]}, view=self.canvas())
        after = np.array([tuple(entry.vector) for entry in bpy.data.objects["Ball"].data.corner_normals])[-len(before):]
        self.assertGreater(float(np.einsum("nk,nk->n", before, after).min()), 0.999)

    def test_coat_refuses(self) -> None:
        _ = ball(), plane()
        view = self.canvas()
        for step, said in (({"what": "Ball"}, "is the form that is covered"), ({"what": "Ground", "where": "TOP"}, "where must be"),
                           ({"what": "Ground", "colours": "RED"}, "colours must be"), ({"what": "Ground", "toward": "LEFT"}, "toward must be"),
                           ({"what": "Nothing"}, "no object 'Nothing'"), ({"what": "Ground", "path": [[1, 1]], "area": [[1, 1], [2, 2], [1, 2]]}, "neither")):
            with self.subTest(said=said), self.assertRaisesRegex(ValueError, said):
                _ = self.do({"do": "coat", "on": "Ball", **step}, view=view)

    def test_scatter_stands_on_the_ground(self) -> None:
        _ = plane()
        _ = ball("Stone", at=(0, 0, 50), radius=0.1)
        told = hand.look(view="az0el50", at=(0, 0, 0), across=12.0, size=SIZE)
        got = self.do({"do": "scatter", "what": "Stone", "area": [[100, 100], [300, 100], [300, 300], [100, 300]], "count": 30,
                       "seed": 1, "on": "Ground"}, view=told["view"])["steps"][0]
        self.assertGreaterEqual(got["made"], 25)
        made = bpy.data.collections[got["collection"]].objects
        self.assertTrue(all(abs(obj.matrix_world.translation.z) < 0.15 for obj in made), [obj.matrix_world.translation.z for obj in made])

    def test_scatter_says_where_there_is_ground(self) -> None:
        _ = plane()
        _ = ball("Stone", at=(0, 0, 50), radius=0.1)
        view = str(hand.look(view="top", at=(0, 0, 0), across=40.0, size=SIZE)["view"])
        step = {"do": "scatter", "what": "Stone", "area": [[10, 10], [40, 10], [40, 40], [10, 40]], "on": "Ground"}
        with self.assertRaisesRegex(ValueError, r"no 'Ground' that is FLAT in that area .* nearest is at \[\d+, \d+\]") as caught:
            _ = self.do({**step, "where": "FLAT"}, view=view)
        x, y = (int(text) for text in str(caught.exception).rsplit("[", 1)[1].split("]")[0].split(","))
        _ = self.do({**step, "where": "FLAT", "count": 1, "area": [[x - 3, y - 3], [x + 3, y - 3], [x + 3, y + 3], [x - 3, y + 3]]}, view=view)
        with self.assertRaisesRegex(ValueError, "in the whole picture"):
            _ = self.do({**step, "where": "STEEP"}, view=view)

    def test_remove(self) -> None:
        _ = ball("A"), ball("B")
        _ = self.do({"do": "remove", "on": ["A"]}, view=self.canvas())
        self.assertEqual([obj.name for obj in _eyes.visible()], ["B"])


#: One call of every step, on a ball, a box and a ground, in the front view.
EVERY: dict[str, dict[str, Any]] = {
    "sculpt": {"path": [[180, 200], [220, 210]], "on": "Ball"},
    "move": {"from": [200, 110], "to": [200, 80], "on": "Ball"},
    "outline": {"path": [[200, 90], [250, 100], [290, 140]], "on": "Ball"},
    "reshape": {"lines": [{"to": [[200, 90], [250, 100], [290, 140]]}, {"from": [200, 200], "nearer": 10}], "on": "Ball"},
    "detail": {"how": "REMESH", "size": 10, "on": "Ball"},
    "clear": {"on": "Ball", "of": "Box"},
    "tread": {"on": "Ball", "by": "Box", "reach": 250},
    "camera": {},
    "draw": {"path": [[50, 50], [100, 90]], "width": 12},
    "form": {"outline": [[40, 40], [120, 40], [80, 110]]},
    "block": {"outline": [[40, 40], [120, 40], [110, 160], [50, 160]], "side": [[180, 40], [220, 40], [220, 160], [180, 160]],
              "side_view": "set by view()"},
    "revolve": {"profile": [[50, 50], [80, 80], [50, 120]]},
    "add": {"kind": "CONE", "at": [60, 60], "size": 40},
    "poly": {"points": [[40, 40], [90, 40], [60, 90]]},
    "ridge": {"skyline": [[40, 300], [200, 280], [360, 300]], "away": 12, "on": "Ground"},
    "faces": {"op": "INSET", "at": [[200, 200]], "by": 2, "on": "Ball"},
    "edges": {"op": "SHARP", "sharp": 5, "on": "Ball"},
    "slice": {"path": [[100, 200], [300, 210]], "on": "Ball"},
    "surface": {"op": "SHELL", "thick": 4, "on": "Ball"},
    "merge": {"op": "JOIN", "on": "Ball", "with": ["Box"]},
    "paint": {"path": [[180, 200], [220, 200]], "colour": "#aa3322", "on": "Ball"},
    "sky": {"colours": ["#ddeeff", "#3366cc"], "texture": 512},
    "gradient": {"from": [200, 100], "to": [200, 300], "colours": ["#ffffff", "#000000"], "on": "Ball"},
    "place": {"on": "Ball", "to": [120, 120], "turn": 30, "about": "Z"},
    "scatter": {"what": "Box", "area": [[20, 180], [380, 180], [380, 380], [20, 380]], "count": 5, "on": "Ground"},
    "coat": {"what": "Box", "on": "Ball", "count": 20, "size": 0.2},
    "remove": {"on": "Ball"},
    "bend": {"at": [200, 200], "from": [200, 280], "turn": 20, "on": "Ball"},
    "band": {"path": [[90, 200], [310, 200]], "on": "Ball"},
    "cloth": {"lines": [[[40, 40], [90, 40]], [[30, 160], [100, 160]]], "folds": 3},
    "toon": {"on": "Ball"},
    "hair": {"from": [[190, 110], [210, 110]], "tips": [[150, 220], [200, 240], [250, 220]], "onto": "Ball"},
    "finish": {"on": "Ball", "kind": "METAL"},
    "pleat": {"on": "Ball", "pleats": 5, "fold": 12},
    "trim": {"path": [[200, 100], [220, 130]], "rim": False, "on": "Ball", "width": 8},
    "light": {"side": 40, "height": 30},
    "mist": {"level": 0.3},
    "land": {"area": [[80, 220], [180, 220], [180, 300], [80, 300]], "by": 1.5, "on": "Ground"},
    "rock": {"on": "Box", "size": 12},
    "water": {"at": [200, 330], "rise": 0.4, "on": "Ground", "texture": 256},
    "cliff": {"foot": [[120, 330], [200, 340], [280, 330]], "top": [[120, 230], [200, 200], [280, 240]], "masses": 4, "breaks": 3, "cracks": 1, "chips": 4, "rubble": 2, "on": "Ground"},
    "fir": {"at": [[120, 330], [280, 330]], "tall": 90, "tiers": 6, "on": "Ground"},
    "tree": {"at": [[120, 330], [280, 330]], "tall": 90, "clumps": 4, "on": "Ground"},
    "river": {"path": [[40, 250], [200, 270], [360, 260]], "width": 0.9, "deep": 0.3, "cut": 0.1, "on": "Ground"},
    "meadow": {"on": "Ground", "tall": 0.4},
    "fall": {"path": [[200, 130], [200, 270]], "on": "Ball"},
    "cloud": {"path": [[100, 120], [300, 120]], "high": 60},
}
#: What has tests of its own in test_hand_posed.py: Posed, as it needs a figure with a skeleton, and Settle, as it needs a cloth.
ELSEWHERE = {"figure", "pose", "settle", "limb", "joint", "hang", "bank", "wind", "sway", "idle"}


class Dressing(Case):
    """Hair, bands, cloth, bent limbs and the toon look: what a character is finished with."""

    def test_a_lock_hangs_from_the_edge_of_what_it_lies_on(self) -> None:
        _ = ball("Cap", at=(0.0, 0.0, 0.5), radius=1.0)
        for name, view, path in (("Fringe", "front", [[200, 90], [205, 150], [200, 260], [195, 360]]),
                                 ("Side", "top", [[200, 200], [240, 200], [300, 205], [345, 210]])):
            with self.subTest(view=view):
                _ = self.do({"do": "draw", "section": "LOCK", "path": path, "width": [20, 40, 30, 4], "ends": ["ROUND", "POINT"], "onto": "Cap", "name": name},
                            view=self.canvas(view=view))
                here = places(bpy.data.objects[name])
                self.assertGreater(np.linalg.norm(here - (0.0, 0.0, 0.5), axis=1).min(), 0.93)  # nowhere through it
                self.assertLess(here[:, 2].min(), 0.2 if view == "top" else -1.5)  # the cap's own edge is at 0.5
        fringe, side = places(bpy.data.objects["Fringe"]), places(bpy.data.objects["Side"])
        tip = fringe[fringe[:, 2].argmin()]
        self.assertTrue(-1.35 < tip[1] < -0.85, tip)  # straight down from where it left the cap, not under it nor out in front
        self.assertAlmostEqual(side[:, 0].max(), 1.45, delta=0.05)

    def test_a_lock_goes_in_front_of_the_face(self) -> None:
        _ = ball("Cap", at=(0.0, 0.0, 1.0), radius=0.6)
        _ = ball("Face", at=(0.0, -0.1, 0.2), radius=0.6)
        _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 110], [200, 160], [200, 190]], "width": [20, 30, 20, 4], "onto": "Cap", "name": "Lock"},
                    view=self.canvas())
        away = np.linalg.norm(places(bpy.data.objects["Lock"]) - (0.0, -0.1, 0.2), axis=1)
        self.assertGreater(away.min(), 0.55)

    def test_finish_sees_a_posed_thing_as_it_was_painted(self) -> None:
        """A sheet's thickness lies over it, and a pose carries it off: neither may shade what is painted."""
        data = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", data)
        bpy.context.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode='EDIT')
        bone = data.edit_bones.new("Bone")
        bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        bpy.ops.object.mode_set(mode='OBJECT')
        rig.pose.bones["Bone"].rotation_mode = 'XYZ'
        rig.pose.bones["Bone"].rotation_euler = (0.6, 0.0, 0.0)
        view = self.canvas()
        painted = []
        for name in ("Free", "Held"):
            _ = self.do({"do": "revolve", "profile": [[240, 100], [250, 200], [280, 300]], "axis": [[200, 100], [200, 300]], "close": False, "name": name, "colour": "#d0c8b0"},
                        {"do": "surface", "op": "SHELL", "on": name, "thick": 6}, view=view)
            obj = bpy.data.objects[name]
            if name == "Held":
                obj.vertex_groups.new(name="Bone").add(range(len(obj.data.vertices)), 1.0, 'REPLACE')
                obj.modifiers.new("Bones", 'ARMATURE').object = rig
                obj.modifiers.move(len(obj.modifiers) - 1, 0)
                bpy.context.view_layer.update()
            _ = self.do({"do": "finish", "on": name, "kind": "CLOTH"}, view=view)
            settings = toon.settings_of(obj).to_dict()
            painted.append(image.read(bpy.data.images[settings["base_color"]], origin="TOP")[..., :3])
            obj.hide_set(True)
        self.assertLess(float(np.abs(painted[0] - painted[1]).max()), 0.02)
        self.assertEqual(rig.data.pose_position, 'POSE')
        self.assertTrue(all(entry.show_viewport for entry in bpy.data.objects["Held"].modifiers))

    def test_a_great_lock_parts_into_tips(self) -> None:
        _ = ball("Cap", at=(0.0, 0.0, 1.0), radius=0.6)
        view = self.canvas()
        lock = {"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 120], [200, 200], [200, 280], [200, 340]], "width": [30, 80, 80, 80, 60], "onto": "Cap",
                "depth": "Cap", "name": "Lock"}
        _ = self.do({**lock, "tips": [0.8, 1.0, 0.7], "part": [0.5, 0.45]}, view=view)
        mesh = bpy.data.objects["Lock"].data
        graph = bmesh.new()
        try:
            graph.from_mesh(mesh)
            self.assertTrue(all(edge.is_manifold for edge in graph.edges))  # a closed sheet
            self.assertGreater(graph.calc_volume(signed=True), 0.0)
        finally:
            graph.free()
        here = places(bpy.data.objects["Lock"])
        wide = [here[(here[:, 0] > low) & (here[:, 0] < high)] for low, high in ((-0.4, -0.16), (-0.1, 0.1), (0.16, 0.4))]
        ends = [float(part[:, 2].min()) for part in wide]
        self.assertAlmostEqual(ends[1], -1.4, delta=0.03)  # the end of the path, for the longest
        self.assertLess(ends[1] + 0.35, ends[0])
        self.assertLess(ends[0] + 0.15, ends[2])
        # What is above the first notch is one piece, and the last gap is empty far below it.
        self.assertTrue(((np.abs(here[:, 0]) < 0.05) & (here[:, 2] > 0.2)).any())
        low = here[np.abs(here[:, 2] + 0.55) < 0.06][:, 0]
        self.assertGreater(np.diff(np.sort(low)).max(), 0.08, np.sort(low))
        # It knows how its strands run: along it, the metres from its root; and where a tip has its borders.
        runs = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.attributes["agent_hand_flow"].data.foreach_get("vector", runs)
        runs = runs.reshape(-1, 3)
        self.assertGreater(np.corrcoef(runs[:, 1], -here[:, 2])[0, 1], 0.99)
        self.assertGreater(runs[here[:, 2] < -0.6, 2].max(), 0.9)
        self.assertLess(runs[(here[:, 2] > 1.2) & (np.abs(here[:, 0]) < 0.1), 2].max(), 0.4)
        _ = self.do({"do": "finish", "on": "Lock", "kind": "HAIR"}, {**lock, "tips": 4, "name": "Four"}, view=view)
        for wrong, said in (({"tips": 3, "section": "ROUND"}, "only a LOCK"), ({"part": 0.5}, "give 2 or more"), ({"tips": [0.6, 1.0], "part": 0.55}, "would part after one of them"),
                            ({"tips": [1.0] * 13}, "2 to 12"), ({"tips": [0.05, 1.0]}, "tips")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex((ValueError, TypeError), said):
                _ = self.do({**lock, **wrong}, view=view)

    def test_a_braid_is_three_strands_that_cross(self) -> None:
        view = self.canvas()
        braid = {"do": "draw", "section": "BRAID", "path": [[100, 200], [300, 200]], "width": 30, "thick": 20, "name": "Braid"}
        _ = self.do(braid, view=view)
        mesh = bpy.data.objects["Braid"].data
        co = places(bpy.data.objects["Braid"])
        ends = np.array([edge.vertices[:] for edge in mesh.edges])
        piece = components(len(co), ends)
        self.assertEqual(len(np.unique(piece)), 3)
        size = np.ptp(co, axis=0)
        across, off = 30.0 * size[0] / 200.0, 20.0 * size[0] / 200.0  # as wide and as thick as asked, by its length
        self.assertAlmostEqual(size[2], across, delta=0.15 * across)
        self.assertAlmostEqual(size[1], off, delta=0.2 * off)
        # Along it each strand is in turn the one in front, and each comes to both sides.
        inside = np.abs(co[:, 0] - co[:, 0].mean()) < 0.4 * size[0]
        first = [int(piece[here][np.argmin(co[here, 1])]) for x in np.linspace(co[inside, 0].min(), co[inside, 0].max(), 40)
                 if (here := np.flatnonzero(np.abs(co[:, 0] - x) < 0.02 * size[0])).size]
        self.assertEqual(len(set(first)), 3)
        for one in np.unique(piece):
            mine = co[(piece == one) & inside, 2] - co[:, 2].mean()
            self.assertGreater(mine.max(), 0.35 * across)
            self.assertLess(mine.min(), -0.35 * across)
        self.assertIn("agent_hand_flow", mesh.attributes)  # so `finish` HAIR paints its strands
        for wrong in ({"tips": 3}, {"strands": 2}):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "only a LOCK"):
                _ = self.do({**braid, **wrong}, view=view)

    def test_a_lock_with_a_depth_goes_where_it_is_drawn(self) -> None:
        _ = ball("Cap", at=(0.0, 0.0, 1.0), radius=0.6)
        view = self.canvas()
        lock = {"do": "draw", "section": "LOCK", "path": [[200, 60, 0], [220, 160, 80], [180, 260, 20]], "width": [20, 20, 20], "onto": "Cap", "depth": "Cap", "ends": "FLAT"}
        told = self.do({**lock, "name": "Bare"}, {**lock, "name": "Off", "lift": [0, 0, 30]}, view=view)
        self.assertFalse(told.get("notes"))
        bare, off = places(bpy.data.objects["Bare"]), places(bpy.data.objects["Off"])
        first, middle, last = (bare[np.abs(bare[:, 2] - high) < 0.12] for high in (1.35, 0.4, -0.55))
        self.assertAlmostEqual(float(first[:, 1].mean() - middle[:, 1].mean()), 0.75, delta=0.12)  # 80 pixels of a centimetre nearer, whatever is under it
        self.assertAlmostEqual(float(first[:, 1].mean() - last[:, 1].mean()), 0.25, delta=0.12)
        self.assertAlmostEqual(float(middle[:, 0].mean()), 0.2, delta=0.05)
        moved = np.linalg.norm(off - bare, axis=1)
        self.assertLess(moved[bare[:, 2] > 1.3].max(), 0.05)
        self.assertAlmostEqual(float(moved[bare[:, 2] < -0.55].max()), 0.3, delta=0.05)

    def test_a_path_that_turns_back_is_told_of(self) -> None:
        view = self.canvas()
        line = {"do": "draw", "section": "LOCK", "width": 40, "ends": "POINT"}
        told = self.do({**line, "path": [[100, 60], [105, 160], [90, 230], [60, 225], [40, 280]], "name": "Folded"}, view=view)
        self.assertTrue(any("'Folded' folds over itself" in note for note in told["notes"]), told)
        told = self.do({**line, "path": [[300, 60], [310, 160], [290, 260], [300, 340]], "name": "Soft"}, view=view)
        self.assertFalse(any("folds over" in note for note in told.get("notes", ())), told)

    def test_lines_between_joined_pieces(self) -> None:
        _, _ = ball("A", at=(-0.4, 0.0, 0.0), radius=0.6), ball("B", at=(0.4, 0.0, 0.0), radius=0.6)
        view = self.canvas()
        apart = shown(hand.look(view=view, mode="TOON", grid=False))
        _ = self.do({"do": "merge", "op": "JOIN", "on": "A", "with": "B"}, view=view)
        joined = shown(hand.look(view=view, mode="TOON", grid=False))
        between = np.s_[180:220, 190:210, :3]
        self.assertLess(apart[between].min(), 0.6)
        self.assertLess(np.abs(apart - joined).max(), 0.02)

    def test_a_band_goes_right_round(self) -> None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.5, depth=3.0)
        bpy.context.object.name = "Post"
        bpy.context.object.scale = (1.0, 0.6, 1.0)
        bpy.context.view_layer.update()
        view = self.canvas()
        told = self.do({"do": "band", "path": [[140, 200], [260, 200]], "on": "Post", "width": 20, "name": "Belt"}, view=view)
        belt = places(bpy.data.objects["Belt"])
        round_ = np.hypot(belt[:, 0] / 0.5, belt[:, 1] / 0.3)
        self.assertGreater(round_.min(), 0.9)
        self.assertLess(round_.max(), 1.3)
        self.assertAlmostEqual(float(np.ptp(belt[:, 2])), 0.2, delta=0.02)
        self.assertLess(np.abs(belt[:, 2]).max(), 0.12)
        self.assertGreater(belt[:, 1].max(), 0.3)  # behind too
        self.assertEqual(told["steps"][0]["round"], "Post")
        self.assertEqual(len([edge for edge in bpy.data.objects["Belt"].data.edges if edge.is_loose]), 0)
        # One that dips in front dips behind, and a flare stands off at its upper rim.
        _ = self.do({"do": "band", "path": [[150, 100], [200, 130], [250, 100]], "on": "Post", "width": 10, "name": "Collar", "flare": 20}, view=view)
        collar = places(bpy.data.objects["Collar"])
        for side in (-1.0, 1.0):
            middle = collar[(np.abs(collar[:, 0]) < 0.05) & (side * collar[:, 1] > 0.0)]
            self.assertAlmostEqual(middle[:, 2].mean(), 0.7, delta=0.04)
        high = np.abs(collar[:, 0]) > 0.45
        upper = collar[high][:, 2] > np.median(collar[high][:, 2])
        self.assertGreater(np.abs(collar[high][upper][:, 0]).mean(), np.abs(collar[high][~upper][:, 0]).mean() + 0.05)
        with self.assertRaisesRegex(ValueError, "does not run across"):
            _ = self.do({"do": "band", "path": [[300, 200], [380, 200]], "on": "Post"}, view=view)

    def test_a_band_takes_the_leg_it_is_drawn_across(self) -> None:
        _, _ = ball("Legs", at=(-0.6, 0.0, 0.0), radius=0.4), ball("Other", at=(0.6, 0.0, 0.0), radius=0.4)
        view = self.canvas()
        _ = self.do({"do": "merge", "op": "JOIN", "on": "Legs", "with": "Other"}, view=view)
        _ = self.do({"do": "band", "path": [[90, 200], [190, 200]], "on": "Legs", "width": 8, "name": "One"},
                    {"do": "band", "path": [[90, 180], [190, 180]], "on": "Legs", "width": 8, "name": "Both", "mirror": "X"},
                    {"do": "band", "path": [[60, 220], [340, 220]], "on": "Legs", "width": 8, "name": "Across", "mirror": "X"}, view=view)
        one, both, across = (places(bpy.data.objects[name])[:, 0] for name in ("One", "Both", "Across"))
        self.assertLess(one.max(), 0.0)
        self.assertAlmostEqual(both.max(), -both.min(), places=4)
        self.assertEqual(len(across), len(both))  # it was on both sides already

    def test_a_taut_band_spans_a_hollow(self) -> None:
        _, _ = ball("Two", at=(-0.4, 0.0, 0.0), radius=0.6), ball("Other", at=(0.4, 0.0, 0.0), radius=0.6)
        view = self.canvas()
        _ = self.do({"do": "merge", "op": "FUSE", "on": "Two", "with": "Other", "cell": 5}, view=view)
        _ = self.do({"do": "band", "path": [[80, 200], [320, 200]], "on": "Two", "width": 10, "name": "Loose"},
                    {"do": "band", "path": [[80, 200], [320, 200]], "on": "Two", "width": 10, "name": "Taut", "taut": True}, view=view)
        depth = {}
        for name in ("Loose", "Taut"):
            here = places(bpy.data.objects[name])
            depth[name] = -here[np.abs(here[:, 0]) < 0.06][:, 1].min()
        self.assertGreater(depth["Taut"], 0.58)
        self.assertLess(depth["Loose"], 0.52)

    def test_cloth_hangs_over_what_is_there(self) -> None:
        _ = ball("Body", radius=0.6)
        view = self.canvas()
        told = self.do({"do": "cloth", "lines": [[[160, 150], [200, 145], [240, 150]], [[120, 300], [200, 310], [280, 300]]], "folds": 5, "onto": "Body",
                        "name": "Cape", "thick": 0, "colour": "#304060"}, view=view)
        self.assertEqual(told["steps"][0]["made"], "Cape")
        here = places(bpy.data.objects["Cape"])
        self.assertGreater(np.linalg.norm(here, axis=1).min(), 0.6)
        self.assertLess(here[:, 1].max(), 0.0)  # in front of it, on the side it was drawn from
        hem, top = here[here[:, 2] < here[:, 2].min() + 0.15], here[here[:, 2] > here[:, 2].max() - 0.1]
        crests = {}
        for name, line in (("hem", hem), ("top", top)):
            order = np.argsort(line[:, 0])
            bent = np.polyfit(line[order, 0], line[order, 1], 2)
            crests[name] = float(np.std(line[order, 1] - np.polyval(bent, line[order, 0])))
        self.assertGreater(crests["hem"], 3.0 * crests["top"])
        for step, words in (({"lines": [[[100, 100], [200, 100]]]}, "two or more"), ({"lines": [[[100, 100], [200, 100]], [[200, 200], [100, 200]]]}, "other way")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, words):
                _ = self.do({"do": "cloth", **step}, view=view)

    def test_bend_an_elbow(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "draw", "path": [[240, 100], [240, 300]], "width": 24, "name": "Arm", "steps": 60, "mirror": "X"},
                    {"do": "draw", "path": [[240, 270], [240, 310]], "width": 34, "name": "Glove", "mirror": "X"}, view=view)
        before = {name: places(bpy.data.objects[name]) for name in ("Arm", "Glove")}
        told = self.do({"do": "bend", "at": [240, 200], "from": [240, 290], "to": [330, 200], "on": "Arm", "with": ["Glove"]}, view=view)
        self.assertAlmostEqual(told["steps"][0]["degrees"], 90.0, places=1)
        for name, old in before.items():
            now = places(bpy.data.objects[name])
            still = (old[:, 2] > 0.2) | (old[:, 0] < 0.0)  # the upper arm, and the other one
            self.assertLess(np.abs(now[still] - old[still]).max(initial=0.0), 1e-5, name)
            swung = (old[:, 2] < -0.2) & (old[:, 0] > 0.0)
            wanted = np.column_stack([0.4 - old[swung][:, 2], old[swung][:, 1], old[swung][:, 0] - 0.4])
            self.assertLess(np.abs(now[swung] - wanted).max(), 1e-3, name)
        _ = hand.undo()
        for name, old in before.items():
            self.assertLess(np.abs(places(bpy.data.objects[name]) - old).max(), 1e-6)
        with self.assertRaisesRegex(ValueError, "'to'"):
            _ = self.do({"do": "bend", "at": [240, 200], "from": [240, 290]}, view=view)

    def test_what_goes_on_from_a_limb_swings_with_it(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "draw", "path": [[240, 100], [240, 300]], "width": 24, "name": "Arm", "steps": 60, "mirror": "X"},
                    {"do": "draw", "path": [[240, 298], [246, 330]], "width": 20, "name": "Hand", "mirror": "X"},
                    {"do": "draw", "path": [[247, 328], [252, 350]], "width": 6, "name": "Finger", "mirror": "X"},
                    {"do": "add", "kind": "BALL", "at": [330, 320], "size": 20, "name": "Bag"}, view=view)
        before = {name: places(bpy.data.objects[name]) for name in ("Hand", "Finger", "Bag")}
        # The finger named before the hand it is on; and a bag that hangs beside the arm, not on it.
        told = self.do({"do": "bend", "at": [240, 200], "from": [240, 280], "to": [320, 200], "on": "Arm", "with": ["Finger", "Hand", "Bag"]}, view=view)
        self.assertEqual(told["steps"][0]["on"], ["Arm", "Finger", "Hand"])
        self.assertTrue(any("'Bag' stayed" in note for note in told["notes"]), told["notes"])
        for name in ("Hand", "Finger"):
            old, now = before[name], places(bpy.data.objects[name])
            right = old[:, 0] > 0.0
            self.assertLess(np.abs(now[~right] - old[~right]).max(), 1e-5, name)
            wanted = np.column_stack([0.4 - old[right][:, 2], old[right][:, 1], old[right][:, 0] - 0.4])
            self.assertLess(np.abs(now[right] - wanted).max(), 1e-3, name)

    def test_the_other_boot_stays(self) -> None:
        """Two legs that all but touch, in one mesh: the boots, one mesh too, go each with its own."""
        view = self.canvas()
        _ = self.do({"do": "draw", "path": [[216, 100], [216, 300]], "width": 24, "name": "Leg", "steps": 60, "mirror": "X"},
                    {"do": "draw", "path": [[215, 280], [217, 330]], "width": 29, "name": "Boot", "mirror": "X"}, view=view)
        old = places(bpy.data.objects["Boot"])
        told = self.do({"do": "bend", "at": [216, 200], "from": [216, 270], "turn": 30, "about": "X", "on": "Leg", "with": "Boot"}, view=view)
        self.assertEqual(told["steps"][0]["on"], ["Leg", "Boot"])
        gone = np.linalg.norm(places(bpy.data.objects["Boot"]) - old, axis=1)
        self.assertLess(gone[old[:, 0] < 0.0].max(), 1e-5)
        self.assertGreater(gone[old[:, 0] > 0.0].min(), 0.2)

    def test_the_toon_look_stays_with_the_thing(self) -> None:
        from agent import toon
        _, _ = ball("One", at=(-0.8, 0.0, 0.0), radius=0.5), ball("Two", at=(0.8, 0.0, 0.0), radius=0.5)
        view = self.canvas()
        _ = self.do({"do": "paint", "all": True, "on": "One", "colour": "#c04020"}, {"do": "paint", "area": [[320, 100], [400, 100], [400, 300], [320, 300]],
                     "on": "Two", "colour": "#2040c0"}, view=view)
        before = state()
        told = self.do({"do": "toon", "on": "*", "width": 2, "line": "#101010", "shadow": "#8080ff"}, view=view)
        self.assertEqual(sorted(told["steps"][0]["on"]), ["One", "Two"])
        for name in ("One", "Two"):
            settings = toon.settings_of(bpy.data.objects[name])
            assert settings is not None
            self.assertAlmostEqual(settings.outline_width, 0.02, delta=0.001)
            self.assertIsInstance(settings.base_color, str)
        seen = shown(hand.look(view=view, mode="TOON", grid=False))
        self.assertGreater(seen[180, 90, 0], 0.6)  # its own colour, lit
        self.assertLess(np.abs(seen[200, 70] - (0.06, 0.06, 0.06, 1.0)).max(), 0.35)  # a dark line round it
        # Painted on, it keeps the look and shows the paint.
        _ = self.do({"do": "paint", "path": [[120, 200]], "width": 40, "hardness": 1, "on": "One", "colour": "#20c040"}, view=view)
        seen = shown(hand.look(view=view, mode="FLAT", grid=False))
        self.assertGreater(seen[200, 120, 1], 0.7)
        _ = hand.undo(2)
        self.assertEqual(state(), before)

    def test_toon_of_plain_and_of_several_colours(self) -> None:
        from agent import toon
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BALL", "at": [120, 200], "size": 80, "name": "Plain", "colour": "#c04020"},
                    {"do": "add", "kind": "BALL", "at": [260, 200], "size": 80, "name": "Red", "colour": "#c02020"},
                    {"do": "add", "kind": "BALL", "at": [320, 200], "size": 80, "name": "Blue", "colour": "#2020c0"},
                    {"do": "merge", "op": "JOIN", "on": "Red", "with": ["Blue"]}, view=view)
        before = state()
        _ = self.do({"do": "toon", "on": ["Plain", "Red"]}, view=view)
        plain, two = (toon.settings_of(bpy.data.objects[name]) for name in ("Plain", "Red"))
        assert plain is not None and two is not None
        self.assertNotIsInstance(plain.base_color, str)  # one colour needs no picture
        self.assertIsInstance(two.base_color, str)
        seen = shown(hand.look(view=view, mode="FLAT", grid=False))
        for x, channel in ((120, 0), (250, 0), (330, 2)):
            self.assertGreater(seen[200, x, channel], 0.6, x)
        # Paint on the plain one gives it a picture, which the look takes up.
        _ = self.do({"do": "paint", "path": [[120, 200]], "width": 20, "hardness": 1, "colour": "#20c040", "on": "Plain"}, view=view)
        settings = toon.settings_of(bpy.data.objects["Plain"])
        assert settings is not None
        self.assertIsInstance(settings.base_color, str)
        self.assertGreater(shown(hand.look(view=view, mode="TOON", grid=False))[195, 118, 1], 0.6)
        _ = hand.undo()
        settings = toon.settings_of(bpy.data.objects["Plain"])
        assert settings is not None
        self.assertNotIsInstance(settings.base_color, str)
        _ = self.do({"do": "toon", "on": "*", "off": True}, view=view)
        self.assertIsNone(toon.settings_of(bpy.data.objects["Plain"]))
        _ = hand.undo(2)
        self.assertEqual(state(), before)


    def test_toon_of_what_is_painted_by_its_vertices(self) -> None:
        from agent import toon
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "gradient", "on": "Ball", "from": [120, 200], "to": [280, 200], "colours": ["#c02020", "#2020c0"], "into": "VERTICES"}, view=view)
        before, flat = state(), shown(hand.look(view=view, mode="FLAT", grid=False))
        told = self.do({"do": "toon", "on": "Ball"}, view=view)
        self.assertTrue(any("no light" in note for note in told["notes"]), told["notes"])
        settings = toon.settings_of(bpy.data.objects["Ball"])
        assert settings is not None
        self.assertIsInstance(settings.base_color, str)
        self.assertLess(np.abs(shown(hand.look(view=view, mode="FLAT", grid=False)) - flat)[130:270, 130:270].max(), 0.04)
        _ = hand.undo()
        self.assertEqual(state(), before)


class Groups(Case):
    def test_a_name_with_a_star(self) -> None:
        for k, x in enumerate((-1.0, 0.0, 1.0)):
            _ = ball(f"Hair{k}", at=(x, 0.0, 0.0), radius=0.4)
        _ = ball("Head", at=(0.0, 2.0, 0.0), radius=0.4)
        view = self.canvas()
        told = self.do({"do": "gradient", "from": [60, 200], "to": [340, 200], "colours": ["#000000", "#ffffff"], "on": "Hair*", "texture": 256}, view=view)
        self.assertEqual(told["steps"][0]["on"], ["Hair0", "Hair1", "Hair2"])
        seen = shown(hand.look(view=view, mode="FLAT", grid=False))
        left, middle, right = (float(seen[200, x, 0]) for x in (100, 200, 300))
        self.assertLess(left, 0.25)
        self.assertAlmostEqual(middle, 0.5, delta=0.12)
        self.assertGreater(right, 0.75)
        # A stroke over two of them leaves the third alone, and says so.
        told = self.do({"do": "paint", "path": [[80, 200], [220, 200]], "width": 6, "colour": "#ff0000", "on": "Hair*"}, view=view)
        self.assertEqual(told["steps"][0]["on"], ["Hair0", "Hair1"])
        self.assertTrue(any("Hair2" in note for note in told["notes"]), told["notes"])
        with self.assertRaisesRegex(ValueError, "Hare"):
            _ = self.do({"do": "remove", "on": "Hare*"}, view=view)
        self.assertEqual(self.do({"do": "remove", "on": "Hair*"}, view=view)["steps"][0]["removed"], ["Hair0", "Hair1", "Hair2"])

    def test_views_that_leave_things_out(self) -> None:
        _, _ = ball("Head", radius=0.5), ball("Hair1", radius=0.7)
        told = hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE, without="Hair*")
        self.assertEqual([entry["name"] for entry in told["shows"]], ["Head"])
        view = told["view"]
        _ = self.do({"do": "add", "kind": "BALL", "at": [320, 200], "size": 40, "name": "Pin"}, view=view)
        _ = ball("Hair2", at=(1.0, 0.0, 0.0), radius=0.7)
        _ = ball("Hat", at=(0.0, 0.0, 1.0), radius=0.3)
        told = hand.look(view=view)
        self.assertEqual(sorted(entry["name"] for entry in told["shows"]), ["Hat", "Head", "Pin"])
        told = hand.look(objects="Hair*", view="front", at=(0, 0, 0), across=4.0, size=SIZE)
        _ = ball("Hair3", at=(-1.0, 0.0, 0.0), radius=0.3)
        self.assertEqual(sorted(entry["name"] for entry in hand.look(view=told["view"])["shows"]), ["Hair1", "Hair2", "Hair3"])

    def test_only_what_matters_is_told_after_steps(self) -> None:
        for k in range(20):
            _ = ball(f"B{k:02d}", at=(-1.6 + 0.32 * (k % 10), 0.0, 0.5 * (k // 10)), radius=0.15)
            bpy.data.objects[f"B{k:02d}"].data.name = f"M{k}"
        told = hand.look(view="front", at=(0, 0, 0), across=4.0, size=SIZE)
        self.assertEqual(len(told["shows"]), 20)
        told = self.do({"do": "add", "kind": "BALL", "at": [200, 320], "size": 4, "name": "Tiny"}, draw=True)
        self.assertEqual(told["shows"][0]["name"], "Tiny")
        self.assertLess(len(told["shows"]), 16)


class Together(Case):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = ball(), plane()
        bpy.ops.mesh.primitive_cube_add(size=0.4, location=(1.4, 0, 0))
        bpy.context.object.name = "Box"
        bpy.data.objects["Ground"].location.z = -1.2
        bpy.context.view_layer.update()

    def view(self, verb: str) -> str:
        if verb == "cloud":
            _ = self.do({"do": "sky", "colours": ["#4080d0"], "texture": 1024}, view=self.canvas())
            history.clear()
            return str(hand.look(stand=(0, -8, 1.6), toward=(0, 10, 6.0), lens=24, size=SIZE)["view"])
        if verb == "clear":  # half in the ball
            bpy.data.objects["Box"].location.x = 1.1
            bpy.context.view_layer.update()
        if verb == "water":  # a hollow round the ball, for the water to stand in
            for vertex in bpy.data.objects["Ground"].data.vertices:
                vertex.co.z = 0.02 * (vertex.co.x ** 2 + vertex.co.y ** 2)
        if verb in {"ridge", "scatter", "land", "water", "cliff", "fir", "tree", "river", "meadow"}:
            return str(hand.look(view="az0el30", at=(0, 0, 0), across=10.0, size=SIZE)["view"])
        if verb == "block":
            EVERY["block"]["side_view"] = self.canvas(view="right")
        return self.canvas()

    def test_undo_gives_back_what_was_there(self) -> None:
        self.assertEqual(set(EVERY) | ELSEWHERE, set(hand.VERBS))
        for verb, arguments in EVERY.items():
            with self.subTest(verb=verb):
                view = self.view(verb)
                before = state()
                told = self.do({"do": verb, **arguments}, view=view)
                self.assertTrue(told["steps"][0])
                self.assertNotEqual(state(), before, "the step changed nothing")
                self.assertEqual(bool(told["changed"]), verb not in {"remove", "sky", "light", "mist", "camera"})
                self.assertEqual(hand.undo()["notes"], [])
                self.assertEqual(state(), before)

    def test_all_or_nothing(self) -> None:
        """Every step, followed by one that cannot be done: nothing is left of it."""
        for verb, arguments in EVERY.items():
            with self.subTest(verb=verb):
                view = self.view(verb)
                before = state()
                with self.assertRaisesRegex(ValueError, "step 2 of 2"):
                    _ = self.do({"do": verb, **arguments}, {"do": "sculpt", "path": [[1, 1]], "brush": "NOPE"}, view=view)
                self.assertEqual(state(), before)
                self.assertEqual(len(history), 0)

    def test_undo_through_a_replaced_mesh(self) -> None:
        """Steps on a mesh that a later step swapped for another are still taken back, in order."""
        view = self.canvas()
        states = [state()]
        for step in ({"do": "sculpt", "path": [[200, 200]], "on": "Ball", "brush": "DRAW"}, {"do": "detail", "how": "REMESH", "size": 10, "on": "Ball"},
                     {"do": "paint", "all": True, "colour": "#112233", "on": "Ball"}, {"do": "merge", "op": "FUSE", "on": "Ball", "with": ["Box"]}):
            _ = self.do(step, view=view)
            states.append(state())
        for wanted in reversed(states[:-1]):
            _ = hand.undo()
            self.assertEqual(state(), wanted)

    def test_somebody_elses_change_is_not_undone_unasked(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "sculpt", "path": [[200, 200]], "on": "Ball"}, view=view)
        bpy.data.objects["Ball"].data.vertices[0].co.x += 0.5
        with self.assertRaisesRegex(ValueError, "changed by something else"):
            _ = hand.undo()
        _ = hand.undo(force=True)

    def test_eight_calls_are_kept(self) -> None:
        view = self.canvas()
        for _k in range(10):
            _ = self.do({"do": "sculpt", "path": [[200, 200]], "on": "Ball"}, view=view)
        self.assertEqual(len(history), 8)
        with self.assertRaisesRegex(ValueError, "8"):
            _ = hand.undo(9)

    def test_steps_say_what_is_wrong(self) -> None:
        view = self.canvas()
        for step, words in (({"do": "scuplt"}, "sculpt"), ({"do": "sculpt", "pth": [[1, 1]]}, "path"), ({"do": "sculpt", "path": "x"}, "path"),
                            ({"do": "sculpt", "path": [[5, 5]]}, "nothing|empty|shows"), ({"do": "paint", "path": [[200, 200]], "colour": "red-ish"}, "#"),
                            ({"do": "remove", "on": "Bal"}, "Ball")):
            with self.subTest(step=step), self.assertRaisesRegex((ValueError, TypeError), words):
                _ = self.do(step, view=view)

    def test_words(self) -> None:
        """Every step and each argument it takes is in what the AI reads."""
        import inspect
        for verb, function in hand.VERBS.items():
            text = hand.verbs(verb)
            for name in list(inspect.signature(function).parameters)[1:]:
                with self.subTest(verb=verb, argument=name):
                    self.assertIn(f"`{ {'everything': 'all', 'with_': 'with', 'open_': 'open', 'start': 'from'}.get(name, name)}", text)
        self.assertGreater(len(hand.guide()), 1000)
        self.assertIn("## judging", hand.guide())
        self.assertNotIn("## landscape", hand.guide())  # only what is asked for
        self.assertIn("## landscape", hand.guide("all"))


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
