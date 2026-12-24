# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false

"""``agent.reference``: splitting a concept turnaround into views and matching a model's silhouettes to it."""

import math
import os
import tempfile
import unittest
from collections.abc import Sequence
from typing import override

import agent
import agent._mcp
import bpy
import numpy as np


def box(name: str, size: tuple[float, float, float], location: tuple[float, float, float]) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    assert obj is not None
    obj.name = name
    obj.scale = size
    return obj


def figure() -> bpy.types.Object:
    """A blocky figure, wider than deep, with arms out to one side: its views all differ."""
    parts = [box("Body", (0.5, 0.25, 0.9), (0.0, 0.0, 0.85)),
             box("Head", (0.25, 0.25, 0.3), (0.0, 0.0, 1.5)),
             box("Arm", (0.5, 0.12, 0.12), (0.45, 0.0, 1.15)),
             box("Leg", (0.15, 0.2, 0.4), (-0.12, 0.0, 0.2)),
             box("Leg2", (0.15, 0.2, 0.4), (0.12, 0.0, 0.2))]
    with bpy.context.temp_override(active_object=parts[0], selected_editable_objects=parts):
        _ = bpy.ops.object.join()
    obj = parts[0]
    with bpy.context.temp_override(active_object=obj, selected_editable_objects=[obj]):
        _ = bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.name = "Figure"
    return obj


def turnaround(masks: Sequence[np.ndarray], gap: int = 40) -> np.ndarray:
    """A concept-style sheet, top row first: dark figures on white, side by side with gaps."""
    height = max(mask.shape[0] for mask in masks)
    columns: list[np.ndarray] = [np.ones((height, gap, 4), dtype=np.float32)]
    for mask in masks:
        panel = np.ones((height, mask.shape[1], 4), dtype=np.float32)
        panel[:mask.shape[0]][mask] = (0.15, 0.1, 0.1, 1.0)
        columns += [panel, np.ones((height, gap, 4), dtype=np.float32)]
    return np.concatenate(columns, axis=1)


def own_sheet(obj: bpy.types.Object | Sequence[bpy.types.Object], views: Sequence[str], size: int = 256
              ) -> np.ndarray:
    parts = [obj] if isinstance(obj, bpy.types.Object) else list(obj)
    masks = []
    for view in views:
        mask = agent.reference.silhouette(parts, view, origin="TOP", size=size)
        rows, cols = np.nonzero(mask)
        masks.append(mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1])
    return turnaround(masks)


class ReferenceTest(unittest.TestCase):
    folder: str

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = self.enterContext(tempfile.TemporaryDirectory())

    def test_silhouette_is_upright(self) -> None:
        # Head at the top, legs at the bottom, the arm (+X) on the picture's right in the front view.
        obj = figure()
        for origin, top_first in (("TOP", True), ("BOTTOM", False)):
            with self.subTest(origin=origin):
                mask = agent.reference.silhouette([obj], "front", origin=origin, size=128)
                mask = mask if top_first else mask[::-1]
                rows = np.flatnonzero(mask.any(axis=1))
                head, legs = mask[rows[0]], mask[rows[-1]]
                self.assertLess(int(head.sum()), int(legs.sum()))
                centre = float(np.flatnonzero(legs).mean())
                columns = np.flatnonzero(mask.any(axis=0))
                self.assertGreater(columns[-1] - centre, 2 * (centre - columns[0]))

    def test_split_sheet_three_panels(self) -> None:
        height, width = 200, 600
        sheet = np.ones((height, width, 4), dtype=np.float32)
        rows, cols = np.mgrid[0:height, 0:width]
        circle = (cols - 100) ** 2 + (rows - 100) ** 2 < 60 ** 2
        rectangle = (cols >= 250) & (cols < 350) & (rows >= 30) & (rows < 170)
        triangle = (rows >= 40) & (rows < 160) & (np.abs(cols - 500) <= (rows - 40) * 0.5)
        for shape in (circle, rectangle, triangle):
            sheet[shape] = (0.2, 0.3, 0.8, 1.0)
        path = agent.image.write(os.path.join(self.folder, "sheet.png"), sheet, origin="TOP")
        masks = agent.reference.split_sheet(str(path), views=("front", "side", "back"), origin="TOP")
        self.assertEqual(list(masks), ["front", "right", "back"])
        for (view, mask), shape in zip(masks.items(), (circle, rectangle, triangle), strict=True):
            with self.subTest(view=view):
                self.assertEqual(mask.dtype, np.bool_)
                self.assertEqual(mask.shape[0], height)
                self.assertLess(abs(int(mask.sum()) - int(shape.sum())) / int(shape.sum()), 0.02)
        # The array, given bottom row first, splits the same, its masks bottom row first too.
        flipped = agent.reference.split_sheet(sheet[::-1], views=("front", "right", "back"), origin="BOTTOM")
        for view in masks:
            np.testing.assert_array_equal(flipped[view], masks[view][::-1])

    def test_panel_count_mismatch_raises(self) -> None:
        sheet = np.ones((50, 300, 4), dtype=np.float32)
        sheet[10:40, 20:80] = (0, 0, 0, 1)
        sheet[10:40, 200:260] = (0, 0, 0, 1)
        with self.assertRaises(ValueError) as caught:
            _ = agent.reference.split_sheet(sheet, views=("front", "right", "back"), origin="TOP")
        for words in ("2 panels", "3 views", "20-79", "200-259", "background", "tolerance"):
            self.assertIn(words, str(caught.exception))
        with self.assertRaises(TypeError):
            _ = agent.reference.split_sheet(sheet, views=("front",))  # pyright: ignore[reportCallIssue]

    def test_match_identical(self) -> None:
        obj = figure()
        views = ("front", "right", "back")
        sheet = own_sheet(obj, views)
        report = agent.reference.match([obj], sheet, origin="TOP", views=views, size=256,
                                       filepath=os.path.join(self.folder, "overlay.png"))
        for view in views:
            with self.subTest(view=view):
                self.assertGreaterEqual(report["views"][view]["iou"], 0.97)
                self.assertLess(report["views"][view]["band_width_error"], 0.05)
        self.assertGreaterEqual(report["mean_iou"], 0.97)
        self.assertAlmostEqual(report["height_m"], 1.65, places=2)
        overlay = agent.image.read(report["filepath"], origin="TOP")
        self.assertEqual(overlay.shape[2], 4)

    def test_match_detects_wrong_proportion(self) -> None:
        obj = figure()
        sheet = own_sheet(obj, ("front",))
        obj.scale.x = 1.3
        report = agent.reference.match([obj], sheet, origin="TOP", views=("front",), size=256,
                                       filepath=os.path.join(self.folder, "overlay.png"))
        front = report["views"]["front"]
        self.assertLess(front["iou"], 0.85)
        self.assertLess(abs(front["band_width_error"] - 0.3), 0.05)
        model_ratio, reference_ratio = front["height_to_width"]
        self.assertLess(model_ratio, reference_ratio)
        self.assertTrue(all(0 <= band < 16 for band in front["worst_bands"]))

    def test_rotated_object(self) -> None:
        obj = figure()
        before = own_sheet(obj, ("front", "right"))
        obj.rotation_euler.z = math.radians(90.0)
        bpy.context.view_layer.update()
        after = own_sheet(obj, ("front", "right"))
        same = agent.reference.match([obj], after, origin="TOP", views=("front", "right"), size=256,
                                     filepath=os.path.join(self.folder, "a.png"))
        self.assertGreaterEqual(same["views"]["front"]["iou"], 0.97)
        old = agent.reference.match([obj], before, origin="TOP", views=("front", "right"), size=256,
                                    filepath=os.path.join(self.folder, "b.png"))
        self.assertLess(old["views"]["front"]["iou"], 0.85)

    def test_reference_by_view(self) -> None:
        obj = figure()
        front = agent.reference.silhouette([obj], "front", origin="BOTTOM", size=128)
        report = agent.reference.match([obj], {"front": front}, origin="BOTTOM", views=("front",), size=128,
                                       filepath=os.path.join(self.folder, "c.png"))
        self.assertGreaterEqual(report["views"]["front"]["iou"], 0.97)
        # Its own silhouette: no band differs, so none is listed as worst.
        self.assertEqual(report["views"]["front"]["band_width_error"], 0.0)
        self.assertEqual(report["views"]["front"]["worst_bands"], [])
        with self.assertRaises(ValueError) as caught:
            _ = agent.reference.match([obj], {"front": front}, views=("front",), size=128)
        self.assertIn("origin", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            _ = agent.reference.match([obj], {"front": front}, origin="TOP", views=("front", "back"), size=128)
        self.assertIn("back", str(caught.exception))


    def test_bad_arguments_name_themselves(self) -> None:
        obj = figure()
        sheet = own_sheet(obj, ("front",))
        cases: list[tuple[str, type[Exception], str]] = [
            ("silhouette([obj], 'front', origin='TOP', size=8)", ValueError, "size"),
            ("silhouette([obj], 'front', origin='TOP', size='big')", TypeError, "size"),
            ("silhouette([obj], 'frnt', origin='TOP')", ValueError, "front"),
            ("silhouette(['Figur'], 'front', origin='TOP')", ValueError, "Figure"),
            ("silhouette([], 'front', origin='TOP')", ValueError, "empty"),
            ("silhouette([obj], 'front', origin='top')", ValueError, "origin"),
            ("match([obj], sheet, origin='TOP', views=('front',), bands=0)", ValueError, "bands"),
            ("match([obj], sheet, origin='TOP', views=('front', 'front'))", ValueError, "repeat"),
            ("match([obj], sheet, origin='TOP', views='front')", ValueError, "views"),
            ("split_sheet(sheet, views=('front',), origin='TOP', tolerance=2)", ValueError, "tolerance"),
            ("split_sheet(sheet, views=('front',), origin='TOP', background='WHITE')", ValueError, "background"),
            ("split_sheet(np.ones((4, 4, 2)), views=('front',), origin='TOP')", ValueError, "shape"),
        ]
        namespace = {"obj": obj, "sheet": sheet, "np": np, **{name: getattr(agent.reference, name)
                                                              for name in agent.reference.__all__}}
        for code, kind, word in cases:
            with self.subTest(code=code):
                with self.assertRaises(kind) as caught:
                    eval(code, namespace)  # The literal calls above; strings, so bad types get past the type checker.
                self.assertIn(word, str(caught.exception))

    def test_a_view_given_twice_by_alias_is_refused(self) -> None:
        obj = figure()
        mask = agent.reference.silhouette([obj], "right", origin="TOP", size=64)
        with self.assertRaises(ValueError) as caught:
            _ = agent.reference.match([obj], {"side": mask, "right": mask}, origin="TOP", views=("right",))
        self.assertIn("'side'", str(caught.exception))
        self.assertIn("'right'", str(caught.exception))

    def test_mcp_match_takes_one_view_as_a_string(self) -> None:
        obj = figure()
        with tempfile.TemporaryDirectory() as folder:
            path = agent.image.write(os.path.join(folder, "front.png"), own_sheet(obj, ("front",)), origin="TOP")
            result = agent._mcp.reference_match([obj.name], str(path), views="front")
        self.assertEqual(list(result["views"]), ["front"])

    def test_transparent_sheet(self) -> None:
        # Transparent PNGs store the clear background as black (or white) RGB: figures of that colour still count.
        height, width = 120, 400
        sheet = np.zeros((height, width, 4), dtype=np.float32)
        dark = np.zeros((height, width), dtype=np.bool_)
        dark[20:100, 40:140] = True
        light = np.zeros((height, width), dtype=np.bool_)
        light[10:110, 250:330] = True
        sheet[dark] = (0.0, 0.0, 0.0, 1.0)
        sheet[light] = (1.0, 1.0, 1.0, 1.0)
        masks = agent.reference.split_sheet(sheet, views=("front", "right"), origin="TOP")
        self.assertEqual(int(masks["front"].sum()), int(dark.sum()))
        self.assertEqual(int(masks["right"].sum()), int(light.sum()))

    def test_outline_reference(self) -> None:
        # Line art: a closed outline at high resolution matches the filled silhouette.
        obj = figure()
        mask = agent.reference.silhouette([obj], "front", origin="TOP", size=256)
        rows, cols = np.nonzero(mask)
        big = np.kron(mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1], np.ones((8, 8), dtype=np.bool_))
        inner = big.copy()
        for _ in range(3):
            padded = np.pad(inner, 1)
            inner = inner & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        outline = big & ~inner
        report = agent.reference.match([obj], turnaround([outline]), origin="TOP", views=("front",), size=256,
                                       filepath=os.path.join(self.folder, "outline.png"))
        self.assertGreaterEqual(report["views"]["front"]["iou"], 0.95)
        # A stroke that encloses nothing thins away when scaled down: an error naming the view.
        stroke = np.eye(2000, dtype=np.bool_)
        with self.assertRaises(ValueError) as caught:
            _ = agent.reference.match([obj], {"front": stroke}, origin="TOP", views=("front",), size=128,
                                      filepath=os.path.join(self.folder, "stroke.png"))
        self.assertIn("front", str(caught.exception))

    def test_height_ignores_non_geometry(self) -> None:
        obj = figure()
        empty = bpy.data.objects.new("Rig", None)
        bpy.context.scene.collection.objects.link(empty)
        empty.location = (0.0, 0.0, -3.0)
        sheet = own_sheet(obj, ("front",))
        report = agent.reference.match([obj, empty], sheet, origin="TOP", views=("front",), size=256,
                                       filepath=os.path.join(self.folder, "h.png"))
        self.assertAlmostEqual(report["height_m"], 1.65, places=2)

    def test_mirrored_side_view(self) -> None:
        # Sheets draw the side view facing either way: the mirrored match is found and reported.
        # A nose makes the profile face one way (the figure alone is the same front and back).
        parts = [figure(), box("Nose", (0.1, 0.2, 0.08), (0.0, -0.2, 1.5))]
        sheet = own_sheet(parts, ("right",))
        as_drawn = agent.reference.match(parts, sheet, origin="TOP", views=("right",), size=256,
                                         filepath=os.path.join(self.folder, "m1.png"))
        self.assertFalse(as_drawn["views"]["right"]["mirrored"])
        flipped = agent.reference.match(parts, sheet[:, ::-1], origin="TOP", views=("side",), size=256,
                                        filepath=os.path.join(self.folder, "m2.png"))
        self.assertTrue(flipped["views"]["right"]["mirrored"])
        self.assertGreaterEqual(flipped["views"]["right"]["iou"], 0.97)

    def test_front_view_compared_as_drawn(self) -> None:
        # A front view is not tried mirrored: a figure's left and right differ less than a generated
        # model differs from its concept, so a mirrored match there is noise (Task 83's characters
        # both matched better mirrored, neither swapped). The arm on the wrong side is a mismatch.
        obj = figure()
        sheet = own_sheet(obj, ("front",))
        flipped = agent.reference.match([obj], sheet[:, ::-1], origin="TOP", views=("front",), size=256,
                                        filepath=os.path.join(self.folder, "f.png"))
        self.assertFalse(flipped["views"]["front"]["mirrored"])
        self.assertLess(flipped["views"]["front"]["iou"], 0.9)

if __name__ == "__main__":
    unittest.main()
