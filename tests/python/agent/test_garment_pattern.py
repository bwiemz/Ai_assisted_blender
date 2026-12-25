# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Garment patterns: ``agent.garment`` panels, seams, meshing, templates and SVG sheets."""

import importlib
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
import numpy.typing as npt
from agent import garment, parts
from agent.garment import Panel, Seam

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def pattern_co(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    attribute = mesh.attributes["pattern_co"]
    assert isinstance(attribute, bpy.types.Float2Attribute)
    values = np.zeros(len(mesh.vertices) * 2, dtype=np.float64)
    attribute.data.foreach_get("vector", values)
    return values.reshape(-1, 2)


def panel_ids(obj: bpy.types.Object) -> npt.NDArray[np.int64]:
    mesh = mesh_of(obj)
    attribute = mesh.attributes["panel"]
    assert isinstance(attribute, bpy.types.IntAttribute)
    values = np.zeros(len(mesh.vertices), dtype=np.int64)
    attribute.data.foreach_get("value", values)
    return values


def triangles(obj: bpy.types.Object) -> npt.NDArray[np.int64]:
    mesh = mesh_of(obj)
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    return corners.reshape(-1, 3)


def shoelace(points: Sequence[tuple[float, float]]) -> float:
    xy = np.array(points)
    return 0.5 * float(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(np.roll(xy[:, 0], -1), xy[:, 1]))


def tri_areas(co: Floats, tris: npt.NDArray[np.int64]) -> Floats:
    a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


TEMPLATES: dict[str, Callable[[], tuple[list[Panel], list[Seam]]]] = {
    "skirt": garment.skirt,
    "skirt4": lambda: garment.skirt(panels=4),
    "top": garment.top,
    "sleeve": garment.sleeve,
    "pants": garment.pants,
}


class PatternTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_failed_pattern_leaves_nothing(self) -> None:
        """A pattern that fails after its object is made (its parts, here) leaves no object or
        mesh behind (D2)."""
        panels, seams = garment.skirt()
        before = (sorted(bpy.data.objects.keys()), sorted(bpy.data.meshes.keys()))
        module = importlib.import_module("agent.garment.pattern")
        with mock.patch.object(module, "stamp", side_effect=RuntimeError("stamp failed")), \
                self.assertRaisesRegex(RuntimeError, "stamp failed"):
            _ = garment.build_pattern(panels, seams, edge_length=0.05)
        self.assertEqual((sorted(bpy.data.objects.keys()), sorted(bpy.data.meshes.keys())), before)

    def test_triangulation_area_matches_outline(self) -> None:
        panels, seams = garment.skirt()
        obj = garment.build_pattern(panels, seams, edge_length=0.02)
        co = pattern_co(obj)
        panel_of = panel_ids(obj)
        tris = triangles(obj)
        areas = tri_areas(co, tris)
        self.assertTrue((areas > 0.0).all(), "every triangle is counter-clockwise and not flat")
        for index, panel in enumerate(panels):
            mine = panel_of[tris[:, 0]] == index
            self.assertAlmostEqual(float(areas[mine].sum()), shoelace(panel.outline),
                                   delta=0.01 * shoelace(panel.outline))

    def test_triangles_are_near_equilateral(self) -> None:
        panels, seams = garment.top()
        obj = garment.build_pattern(panels, seams, edge_length=0.015)
        co = pattern_co(obj)
        tris = triangles(obj)
        lengths = np.stack([np.linalg.norm(co[tris[:, k]] - co[tris[:, (k + 1) % 3]], axis=1) for k in range(3)])
        self.assertAlmostEqual(float(np.median(lengths)), 0.015, delta=0.003)
        aspect = lengths.max(axis=0) / lengths.min(axis=0)
        self.assertLess(float(np.percentile(aspect, 95)), 2.5)

    def test_seam_counts_match(self) -> None:
        panels, seams = garment.skirt(flare=0.5)
        obj = garment.build_pattern(panels, seams, edge_length=0.02)
        pairs = garment.seam_pairs(obj)
        which = np.array(list(obj["agent_seam_index"]))
        co = pattern_co(obj)
        panel_of = panel_ids(obj)
        by_name = {p.name: i for i, p in enumerate(panels)}
        for index, seam in enumerate(seams):
            mine = pairs[which == index]
            self.assertGreater(len(mine), 10)
            self.assertTrue((panel_of[mine[:, 0]] == by_name[seam.a]).all())
            self.assertTrue((panel_of[mine[:, 1]] == by_name[seam.b]).all())
            for column, name, edge in ((0, seam.a, seam.a_edge), (1, seam.b, seam.b_edge)):
                points = co[mine[:, column]]
                walked = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                drawn = garment.edge_length(panels[by_name[name]], edge)
                self.assertAlmostEqual(walked, drawn, delta=0.01 * drawn)
            # Both sides start at the hem: reverse joins a's start to b's end.
            self.assertAlmostEqual(float(co[mine[0, 0], 1]), 0.0, places=6)
            self.assertAlmostEqual(float(co[mine[0, 1], 1]), 0.0, places=6)

    def test_uv_is_pattern(self) -> None:
        panels, seams = garment.pants()
        obj = garment.build_pattern(panels, seams)
        mesh = mesh_of(obj)
        uv = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers[garment.PATTERN_UV].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        corners = triangles(obj).ravel()
        offsets = np.array(garment.layout(panels))
        co = pattern_co(obj)
        panel_of = panel_ids(obj)
        placed = co[corners] + offsets[panel_of[corners]]
        scale = (uv - uv.min(axis=0)) / np.maximum(placed - placed.min(axis=0), 1e-12)
        ratio = scale[(placed - placed.min(axis=0)) > 0.05]
        self.assertLess(float(ratio.max() - ratio.min()), 1e-4, "one scale for every panel and axis")
        self.assertLessEqual(float(uv.max()), 1.0 + 1e-6)
        self.assertGreaterEqual(float(uv.min()), -1e-6)
        groups = {group.name for group in obj.vertex_groups}
        self.assertEqual(groups, {p.name for p in panels} | {f"{parts.GROUP_PREFIX}garment"})  # and its part's

    def test_bad_panels(self) -> None:
        square = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        cases: list[tuple[list[Panel], list[Seam], str]] = [
            ([Panel("a", ((0, 0), (1, 0)))], [], "at least 3"),
            ([Panel("a", tuple(reversed(square)))], [], "clockwise"),
            ([Panel("a", ((0, 0), (3, 0), (3, 2), (1, -1), (0, 2)))], [], "crosses itself"),
            ([Panel("a", ((0, 0), (1, 0), (2, 0)))], [], "no area"),
            ([Panel("a", square), Panel("a", square)], [], "two panels"),
            ([Panel("a", ((0, 0), (float("nan"), 0), (1, 1)))], [], "finite"),
            ([Panel("front", square)], [Seam("front", (0, 1), "fornt", (2, 3))], "closest: 'front'"),
            ([Panel("a", square)], [Seam("a", (0, 4), "a", (2, 3))], "out of range"),
            ([Panel("a", square)], [Seam("a", (1, 1), "a", (2, 3))], "empty"),
            ([Panel("a", square)], [Seam("a", (0, 2), "a", (1, 3))], "both use segment"),
            ([Panel("a", square), Panel("b", square)],
             [Seam("a", (0, 1), "b", (0, 1)), Seam("a", (0, 1), "b", (2, 3))], "both use segment"),
        ]
        for panels, seams, needle in cases:
            with self.subTest(needle=needle), self.assertRaisesRegex(ValueError, needle):
                garment.build_pattern(panels, seams)
        with self.assertRaisesRegex(ValueError, "edge_length"):
            garment.build_pattern([Panel("a", square)], edge_length=0.0)

    def test_templates_build(self) -> None:
        for name, make in TEMPLATES.items():
            with self.subTest(template=name):
                panels, seams = make()
                by_name = {p.name: p for p in panels}
                for seam in seams:
                    ratio = (garment.edge_length(by_name[seam.a], seam.a_edge)
                             / garment.edge_length(by_name[seam.b], seam.b_edge))
                    self.assertGreater(ratio, 0.95, seam)
                    self.assertLess(ratio, 1.05, seam)
                obj = garment.build_pattern(panels, seams, name=name)
                mesh = mesh_of(obj)
                self.assertGreater(len(mesh.polygons), 100)
                used = np.unique(triangles(obj))
                self.assertEqual(len(used), len(mesh.vertices), "no loose vertices")
                self.assertEqual(garment.pattern_of(obj), (panels, seams))

    def test_a_long_top_widens_to_its_hem(self) -> None:
        """Below the waist it is as wide as the body there, and its side seams still match."""
        panels, seams = garment.top(chest=0.8, waist=0.64, length=0.6, ease=0.08, hem=0.84, hem_drop=0.2)
        outline = np.array(panels[0].outline)
        self.assertAlmostEqual(np.ptp(outline[outline[:, 1] < 1e-6][:, 0]).item(), (0.84 + 0.08) / 2.0)
        self.assertAlmostEqual(np.ptp(outline[np.abs(outline[:, 1] - 0.2) < 1e-6][:, 0]).item(), (0.64 + 0.08) / 2.0)
        obj = garment.build_pattern(panels, seams, edge_length=0.03, name="Long")
        self.assertGreater(len(garment.seam_pairs(obj)), 0)
        for drop in (-0.1, 0.5):
            with self.subTest(drop=drop), self.assertRaisesRegex(ValueError, "hem_drop"):
                _ = garment.top(length=0.6, hem_drop=drop)

    def test_tube_seam_on_one_panel(self) -> None:
        panels, seams = garment.sleeve()
        obj = garment.build_pattern(panels, seams)
        pairs = garment.seam_pairs(obj)
        co = pattern_co(obj)
        # The underarm seam joins the left and right sides at the same heights.
        np.testing.assert_allclose(co[pairs[:, 0], 1], co[pairs[:, 1], 1], atol=1e-6)
        self.assertTrue((co[pairs[:, 0], 0] > 0).all() and (co[pairs[:, 1], 0] < 0).all())

    def test_svg_written(self) -> None:
        panels, seams = garment.pants()
        with tempfile.TemporaryDirectory() as tmp:
            path = garment.to_svg(panels, seams, Path(tmp) / "pants.svg")
            root = ET.parse(path).getroot()  # our own output, not untrusted XML
        ns = "{http://www.w3.org/2000/svg}"
        drawn = [el.get("data-panel") for el in root.iter(f"{ns}path")]
        self.assertEqual(drawn, [p.name for p in panels])
        labels = {el.text for el in root.iter(f"{ns}text")}
        self.assertTrue({f"S{k + 1}" for k in range(len(seams))} <= labels)

    def test_non_panel_raises_type_error(self) -> None:
        bad: Any = [{"name": "a", "outline": [(0, 0), (1, 0), (1, 1)]}]
        with self.assertRaises(TypeError):
            garment.build_pattern(bad)


if __name__ == "__main__":
    unittest.main()
