# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Trim-sheet alignment (``agent.uv.trim_align``) and kit export (``agent.texture.export_kit``)."""

import math
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, override

import bpy
import numpy as np
from agent import uv
from agent.texture import export_kit
from agent.uv import TrimRow, TrimSheet
from test_pack import decode
from test_uv import Floats, Vec2, Vec3, grid, merge, mesh_object, read_uvs, signed_area

Mesh = tuple[list[Vec3], list[list[int]], list[list[Vec2]]]

SHEET = TrimSheet("Kit", 1024, [TrimRow("Panel", 0.0, 0.5), TrimRow("Bevel", 0.5, 0.625),
                                TrimRow("Rim", 0.625, 0.8, tileable_u=False)])
DENSITY = 512.0  # px per metre: Panel covers 1 m, Bevel 0.25 m, Rim 0.35 m


def strip(length: float, width: float, *, along_y: bool = False, at: float = 0.0, segments: int = 6, noise: float = 0.002,
          uv_at: Callable[[float, float], Vec2] | None = None) -> Mesh:
    """A flat strip ``length`` by ``width`` metres (along x, or y), its UVs ``uv_at(x, y)`` (by
    default a jittered, turned copy of its shape)."""
    rng = np.random.default_rng(int(length * 100 + width * 10))
    along = [length * k / segments for k in range(segments + 1)]
    across = [0.0, width / 2, width]
    jitter = rng.normal(0.0, noise, (len(along), len(across), 2))

    def default(x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(0.4), math.sin(0.4)
        return 0.3 + 0.1 * (x * c - y * s), 0.3 + 0.1 * (x * s + y * c)

    layout = uv_at or default

    def noisy(a: int, b: int) -> Vec2:  # a along the strip, b across it
        u, v = layout(along[a], across[b])
        return u + float(jitter[a, b, 0]), v + float(jitter[a, b, 1])

    sides = [at, at + width / 2, at + width]
    if along_y:
        return grid(sides, along, lambda i, j: noisy(j, i))
    return grid(along, sides, noisy)


def mirrored(x: float, y: float) -> Vec2:
    return 0.2 + 0.1 * x, 0.6 - 0.1 * y


class TrimTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def assert_spans(self, values: Floats, low: float, high: float) -> None:
        self.assertAlmostEqual(float(values.min()), low, places=6)
        self.assertAlmostEqual(float(values.max()), high, places=6)

    def assert_front_facing(self, obj: bpy.types.Object) -> None:
        for face in read_uvs(obj).reshape(-1, 4, 2):
            self.assertGreater(signed_area(face), 0.0)

    def test_a_strip_spans_its_row(self) -> None:
        obj = mesh_object("Strip", *strip(3.0, 0.25))
        result = uv.trim_align(obj, SHEET, assignments={0: "Bevel"}, px_per_m=DENSITY)
        self.assertEqual(result["skipped"], [])
        [entry] = result["aligned"]
        self.assertEqual((entry["island"], entry["row"], entry["straightened"]), (0, "Bevel", True))
        self.assertAlmostEqual(entry["width_m"], 0.25, places=5)
        self.assertAlmostEqual(entry["length_m"], 3.0, places=5)
        values = read_uvs(obj)
        self.assert_spans(values[:, 1], 0.5, 0.625)
        # Tileable: u from 0 at the density asked for, past 1.
        self.assert_spans(values[:, 0], 0.0, 3.0 * DENSITY / SHEET.size_px)
        self.assertAlmostEqual(float(values[:, 0].max()) * SHEET.size_px / 3.0, DENSITY, delta=DENSITY * 0.01)
        self.assert_front_facing(obj)
        # Straight: each cross-section at one u.
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        by_x: dict[float, list[float]] = {}
        for corner, loop in enumerate(mesh.loops):
            by_x.setdefault(round(mesh.vertices[loop.vertex_index].co.x, 4), []).append(float(values[corner, 0]))
        for us in by_x.values():
            self.assertLess(max(us) - min(us), 1e-6)

    def test_non_tileable_rows_span_once(self) -> None:
        obj = mesh_object("Strip", *strip(3.0, 0.25))
        _ = uv.trim_align(obj, SHEET, assignments={"0": "Rim"}, px_per_m=DENSITY)  # JSON keys are strings
        values = read_uvs(obj)
        self.assert_spans(values[:, 0], 0.0, 1.0)
        self.assert_spans(values[:, 1], 0.625, 0.8)

    def test_auto_rows_by_width(self) -> None:
        obj = mesh_object("Two", *merge(strip(3.0, 0.25), strip(2.0, 1.0, at=5.0), strip(2.0, 0.33, at=10.0)))
        result = uv.trim_align(obj, SHEET, px_per_m=DENSITY)
        self.assertEqual([(e["island"], e["row"]) for e in result["aligned"]], [(0, "Bevel"), (1, "Panel"), (2, "Rim")])
        # A tie goes to the first row listed.
        tied = TrimSheet("Tied", 1024, [TrimRow("A", 0.0, 0.125), TrimRow("B", 0.5, 0.625)])
        self.assertEqual(uv.trim_align(obj, tied, px_per_m=DENSITY)["aligned"][0]["row"], "A")

    def test_orientation_and_winding(self) -> None:
        # Along y in 3D, and mirrored in UV: still length along u, faces front-facing.
        cases: list[tuple[str, dict[str, Any]]] = [("along y", {"along_y": True}), ("mirrored", {"uv_at": mirrored})]
        for name, kwargs in cases:
            with self.subTest(name):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                obj = mesh_object("Strip", *strip(2.0, 0.25, **kwargs))
                _ = uv.trim_align(obj, SHEET, assignments={0: "Bevel"}, px_per_m=DENSITY)
                values = read_uvs(obj)
                self.assert_spans(values[:, 0], 0.0, 1.0)  # 2 m at 0.5 UV per metre
                self.assert_spans(values[:, 1], 0.5, 0.625)
                self.assert_front_facing(obj)

    def test_islands_that_are_not_grids(self) -> None:
        # Triangles: laid out by their UVs' smallest rectangle, at their density (so clean UVs here:
        # 2 mm of jitter across a 25 cm strip moves its UV area by percents).
        verts, quads, uvs = strip(3.0, 0.25, noise=0.0)
        faces = [tri for quad in quads for tri in ([quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]])]
        corner_uvs = [tri for face in uvs for tri in ([face[0], face[1], face[2]], [face[0], face[2], face[3]])]
        obj = mesh_object("Tris", verts, faces, corner_uvs)
        result = uv.trim_align(obj, SHEET, assignments={0: "Bevel"}, px_per_m=DENSITY)
        self.assertFalse(result["aligned"][0]["straightened"])
        values = read_uvs(obj)
        self.assert_spans(values[:, 1], 0.5, 0.625)
        self.assertAlmostEqual(float(values[:, 0].max()), 3.0 * DENSITY / SHEET.size_px, places=5)
        for face in values.reshape(-1, 3, 2):
            self.assertGreater(signed_area(face), 0.0)

    def test_widths_follow_the_faces_edges(self) -> None:
        # A U of 3 x 3 cells without the middle column's top two, its arms splayed apart: the grid
        # points across the gap are no edge of the mesh, so they must not widen the middle column.
        splay = 2.0
        verts, faces, uvs = grid([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], lambda i, j: (0.1 + 0.05 * i, 0.1 + 0.05 * j))
        keep = [f for f in range(len(faces)) if f not in (4, 7)]  # cells (1, 1) and (1, 2)
        for j in (2, 3):
            for i in range(4):
                x, y, z = verts[j * 4 + i]
                verts[j * 4 + i] = (x + (splay if i >= 2 else -splay) * (j - 1), y, z)
        obj = mesh_object("U", verts, [faces[f] for f in keep], [uvs[f] for f in keep])
        [entry] = uv.trim_align(obj, SHEET, assignments={0: "Panel"}, px_per_m=DENSITY)["aligned"]
        self.assertTrue(entry["straightened"])
        self.assertAlmostEqual(entry["width_m"], 3.0, places=5)  # the columns, 1 m each
        self.assertAlmostEqual(entry["length_m"], 1.0 + 2.0 * math.hypot(1.0, splay), places=5)

    def test_other_islands_stay(self) -> None:
        obj = mesh_object("Two", *merge(strip(3.0, 0.25), strip(2.0, 1.0, at=5.0)))
        before = read_uvs(obj)
        _ = uv.trim_align(obj, SHEET, assignments={1: "Panel"}, px_per_m=DENSITY)
        after = read_uvs(obj)
        np.testing.assert_array_equal(after[:48], before[:48])  # island 0: 12 quads
        self.assertFalse(np.allclose(after[48:], before[48:]))

    def test_sheets_from_dicts(self) -> None:
        obj = mesh_object("Strip", *strip(3.0, 0.25))
        sheet = {"name": "Kit", "size_px": 1024, "rows": [{"name": "Bevel", "v0": 0.5, "v1": 0.625}]}
        self.assertEqual(uv.trim_align(obj, sheet, px_per_m=DENSITY)["aligned"][0]["row"], "Bevel")

    def test_bad_input(self) -> None:
        rows: list[dict[str, object]] = [
            {"name": "", "v0": 0.0, "v1": 0.5}, {"name": "A", "v0": 0.5, "v1": 0.5}, {"name": "A", "v0": -0.1, "v1": 0.5},
            {"name": "A", "v0": 0.0, "v1": 1.5}, {"name": "A", "v0": "0", "v1": 0.5}, {"name": "A", "v0": 0.0, "v1": math.nan},
        ]
        for row in rows:
            with self.assertRaises(ValueError, msg=str(row)):
                _ = TrimRow(**row)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _ = TrimRow("A", 0.0, 0.5, tileable_u="yes")  # pyright: ignore[reportArgumentType]
        sheets: list[tuple[dict[str, object], type[Exception]]] = [
            ({"size_px": 0}, ValueError), ({"size_px": True}, ValueError), ({"size_px": 20000}, ValueError),
            ({"rows": []}, ValueError), ({"rows": [TrimRow("A", 0.0, 0.5), TrimRow("A", 0.5, 1.0)]}, ValueError),
            ({"rows": "A"}, TypeError), ({"rows": [3]}, TypeError),
        ]
        for change, error in sheets:
            fields: dict[str, Any] = {"name": "Kit", "size_px": 1024, "rows": [TrimRow("A", 0.0, 0.5)], **change}
            with self.assertRaises(error, msg=str(change)):
                _ = TrimSheet(**fields)
        obj = mesh_object("Strip", *strip(3.0, 0.25))
        before = read_uvs(obj)
        calls: list[dict[str, Any]] = [
            {"px_per_m": 0.0}, {"px_per_m": math.inf}, {"px_per_m": True}, {"assignments": "auto"},
            {"assignments": {1: "Bevel"}}, {"assignments": {0: "Bevl"}}, {"assignments": {"x": "Bevel"}},
            {"assignments": {"\u00b2": "Bevel"}}, {"assignments": {0: "Bevel", "0": "Panel"}},
        ]
        for call in calls:
            kwargs: dict[str, Any] = {"px_per_m": DENSITY, **call}
            with self.assertRaises(ValueError, msg=str(call)):
                _ = uv.trim_align(obj, SHEET, **kwargs)
        for assignments in (["Bevel"], {0: ["Bevel"]}):
            with self.assertRaises(TypeError, msg=str(assignments)):
                _ = uv.trim_align(obj, SHEET, assignments=assignments, px_per_m=DENSITY)  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "Bevel"):  # suggested
            _ = uv.trim_align(obj, SHEET, assignments={0: "Bevl"}, px_per_m=DENSITY)
        np.testing.assert_array_equal(read_uvs(obj), before)


class KitTest(unittest.TestCase):
    folder: tempfile.TemporaryDirectory[str]
    out: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = tempfile.TemporaryDirectory()
        self.out = Path(self.folder.name) / "kit"

    @override
    def tearDown(self) -> None:
        self.folder.cleanup()

    def piece(self, name: str, colour: tuple[float, float, float], location: float) -> bpy.types.Object:
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(location, 0.0, 0.0))
        obj = bpy.context.active_object
        assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
        obj.name = name
        material = bpy.data.materials.new(f"{name}Mat")
        obj.data.materials.append(material)
        tree = material.node_tree
        assert tree is not None
        principled = tree.nodes["Principled BSDF"]
        principled.inputs["Base Color"].default_value = (*colour, 1.0)  # pyright: ignore[reportAttributeAccessIssue]
        principled.inputs["Roughness"].default_value = 0.25  # pyright: ignore[reportAttributeAccessIssue]
        return obj

    def test_two_pieces_two_sets(self) -> None:
        wall = self.piece("Wall", (1.0, 0.0, 0.0), 0.0)
        floor = self.piece("Floor", (0.0, 0.0, 1.0), 3.0)
        sets = export_kit([wall, floor], str(self.out), size=16)
        self.assertEqual(set(sets), {"Wall", "Floor"})
        for name, colour in (("Wall", (1.0, 0.0, 0.0)), ("Floor", (0.0, 0.0, 1.0))):
            self.assertEqual(set(sets[name]), {"BC", "N", "ORM"})
            self.assertEqual(Path(sets[name]["BC"]), self.out / f"T_{name}_BC.png")
            np.testing.assert_allclose(decode(sets[name]["BC"])[0][8, 8, :3], colour, atol=1 / 255)
            self.assertAlmostEqual(float(decode(sets[name]["ORM"])[0][8, 8, 1]), 0.25, delta=1 / 255)
        self.assertEqual(len(list(self.out.iterdir())), 6)  # only the sets: bakes went to a scratch folder

    def test_all_or_nothing(self) -> None:
        wall = self.piece("Wall", (1.0, 0.0, 0.0), 0.0)
        hidden = self.piece("Hidden", (0.0, 1.0, 0.0), 3.0)
        hidden.hide_set(True)
        with self.assertRaisesRegex(ValueError, "hidden"):
            _ = export_kit([wall, hidden], str(self.out), size=16)
        self.assertFalse(self.out.exists() and any(self.out.iterdir()))
        twin = self.piece("Wall_", (0.0, 1.0, 0.0), 6.0)
        twin.name = "Wall.001"
        other = self.piece("Wall_001", (0.0, 1.0, 0.0), 9.0)
        with self.assertRaisesRegex(ValueError, "rename"):
            _ = export_kit([twin, other], str(self.out), size=16)
        dots = self.piece("...", (0.0, 1.0, 0.0), 12.0)
        with self.assertRaisesRegex(ValueError, "to name its textures by"):  # before the bake, not after it
            _ = export_kit([wall, dots], str(self.out), size=16)
        for objects, preset in (([], "UE_STANDARD"), ([wall], "UE_ANIMEE")):
            with self.assertRaises(ValueError):
                _ = export_kit(objects, str(self.out), preset=preset, size=16)
        for bad in ([bpy.data.objects.new("Empty", None)], ["Wall"]):  # a name, as an MCP caller might send
            with self.assertRaises(TypeError):
                _ = export_kit(bad, str(self.out), size=16)  # pyright: ignore[reportArgumentType]
        self.assertFalse(self.out.exists() and any(self.out.iterdir()))


if __name__ == "__main__":
    unittest.main()
