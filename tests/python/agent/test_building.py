# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Facades: ``agent.building``'s split grammar, its styles and the facade meshes built from them."""

import hashlib
import json
import unittest
from typing import Any, override

import bpy
import numpy as np
import numpy.typing as npt
from agent import building
from agent.building import grammar

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int32]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def co_of(mesh: bpy.types.Mesh) -> Floats:
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def per_face(mesh: bpy.types.Mesh, key: str, width: int = 1) -> Floats:
    values = np.zeros(len(mesh.polygons) * width)
    mesh.polygons.foreach_get(key, values)
    return values.reshape(-1, width) if width > 1 else values


def slots(mesh: bpy.types.Mesh) -> Ints:
    values = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", values)
    return values


def cells_of(mesh: bpy.types.Mesh) -> Ints:
    found = mesh.attributes.get(building.CELL_ATTRIBUTE)
    assert isinstance(found, bpy.types.IntAttribute) and found.domain == 'FACE'
    values = np.zeros(len(found.data), dtype=np.int32)
    found.data.foreach_get("value", values)
    return values


def record(obj: bpy.types.Object) -> dict[str, Any]:
    value = obj[building.RECORD]
    assert isinstance(value, str)
    found = json.loads(value)
    assert isinstance(found, dict)
    return found


def mesh_hash(obj: bpy.types.Object) -> str:
    mesh = mesh_of(obj)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    digest = hashlib.sha256(np.round(co_of(mesh), 5).tobytes())
    digest.update(corners.tobytes())
    digest.update(slots(mesh).tobytes())
    return digest.hexdigest()


class GrammarTest(unittest.TestCase):
    def test_grammar_sizes(self) -> None:
        rules = {"row": {"split": "X", "parts": [{"size": "1m", "rule": "WALL"}, {"size": "1r", "rule": "WINDOW"},
                                                 {"size": "2r", "rule": "DOOR"}]}}
        cells = grammar.evaluate(rules, "row", 7.0, 3.0)
        self.assertEqual([c.rule for c in cells], ["WALL", "WINDOW", "DOOR"])
        np.testing.assert_allclose([c.w for c in cells], (1.0, 2.0, 4.0))
        np.testing.assert_allclose([c.x for c in cells], (0.0, 1.0, 3.0))
        repeated = {"bays": {"split": "Y", "parts": [{"size": "~3m", "rule": ["WINDOW", "WINDOW", "BAY_WINDOW"]}]}}
        cells = grammar.evaluate(repeated, "bays", 2.0, 10.0)
        self.assertEqual([c.rule for c in cells], ["WINDOW", "WINDOW", "BAY_WINDOW"])
        np.testing.assert_allclose([c.h for c in cells], 10.0 / 3.0)
        self.assertEqual(cells[2].path, "bays/BAY_WINDOW#2")
        with self.assertRaisesRegex(ValueError, "storey"):
            grammar.evaluate({"row": {"split": "X", "parts": [{"size": "1r", "rule": "storey"}]}}, "row", 4.0, 3.0)
        with self.assertRaisesRegex(ValueError, "row"):  # repeated and weighted parts in one split
            grammar.evaluate({"row": {"split": "X", "parts": [{"size": "~1m", "rule": "WALL"},
                                                             {"size": "1r", "rule": "DOOR"}]}}, "row", 4.0, 3.0)
        with self.assertRaisesRegex(ValueError, "row"):  # 5 m of fixed parts in 4 m
            grammar.evaluate({"row": {"split": "X", "parts": [{"size": "5m", "rule": "WALL"}]}}, "row", 4.0, 3.0)


class FacadeTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_victorian_facade_counts(self) -> None:
        obj = building.facade(12.0, 14.4)
        found = record(obj)
        self.assertEqual(found["floors"], 4)
        self.assertEqual(found["style"], "VICTORIAN")
        cells = found["cells"]
        windows = [k for k, c in enumerate(cells) if c["rule"] in ("WINDOW", "ARCH_WINDOW", "BAY_WINDOW")]
        bays = round(12.0 / 3.0)
        self.assertEqual(len(windows), bays * 3)  # 3 upper floors of 4 bays
        self.assertEqual(sum(cells[k]["rule"] == "BAY_WINDOW" for k in windows), 3)  # every third bay
        mesh = mesh_of(obj)
        glass = building.SLOTS.index("glass")
        face_cells, face_slots = cells_of(mesh), slots(mesh)
        for k in windows:
            self.assertTrue(((face_cells == k) & (face_slots == glass)).any(), cells[k]["path"])
        self.assertEqual([m.name if m else None for m in mesh.materials], [f"AgentFacade_{s}" for s in building.SLOTS])
        self.assertIn("UVMap", mesh.uv_layers)

    def test_modern_mullions(self) -> None:
        width = 10.0
        obj = building.facade(width, 3.4 + 2 * 3.4 + 1.0, style="MODERN")
        cells = record(obj)["cells"]
        self.assertEqual(record(obj)["floors"], 3)
        mesh = mesh_of(obj)
        curtain = np.array([c["rule"] == "CURTAIN_WALL" for c in cells])[cells_of(mesh)]
        normals, centres = per_face(mesh, "normal", 3), per_face(mesh, "center", 3)
        # The mullions' front faces: frame, looking out, the farthest out of the curtain wall.
        front = curtain & (slots(mesh) == building.SLOTS.index("frame")) & (normals[:, 1] < -0.99)
        out = centres[front, 1].min()
        xs = np.unique(np.round(centres[front & (np.abs(centres[:, 1] - out) < 1e-6), 0], 3))
        inner = xs[(xs > 0.1) & (xs < width - 0.1)]  # the mullions at the ends are half ones
        self.assertGreater(len(inner), 4)
        np.testing.assert_allclose(np.diff(inner), 1.5, atol=0.01)
        np.testing.assert_allclose(inner[0], 1.5, atol=0.01)

    def test_facade_deterministic(self) -> None:
        first = mesh_hash(building.facade(12.0, 14.4, seed=3))
        self.assertEqual(mesh_hash(building.facade(12.0, 14.4, seed=3)), first)
        others = {mesh_hash(building.facade(12.0, 14.4, seed=seed)) for seed in range(4, 8)}
        self.assertTrue(others - {first})  # some other seed chooses other ground bays

    def test_facade_twice(self) -> None:
        first = building.facade(9.0, 7.2)
        before = (mesh_hash(first), first[building.RECORD])
        second = building.facade(9.0, 7.2, style="MODERN")
        self.assertEqual((first.name, second.name), ("Facade", "Facade.001"))
        self.assertEqual((mesh_hash(first), first[building.RECORD]), before)
        self.assertEqual(len(bpy.data.materials), len(building.SLOTS))  # made once, shared

    def test_bounds(self) -> None:
        for style, width, height in (("VICTORIAN", 12.0, 14.4), ("MODERN", 10.0, 11.2)):
            with self.subTest(style=style):
                co = co_of(mesh_of(building.facade(width, height, style=style)))
                low, high = co.min(axis=0), co.max(axis=0)
                np.testing.assert_allclose((low[0], low[2], high[0], high[2]), (0.0, 0.0, width, height), atol=1e-5)
                self.assertGreaterEqual(float(low[1]), -building.MOST_PROJECTION - 1e-6)  # out toward -Y
                self.assertLess(float(low[1]), -0.1)  # cornices, oriels and mullions do come out
                self.assertLessEqual(float(high[1]), 0.25)  # openings set back

    def test_every_terminal_builds(self) -> None:
        parts = [{"size": "2m", "rule": terminal} for terminal in grammar.TERMINALS]
        style = {"start": "row", "rules": {"row": {"split": "X", "parts": parts}}}
        obj = building.facade(2.0 * len(parts), 4.0, style=style, name="Sampler")
        found = record(obj)
        self.assertEqual((found["style"], found["floors"]), ("custom", 0))
        self.assertEqual([c["rule"] for c in found["cells"]], list(grammar.TERMINALS))
        self.assertEqual(sorted(set(cells_of(mesh_of(obj)).tolist())), list(range(len(parts))))
        self.assertEqual({m.name for m in bpy.data.meshes}, {"Sampler"})  # the arch's and railing's meshes are gone

    def test_facade_errors(self) -> None:
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials))
        with self.assertRaisesRegex(ValueError, "GOTHIC"):
            building.facade(10.0, 10.0, style="GOTHIC")
        with self.assertRaisesRegex(TypeError, "width"):
            building.facade("10", 10.0)  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)
        with self.assertRaisesRegex(ValueError, "height"):
            building.facade(10.0, -1.0)
        odd = {"start": "row", "rules": {"row": {"split": "X", "parts": [
            {"size": "1r", "rule": "WINDOW", "args": {"shutters": True}}]}}}
        with self.assertRaisesRegex(ValueError, "row/WINDOW.*shutters"):
            building.facade(4.0, 3.0, style=odd)
        tiny = {"start": "row", "rules": {"row": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"}, {"size": "0.1m", "rule": "ARCH_WINDOW"}]}}}
        with self.assertRaisesRegex(ValueError, "row/ARCH_WINDOW"):  # too small: refused, not a broken mesh
            building.facade(4.0, 0.12, style=tiny)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials)), counts)


if __name__ == "__main__":
    _ = unittest.main()
