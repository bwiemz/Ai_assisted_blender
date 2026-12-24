# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# (NewStylesTest's tmp and old are set in setUp, as unittest does)
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Facades: ``agent.building``'s split grammar, its styles and the facade meshes built from them."""

import hashlib
import importlib
import json
import math
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
import numpy.typing as npt
from agent import building, gate, parts
from agent.building import grammar
from mathutils import Vector
from mathutils.bvhtree import BVHTree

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


def face_vertices(mesh: bpy.types.Mesh) -> list[list[int]]:
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    return [corners[s:s + n].tolist() for s, n in zip(starts.tolist(), totals.tolist(), strict=True)]


def record(obj: bpy.types.Object) -> dict[str, Any]:
    value = obj[building.RECORD]
    assert isinstance(value, str)
    found = json.loads(value)
    assert isinstance(found, dict)
    return found


def world_co(obj: bpy.types.Object) -> Floats:
    m = np.array(obj.matrix_world)
    return co_of(mesh_of(obj)) @ m[:3, :3].T + m[:3, 3]


def open_edges(obj: bpy.types.Object) -> tuple[int, int]:
    """The edges of ``obj``'s evaluated mesh that only one face uses, and those three or more do
    (Gate 1's ``manifold`` counts both)."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        corners = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("edge_index", corners)
        uses = np.bincount(corners, minlength=len(mesh.edges))
        return int((uses == 1).sum()), int((uses > 2).sum())
    finally:
        evaluated.to_mesh_clear()


def face_ints(mesh: bpy.types.Mesh, name: str) -> Ints:
    found = mesh.attributes.get(name)
    assert isinstance(found, bpy.types.IntAttribute) and found.domain == 'FACE'
    values = np.zeros(len(found.data), dtype=np.int32)
    found.data.foreach_get("value", values)
    return values


RECT = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
L_SHAPE = [(0.0, 0.0), (12.0, 0.0), (12.0, 6.0), (6.0, 6.0), (6.0, 12.0), (0.0, 12.0)]


def floor_cells(cells: list[dict[str, Any]], floor_rules: list[str]) -> dict[str, list[str]]:
    """The terminals of each floor, by the path of the floor rule's application (as the record's
    ``floors`` counts them)."""
    found: dict[str, list[str]] = {}
    for cell in cells:
        steps = str(cell["path"]).split("/")
        for k, step in enumerate(steps):
            if step.split("#")[0] in floor_rules:
                found.setdefault("/".join(steps[:k + 1]), []).append(str(cell["rule"]))
                break
    return found


#: The styles Task 167 adds.
NEW_STYLES = ("EAST_ASIAN", "GOTHIC", "INDUSTRIAL")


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


    def test_grammar_bounds(self) -> None:
        # Work the cell and depth caps cannot see: refused at once, naming the rule.
        loop = {"a": {"split": "X", "parts": [{"size": "1r", "rule": "a"}, {"size": "1r", "rule": "a"}]}}
        with self.assertRaisesRegex(ValueError, "'a'.*itself"):
            grammar.evaluate(loop, "a", 0.001, 3.0)  # 1 mm: the loop would end below 1e-6 m without a cell
        fine = {"row": {"split": "X", "parts": [{"size": "~0.000001m", "rule": "WALL"}]}}
        with self.assertRaisesRegex(ValueError, "'row'"):
            grammar.evaluate(fine, "row", 1.0, 3.0)
        with self.assertRaisesRegex(ValueError, "width"):
            grammar.evaluate({"row": {"split": "X", "parts": [{"size": "1r", "rule": "WALL"}]}}, "row", 1e10, 3.0)
        with self.assertRaisesRegex(ValueError, "'row'.*3 m of 6 m"):  # metre-sized parts leaving a hole
            grammar.evaluate({"row": {"split": "X", "parts": [{"size": "3m", "rule": "WALL"}]}}, "row", 6.0, 3.0)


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
        for style, width, height in (("VICTORIAN", 12.0, 14.4), ("MODERN", 10.0, 11.2), ("EAST_ASIAN", 12.0, 15.0),
                                     ("GOTHIC", 12.0, 15.0), ("INDUSTRIAL", 12.0, 15.0)):
            with self.subTest(style=style):
                co = co_of(mesh_of(building.facade(width, height, style=style)))
                low, high = co.min(axis=0), co.max(axis=0)
                np.testing.assert_allclose((low[0], low[2], high[0], high[2]), (0.0, 0.0, width, height), atol=1e-5)
                self.assertGreaterEqual(float(low[1]), -building.MOST_PROJECTION - 1e-6)  # out toward -Y
                self.assertLess(float(low[1]), -0.1)  # cornices, oriels and mullions do come out
                self.assertAlmostEqual(float(high[1]), building.WALL_DEPTH, delta=1e-6)  # the wall's back

    def test_every_terminal_builds(self) -> None:
        parts = [{"size": "2m", "rule": terminal} for terminal in grammar.TERMINALS]
        style = {"start": "row", "rules": {"row": {"split": "X", "parts": parts}}}
        obj = building.facade(2.0 * len(parts), 4.0, style=style, name="Sampler")
        found = record(obj)
        self.assertEqual((found["style"], found["floors"]), ("custom", 0))
        self.assertEqual([c["rule"] for c in found["cells"]], list(grammar.TERMINALS))
        self.assertEqual(sorted(set(cells_of(mesh_of(obj)).tolist())), list(range(len(parts))))
        self.assertEqual({m.name for m in bpy.data.meshes}, {"Sampler"})  # the arch's and railing's meshes are gone

    def test_facade_piece_caps(self) -> None:
        wide = {"start": "row", "rules": {"row": {"split": "X", "parts": [
            {"size": "1r", "rule": "CURTAIN_WALL", "args": {"mullion": 0.07}}]}}}
        with self.assertRaisesRegex(ValueError, "row/CURTAIN_WALL"):  # 14,000 mullions
            building.facade(1000.0, 3.0, style=wide)
        tall = {"start": "col", "rules": {"col": {"split": "Y", "parts": [
            {"size": "1r", "rule": "WALL", "args": {"rusticated": True}}]}}}
        with self.assertRaisesRegex(ValueError, "col/WALL"):  # 13,000 courses
            building.facade(2.0, 4000.0, style=tall)
        for terminal, args, width, height in (("LATTICE_WINDOW", {"lattice": 0.06}, 1000.0, 3.0),  # 16,600 bars
                                              ("STEEL_WINDOW", {"pane": 0.06}, 1000.0, 3.0),
                                              ("EAVE", {"tiles": 0.06}, 1000.0, 0.6),  # 16,600 tile rows
                                              ("ROLLER_DOOR", {}, 2.0, 4000.0),  # 40,000 slats
                                              ("PIER", {}, 1.0, 4000.0)):  # 13,000 courses
            with self.subTest(terminal=terminal):
                one = {"start": "row", "rules": {"row": {"split": "X", "parts": [
                    {"size": "1r", "rule": terminal, "args": args}]}}}
                with self.assertRaisesRegex(ValueError, f"row/{terminal}"):
                    building.facade(width, height, style=one)

    def test_facade_errors(self) -> None:
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials))
        with self.assertRaisesRegex(ValueError, "BAROQUE"):
            building.facade(10.0, 10.0, style="BAROQUE")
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
        for terminal in ("TRACERY_WINDOW", "POINTED_DOOR", "LATTICE_WINDOW", "STEEL_WINDOW", "EAVE", "ROLLER_DOOR"):
            small = {"start": "row", "rules": {"row": {"split": "X", "parts": [
                {"size": "1r", "rule": "WALL"}, {"size": "0.1m", "rule": terminal}]}}}
            with self.subTest(terminal=terminal), self.assertRaisesRegex(ValueError, f"row/{terminal}"):
                building.facade(4.0, 0.12, style=small)
        typed = {"start": "row", "rules": {"row": {"split": "X", "parts": [
            {"size": "1r", "rule": "LATTICE_WINDOW", "args": {"lattice": "fine"}}]}}}
        with self.assertRaisesRegex(TypeError, "row/LATTICE_WINDOW.*lattice"):
            building.facade(2.0, 3.0, style=typed)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials)), counts)


class NewStylesTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    old: str | None

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(self.tmp.name) / "labels")

    @override
    def tearDown(self) -> None:
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def test_new_styles(self) -> None:
        """EAST_ASIAN, GOTHIC and INDUSTRIAL each build at 12 x 15 m with glazing on every floor. As
        a 12 x 15 m building of four floors under a gable, each passes Gate 1 (T2 building) whole,
        ``manifold`` included (its facades are closed solids, Task 176), and its doors let a
        character through."""
        footprint = [(0.0, 0.0), (12.0, 0.0), (12.0, 15.0), (0.0, 15.0)]
        for style in NEW_STYLES:
            with self.subTest(style=style):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                found = record(building.facade(12.0, 15.0, style=style))
                self.assertEqual(found["style"], style)
                floors = floor_cells(found["cells"], building.STYLES[style]["floor_rules"])
                self.assertEqual(len(floors), found["floors"])
                self.assertGreaterEqual(found["floors"], 3)
                for path, rules in floors.items():
                    self.assertTrue(set(rules) & set(building.GLAZED), (path, rules))
                made = building.mass(footprint, floors=4, style=style, roof="GABLE", name=style)
                result = gate.check(list(made.objects), "T2", "building", record=False)
                failed = [(c["name"], c["view"], c["value"]) for c in result["checks"] if c["passed"] is False]
                self.assertEqual(failed, [])
                doors = [c for c in result["checks"] if c["name"] == "size" and c["region"] == "door"]
                self.assertTrue(doors)
                self.assertTrue(all(c["passed"] is True for c in doors), doors)

    def test_facades_are_not_see_through(self) -> None:
        """No line of sight passes through a facade of any style (the gate's manifold check, which
        facades fail by construction, would otherwise be the one to see a hole): every ray straight
        across it meets a face, glass in a window, a leaf in a door."""
        for style in building.STYLES:
            with self.subTest(style=style):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                obj = building.facade(12.0, 15.0, style=style)
                tree = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
                misses = [(round(float(x), 2), round(float(z), 2)) for x in np.arange(0.01, 12.0, 0.02)
                          for z in np.arange(0.05, 15.0, 0.1)
                          if tree.ray_cast(Vector((x, -2.0, z)), Vector((0.0, 1.0, 0.0)), 4.0)[0] is None]
                self.assertEqual(misses[:5], [], f"{len(misses)} rays pass through")

    def test_eaves_turn_corners(self) -> None:
        """EAST_ASIAN's eaves go round the building's corners as cornices do, leaving no bite out of
        the eave line where two facades meet."""
        made = building.mass([(0.0, 0.0), (12.0, 0.0), (12.0, 15.0), (0.0, 15.0)], floors=2, style="EAST_ASIAN",
                             roof="GABLE", name="eaves")
        depsgraph = bpy.context.evaluated_depsgraph_get()
        trees = [BVHTree.FromObject(obj, depsgraph) for obj in made.objects if obj.type == 'MESH']
        probes = 0
        for side in made.objects:
            if "agent_facade" not in side:
                continue
            for cell in json.loads(str(side["agent_facade"]))["cells"]:
                if cell["rule"] != "EAVE" or abs(float(cell["x"])) > 1e-6:
                    continue
                # Before the facade's start and out from it: the corner square both eaves must cover.
                top = side.matrix_world @ Vector((-0.25, -0.25, float(cell["y"]) + float(cell["h"]) + 0.01))
                hits = [tree.ray_cast(top, Vector((0.0, 0.0, -1.0)), float(cell["h"]) + 0.02)[0] for tree in trees]
                self.assertTrue(any(hit is not None for hit in hits), (side.name, cell["y"]))
                probes += 1
        self.assertEqual(probes, 8)  # 4 corners, 2 floors

    def test_narrow_facades_have_a_door(self) -> None:
        """A ground floor of one bay is the door's: a narrow building of a new style has a door."""
        doors = {"EAST_ASIAN": "DOOR", "GOTHIC": "POINTED_DOOR", "INDUSTRIAL": "ROLLER_DOOR"}
        for style, door in doors.items():
            for width in (5.0, 6.0):
                with self.subTest(style=style, width=width):
                    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                    height = 2.0 * float(building.STYLES[style]["floor_height"]) + 1.0
                    found = record(building.facade(width, height, style=style))
                    self.assertIn(door, {cell["rule"] for cell in found["cells"]})

    def test_style_parts(self) -> None:
        """Each new style's floors carry its pieces, and each stamps its own parts: EAST_ASIAN a
        tiled eave per floor and timber posts, GOTHIC buttresses, tracery windows and a pointed
        door, INDUSTRIAL brick piers, steel windows and roller doors (doors, by the gate)."""
        per_floor = {"EAST_ASIAN": {"EAVE", "POST", "LATTICE_WINDOW"},
                     "GOTHIC": {"BUTTRESS", "TRACERY_WINDOW"},
                     "INDUSTRIAL": {"PIER", "STEEL_WINDOW"}}
        on_ground = {"EAST_ASIAN": "DOOR", "GOTHIC": "POINTED_DOOR", "INDUSTRIAL": "ROLLER_DOOR"}
        named = {"EAST_ASIAN": {"eave", "post", "window", "door", "wall"},
                 "GOTHIC": {"buttress", "window", "door", "cornice", "wall"},
                 "INDUSTRIAL": {"pier", "window", "door", "cornice", "wall"}}
        for style in NEW_STYLES:
            with self.subTest(style=style):
                obj = building.facade(12.0, 15.0, style=style, name=style)
                found = record(obj)
                floors = floor_cells(found["cells"], building.STYLES[style]["floor_rules"])
                for path, rules in floors.items():
                    self.assertLessEqual(per_floor[style], set(rules), path)
                ground = [rules for path, rules in floors.items() if path.split("/")[-1].startswith("ground")]
                self.assertEqual(len(ground), 1)
                self.assertIn(on_ground[style], ground[0])
                self.assertLessEqual(named[style], {p["name"] for p in parts.summary(obj)["parts"]})
        east = building.facade(12.0, 15.0, style="EAST_ASIAN", name="East")
        self.assertIn("eave", {p["name"] for p in parts.summary(east)["parts"]})


class MassTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def facades(self, made: bpy.types.Collection) -> list[bpy.types.Object]:
        found = [obj for obj in made.objects if building.RECORD in obj]
        return sorted(found, key=lambda obj: int(obj.name.rsplit("_", 1)[1]))

    def drop(self, made: bpy.types.Collection, at: tuple[float, float]) -> float | None:
        """The height of the first thing a ray down through ``at`` meets in ``made``, if any."""
        found: float | None = None
        for obj in made.objects:
            tree = BVHTree.FromPolygons(world_co(obj).tolist(), face_vertices(mesh_of(obj)))
            hit = tree.ray_cast(Vector((at[0], at[1], 100.0)), Vector((0.0, 0.0, -1.0)))[0]
            if hit is not None and (found is None or hit.z > found):
                found = hit.z
        return found

    def test_mass_rectangle(self) -> None:
        height = 3 * 3.6  # VICTORIAN floors
        steep, low = math.tan(math.radians(70.0)), math.tan(math.radians(20.0))
        for kind in building.ROOF_KINDS:
            with self.subTest(roof=kind):
                made = building.mass(RECT, floors=3, roof=kind, name=f"B_{kind}")
                self.assertIn(made.name, bpy.context.scene.collection.children)
                facades = self.facades(made)
                self.assertEqual(len(facades), 4)
                for obj in facades:
                    self.assertEqual(record(obj)["floors"], 3, obj.name)
                for k, (x, y) in enumerate(RECT):
                    for obj in (facades[k], facades[k - 1]):  # the facades either side of corner k share it
                        co = world_co(obj)
                        for z in (0.0, height):
                            gap = float(np.linalg.norm(co - (x, y, z), axis=1).min())
                            self.assertLess(gap, 1e-4, f"{obj.name} at corner {k}, z {z}")
                front = world_co(facades[0])  # along y = 0: out is -Y, the wall's back in the building
                self.assertLess(float(front[:, 1].min()), -0.1)
                self.assertLessEqual(float(front[:, 1].max()), building.WALL_DEPTH + 1e-6)
                (roof,) = [obj for obj in made.objects if obj.name.endswith("_roof")]
                co = world_co(roof)
                inside = co[(co[:, 0] > -1e-6) & (co[:, 0] < 10.0 + 1e-6) & (co[:, 1] > -1e-6) & (co[:, 1] < 8.0 + 1e-6)]
                self.assertAlmostEqual(float(inside[:, 2].min()), height, delta=1e-3)
                if kind == "MANSARD":
                    curb = height + 0.7 * 4.0 / (0.7 / steep + 0.3 / low)
                    self.assertLess(float(np.abs(co[:, 2] - curb).min()), 1e-4)
                if kind == "FLAT":  # the top cornice turns each corner: from above, just outside one, it is there
                    for x, y, dx, dy in ((0.0, 0.0, -1, -1), (10.0, 8.0, 1, 1)):
                        down = self.drop(made, (x + 0.2 * dx, y + 0.2 * dy))
                        self.assertIsNotNone(down, (x, y))
                        assert down is not None
                        self.assertAlmostEqual(down, height, delta=1e-4)

    def test_mass_gables_on_an_l(self) -> None:
        for turn in (0.0, 0.5):
            spin = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
            plan = np.array(L_SHAPE) @ spin
            top = 2 * 3.6
            made = building.mass(plan.tolist(), floors=2, roof="GABLE", name="L")
            rise = 3.0 * math.tan(math.radians(35.0))
            (dressing,) = [obj for obj in made.objects if obj.name.endswith("_corners")]
            co = world_co(dressing)
            for middle in ((12.0, 3.0), (3.0, 12.0)):  # both wings' ends are walled up to the ridge
                peak = np.array([*(np.array(middle) @ spin), top + rise])
                self.assertLess(float(np.linalg.norm(co - peak, axis=1).min()), 1e-3)
            (roof,) = [obj for obj in made.objects if obj.name.endswith("_roof")]
            self.assertAlmostEqual(float(world_co(roof)[:, 2].max()), top + rise + 0.12 / math.cos(math.radians(35.0)),
                                   delta=1e-3)

    def test_mass_any_footprint(self) -> None:
        made = building.mass(L_SHAPE, floors=2, style="MODERN", seed=3)
        facades = self.facades(made)
        self.assertEqual(len(facades), 6)
        self.assertEqual({record(obj)["floors"] for obj in facades}, {2})
        co = np.concatenate([world_co(obj) for obj in made.objects])
        self.assertAlmostEqual(float(co[:, 2].max()), 2 * 3.4 + 1.0, delta=0.05)  # MODERN's own parapet
        (roof,) = [obj for obj in made.objects if obj.name.endswith("_roof")]
        self.assertAlmostEqual(float(world_co(roof)[:, 2].min()), 2 * 3.4, delta=1e-4)  # the deck, on the floors
        # The facades' own parapet, seen from the deck, is the back of their walls: every ray across
        # the deck at the parapet's height meets a face looking back at it, never a back face.
        trees = [(obj, BVHTree.FromPolygons(world_co(obj).tolist(), face_vertices(mesh_of(obj)))) for obj in facades]
        for x, y, way in ((3.0, 3.0, (-1.0, 0.0)), (3.0, 3.0, (0.0, -1.0)), (9.0, 3.0, (1.0, 0.0)), (3.0, 9.0, (0.0, 1.0))):
            origin, direction = Vector((x, y, 2 * 3.4 + 0.5)), Vector((*way, 0.0))
            hits: list[tuple[float, Vector]] = []
            for _, tree in trees:
                location, normal, _index, distance = tree.ray_cast(origin, direction, 50.0)
                if location is not None and normal is not None and distance is not None:
                    hits.append((distance, normal))
            self.assertTrue(hits, (x, y, way))
            distance, normal = min(hits, key=lambda h: h[0])
            self.assertLess(normal.dot(direction), 0.0, (x, y, way, distance))
        tall = building.mass(RECT, floors=4, floor_height=4.0, name="Tall")  # floors kept at another floor height
        self.assertEqual({record(obj)["floors"] for obj in self.facades(tall)}, {4})
        self.assertAlmostEqual(float(world_co(self.facades(tall)[0])[:, 2].max()), 16.0, delta=1e-4)

    def test_mass_floor_height_kept(self) -> None:
        # 11/3 m written to 9 decimals rounds up: 20 floors' repeats would fit only 19 of them.
        made = building.mass(RECT, floors=20, floor_height=11.0 / 3.0)
        self.assertEqual({record(obj)["floors"] for obj in self.facades(made)}, {20})

    def test_mass_errors(self) -> None:
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.collections))
        with self.assertRaisesRegex(ValueError, "floors"):
            building.mass(RECT, floors=0)
        with self.assertRaisesRegex(ValueError, "DOME"):
            building.mass(RECT, floors=2, roof="DOME")
        with self.assertRaisesRegex(ValueError, "footprint"):  # a mansard needs a rectangle or regular polygon
            building.mass(L_SHAPE, floors=2, roof="MANSARD")
        with self.assertRaisesRegex(ValueError, "footprint"):
            building.mass([(0.0, 0.0), (4.0, 4.0), (4.0, 0.0), (0.0, 4.0)], floors=1)  # crosses itself
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials),
                          len(bpy.data.collections)), counts)

    def test_mass_wall_limit(self) -> None:
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.collections))
        module = importlib.import_module("agent.building.mass")
        with mock.patch.object(module, "_MOST_WALL", 100.0, create=True), self.assertRaisesRegex(ValueError, "footprint.*floors"):
            building.mass(RECT, floors=3)  # its facades, a few hundred square metres, over a 100 m^2 limit
        ring = [(3000.0 * math.cos(a), 3000.0 * math.sin(a)) for a in np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)]
        started = time.perf_counter()
        with self.assertRaisesRegex(ValueError, "footprint.*floors"):  # 19 km of sides 720 m tall
            building.mass(ring, floors=200)
        self.assertLess(time.perf_counter() - started, 2.0)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials),
                          len(bpy.data.collections)), counts)

    def test_interior_cards(self) -> None:
        made = building.mass(RECT, floors=3)
        cards = building.interior_cards(made, depth=3.0, atlas_cells=8, seed=1)
        self.assertIn(cards.name, made.objects)
        facades = self.facades(made)
        windows = sorted((obj.name, k) for obj in facades for k, cell in enumerate(record(obj)["cells"])
                         if cell["rule"] in building.GLAZED)
        mesh = mesh_of(cards)
        self.assertEqual(len(mesh.polygons), len(windows))
        rooms = face_ints(mesh, building.CARD_ATTRIBUTE)
        self.assertTrue(((rooms >= 0) & (rooms < 8)).all())
        self.assertGreater(len(set(rooms.tolist())), 1)
        placed = json.loads(str(cards[building.CARDS_RECORD]))["cards"]
        self.assertEqual(sorted((card["facade"], card["cell"]) for card in placed), windows)
        world = world_co(cards)
        glass = building.SLOTS.index("glass")
        for ring, card in zip(face_vertices(mesh), placed, strict=True):
            facade = bpy.data.objects[card["facade"]]
            own = mesh_of(facade)
            mine = (cells_of(own) == card["cell"]) & (slots(own) == glass)
            corners = sorted({v for k, face in enumerate(face_vertices(own)) if mine[k] for v in face})
            glass_y = float(co_of(own)[corners, 1].max())  # the innermost glass
            m = np.array(facade.matrix_world.inverted())
            local = world[ring] @ m[:3, :3].T + m[:3, 3]
            np.testing.assert_allclose(local[:, 1], glass_y + 3.0, atol=1e-4)

    def test_floor_plan_reachable(self) -> None:
        footprint = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
        plan = building.floor_plan(footprint, rooms=5, seed=2)
        found = json.loads(str(plan[building.PLAN_RECORD]))
        rooms, doors = found["rooms"], found["doors"]
        self.assertEqual(len(rooms), 5)
        for room in rooms:
            corners = np.array(room["corners"])
            self.assertGreaterEqual(float(np.ptp(corners, axis=0).min()), 2.5 - 1e-9, room)
        reached, todo = {0}, [0]
        while todo:
            here = todo.pop()
            for door in doors:
                if here in door["rooms"]:
                    other = door["rooms"][1 - door["rooms"].index(here)]
                    if other not in reached:
                        reached.add(other)
                        todo.append(other)
        self.assertEqual(reached, set(range(5)))
        mesh = mesh_of(plan)
        self.assertEqual(set(face_ints(mesh, building.ROOM_ATTRIBUTE).tolist()) - {-1}, set(range(5)))
        tree = BVHTree.FromPolygons(co_of(mesh).tolist(), face_vertices(mesh))
        for door in doors:  # a door is a gap: a ray along the wall's normal through it meets no wall
            centre, normal = Vector((*door["centre"], 1.0)), Vector((*door["normal"], 0.0))
            hit = tree.ray_cast(centre - normal * 0.5, normal, 1.0)[0]
            self.assertIsNone(hit, door)
        with self.assertRaisesRegex(ValueError, "rooms"):
            building.floor_plan(footprint, rooms=40)
        with self.assertRaisesRegex(ValueError, "rooms"):
            building.floor_plan(footprint, rooms=0)


PLAIN = {"start": "floor", "floor_height": 3.0, "floor_rules": ["floor"],
         "rules": {"floor": {"split": "X", "parts": [{"size": "1r", "rule": "WALL"}]}}}
HEXAGON = [(8.0 * math.cos(a), 8.0 * math.sin(a)) for a in np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)]
#: Every terminal, the flags both ways, in one row (for the closed-terminal test).
SAMPLER = {"start": "row", "rules": {"row": {"split": "X", "parts": [
    *({"size": "2m", "rule": terminal} for terminal in grammar.TERMINALS),
    {"size": "2m", "rule": "WALL", "args": {"rusticated": True}},
    {"size": "2m", "rule": "ARCH_WINDOW", "args": {"keystone": True}}]}}}


class ClosedTest(unittest.TestCase):
    """Task 176: facades and buildings are closed solids, as Gate 1's ``manifold`` check asks."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def facades(self, made: bpy.types.Collection) -> list[bpy.types.Object]:
        found = [obj for obj in made.objects if building.RECORD in obj]
        return sorted(found, key=lambda obj: int(obj.name.rsplit("_", 1)[1]))

    def test_facades_are_closed(self) -> None:
        """Every style's facade, large and small, at several seeds, has no edge one face uses and
        none three faces do."""
        sizes = ((12.0, 15.0, 0), (12.0, 15.0, 1), (12.0, 15.0, 2), (12.0, 15.0, 3), (7.3, 9.1, 5), (5.0, 6.0, 0),
                 (3.0, 4.0, 0))
        for style in building.STYLES:
            built = 0
            for width, height, seed in sizes:
                with self.subTest(style=style, size=(width, height), seed=seed):
                    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                    try:
                        obj = building.facade(width, height, style=style, seed=seed)
                    except ValueError:  # a size the style's rules cannot fit
                        continue
                    built += 1
                    self.assertEqual(open_edges(obj), (0, 0))
            self.assertGreaterEqual(built, 5, style)

    def test_every_terminal_is_closed(self) -> None:
        """Each terminal, rusticated walls and keystones too, builds closed: one row of them all,
        and each alone between walls."""
        self.assertEqual(open_edges(building.facade(2.0 * (len(grammar.TERMINALS) + 2), 4.0, style=SAMPLER)), (0, 0))
        for terminal in grammar.TERMINALS:
            with self.subTest(terminal=terminal):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                alone = {"start": "row", "rules": {"row": {"split": "X", "parts": [
                    {"size": "1m", "rule": "WALL"}, {"size": "2m", "rule": terminal}, {"size": "1m", "rule": "WALL"}]}}}
                self.assertEqual(open_edges(building.facade(4.0, 4.0, style=alone)), (0, 0))

    def test_buildings_are_closed(self) -> None:
        """Every style's building, on a rectangle, an L and a hexagon, under every roof its
        footprint takes, is closed object by object: facades, roof and corners."""
        rectangle = [(0.0, 0.0), (12.0, 0.0), (12.0, 15.0), (0.0, 15.0)]
        for style in building.STYLES:
            for footprint, roofs in ((rectangle, building.ROOF_KINDS), (L_SHAPE, ("FLAT",)),
                                     (HEXAGON, ("FLAT", "HIP", "MANSARD"))):
                for roof in roofs:
                    with self.subTest(style=style, corners=len(footprint), roof=roof):
                        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                        made = building.mass(footprint, floors=2, style=style, roof=roof)
                        for obj in made.objects:
                            self.assertEqual(open_edges(obj), (0, 0), obj.name)

    def test_walls_are_mitred(self) -> None:
        """Where two facades meet, their walls meet on the corner's mitre: at a convex right angle
        each wall's back stops the wall's depth short of the corner, at a concave one it runs that
        far past it, and on a hexagon by the depth times tan(30 degrees)."""
        depth = building.WALL_DEPTH
        for footprint in (L_SHAPE, HEXAGON):
            with self.subTest(corners=len(footprint)):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                made = building.mass(footprint, floors=1, style=PLAIN)
                corners = np.array(footprint)
                unit = np.roll(corners, -1, axis=0) - corners
                unit /= np.linalg.norm(unit, axis=1)[:, None]
                before = np.roll(unit, 1, axis=0)
                turns = np.arctan2(before[:, 0] * unit[:, 1] - before[:, 1] * unit[:, 0], np.sum(before * unit, axis=1))
                mitres = depth * np.tan(turns / 2.0)
                facades = self.facades(made)
                self.assertEqual(len(facades), len(footprint))
                for k, obj in enumerate(facades):
                    co = co_of(mesh_of(obj))
                    back = co[np.abs(co[:, 1] - depth) < 1e-6]
                    width = float(record(obj)["width"])
                    np.testing.assert_allclose((back[:, 0].min(), back[:, 0].max()),
                                               (mitres[k], width - mitres[(k + 1) % len(footprint)]), atol=1e-6)

    def test_mitres_clamp_near_the_ends(self) -> None:
        """Beside openings near the ends, a mitre longer than the wall's first column is held to 45%
        of it (the back never crosses itself), one running past the far end stays as given, and the
        facade stays closed."""
        row = {"start": "row", "rules": {"row": {"split": "X", "parts": [
            {"size": "0.2m", "rule": "WALL"}, {"size": "1.2m", "rule": "WINDOW"}, {"size": "1r", "rule": "WALL"},
            {"size": "1.2m", "rule": "WINDOW"}, {"size": "0.3m", "rule": "WALL"}]}}}
        obj = building.facade(4.0, 3.0, style=row, ends=(1.0, -1.0))
        self.assertEqual(open_edges(obj), (0, 0))
        co = co_of(mesh_of(obj))
        back = co[np.abs(co[:, 1] - building.WALL_DEPTH) < 1e-6]
        np.testing.assert_allclose((back[:, 0].min(), back[:, 0].max()), (0.45 * 0.2, 5.0), atol=1e-6)

    def test_ends_are_checked(self) -> None:
        """``ends`` is two numbers, each at most 4 m either way; anything else is refused by name."""
        for bad, error in ((0.3, TypeError), ((0.3, "x"), TypeError), ((0.1, 0.2, 0.3), ValueError),
                           ((0.3, float("nan")), ValueError), ((5.0, 0.0), ValueError)):
            with self.subTest(ends=bad), self.assertRaisesRegex(error, "ends"):
                building.facade(4.0, 3.0, ends=bad)  # pyright: ignore[reportArgumentType] (MCP callers send any JSON)
        self.assertEqual(len(bpy.data.objects), 0)

    def test_bands_show_from_the_front(self) -> None:
        """A door's fanlight and a shop front's transom are seen from the street: the faces looking
        out at the leaf's depth (0.2 m) are its frame-slot leaf under glass, and at the shop
        front's glazing (0.1 m) glass, a frame band, glass."""
        row = {"start": "row", "rules": {"row": {"split": "X", "parts": [
            {"size": "1m", "rule": "WALL"}, {"size": "2m", "rule": "DOOR"}, {"size": "3m", "rule": "SHOPFRONT"},
            {"size": "1m", "rule": "WALL"}]}}}
        mesh = mesh_of(building.facade(7.0, 4.0, style=row))
        normals, centres, owners, face_slots = per_face(mesh, "normal", 3), per_face(mesh, "center", 3), cells_of(mesh), \
            slots(mesh)
        for cell, depth, wanted in ((1, 0.2, ["frame", "glass"]), (2, 0.1, ["glass", "frame", "glass"])):
            with self.subTest(cell=cell):
                mine = (normals[:, 1] < -0.99) & (owners == cell) & (np.abs(centres[:, 1] - depth) < 1e-6)
                order = np.argsort(centres[mine, 2])
                self.assertEqual([building.SLOTS[s] for s in face_slots[mine][order].tolist()], wanted)

    def test_facade_with_no_cells_is_empty(self) -> None:
        """A facade so narrow the grammar keeps none of its cells builds an empty object, as it did
        before the wall became a slab, mitred or not."""
        for ends in ((0.0, 0.0), (0.3, 0.3)):
            with self.subTest(ends=ends):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                obj = building.facade(1e-7, 3.0, ends=ends)
                self.assertEqual((len(mesh_of(obj).polygons), record(obj)["cells"]), (0, []))

    def test_closed_facade_cost(self) -> None:
        """Closing a facade at most doubles its faces: 12 x 15 m of VICTORIAN had 1,237 open."""
        self.assertLessEqual(len(mesh_of(building.facade(12.0, 15.0)).polygons), 2 * 1237)


class BuildingMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for buildings (G34) and the shared point lists (Phase C)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def facades(self, made: bpy.types.Collection) -> list[bpy.types.Object]:
        found = [obj for obj in made.objects if building.RECORD in obj]
        return sorted(found, key=lambda obj: int(obj.name.rsplit("_", 1)[1]))

    def test_unpicked_options_args_are_checked(self) -> None:
        """A terminal's arguments are checked on every part and option, not only those a seed
        picked: an option of weight 0 with a bad argument is refused."""
        for terminal, args, error in (("WINDOW", {"shutters": True}, ValueError),
                                      ("LATTICE_WINDOW", {"lattice": "fine"}, TypeError)):
            style = {"start": "row", "rules": {
                "row": {"split": "X", "parts": [{"size": "1r", "rule": "pick"}]},
                "pick": {"choose": [{"rule": "WALL", "weight": 1.0}, {"rule": terminal, "weight": 0.0, "args": args}]}}}
            with self.subTest(terminal=terminal), self.assertRaisesRegex(error, f"{terminal}.*{next(iter(args))}"):
                _ = building.facade(4.0, 3.0, style=style)

    def test_negative_seeds_differ(self) -> None:
        """A seed and its negative give different results: random.Random seeds an int by its
        absolute value, so the tools take a negative seed modulo 2**64."""
        rules = {"row": {"split": "X", "parts": [{"size": "~1m", "rule": "pick"}]},
                 "pick": {"choose": [{"rule": "WALL"}, {"rule": "WINDOW"}]}}

        def picks(seed: int) -> list[str]:
            return [cell.rule for cell in grammar.evaluate(rules, "row", 40.0, 3.0, seed=seed)]

        self.assertEqual(picks(5), picks(5))
        self.assertNotEqual(picks(5), picks(-5))
        footprint = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
        rooms = [json.loads(str(building.floor_plan(footprint, rooms=5, seed=s)[building.PLAN_RECORD]))["rooms"]
                 for s in (2, -2)]
        self.assertNotEqual(rooms[0], rooms[1])

    def test_pinched_footprints_are_refused(self) -> None:
        """A footprint whose corner touches another of its sides (no proper crossing) is refused."""
        counts = (len(bpy.data.objects), len(bpy.data.collections))
        for outline in ([(0, 0), (4, 0), (4, 4), (8, 4), (8, 8), (4, 8), (4, 4), (0, 4)],  # two squares at a corner
                        [(0, 0), (8, 0), (8, 8), (4, 0), (0, 8)]):  # a corner on the first side
            with self.subTest(outline=outline), self.assertRaisesRegex(ValueError, "footprint.*touches"):
                _ = building.mass(outline, floors=1, style="MODERN")
        self.assertEqual((len(bpy.data.objects), len(bpy.data.collections)), counts)

    def test_narrow_footprint_is_refused(self) -> None:
        """A FLAT roof's parapet, 0.25 m thick, on a footprint 0.4 m wide would turn inside out:
        refused, naming the footprint."""
        with self.assertRaisesRegex(ValueError, "footprint.*narrow"):
            _ = building.mass([(0.0, 0.0), (10.0, 0.0), (10.0, 0.4), (0.0, 0.4)], floors=1, style=PLAIN)
        _ = building.mass([(0.0, 0.0), (10.0, 0.0), (10.0, 0.8), (0.0, 0.8)], floors=1, style=PLAIN)  # its coping ring 0.2 m wide

    def test_flat_roof_as_narrow_as_its_deck_allows(self) -> None:
        """A FLAT roof takes any footprint its deck fits in (over twice the wall's depth): where
        the coping cannot also come in past the parapet, it only comes out, and stays closed."""
        for width in (0.62, 0.68):
            with self.subTest(width=width):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                made = building.mass([(0.0, 0.0), (width, 0.0), (width, 3.0), (0.0, 3.0)], floors=1,
                                     style="VICTORIAN", roof="FLAT")
                for obj in made.objects:
                    self.assertEqual(open_edges(obj), (0, 0), obj.name)
                (roof,) = [obj for obj in made.objects if obj.name.endswith("_roof")]
                co = world_co(roof)
                top = co[:, 2].max()
                coping = co[co[:, 2] > top - 1e-6]
                self.assertAlmostEqual(float(coping[:, 0].min()), -0.05, places=5)  # out over the wall
                self.assertAlmostEqual(float(coping[:, 0].max()), width + 0.05, places=5)

    def test_interior_cards_name_a_corrupt_record(self) -> None:
        """A facade whose record is not JSON is named in the error, not left to json's message."""
        made = building.mass(RECT, floors=1)
        facade = self.facades(made)[0]
        facade[building.RECORD] = "{broken"
        with self.assertRaisesRegex(ValueError, re.escape(facade.name)):
            _ = building.interior_cards(made)

    def test_mirrored_facade_keeps_cards_behind_its_glass(self) -> None:
        """A facade mirrored by a negative Y scale gets its cards behind its glass, in its own
        depth, looking out as its wall does."""
        made = building.mass(RECT, floors=2)
        facade = self.facades(made)[0]
        facade.scale.y = -1.0
        bpy.context.view_layer.update()
        cards = building.interior_cards(made, depth=3.0)
        placed = json.loads(str(cards[building.CARDS_RECORD]))["cards"]
        mesh, own = mesh_of(cards), mesh_of(facade)
        world = world_co(cards)
        m = np.array(facade.matrix_world.inverted())
        out = np.array(facade.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0)))
        glass = building.SLOTS.index("glass")
        checked = 0
        for k, (ring, card) in enumerate(zip(face_vertices(mesh), placed, strict=True)):
            if card["facade"] != facade.name:
                continue
            mine = (cells_of(own) == card["cell"]) & (slots(own) == glass)
            corners = sorted({v for j, face in enumerate(face_vertices(own)) if mine[j] for v in face})
            glass_y = float(co_of(own)[corners, 1].max())
            local = world[ring] @ m[:3, :3].T + m[:3, 3]
            np.testing.assert_allclose(local[:, 1], glass_y + 3.0, atol=1e-4)
            self.assertGreater(float(np.dot(np.array(mesh.polygons[k].normal), out)), 0.0)
            checked += 1
        self.assertGreater(checked, 0)

    def test_long_names_keep_their_suffixes(self) -> None:
        """A building named near Blender's 255-byte limit keeps each object's suffix, its name
        cut instead."""
        made = building.mass(RECT, floors=1, name="b" * 250)
        names = [obj.name for obj in made.objects]
        for k in range(4):
            self.assertTrue(any(name.endswith(f"_facade_{k}") for name in names), names)
        self.assertTrue(any(name.endswith("_roof") for name in names), names)
        self.assertTrue(building.interior_cards(made).name.endswith("_interiors"))

    def test_clockwise_footprint_facades_face_out(self) -> None:
        """Every facade of a clockwise footprint looks out of the building."""
        made = building.mass(RECT[::-1], floors=1)
        centre = np.mean(np.array(RECT), axis=0)
        facades = self.facades(made)
        self.assertEqual(len(facades), 4)
        for obj in facades:
            out = np.array(obj.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0)))[:2]
            middle = np.array(obj.matrix_world @ Vector((record(obj)["width"] / 2.0, 0.0, 0.0)))[:2]
            self.assertGreater(float(np.dot(out, middle - centre)), 0.0, obj.name)

    def test_failed_mass_keeps_existing_materials(self) -> None:
        """A failed building takes away only the materials it made: one already there stays."""
        _ = bpy.data.materials.new("AgentFacade_wall")
        module = importlib.import_module("agent.building.mass")
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.collections))
        with mock.patch.object(module, "_corners", side_effect=RuntimeError("late")), \
                self.assertRaisesRegex(RuntimeError, "late"):
            _ = building.mass(RECT, floors=1)
        self.assertIn("AgentFacade_wall", bpy.data.materials)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials),
                          len(bpy.data.collections)), counts)

    def test_points_refuse_bools_strings_and_overflow(self) -> None:
        """A point list (shapes.core.points) takes numbers only: a string or a bool is a
        TypeError naming it, an int too large for a float a ValueError."""
        for label, bad, error in (("string", [(0, 0), (10, 0), (10, "8"), (0, 8)], TypeError),
                                  ("bool", [(0, 0), (10, 0), (10, True), (0, 8)], TypeError),
                                  ("overflow", [(0, 0), (10, 0), (10, 10**400), (0, 8)], ValueError)):
            with self.subTest(label), self.assertRaisesRegex(error, "footprint"):
                _ = building.mass(bad, floors=1)  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)

if __name__ == "__main__":
    _ = unittest.main()
