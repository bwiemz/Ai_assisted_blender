# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Gate 1's silhouette check against concept views, per view and region, and calibrating its thresholds."""

import math
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import agent_labels
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import gate, parts, reference, snapshot
from mathutils import Matrix

Mask = npt.NDArray[np.bool_]


def block(name: str, size: tuple[float, float, float], centre: tuple[float, float, float],
          part: str | None = None) -> bpy.types.Object:
    """A box of ``size`` around ``centre`` (the object at the origin), every face in ``part``."""
    bm = bmesh.new()
    mesh = bpy.data.meshes.new(name)
    try:
        _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.LocRotScale(centre, None, size))
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    if part is not None:
        _ = parts.assign(obj, [part] * len(mesh.polygons))
    bpy.context.view_layer.update()
    return obj


def figure(*, arm: bool = False) -> list[bpy.types.Object]:
    """A body with a hair cap on top (its faces the part ``hair_top``), and an arm held out front-right."""
    made = [block("Body", (0.4, 0.3, 1.5), (0.0, 0.0, 0.75)),
            block("Hair", (0.36, 0.36, 0.25), (0.0, 0.0, 1.625), "hair_top")]
    if arm:
        made.append(block("Arm", (0.3, 0.1, 0.1), (0.35, -0.25, 1.0)))
    return made


def own_masks(objects: list[bpy.types.Object], view: str) -> dict[str, Mask]:
    """The objects' whole silhouette and their hair's and body's visible pixels in ``view``, top row first."""
    buffer = snapshot.gbuffer(objects, view, size=512)
    hair = buffer.object == buffer.names.index("Hair")
    covered = buffer.tri >= 0
    return {"all": covered[::-1].copy(), "hair": hair[::-1].copy(), "body": (covered & ~hair)[::-1].copy()}


def accepted(value: float) -> dict[str, Any]:
    """An accepted asset's report: a front silhouette scoring ``value`` whole and 0.1 less on the hair."""
    entry = {"gate": "G1", "passed": True, "threshold": 0.85, "detail": {}}
    return {"passed": True, "tier": "T1", "kind": "character", "advisory": [], "checks": [
        {**entry, "name": "silhouette", "view": "front", "region": "all", "value": value},
        {**entry, "name": "silhouette", "view": "front", "region": "hair", "value": value - 0.1}]}


def silhouettes(result: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(c["view"], c["region"]): c for c in result["checks"] if c["name"] == "silhouette"}


class GateSilhouetteTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.old: str | None = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(self.tmp.name) / "labels")

    @override
    def tearDown(self) -> None:
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def test_align_recovers_yaw(self) -> None:
        objs = figure(arm=True)
        for obj in objs:
            obj.rotation_euler.z = math.radians(8.0)
        bpy.context.view_layer.update()
        concept = reference.silhouette(objs, "front", origin="TOP", size=512)
        for obj in objs:
            obj.rotation_euler.z = 0.0
        bpy.context.view_layer.update()
        fit = reference.align(objs, concept, "front", origin="TOP")
        self.assertAlmostEqual(fit["yaw"], 8.0, delta=1.0)
        self.assertGreaterEqual(fit["iou"], 0.97)
        self.assertFalse(fit["mirrored"])
        self.assertEqual([o.rotation_euler.z for o in objs], [0.0] * 3)  # the scene is not changed
        # The fit maps the model's render onto the concept: a concept drawn at half the size.
        half = reference.silhouette(objs, "front", origin="TOP", size=256)
        fit = reference.align(objs, half, "front", origin="TOP", yaw_range=0.0, steps=1)
        self.assertEqual(fit["yaw"], 0.0)
        self.assertAlmostEqual(fit["scale"], 0.5, delta=0.02)
        self.assertEqual(len(fit["offset"]), 2)
        for value in fit["offset"]:
            self.assertLessEqual(abs(value), 3.0)

    def test_silhouette_per_view_region(self) -> None:
        body, hair = figure()
        concept = {"front": own_masks([body, hair], "front"), "side": own_masks([body, hair], "right"),
                   "back": own_masks([body, hair], "back")}
        result = gate.check([body, hair], "T3", "prop", concept=concept, origin="TOP")
        found = silhouettes(result)
        self.assertEqual(set(found), {(v, r) for v in ("front", "right", "back") for r in ("all", "hair", "body")})
        for key, entry in found.items():
            self.assertIs(entry["passed"], True, (key, entry))
            self.assertEqual(entry["gate"], "G1")
        self.assertEqual(found[("front", "all")]["threshold"], 0.85)
        self.assertEqual(found[("front", "hair")]["threshold"], 0.70)
        self.assertEqual(found[("right", "all")]["threshold"], 0.80)
        self.assertEqual(found[("right", "hair")]["threshold"], 0.65)
        mesh = hair.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.transform(Matrix.Translation((0.0, 0.0, 1.625)) @ Matrix.Scale(1.3, 4) @ Matrix.Translation((0.0, 0.0, -1.625)))
        mesh.update()
        bpy.context.view_layer.update()
        found = silhouettes(gate.check([body, hair], "T3", "prop", concept=concept, origin="TOP"))
        for view in ("front", "right", "back"):
            self.assertIs(found[(view, "hair")]["passed"], False, found[(view, "hair")])
            whole = found[(view, "all")]
            self.assertGreaterEqual(whole["value"], whole["threshold"] - 0.05, whole)

    def test_missing_region_mask_is_unmeasured(self) -> None:
        body, hair = figure()
        masks = own_masks([body, hair], "front")
        result = gate.check([body, hair], "T3", "prop", concept={"front": {"all": masks["all"]}}, origin="TOP")
        found = silhouettes(result)
        self.assertIs(found[("front", "all")]["passed"], True)
        for region in ("hair", "body"):
            entry = found[("front", region)]
            self.assertIsNone(entry["passed"], entry)
            self.assertIsNone(entry["value"], entry)
        self.assertTrue(result["passed"], result["checks"])
        # A bare mask is the whole silhouette.
        found = silhouettes(gate.check([body, hair], "T3", "prop", concept={"front": masks["all"]}, origin="TOP"))
        self.assertIs(found[("front", "all")]["passed"], True)
        self.assertIsNone(found[("front", "hair")]["passed"])

    def test_concept_refuses_bad_input(self) -> None:
        body, hair = figure()
        masks = own_masks([body, hair], "front")
        with self.assertRaisesRegex(ValueError, "origin"):
            _ = gate.check([body, hair], "T3", "prop", concept={"front": masks["all"]})
        with self.assertRaisesRegex(ValueError, "face"):
            _ = gate.check([body, hair], "T3", "prop", concept={"front": {"all": masks["all"], "face": masks["hair"]}},
                           origin="TOP")
        with self.assertRaisesRegex(ValueError, "all"):
            _ = gate.check([body, hair], "T3", "prop", concept={"front": {"hair": masks["hair"]}}, origin="TOP")
        with self.assertRaisesRegex(ValueError, "view"):
            _ = gate.check([body, hair], "T3", "prop", concept={"frnot": masks["all"]}, origin="TOP")
        with self.assertRaisesRegex(TypeError, "concept"):
            _ = gate.check([body, hair], "T3", "prop", concept=cast_any([masks["all"]]), origin="TOP")
        with self.assertRaisesRegex(ValueError, "yaw_range"):
            _ = reference.align([body, hair], masks["all"], "front", origin="TOP", yaw_range=-1.0)
        with self.assertRaisesRegex(ValueError, "steps"):
            _ = reference.align([body, hair], masks["all"], "front", origin="TOP", steps=0)

    def test_align_offset_follows_the_concept(self) -> None:
        """A concept drawn further right (down) puts the model's pixels further right (down) (D8)."""
        objs = figure(arm=True)
        concept = reference.silhouette(objs, "front", origin="TOP", size=512)
        margin = 40
        for dx, dy in ((40, 0), (-40, 0), (0, 30), (0, -30)):
            with self.subTest(dx=dx, dy=dy):
                moved = np.zeros((512 + 2 * margin, 512 + 2 * margin), dtype=np.bool_)
                moved[margin + dy:margin + dy + 512, margin + dx:margin + dx + 512] = concept
                fit = reference.align(objs, moved, "front", origin="TOP", yaw_range=0.0, steps=1)
                self.assertAlmostEqual(fit["scale"], 1.0, delta=0.02)
                self.assertAlmostEqual(fit["offset"][0] - margin, dx, delta=3.0)
                self.assertAlmostEqual(fit["offset"][1] - margin, dy, delta=3.0)

    def test_mirrored_side_concept(self) -> None:
        """A side concept drawn facing the other way is matched mirrored at gate level, and the entry says so (D8)."""
        objs = figure(arm=True)
        masks = own_masks(objs, "right")
        flipped = {region: np.ascontiguousarray(mask[:, ::-1]) for region, mask in masks.items()}
        self.assertFalse(np.array_equal(masks["all"], flipped["all"]))  # the arm makes the side view lopsided
        for concept, mirrored in ((masks, False), (flipped, True)):
            found = silhouettes(gate.check(objs, "T3", "prop", concept={"side": concept}, origin="TOP"))
            for region in ("all", "hair", "body"):
                with self.subTest(mirrored=mirrored, region=region):
                    entry = found[("right", region)]
                    self.assertIs(entry["passed"], True, entry)
                    self.assertIs(entry["detail"]["mirrored"], mirrored, entry)

    def test_gate_entry_gives_the_turn(self) -> None:
        """A model turned from its concept is turned back before it is scored, and the entry gives the turn (D8)."""
        objs = figure(arm=True)
        for obj in objs:
            obj.rotation_euler.z = math.radians(8.0)
        bpy.context.view_layer.update()
        concept = {"front": own_masks(objs, "front")}
        for obj in objs:
            obj.rotation_euler.z = 0.0
        bpy.context.view_layer.update()
        found = silhouettes(gate.check(objs, "T3", "prop", concept=concept, origin="TOP"))
        for region in ("all", "hair", "body"):
            entry = found[("front", region)]
            self.assertAlmostEqual(entry["detail"]["yaw"], 8.0, delta=1.0, msg=region)
            self.assertIs(entry["passed"], True, entry)

    def test_calibrate_rolls_back(self) -> None:
        """A threshold that fails to write leaves none of calibrate's thresholds stored (D8)."""
        reports = [accepted(v) for v in (0.80, 0.84, 0.88, 0.92, 0.96)]
        real = agent_labels.set_threshold
        calls: list[int] = []

        def failing(*args: Any, **kwargs: Any) -> None:
            calls.append(1)
            if len(calls) == 2:
                raise sqlite3.OperationalError("disk I/O error")
            real(*args, **kwargs)

        with mock.patch.object(agent_labels, "set_threshold", side_effect=failing), \
                self.assertRaisesRegex(sqlite3.OperationalError, "disk I/O"):
            _ = gate.calibrate(reports)
        self.assertEqual(len(calls), 2)
        conn = agent_labels.connect()
        try:
            stored = [agent_labels.threshold(conn, "G1", "silhouette", tier="T1", kind="character", view="front",
                                             region=region) for region in ("all", "hair")]
        finally:
            conn.close()
        self.assertEqual(stored, [None, None])

    def test_calibrate_from_accepted(self) -> None:
        values = [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]

        def report(value: float) -> dict[str, Any]:
            entry = {"gate": "G1", "passed": True, "threshold": 0.85, "detail": {}}
            return {"passed": True, "tier": "T1", "kind": "character", "advisory": [], "checks": [
                {**entry, "name": "silhouette", "view": "front", "region": "all", "value": value},
                {**entry, "name": "silhouette", "view": "front", "region": "hair", "value": value - 0.1},
                {**entry, "name": "silhouette", "view": "front", "region": "body", "value": None, "passed": None},
                {**entry, "name": "manifold", "view": None, "region": None, "value": 0.0, "threshold": 0.0}]}

        reports = [report(v) for v in values]
        out = gate.calibrate(reports)
        self.assertEqual(out["n"], 10)
        rows = {(t["check"], t["view"], t["region"]): t for t in out["thresholds"]}
        self.assertEqual(set(rows), {("silhouette", "front", "all"), ("silhouette", "front", "hair")})
        expected = round(float(np.quantile(values, 0.05)) - 0.02, 4)
        self.assertAlmostEqual(rows[("silhouette", "front", "all")]["value"], expected, places=4)
        self.assertEqual((rows[("silhouette", "front", "all")]["tier"], rows[("silhouette", "front", "all")]["kind"]),
                         ("T1", "character"))
        conn = agent_labels.connect()
        try:
            stored = agent_labels.threshold(conn, "G1", "silhouette", tier="T1", kind="character", view="front",
                                            region="all")
        finally:
            conn.close()
        self.assertIsNotNone(stored)
        self.assertAlmostEqual(stored or 0.0, expected, places=4)
        with self.assertRaisesRegex(ValueError, "reports"):
            _ = gate.calibrate(reports[:4])
        with self.assertRaisesRegex(ValueError, "quantile"):
            _ = gate.calibrate(reports, quantile=1.5)


def cast_any(value: object) -> Any:
    return value


if __name__ == "__main__":
    _ = unittest.main()
