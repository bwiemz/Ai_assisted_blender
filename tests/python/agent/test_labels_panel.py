# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# (tmp, folder and old are set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false
# The add-on's operators and panel are registered at run time, unknown to the bpy stubs; so is
# addon_utils' error handler:
# pyright: reportAttributeAccessIssue=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

"""The Asset review panel's verdict buttons (explicit labels; Approve also exports) and gate.record_implicit."""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import addon_utils
import agent_labels
import bpy
from agent import gate


def cube(name: str) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    assert obj is not None
    obj.name = name
    return obj


def make_active(obj: bpy.types.Object) -> None:
    for other in bpy.context.view_layer.objects:
        other.select_set(other == obj)
    bpy.context.view_layer.objects.active = obj


class LabelsPanelTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    folder: Path
    old: str | None

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.old = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(self.folder / "labels")
        _ = addon_utils.enable("agent_bridge", default_set=True)

    @override
    def tearDown(self) -> None:
        addon_utils.disable("agent_bridge", default_set=True)
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def prefs(self) -> Any:
        return bpy.context.preferences.addons["agent_bridge"].preferences

    def labels(self) -> list[tuple[Any, ...]]:
        conn = agent_labels.connect()
        try:
            return [tuple(row) for row in conn.execute(
                "SELECT asset_id, verdict, tags, note, source, weight FROM labels ORDER BY id")]
        finally:
            conn.close()

    def test_approve_writes_label_and_exports(self) -> None:
        crate = cube("Crate")
        make_active(crate)
        self.prefs().export_dir = str(self.folder / "export")
        self.assertEqual(bpy.ops.agent_bridge.approve_export(), {'FINISHED'})
        asset = str(crate["agent_asset_id"])  # tagged on its first verdict
        self.assertEqual(self.labels(), [(asset, "ACCEPT", "", "", "panel", 1.0)])
        manifest = self.folder / "export" / "Crate" / "manifest.json"
        self.assertTrue(manifest.is_file())
        self.assertEqual(json.loads(manifest.read_text(encoding="utf-8"))["target"], "UE5")
        conn = agent_labels.connect()
        try:
            row = conn.execute("SELECT tier, kind FROM assets WHERE asset_id = ?", (asset,)).fetchone()
        finally:
            conn.close()
        self.assertEqual(tuple(row), ("T2", "prop"))
        barrel = cube("Barrel")
        make_active(barrel)
        self.prefs().export_dir = ""
        with self.assertRaisesRegex(RuntimeError, "export folder"):
            _ = bpy.ops.agent_bridge.approve_export()
        self.assertEqual(len(self.labels()), 1)  # refused before anything was written
        self.assertNotIn("agent_asset_id", barrel.keys())
        self.prefs().export_dir = "export"  # relative: a preference belongs to no file
        with self.assertRaisesRegex(RuntimeError, "export folder"):
            _ = bpy.ops.agent_bridge.approve_export()
        empty = bpy.data.objects.new("Marker", None)
        bpy.context.scene.collection.objects.link(empty)
        make_active(empty)
        self.prefs().export_dir = str(self.folder / "export")
        with self.assertRaisesRegex(RuntimeError, "no mesh"):
            _ = bpy.ops.agent_bridge.approve_export()
        self.assertEqual(len(self.labels()), 1)
        barrel.scale = (-1.0, 1.0, 1.0)  # an export check refuses a negative scale
        make_active(barrel)
        self.assertEqual(bpy.ops.agent_bridge.approve_export(), {'FINISHED'})  # the verdict stands
        self.assertEqual(self.labels()[-1], (str(barrel["agent_asset_id"]), "ACCEPT", "", "", "panel", 1.0))
        self.assertFalse((self.folder / "export" / "Barrel").exists())

    def test_reject_writes_tags(self) -> None:
        sword = cube("Sword")
        asset = gate.tag_asset([sword], tier="T1", kind="weapon")
        strap = cube("Strap")
        strap.parent = sword
        make_active(strap)  # a part of the asset: its root's asset is judged
        self.assertEqual(bpy.ops.agent_bridge.reject_defect(silhouette=True, topology=True, note="melted rim"),
                         {'FINISHED'})
        _ = bpy.ops.agent_bridge.reject_defect()
        self.assertEqual(self.labels(), [(asset, "REJECT", "ST", "melted rim", "panel", 1.0),
                                         (asset, "REJECT", "", "", "panel", 1.0)])
        self.assertEqual(sword["agent_tier"], "T1")  # a tagged asset keeps its tier and kind

    def test_failed_label_leaves_the_root_untagged(self) -> None:
        """A verdict whose label cannot be written leaves an untagged asset's root as it was (D23)."""
        lamp = cube("Lamp")
        lamp["agent_tier"] = "T3"  # a tier from before, but no asset id: not tagged
        make_active(lamp)
        with mock.patch.object(agent_labels, "add_label", side_effect=sqlite3.OperationalError("database is locked")), \
                self.assertRaisesRegex(RuntimeError, "locked"):
            _ = bpy.ops.agent_bridge.reject_defect(tier="T2", kind="prop")
        self.assertIsNone(lamp.get("agent_asset_id"))
        self.assertEqual(lamp.get("agent_tier"), "T3")
        self.assertIsNone(lamp.get("agent_kind"))
        self.assertEqual(self.labels(), [])

    def test_implicit_weights(self) -> None:
        promoted = gate.record_implicit("asset01", "promoted")
        regenerated = gate.record_implicit("asset02", "regenerated")
        won = gate.record_implicit("asset03", "polish_win", pair="asset02")
        self.assertEqual((promoted["table"], regenerated["table"], won["table"]), ("labels", "labels", "pairs"))
        for found in (promoted, regenerated, won):
            with self.subTest(event=found["event"]):
                self.assertEqual(found["weight"], agent_labels.IMPLICIT_WEIGHT[found["event"]])
                self.assertLess(found["weight"], 1.0)  # below an explicit label's
        self.assertEqual(self.labels(), [("asset01", "ACCEPT", "", "", "implicit", 0.5),
                                         ("asset02", "REJECT", "", "", "implicit", 0.5)])
        conn = agent_labels.connect()
        try:
            pair = tuple(conn.execute("SELECT a, b, winner, consistent, source, weight FROM pairs").fetchone())
        finally:
            conn.close()
        self.assertEqual(pair, ("asset03", "asset02", "A", 1, "implicit", 0.3))
        for args, kwargs, error, word in ((("asset01", "liked"), {}, ValueError, "event"),
                                          (("asset01", "polish_win"), {}, ValueError, "pair"),
                                          (("asset01", "promoted"), {"pair": "asset02"}, ValueError, "pair"),
                                          (("asset01", "polish_win"), {"pair": "asset01"}, ValueError, "pair"),
                                          ((3, "promoted"), {}, TypeError, "asset_id")):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaisesRegex(error, word):
                _ = gate.record_implicit(*args, **kwargs)  # pyright: ignore[reportArgumentType] (wrong on purpose)
        self.assertEqual(len(self.labels()), 2)  # refused events write nothing

    def test_panel_registered(self) -> None:
        # The add-on's module, imported once the add-on is enabled:
        from agent_bridge import labels_panel

        panel = bpy.types.AGENT_BRIDGE_PT_asset_review
        self.assertEqual((panel.bl_space_type, panel.bl_region_type, panel.bl_category, panel.bl_label),
                         ('VIEW_3D', 'UI', "Agent", "Asset review"))
        self.assertEqual(bpy.ops.agent_bridge.approve_export.get_rna_type().name, "Approve & Export to UE5")
        self.assertEqual(bpy.ops.agent_bridge.reject_defect.get_rna_type().name, "Reject + Log Defect")
        for op in (bpy.ops.agent_bridge.approve_export, bpy.ops.agent_bridge.reject_defect):
            props = op.get_rna_type().properties
            self.assertEqual(tuple(item.identifier for item in props["tier"].enum_items), gate.TIERS)
            self.assertEqual(tuple(item.identifier for item in props["kind"].enum_items), gate.KINDS)
        self.assertIsNone(labels_panel.review(bpy.context))  # no active object: nothing to review
        crate = cube("Crate")
        make_active(crate)
        state = labels_panel.review(bpy.context)
        assert state is not None
        self.assertEqual((state["root"], state["asset_id"], state["toon"]), ("Crate", None, "no"))
        addon_utils.disable("agent_bridge", default_set=True)
        self.assertFalse(hasattr(bpy.types, "AGENT_BRIDGE_PT_asset_review"))  # unregistered with the add-on
        _ = addon_utils.enable("agent_bridge", default_set=True)


if __name__ == "__main__":
    unittest.main()
