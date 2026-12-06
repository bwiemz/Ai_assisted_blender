# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of ``validate_gap6``'s own wiring and summary, in Blender (it imports ``bpy``)::

    blender -b --factory-startup --python-exit-code 1 \\
        --python tools/agent/test_bootstrap.py -- tools/agent/test_validate_gap6.py
"""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import bench_defects  # pyright: ignore[reportImplicitRelativeImport] (run beside it: test_bootstrap puts tools/agent on sys.path)
import bmesh
import bpy
import validate_gap6  # pyright: ignore[reportImplicitRelativeImport] (run beside it: test_bootstrap puts tools/agent on sys.path)
from agent import parts
from mathutils import Matrix


class ValidateGap6Test(unittest.TestCase):
    def test_by_tier(self) -> None:
        """Only steps that ran count; an asset's failed checks count once per check name."""
        records: dict[str, dict[str, Any]] = {
            "gate:A": {"status": "ok", "tier": "T2", "passed": True, "failed": []},
            "gate:B": {"status": "ok", "tier": "T2", "passed": False,
                       "failed": [{"name": "silhouette", "view": "front"}, {"name": "silhouette", "view": "right"},
                                  {"name": "triangles"}]},
            "gate:C": {"status": "failed", "tier": "T1"},
            "gate:D": {"status": "ok", "tier": "T3", "passed": False, "failed": [{"name": "manifold"}]},
        }
        self.assertEqual(validate_gap6.by_tier(records), {
            "T2": {"assets": 2, "passed": 1, "failed_checks": {"silhouette": 1, "triangles": 1}},
            "T3": {"assets": 1, "passed": 0, "failed_checks": {"manifold": 1}},
        })

    def test_inject_target_is_the_largest_part_by_area(self) -> None:
        """
        The largest part by area of all the asset's meshes, not on the mesh with the most faces;
        a mesh without parts counts whole.
        """
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        assert scene is not None

        def grid(name: str, segments: int, size: float, at: float = 0.0) -> bpy.types.Object:
            bm = bmesh.new()
            _ = bmesh.ops.create_grid(bm, x_segments=segments, y_segments=segments, size=size,
                                      matrix=Matrix.Translation((at, 0.0, 0.0)))
            mesh = bpy.data.meshes.new(name)
            bm.to_mesh(mesh)
            bm.free()
            obj = bpy.data.objects.new(name, mesh)
            scene.collection.objects.link(obj)
            return obj

        two = grid("Two", 4, 0.1)  # 16 small faces
        bm = bmesh.new()
        bm.from_mesh(cast(bpy.types.Mesh, two.data))
        _ = bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=2.0,
                                  matrix=Matrix.Translation((5.0, 0.0, 0.0)))  # 1 big face
        bm.to_mesh(cast(bpy.types.Mesh, two.data))
        bm.free()
        _ = parts.assign(two, ["many"] * 16 + ["big"])
        dense = grid("Dense", 20, 0.5)  # the most faces, all small
        _ = parts.assign(dense, ["dense"] * 400)
        wide = grid("Wide", 1, 10.0)  # no parts, larger than any part
        plain = bpy.data.objects.new("Plain", bpy.data.meshes.new("Plain"))
        scene.collection.objects.link(plain)
        self.assertEqual(validate_gap6.inject_target({"objects": ["Dense", "Two", "Plain"]}),
                         {"object": "Two", "part": "big"})
        self.assertEqual(validate_gap6.inject_target({"objects": ["Two", wide.name]}), {"object": "Wide"})
        self.assertEqual(validate_gap6.inject_target({"objects": ["Plain"]}), {"object": "Plain"})

    def test_bible_panels_cover_what_dino_scores(self) -> None:
        """
        dino compares each CLAY and SILHOUETTE panel the bench sends with the bible's renders of
        the same pass and view, so the bible draws exactly those.
        """
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        _ = bpy.ops.mesh.primitive_cube_add()
        with tempfile.TemporaryDirectory() as tmp:
            rh = Path(tmp) / "rh"
            rh.mkdir()
            _ = bpy.ops.export_scene.fbx(filepath=str(rh / "Cube.fbx"))
            asset = validate_gap6.Asset("Cube", "Cube.fbx", "T3", "prop", "a cube")
            drawn = validate_gap6.bible_panels(rh, asset, Path(tmp) / "bible")
            listed = json.loads((Path(drawn["folder"]) / "panels.json").read_text(encoding="utf-8"))["panels"]
            bible = {(p["pass"], p["view"]) for p in listed}

            class Critic:
                def __init__(self) -> None:
                    self.sent: list[dict[str, str]] = []

                def score(self, images: list[dict[str, str]], *_args: object, **_kwargs: object) -> dict[str, Any]:
                    self.sent.extend(images)
                    return {"available": False, "reason": "a test"}

            critic = Critic()
            meshes = [obj for obj in bpy.data.objects if obj.type == 'MESH']
            _ = bench_defects.encoder_scores((critic, None), meshes, asset.text, Path(tmp) / "panels")
            scored = {(p["pass"], p["view"]) for p in critic.sent if p["pass"] in ("CLAY", "SILHOUETTE")}
        self.assertTrue(scored)
        self.assertEqual(bible, scored)

    def test_block_without_rh_assets(self) -> None:
        """
        With an empty scratch copy, each RH asset's steps are skipped (not failed), and the block's
        buildings go through parts, the gate and their sheets, recorded in the run's own label
        store.
        """
        old = os.environ.get("BLENDER_AGENT_LABELS")
        with tempfile.TemporaryDirectory() as tmp:
            rh, out = Path(tmp) / "rh", Path(tmp) / "out"
            rh.mkdir()
            try:
                code = validate_gap6.main([str(rh), str(out), "--only", "import,parts,gate,sheets,bible",
                                           "--no-critic"])
                self.assertEqual(os.environ["BLENDER_AGENT_LABELS"], str((out / "labels").resolve()))
            finally:
                if old is None:
                    os.environ.pop("BLENDER_AGENT_LABELS", None)
                else:
                    os.environ["BLENDER_AGENT_LABELS"] = old
            results = json.loads((out / "results.json").read_text(encoding="utf-8"))
            steps = results["steps"]
            self.assertEqual(code, 0, {k: v.get("error") for k, v in steps.items() if v["status"] == "failed"})
            for asset in validate_gap6.ASSETS:
                self.assertEqual(steps[f"import:{asset.name}"]["status"], "skipped")
                self.assertIn("missing", steps[f"import:{asset.name}"]["reason"])
                self.assertEqual(steps[f"gate:{asset.name}:open"]["status"], "skipped")
            for asset in validate_gap6.BIBLE:
                self.assertEqual(steps[f"bible:{asset.name}"]["status"], "skipped")
            block = steps[f"import:{validate_gap6.BLOCK}"]
            self.assertEqual(block["status"], "ok")
            buildings = int(block["buildings"])
            self.assertGreater(buildings, 0)
            gated = [k for k in steps if k.startswith(f"gate:{validate_gap6.BLOCK}/")]
            self.assertEqual(len(gated), buildings)
            self.assertEqual(results["summary"]["gate_by_tier"]["T3"]["assets"], buildings)
            conn = sqlite3.connect(out / "labels" / "labels.sqlite")
            try:
                kinds = sorted(row[0] for row in conn.execute("SELECT kind FROM sheets"))
            finally:
                conn.close()
            self.assertEqual(kinds, ["diagnostic"] * buildings + ["panels"] * buildings)


if __name__ == "__main__":
    _ = unittest.main()
