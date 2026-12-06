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
from typing import Any

import validate_gap6  # pyright: ignore[reportImplicitRelativeImport] (run beside it: test_bootstrap puts tools/agent on sys.path)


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
                code = validate_gap6.main([str(rh), str(out), "--only", "import,parts,gate,sheets", "--no-critic"])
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
