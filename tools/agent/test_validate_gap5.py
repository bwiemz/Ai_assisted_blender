# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of ``validate_gap5``'s own verdicts, in Blender (it imports ``bpy``)::

    blender -b --factory-startup --python-exit-code 1 \\
        --python tools/agent/test_bootstrap.py -- tools/agent/test_validate_gap5.py
"""

import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any, override

import bmesh
import bpy
import validate_gap5  # pyright: ignore[reportImplicitRelativeImport] (run beside it: test_bootstrap puts tools/agent on sys.path)

# After validate_gap5, which re-imports the package: this is the module it calls.
from agent import export


def _sphere() -> bpy.types.Object:
    mesh = bpy.data.meshes.new("Ball")
    bm = bmesh.new()
    _ = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.5, calc_uvs=True)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Ball", mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


class ExportStepTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_export_fails_when_verify_fails(self) -> None:
        """An export that ``verify`` finds wrong is a failed step, whatever else it recorded."""
        body = _sphere()
        original = export.verify

        def failing(manifest_path: str) -> Mapping[str, Any]:
            report = dict(original(manifest_path))
            report.update(ok=False, failed=["LOD_COUNT"])
            return report

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rec = validate_gap5.Recorder(out)
            export.verify = failing
            try:
                validate_gap5.run_engine(rec, out, out, {"export"}, {"body": body, "armature": None})
            finally:
                export.verify = original
            entry = rec.steps["export"]
        self.assertEqual(entry["status"], "failed")
        self.assertIn("LOD_COUNT", entry["error"])
        self.assertIs(entry["verify_ok"], False)

    def test_export_passes_when_verify_passes(self) -> None:
        body = _sphere()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rec = validate_gap5.Recorder(out)
            validate_gap5.run_engine(rec, out, out, {"export"}, {"body": body, "armature": None})
            entry = rec.steps["export"]
        self.assertEqual(entry["status"], "ok", entry.get("error"))
        self.assertIs(entry["verify_ok"], True)
