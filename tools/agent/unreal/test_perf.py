# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The performance report's verdict per tier, from a fixture readback, and its run's shape with
Unreal stubbed, with no Unreal or Blender::

    python3 tools/agent/unreal/test_perf.py
"""

import json
import os
import sys
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gym
import perf
import ue
from agent_labels import gpu  # gym puts scripts/modules on the path

MIB = 1 << 20


def readback(**changes: Any) -> dict[str, Any]:
    """What ``perf_ue.py`` reads from a toon hero: three sections at LOD 0 (slots 0 and 1 redrawn by
    their outline overlay, slot 2 not), two at LOD 1; three materials; 28 MiB of its own textures
    and an engine texture it shares."""
    record: dict[str, Any] = {
        "format": perf.PERF_FORMAT, "version": 1, "name": "Hero", "kind": "skeletal", "mesh": "/Game/Hero/SK_Hero.SK_Hero",
        "levels": [{"lod": 0, "triangles": 30000, "slots": [0, 1, 2]}, {"lod": 1, "triangles": 12000, "slots": [0, 1]}],
        "slots": [{"slot": "Body", "material": "/Game/Hero/MI_Body.MI_Body", "overlay": "/Game/Hero/MI_Body_Outline.MI_Body_Outline"},
                  {"slot": "Face", "material": "/Game/Hero/MI_Face.MI_Face", "overlay": "/Game/Hero/MI_Body_Outline.MI_Body_Outline"},
                  {"slot": "Eyes", "material": "/Game/Hero/MI_Face.MI_Face", "overlay": None}],
        "mesh_overlay": None,
        "materials": [
            {"name": "MI_Body", "path": "/Game/Hero/MI_Body.MI_Body", "pixel_instructions": 350,
             "vertex_instructions": 180, "samplers": 7, "texture_samples": 5, "error": None},
            {"name": "MI_Body_Outline", "path": "/Game/Hero/MI_Body_Outline.MI_Body_Outline", "pixel_instructions": 90,
             "vertex_instructions": 120, "samplers": 1, "texture_samples": 0, "error": None},
            {"name": "MI_Face", "path": "/Game/Hero/MI_Face.MI_Face", "pixel_instructions": 310,
             "vertex_instructions": 180, "samplers": 6, "texture_samples": 4, "error": None}],
        "textures": [{"path": "/Game/Hero/T_Hero_BC.T_Hero_BC", "bytes": 16 * MIB, "shared": False},
                     {"path": "/Game/Hero/T_Hero_ORM.T_Hero_ORM", "bytes": 8 * MIB, "shared": False},
                     {"path": "/Game/Hero/T_Hero_ILM.T_Hero_ILM", "bytes": 4 * MIB, "shared": False},
                     {"path": "/Engine/EngineResources/DefaultTexture.DefaultTexture", "bytes": 64 * MIB, "shared": True}],
        "nanite": False,
        "hlod": {"included": True, "layer": None},
    }
    record.update(changes)
    return record


def by_name(report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(check["name"]): dict(check) for check in report["checks"]}


class PerfChecksTest(unittest.TestCase):
    def test_perf_checks(self) -> None:
        """A toon hero within T1's budgets passes every check; at T2 its draw calls (5, at most 4)
        and its pixel instructions (350, at most 300) fail, its textures (28 MiB of 32) pass, and
        Nanite is not checked."""
        first = perf.evaluate(readback(), tier="T1")
        self.assertEqual(first["levels"], [{"lod": 0, "triangles": 30000, "sections": 3, "draw_calls": 5},
                                           {"lod": 1, "triangles": 12000, "sections": 2, "draw_calls": 4}])
        self.assertEqual(first["materials"], [
            {"name": "MI_Body", "pixel_instructions": 350, "vertex_instructions": 180, "samplers": 7,
             "texture_samples": 5},
            {"name": "MI_Body_Outline", "pixel_instructions": 90, "vertex_instructions": 120, "samplers": 1,
             "texture_samples": 0},
            {"name": "MI_Face", "pixel_instructions": 310, "vertex_instructions": 180, "samplers": 6,
             "texture_samples": 4}])
        self.assertEqual(first["texture_memory_mb"], 28.0)
        self.assertIs(first["nanite"], False)
        self.assertEqual(first["hlod"], {"included": True, "layer": None})
        self.assertEqual(first["checks"], [
            {"name": "draw_calls", "passed": True, "value": 5, "limit": 8},
            {"name": "pixel_instructions", "passed": True, "value": 350, "limit": 400},
            {"name": "texture_memory_mb", "passed": True, "value": 28.0, "limit": 64.0},
            {"name": "nanite", "passed": True, "value": False, "limit": False}])
        self.assertIs(first["passed"], True)
        second = perf.evaluate(readback(), tier="T2")
        self.assertEqual(second["checks"], [
            {"name": "draw_calls", "passed": False, "value": 5, "limit": 4},
            {"name": "pixel_instructions", "passed": False, "value": 350, "limit": 300},
            {"name": "texture_memory_mb", "passed": True, "value": 28.0, "limit": 32.0}])
        self.assertIs(second["passed"], False)
        third = by_name(perf.evaluate(readback(), tier="T3"))
        self.assertEqual(third["texture_memory_mb"], {"name": "texture_memory_mb", "passed": False, "value": 28.0,
                                                      "limit": 8.0})

    def test_mesh_overlay_redraws_every_section(self) -> None:
        """An overlay on the mesh itself draws every section once more, a slot's own overlay or not."""
        found = perf.evaluate(readback(mesh_overlay="/Game/Hero/MI_Ink.MI_Ink"), tier="T1")
        self.assertEqual([level["draw_calls"] for level in found["levels"]], [6, 4])

    def test_nanite_on_a_skinned_hero_fails_t1(self) -> None:
        """T1 wants Nanite off on a skinned mesh; a static T1 mesh with Nanite on is not checked for it."""
        skinned = by_name(perf.evaluate(readback(nanite=True), tier="T1"))
        self.assertEqual(skinned["nanite"], {"name": "nanite", "passed": False, "value": True, "limit": False})
        static = perf.evaluate(readback(nanite=True, kind="static"), tier="T1")
        self.assertNotIn("nanite", by_name(static))
        self.assertIs(static["passed"], True)

    def test_unmeasured_fails(self) -> None:
        """A material whose statistics Unreal could not give, or a mesh with no levels, fails its
        check with no value, rather than passing unmeasured."""
        broken = readback()
        broken["materials"][1] = {**broken["materials"][1], "pixel_instructions": None, "vertex_instructions": None,
                                  "samplers": None, "texture_samples": None, "error": "failed to compile"}
        found = by_name(perf.evaluate(broken, tier="T1"))
        self.assertEqual(found["pixel_instructions"], {"name": "pixel_instructions", "passed": False, "value": None,
                                                       "limit": 400})
        empty = perf.evaluate(readback(levels=[]), tier="T1")
        self.assertEqual(by_name(empty)["draw_calls"], {"name": "draw_calls", "passed": False, "value": None, "limit": 8})
        self.assertIs(empty["passed"], False)

    def test_budgets_override_a_tier(self) -> None:
        """``budgets`` replaces the tier's values it names and keeps the rest; a true
        ``nanite_on_skinned`` lifts the Nanite check."""
        found = by_name(perf.evaluate(readback(nanite=True), tier="T2",
                                      budgets={"draw_calls": 5, "pixel_instructions": 350.0}))
        self.assertEqual((found["draw_calls"]["passed"], found["draw_calls"]["limit"]), (True, 5))
        self.assertEqual((found["pixel_instructions"]["passed"], found["pixel_instructions"]["limit"]), (True, 350.0))
        self.assertEqual(found["texture_memory_mb"]["limit"], 32.0)
        lifted = perf.evaluate(readback(nanite=True), tier="T1", budgets={"nanite_on_skinned": True})
        self.assertNotIn("nanite", by_name(lifted))

    def test_refusals_name_the_input(self) -> None:
        """A wrong tier, budget or readback is refused, naming it."""
        cases: list[tuple[type[Exception], str, dict[str, Any]]] = [
            (ValueError, "tier", {"tier": "T4"}),
            (TypeError, "tier", {"tier": 1}),
            (TypeError, "budgets", {"tier": "T1", "budgets": [("draw_calls", 3)]}),
            (ValueError, "budgets", {"tier": "T1", "budgets": {"triangles": 3}}),
            (ValueError, "draw_calls", {"tier": "T1", "budgets": {"draw_calls": -1}}),
            (TypeError, "draw_calls", {"tier": "T1", "budgets": {"draw_calls": "8"}}),
            (TypeError, "draw_calls", {"tier": "T1", "budgets": {"draw_calls": True}}),
            (ValueError, "texture_memory_mb", {"tier": "T1", "budgets": {"texture_memory_mb": float("nan")}}),
            (TypeError, "nanite_on_skinned", {"tier": "T1", "budgets": {"nanite_on_skinned": 0}}),
        ]
        for kind, named, arguments in cases:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(kind, named):
                _ = perf.evaluate(readback(), **arguments)
        with self.assertRaisesRegex(ValueError, "readback"):
            _ = perf.evaluate({"format": "AGENT_ROUNDTRIP"}, tier="T1")
        with self.assertRaisesRegex(TypeError, "readback"):
            _ = perf.evaluate(cast_any([1, 2]), tier="T1")

    def test_budgets_file_holds_the_spec_table(self) -> None:
        """``budgets.json``: the plan's table per tier."""
        self.assertEqual(perf.load_budgets(), {
            "T1": {"draw_calls": 8, "pixel_instructions": 400, "texture_memory_mb": 64.0, "nanite_on_skinned": False},
            "T2": {"draw_calls": 4, "pixel_instructions": 300, "texture_memory_mb": 32.0},
            "T3": {"draw_calls": 2, "pixel_instructions": 200, "texture_memory_mb": 8.0}})
        self.assertEqual(perf.TIERS, ("T1", "T2", "T3"))


def cast_any(value: object) -> Any:
    """``value`` typed as anything, for a refusal test."""
    return value


class ReportRunTest(unittest.TestCase):
    def test_report_runs_unreal_once_under_the_gpu_lock(self) -> None:
        """``report`` refuses a wrong tier before Unreal starts; otherwise it runs ``perf_ue.py`` with
        a renderer, holding the GPU, writes ``perf.json`` beside the manifest and returns the verdict
        with its path and the editor's log."""
        folder = Path(tempfile.mkdtemp())
        manifest = folder / "manifest.json"
        _ = manifest.write_text(json.dumps({"format": "agent.export/1", "target": "UE5", "name": "Hero",
                                            "kind": "skeletal", "script": "import_Hero.py", "files": []}),
                                encoding="utf-8")
        calls: list[dict[str, Any]] = []

        def fake_run(project: Path, script: Path, **kwargs: Any) -> ue.UERun:
            calls.append({"project": project, "script": script, "holder": gpu.holder(), **kwargs})
            args = dict(kwargs["args"])
            _ = Path(args["out"]).write_text(json.dumps(readback()), encoding="utf-8")
            return ue.UERun(0, folder / "editor.log", [], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        def no_build(_project: Path) -> None:
            return None

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build):
            with self.assertRaisesRegex(ValueError, "tier"):
                _ = perf.report(str(manifest), tier="T9", project=folder / "Project")
            self.assertEqual(calls, [])
            found = perf.report(str(manifest), tier="T2", project=folder / "Project")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["script"].name, "perf_ue.py")
        self.assertIs(calls[0]["render"], True)
        self.assertEqual(calls[0]["args"]["script"], str(folder / "import_Hero.py"))
        holder = calls[0]["holder"]
        self.assertIsNotNone(holder)
        assert holder is not None
        self.assertEqual(holder.get("owner"), "unreal")
        self.assertIs(found["passed"], False)
        self.assertEqual(found["path"], str(folder / perf.PERF_FILE))
        self.assertEqual(found["log"], str(folder / "editor.log"))
        written = json.loads((folder / perf.PERF_FILE).read_text(encoding="utf-8"))
        self.assertEqual(written["checks"], found["checks"])
        self.assertEqual(written["readback"]["mesh"], "/Game/Hero/SK_Hero.SK_Hero")

    def test_unreal_error_is_raised(self) -> None:
        """A readback carrying Unreal's error raises it, and leaves no ``perf.json``."""
        folder = Path(tempfile.mkdtemp())
        manifest = folder / "manifest.json"
        _ = manifest.write_text(json.dumps({"format": "agent.export/1", "target": "UE5", "name": "Hero",
                                            "kind": "static", "script": "import_Hero.py", "files": []}),
                                encoding="utf-8")

        def fake_run(_project: Path, _script: Path, **kwargs: Any) -> ue.UERun:
            _ = Path(dict(kwargs["args"])["out"]).write_text(
                json.dumps({"format": perf.PERF_FORMAT, "version": 1, "error": "RuntimeError: no StaticMesh"}),
                encoding="utf-8")
            return ue.UERun(1, folder / "editor.log", ["boom"], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            return Path(path) / f"Project{len(plugins)}.uproject"

        def no_build(_project: Path) -> None:
            return None

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), self.assertRaisesRegex(RuntimeError, "no StaticMesh"):
            _ = perf.report(str(manifest), tier="T3", project=folder / "Project")
        self.assertFalse((folder / perf.PERF_FILE).exists())


if __name__ == "__main__":
    _ = unittest.main()
