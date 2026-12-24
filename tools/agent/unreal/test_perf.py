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
import types
import unittest
import urllib.request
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

    def test_dropped_overlay_is_not_counted(self) -> None:
        """An overlay Unreal drops (a skeletal mesh's without the skeletal mesh usage) draws nothing
        again and is listed; a slot's dropped overlay leaves its sections to the mesh's own."""
        self.assertEqual(perf.evaluate(readback(), tier="T1")["dropped_overlays"], [])
        outline = "/Game/Hero/MI_Body_Outline.MI_Body_Outline"
        ink = "/Game/Hero/MI_Ink.MI_Ink"
        slots = [{**slot, "overlay_dropped": slot["overlay"] is not None} for slot in readback()["slots"]]
        found = perf.evaluate(readback(slots=slots), tier="T1")
        self.assertEqual([level["draw_calls"] for level in found["levels"]], [3, 2])
        self.assertEqual(found["dropped_overlays"], [outline])
        own = perf.evaluate(readback(mesh_overlay=ink, mesh_overlay_dropped=True), tier="T1")
        self.assertEqual([level["draw_calls"] for level in own["levels"]], [5, 4])
        self.assertEqual(own["dropped_overlays"], [ink])
        kept = perf.evaluate(readback(slots=slots, mesh_overlay=ink, mesh_overlay_dropped=False), tier="T1")
        self.assertEqual([level["draw_calls"] for level in kept["levels"]], [6, 4])
        self.assertEqual(kept["dropped_overlays"], [outline])

    def test_own_texture_without_bytes_is_unmeasured(self) -> None:
        """An own texture whose size Unreal could not work out (bytes None) leaves the texture
        memory unmeasured, its check failed; a shared one's is not counted either way."""
        textures = readback()["textures"]
        textures[0] = {**textures[0], "bytes": None}
        found = perf.evaluate(readback(textures=textures), tier="T1")
        self.assertIsNone(found["texture_memory_mb"])
        self.assertEqual(by_name(found)["texture_memory_mb"], {"name": "texture_memory_mb", "passed": False,
                                                               "value": None, "limit": 64.0})
        self.assertIsNone(found["textures"][0]["mb"])
        shared = readback()["textures"]
        shared[3] = {**shared[3], "bytes": None}
        self.assertEqual(perf.evaluate(readback(textures=shared), tier="T1")["texture_memory_mb"], 28.0)

    def test_broken_readback_is_refused_naming_it(self) -> None:
        """A readback missing what perf_ue.py writes, or holding the wrong kind of value, is refused
        as a ValueError naming the readback, not a bare KeyError, TypeError or AttributeError."""
        good = readback()
        broken: list[dict[str, Any]] = [
            readback(levels=[{"triangles": 3, "slots": [0]}]),
            readback(levels="LOD0"),
            readback(levels=[{"lod": 0, "triangles": 3, "slots": ["a"]}]),
            readback(slots=["Body"]),
            readback(materials=[{"path": "/Game/Hero/MI_Body.MI_Body"}]),
            readback(materials=[7]),
            readback(textures=["/Game/Hero/T_Hero_BC.T_Hero_BC"]),
        ]
        for index, record in enumerate(broken):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "readback"):
                _ = perf.evaluate(record, tier="T1")
        # A value of the wrong kind where a count belongs is unmeasured, not refused (``_count``).
        text = perf.evaluate(readback(textures=[{**good["textures"][0], "bytes": "16"}]), tier="T1")
        self.assertIsNone(text["texture_memory_mb"])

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

    def test_zero_is_unmeasured(self) -> None:
        """Unreal's zeros for what it did not measure fail their checks: a material with no pixel
        shader instructions (no shader map), an own texture of 0 bytes (an error), a readback with
        no textures listed, and a LOD 0 with no section drawn."""
        broken = readback()
        broken["materials"][0] = {**broken["materials"][0], "pixel_instructions": 0, "vertex_instructions": 0}
        found = by_name(perf.evaluate(broken, tier="T3"))
        self.assertEqual((found["pixel_instructions"]["value"], found["pixel_instructions"]["passed"]), (None, False))
        textures = readback()["textures"]
        textures[1] = {**textures[1], "bytes": 0}
        self.assertIsNone(by_name(perf.evaluate(readback(textures=textures), tier="T1"))["texture_memory_mb"]["value"])
        unlisted = readback()
        del unlisted["textures"]
        self.assertIsNone(by_name(perf.evaluate(unlisted, tier="T1"))["texture_memory_mb"]["value"])
        bare = perf.evaluate(readback(levels=[{"lod": 0, "triangles": 30000, "slots": []}]), tier="T1")
        self.assertEqual(bare["levels"], [{"lod": 0, "triangles": 30000, "sections": 0, "draw_calls": None}])
        self.assertEqual(by_name(bare)["draw_calls"]["passed"], False)

    def test_unknown_slot_is_unmeasured(self) -> None:
        """A section on a slot the mesh does not list (a material map's INDEX_NONE) leaves its
        level's draw calls unknown, rather than counting the section as never redrawn."""
        for slot in (-1, 3):
            with self.subTest(slot=slot):
                found = perf.evaluate(readback(levels=[{"lod": 0, "triangles": 30000, "slots": [0, slot]}]), tier="T1")
                self.assertIsNone(found["levels"][0]["draw_calls"])
                self.assertEqual(by_name(found)["draw_calls"]["passed"], False)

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

    def test_broken_budgets_file_is_named(self) -> None:
        """A budgets file that is missing, unreadable or not JSON is refused as a ValueError naming it."""
        folder = Path(tempfile.mkdtemp())
        bad = folder / "budgets.json"
        _ = bad.write_text("{", encoding="utf-8")
        binary = folder / "binary.json"
        _ = binary.write_bytes(b"\xff\xfe{")
        for file in (folder / "missing.json", bad, binary, folder):
            with self.subTest(file=file.name), self.assertRaisesRegex(ValueError, str(file)):
                _ = perf.load_budgets(file)

    def test_budgets_file_holds_the_spec_table(self) -> None:
        """``budgets.json``: the plan's table per tier."""
        self.assertEqual(perf.load_budgets(), {
            "T1": {"draw_calls": 8, "pixel_instructions": 400, "texture_memory_mb": 64.0, "nanite_on_skinned": False},
            "T2": {"draw_calls": 4, "pixel_instructions": 300, "texture_memory_mb": 32.0},
            "T3": {"draw_calls": 2, "pixel_instructions": 200, "texture_memory_mb": 8.0}})
        self.assertEqual(perf.TIERS, ("T1", "T2", "T3"))


def no_network(*_args: object, **_kwargs: object) -> Any:
    """Stands in for every HTTP request: a test must never reach a critic worker running on this machine."""
    raise AssertionError("the test reached the network (a critic worker?)")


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

        asked: list[dict[str, Any] | None] = []

        def unload_critic() -> None:
            asked.append(gpu.holder())

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_unload_critic", unload_critic), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network):
            with self.assertRaisesRegex(ValueError, "tier"):
                _ = perf.report(str(manifest), tier="T9", project=folder / "Project")
            self.assertEqual(calls, [])
            found = perf.report(str(manifest), tier="T2", project=folder / "Project")
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(asked), 1)  # the critic asked to unload once, with the GPU held
        self.assertEqual((asked[0] or {}).get("owner"), "unreal")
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
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_unload_critic", lambda: None), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network), \
                self.assertRaisesRegex(RuntimeError, "no StaticMesh"):
            _ = perf.report(str(manifest), tier="T3", project=folder / "Project")
        self.assertFalse((folder / perf.PERF_FILE).exists())

    def run_failing(self, folder: Path, readback_text: str | None) -> None:
        """``report`` on a static export whose Unreal run writes ``readback_text`` (None: nothing)."""
        manifest = folder / "manifest.json"
        _ = manifest.write_text(json.dumps({"format": "agent.export/1", "target": "UE5", "name": "Hero",
                                            "kind": "static", "script": "import_Hero.py", "files": []}),
                                encoding="utf-8")

        def fake_run(_project: Path, _script: Path, **kwargs: Any) -> ue.UERun:
            if readback_text is not None:
                _ = Path(dict(kwargs["args"])["out"]).write_text(readback_text, encoding="utf-8")
            return ue.UERun(1, folder / "editor.log", ["boom"], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            return Path(path) / f"Project{len(plugins)}.uproject"

        def no_build(_project: Path) -> None:
            return None

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_unload_critic", lambda: None), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network):
            _ = perf.report(str(manifest), tier="T3", project=folder / "Project")

    def test_failed_run_keeps_the_old_report(self) -> None:
        """A run that fails (Unreal's error, nothing read back, a readback that is not JSON) leaves
        an existing ``perf.json`` as it was; the one that is not JSON is Unreal's failure, named."""
        error = json.dumps({"format": perf.PERF_FORMAT, "version": 1, "error": "RuntimeError: no StaticMesh"})
        for text, named in ((error, "no StaticMesh"), (None, "read nothing back"), ("{", "not JSON")):
            folder = Path(tempfile.mkdtemp())
            old = folder / perf.PERF_FILE
            _ = old.write_text('{"passed": true}\n', encoding="utf-8")
            with self.subTest(named=named), self.assertRaisesRegex(RuntimeError, named):
                self.run_failing(folder, text)
            self.assertEqual(old.read_text(encoding="utf-8"), '{"passed": true}\n')

    def test_broken_manifest_is_named(self) -> None:
        """A manifest that is not JSON is refused as a ValueError naming it, before Unreal starts."""
        folder = Path(tempfile.mkdtemp())
        manifest = folder / "manifest.json"
        _ = manifest.write_text("{", encoding="utf-8")
        started: list[object] = []

        def fake_run(*args: object, **kwargs: object) -> object:
            started.append((args, kwargs))
            raise AssertionError("Unreal started")

        with mock.patch.object(ue, "run_script", fake_run), self.assertRaisesRegex(ValueError, "manifest_path"):
            _ = perf.report(str(manifest), tier="T1", project=folder / "Project")
        self.assertEqual(started, [])


class Asset:
    """A stand-in Unreal object with a path and editor properties."""

    path: str
    properties: dict[str, Any]
    asked: list[str]

    def __init__(self, path: str, **properties: Any) -> None:
        self.path = path
        self.properties = properties
        self.asked = []

    def get_path_name(self) -> str:
        return self.path

    def get_editor_property(self, name: str) -> Any:
        self.asked.append(name)
        if name not in self.properties:
            raise AttributeError(f"no property {name}")  # as unreal does, with its own exception
        return self.properties[name]


def perf_ue_with(**members: Any) -> Any:
    """perf_ue's definitions (it measures once loaded: everything before that), against a stand-in
    ``unreal`` holding ``members``."""
    fake: Any = types.ModuleType("unreal")
    fake.MaterialEditingLibrary = types.SimpleNamespace()
    for name, value in members.items():
        setattr(fake, name, value)
    path = Path(__file__).resolve().parent / "perf_ue.py"
    source = path.read_text(encoding="utf-8")
    namespace: dict[str, Any] = {"__name__": "perf_ue", "__file__": str(path)}
    with mock.patch.dict(sys.modules, {"unreal": fake}):
        exec(compile(source[:source.index('\n_out = argument("out")')], str(path), "exec"), namespace)  # noqa: S102 (this checkout's perf_ue.py)
    return types.SimpleNamespace(**namespace)


class PerfUeTest(unittest.TestCase):
    def test_levels_take_the_plugins_slots(self) -> None:
        """Each level's slots are the plugin's, the material slot of each section the engine draws
        (resolved as the renderer resolves it), for both mesh kinds."""
        levels = [Asset("", triangles=120, slots=[0, 2]), Asset("", triangles=60, slots=[0])]

        def get_levels(_mesh: object) -> list[Asset]:
            return levels

        side = perf_ue_with(AgentReadbackLibrary=types.SimpleNamespace(get_levels=get_levels))
        for kind in ("static", "skeletal"):
            with self.subTest(kind=kind):
                self.assertEqual(side.read_levels(Asset("/Game/A/M.M"), kind),
                                 [{"lod": 0, "triangles": 120, "slots": [0, 2]}, {"lod": 1, "triangles": 60, "slots": [0]}])

    def test_mesh_overlay(self) -> None:
        """A static mesh has no overlay of its own in 5.9 (nothing is asked); a skeletal mesh's is
        its getter's, and a failure to read it is raised, not taken for none."""
        side = perf_ue_with()
        static = Asset("/Game/A/SM_A.SM_A")
        self.assertIsNone(side.mesh_overlay(static, "static"))
        self.assertEqual(static.asked, [])
        ink = Asset("/Game/A/MI_Ink.MI_Ink")
        skinned = types.SimpleNamespace(get_overlay_material=lambda: ink)
        self.assertEqual(side.mesh_overlay(skinned, "skeletal"), "/Game/A/MI_Ink.MI_Ink")

        def fails() -> object:
            raise RuntimeError("async build")

        with self.assertRaisesRegex(RuntimeError, "async build"):
            _ = side.mesh_overlay(types.SimpleNamespace(get_overlay_material=fails), "skeletal")

    def test_skeletal_overlay_without_usage_is_dropped(self) -> None:
        """A skeletal mesh's overlay without the skeletal mesh usage is marked dropped, as the
        renderer drops it, and is not among the materials drawn; a static mesh's never is (nothing
        is asked), nor is a slot with no overlay."""
        usage: dict[str, bool] = {"/Game/A/MI_Ink.MI_Ink": True, "/Game/A/MI_Plain.MI_Plain": False}
        asked: list[tuple[str, object]] = []

        def has_material_usage(material: Asset, flag: object) -> bool:
            asked.append((material.get_path_name(), flag))
            return usage[material.get_path_name()]

        assets = {path: Asset(path) for path in ("/Game/A/MI_A.MI_A", *usage)}
        side = perf_ue_with(MaterialEditingLibrary=types.SimpleNamespace(has_material_usage=has_material_usage),
                            MaterialUsage=types.SimpleNamespace(MATUSAGE_SKELETAL_MESH="skeletal usage"),
                            load_asset=assets.__getitem__)
        slots = [Asset("", material_slot_name="Body", material_interface=assets["/Game/A/MI_A.MI_A"],
                       overlay_material_interface=assets["/Game/A/MI_Ink.MI_Ink"]),
                 Asset("", material_slot_name="Hair", material_interface=assets["/Game/A/MI_A.MI_A"],
                       overlay_material_interface=assets["/Game/A/MI_Plain.MI_Plain"]),
                 Asset("", material_slot_name="Eyes", material_interface=assets["/Game/A/MI_A.MI_A"],
                       overlay_material_interface=None)]
        skinned = Asset("/Game/A/SK_A.SK_A", materials=slots)
        read = side.read_slots(skinned, "skeletal")
        self.assertEqual([slot["overlay_dropped"] for slot in read], [False, True, False])
        self.assertEqual(asked, [("/Game/A/MI_Ink.MI_Ink", "skeletal usage"), ("/Game/A/MI_Plain.MI_Plain", "skeletal usage")])
        drawn = side.drawn_materials(read, "/Game/A/MI_Plain.MI_Plain", mesh_dropped=True)
        self.assertEqual([m.get_path_name() for m in drawn], ["/Game/A/MI_A.MI_A", "/Game/A/MI_Ink.MI_Ink"])
        asked.clear()
        static = side.read_slots(Asset("/Game/A/SM_A.SM_A", static_materials=slots), "static")
        self.assertEqual([slot["overlay_dropped"] for slot in static], [False, False, False])
        self.assertEqual(asked, [])
        self.assertIs(side.overlay_dropped(assets["/Game/A/MI_Plain.MI_Plain"], "skeletal"), True)
        self.assertIs(side.overlay_dropped(None, "skeletal"), False)

    def test_hlod_is_unreals_own_answer(self) -> None:
        """An actor of the mesh is placed, asked whether Unreal's HLOD builds take it (the plugin's
        IsHLODRelevant: false for any skinned mesh) and for its layer, then removed."""
        placed = Asset("/Game/Map.Map:PersistentLevel.Lyra", hlod_layer=None)
        removed: list[object] = []
        relevant: dict[str, bool] = {"/Game/Map.Map:PersistentLevel.Lyra": False}

        def spawn(_mesh: object, _where: object) -> Asset:
            return placed

        actors = types.SimpleNamespace(spawn_actor_from_object=spawn, destroy_actor=removed.append)

        def subsystem(_cls: object) -> object:
            return actors

        def vector(*_xyz: float) -> None:
            return None

        def is_hlod_relevant(actor: Asset) -> bool:
            return relevant[actor.get_path_name()]

        side = perf_ue_with(get_editor_subsystem=subsystem, EditorActorSubsystem=object, Vector=vector,
                            AgentReadbackLibrary=types.SimpleNamespace(is_hlod_relevant=is_hlod_relevant))
        self.assertEqual(side.read_hlod(Asset("/Game/Lyra/SK_Lyra.SK_Lyra")),
                         {"included": False, "layer": None, "error": None})
        self.assertEqual(removed, [placed])


if __name__ == "__main__":
    _ = unittest.main()
