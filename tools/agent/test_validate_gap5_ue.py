# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of ``validate_gap5_ue``'s verdicts on Unreal's logs, materials and screenshots, with no
Blender or Unreal. Run with any Python 3.11+ that has numpy::

    python3 tools/agent/test_validate_gap5_ue.py
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import numpy.typing as npt
import validate_gap5_ue as gap5  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it)
from validate_gap5_ue import (  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it; tools/agent on extraPaths would shadow the stdlib's typing with tools/agent/typing)
    Step,
    check_import,
    check_layout,
    check_master,
    judge_render,
    judge_roundtrip,
    lyra,
    note_errors,
    ue,  # pyright: ignore[reportPrivateLocalImportUsage] (beside it, as the validator imports it)
)

CONTRACT: dict[str, dict[str, object]] = {"scalars": {"Rim": 0.3}, "vectors": {"ShadowTint": [1.0, 1.0, 1.0, 1.0]},
                                          "textures": {"ILM": {}}, "flags": {"FaceSDF": True}}
NAMES = {"scalar": ["Rim", "OutlineWidth"], "vector": ["ShadowTint", "OutlineColor"], "texture": ["ILM"],
         "static_switch": ["FaceSDF"]}


def master_reports(toon_instructions: int) -> list[dict[str, object]]:
    return [{"step": "material", "name": "M_AgentToon", "errors": [], "parameters": NAMES,
             "pixel_instructions": toon_instructions},
            {"step": "material", "name": "M_AgentOutline", "errors": [], "parameters": NAMES,
             "pixel_instructions": 24},
            {"step": "done", "ok": True}]


def head(character_left: float, character_right: float) -> npt.NDArray[np.float64]:
    """A 200-pixel picture of a disc on grey: its half on the image's right (the character's
    left, seen from the front) at ``character_left``, the other at ``character_right``."""
    rows, columns = np.mgrid[0:200, 0:200]
    picture = np.full((200, 200), 0.2)
    disc = (rows - 100) ** 2 + (columns - 100) ** 2 < 60 ** 2
    picture[disc & (columns >= 100)] = character_left
    picture[disc & (columns < 100)] = character_right
    return picture


#: Unreal's and Blender's shots of a head lit from its left, then from its right.
GOOD = {"left_a": head(0.69, 0.60), "left_b": head(0.69, 0.60), "right": head(0.60, 0.69),
        "blender_left": head(0.70, 0.60), "blender_right": head(0.60, 0.70)}


def toon_entry(instance: str, rim: float) -> dict[str, Any]:
    return {"instance": instance, "scalars": {"Rim": rim, "OutlineWidth": 0.2, "FaceMaskUV": -1.0},
            "vectors": {"ShadowTint": [1.0, 1.0, 1.0, 1.0]}, "textures": {"ILM": {"file": f"T_{instance}_ILM.png"}},
            "flags": {"FaceSDF": False}}


#: A two-mesh toon export's contract: the head's (the asset's own) and the band's.
HEAD_ENTRY, BAND_ENTRY = toon_entry("MI_AgentHead", 0.3), toon_entry("MI_AgentHead_Band_001", 0.7)
TWO: dict[str, Any] = {**{k: v for k, v in HEAD_ENTRY.items() if k != "instance"},
                       "materials": {"AgentToon_AnimeHead": HEAD_ENTRY, "AgentToon_Band.001": BAND_ENTRY}}
TOON_PARENT = "/Game/BlenderAgent/M_AgentToon.M_AgentToon"


def held(entry: dict[str, Any]) -> dict[str, Any]:
    """The values an instance made from ``entry`` holds, as check_toon_import reports them."""
    textures = {key: "/Game/AgentHead/{0}.{0}".format(Path(value["file"]).stem) for key, value in entry["textures"].items()}
    return {"scalars": entry["scalars"], "vectors": entry["vectors"], "flags": entry["flags"], "textures": textures}


#: How check_toon_import reports an instance that does not override its blend mode.
OPAQUE: dict[str, Any] = {"masked": False, "clip": None}


def import_report(slots: list[tuple[str, str, str]], band_rim: float = 0.7, band_entry: dict[str, Any] | None = None,
                  cuts: dict[str, dict[str, Any]] | None = None, head_entry: dict[str, Any] | None = None,
                  uv: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    entry = BAND_ENTRY if band_entry is None else band_entry
    head = HEAD_ENTRY if head_entry is None else head_entry
    band = {**entry, "scalars": {**entry["scalars"], "Rim": band_rim}}
    cut = cuts or {}
    names = {"scalar": ["Rim", "OutlineWidth", "FaceMaskUV"], "vector": ["ShadowTint"], "texture": ["ILM"],
             "static_switch": ["FaceSDF"]}
    path = "/Game/AgentHead/{0}.{0}"
    return [{"step": "import", "instance": path.format("MI_AgentHead"), "parent": TOON_PARENT,
             "values": held(head), "names": names,
             "instances": {"MI_AgentHead": {"parent": TOON_PARENT, "values": held(head),
                                            "cut": cut.get("MI_AgentHead", OPAQUE)},
                           "MI_AgentHead_Band_001": {"parent": TOON_PARENT, "values": held(band),
                                                     "cut": cut.get("MI_AgentHead_Band_001", OPAQUE)}},
             "mesh": {"materials": [path.format(m) for _, m, _ in slots],
                      "overlays": [path.format(o) for _, _, o in slots],
                      "slots": [{"name": n, "material": path.format(m), "overlay": path.format(o)} for n, m, o in slots],
                      "uv": {"channels": 2, "lightmap": 1, "written": [1]} if uv is None else uv}}]


GOOD_SLOTS = [("AgentToon_AnimeHead", "MI_AgentHead", "MI_AgentHead_Outline"),
              ("AgentToon_Band_001", "MI_AgentHead_Band_001", "MI_AgentHead_Band_001_Outline")]


class VerdictTest(unittest.TestCase):
    def test_import_gives_every_slot_its_instance(self) -> None:
        """Each slot holds its material's own toon instance and outline, each with its values."""
        manifest = {"kind": "static"}
        step = Step("import")
        check_import(step, import_report(GOOD_SLOTS), TWO, manifest)
        self.assertEqual(step.problems, [])
        for what, report, expected in (
            ("engine default", import_report([GOOD_SLOTS[0], ("AgentToon_Band_001", "WorldGridMaterial",
                                                              "MI_AgentHead_Outline")]), "AgentToon_Band_001"),
            ("other values", import_report(GOOD_SLOTS, band_rim=0.1), "MI_AgentHead_Band_001"),
        ):
            with self.subTest(what=what):
                step = Step("import")
                check_import(step, report, TWO, manifest)
                self.assertTrue(any(expected in p for p in step.problems), step.problems)


    def test_cut_instances_are_masked(self) -> None:
        """An instance whose alpha cuts the surface is Masked at clip 0.5; any other is not Masked."""
        cut_band = {**BAND_ENTRY, "flags": {**BAND_ENTRY["flags"], "AlphaFromAttribute": True}}
        contract = {**TWO, "materials": {"AgentToon_AnimeHead": HEAD_ENTRY, "AgentToon_Band.001": cut_band}}
        masked = {"masked": True, "clip": 0.5}
        for what, band_cut, head_cut, expected in (
            ("masked", masked, OPAQUE, None),
            ("opaque", OPAQUE, OPAQUE, "MI_AgentHead_Band_001"),
            ("other clip", {"masked": True, "clip": 0.3}, OPAQUE, "MI_AgentHead_Band_001"),
            ("head masked", masked, masked, "MI_AgentHead "),
        ):
            with self.subTest(what=what):
                report = import_report(GOOD_SLOTS, band_entry=cut_band,
                                       cuts={"MI_AgentHead": head_cut, "MI_AgentHead_Band_001": band_cut})
                step = Step("import")
                check_import(step, report, contract, {"kind": "static"})
                if expected is None:
                    self.assertEqual(step.problems, [])
                else:
                    self.assertTrue(any(p.startswith(expected) and "Masked" in p for p in step.problems), step.problems)

    def test_base_colour_cut_instances_are_masked(self) -> None:
        """An instance cut by its base colour's alpha (lace) is Masked at clip 0.5 too."""
        lace = {**BAND_ENTRY, "flags": {**BAND_ENTRY["flags"], "AlphaFromBaseColor": True}}
        contract = {**TWO, "materials": {"AgentToon_AnimeHead": HEAD_ENTRY, "AgentToon_Band.001": lace}}
        for what, band_cut, passes in (("masked", {"masked": True, "clip": 0.5}, True), ("opaque", OPAQUE, False)):
            with self.subTest(what=what):
                step = Step("import")
                check_import(step, import_report(GOOD_SLOTS, band_entry=lace, cuts={"MI_AgentHead_Band_001": band_cut}),
                             contract, {"kind": "static"})
                if passes:
                    self.assertEqual(step.problems, [])
                else:
                    self.assertTrue(any(p.startswith("MI_AgentHead_Band_001") and "Masked" in p for p in step.problems),
                                    step.problems)

    def test_toon_uv_channels_survive(self) -> None:
        """Every UV channel an instance reads (face mask, highlight, alpha) is on the mesh and no
        lightmap UVs are generated into it: a re-import kept an older, lower lightmap channel over
        the face mask. The mesh's lightmap index alone is not checked: past Lightmass's 4 channels
        Unreal clamps it to 3 whatever the script sets (the Phase B fix's Unreal run)."""
        def channels(entry: dict[str, Any], **uv: float) -> dict[str, Any]:
            return {**entry, "scalars": {**entry["scalars"], **uv}}

        head = channels(HEAD_ENTRY, FaceMaskUV=2.0)
        band = channels(BAND_ENTRY, HighlightUV=1.0, AlphaUV=3.0)
        contract = {**TWO, "scalars": head["scalars"],
                    "materials": {"AgentToon_AnimeHead": head, "AgentToon_Band.001": band}}
        cases: list[tuple[dict[str, Any], str | None]] = [
            ({"channels": 4, "lightmap": 3, "written": []}, None),
            ({"channels": 5, "lightmap": 3, "written": [5]}, None),
            ({"channels": 4, "lightmap": 2, "written": [2]}, "MI_AgentHead's FaceMaskUV"),
            ({"channels": 4, "lightmap": 3, "written": [1, 4]}, "MI_AgentHead_Band_001's HighlightUV"),
            ({"channels": 3, "lightmap": 3, "written": [3]}, "MI_AgentHead_Band_001's AlphaUV"),
            ({"channels": 4, "lightmap": 3}, "MI_AgentHead's FaceMaskUV"),  # no report of what is written
        ]
        for uv, expected in cases:
            with self.subTest(uv=uv):
                step = Step("import")
                check_import(step, import_report(GOOD_SLOTS, band_entry=band, head_entry=head, uv=uv), contract,
                             {"kind": "static"})
                if expected is None:
                    self.assertEqual(step.problems, [])
                else:
                    self.assertTrue(any(p.startswith(expected) for p in step.problems), step.problems)

    def test_errors_in_the_log(self) -> None:
        """Python and shader compiler errors fail a step; other errors are only recorded."""
        for line, fails in (
            ("LogPython: Error: Traceback (most recent call last):", True),
            ("LogShaderCompilers: Error: /Engine/Generated/Material.ush(12): error X3000: syntax error", True),
            ("LogMaterial: Error: M_AgentToon: [SM6] Custom: undeclared identifier 'Sdf'", True),
            ("LogAssetRegistry: Error: Package /Game/Old has a bad path", False),
        ):
            with self.subTest(line=line):
                step = Step("master")
                note_errors(step, [line])
                self.assertEqual(bool(step.problems), fails, step.problems)
                self.assertIn(line, step.found["python_errors"] + step.found["other_errors"])

    def test_master_needs_a_compiled_shader(self) -> None:
        """A material with no pixel shader instructions has no compiled shader map."""
        step = Step("master")
        check_master(step, master_reports(646), CONTRACT)
        self.assertEqual(step.problems, [])
        step = Step("master")
        check_master(step, master_reports(0), CONTRACT)
        self.assertTrue(any("M_AgentToon" in p and "instructions" in p for p in step.problems), step.problems)

    def test_render_passes_when_it_matches_toon_shade(self) -> None:
        step = Step("render")
        judge_render(step, GOOD)
        self.assertEqual(step.problems, [])
        self.assertAlmostEqual(step.found["ratio_left"], 1.15, places=2)
        self.assertAlmostEqual(step.found["ratio_right"], 0.87, places=2)

    def test_render_fails(self) -> None:
        """Shots still changing, a light from the right shaded as from the left, flat shading."""
        for what, shots, expected in (
            ("not settled", {**GOOD, "left_a": head(0.5, 0.5)}, "settle"),
            ("mirrored", {**GOOD, "right": head(0.69, 0.60)}, "from the right"),
            ("flat", {**GOOD, "left_a": head(0.6, 0.6), "left_b": head(0.6, 0.6)}, "from the left"),
        ):
            with self.subTest(what=what):
                step = Step("render")
                judge_render(step, shots)
                self.assertTrue(any(expected in p for p in step.problems), step.problems)

    def test_render_without_a_head(self) -> None:
        step = Step("render")
        judge_render(step, {**GOOD, "right": np.full((200, 200), 0.2)})
        self.assertTrue(any("not in the picture" in p for p in step.problems), step.problems)

    def test_roundtrip_verdict(self) -> None:
        clean: dict[str, Any] = {"passed": True, "mismatches": [], "notes": [], "render": None}
        step = Step("prop")
        judge_roundtrip(step, {"verify_failed": [], "roundtrip": clean})
        self.assertEqual(step.problems, [])
        # Unreal's own physics bodies are a note: still a pass.
        step = Step("character")
        noted = {**clean, "notes": [{"field": "physics.bodies", "expected": [], "got": [{"bone": "neck_01"}]}]}
        judge_roundtrip(step, {"verify_failed": [], "roundtrip": noted})
        self.assertEqual(step.problems, [])
        # verify(unreal=True) repeats each mismatch as an "unreal <field>" check: named once.
        mismatch = {"field": "lods[0].triangles", "expected": 12, "got": 10}
        step = Step("prop")
        judge_roundtrip(step, {"verify_failed": [{"file": "", "check": "unreal lods[0].triangles", "ok": False}],
                               "roundtrip": {**clean, "passed": False, "mismatches": [mismatch]}})
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("lods[0].triangles", step.problems[0])
        # Any other failed check fails the step, the round-trip clean or not.
        step = Step("character")
        judge_roundtrip(step, {"verify_failed": [{"file": "SK_Hero.fbx", "check": "bones", "ok": False}], "roundtrip": clean})
        self.assertTrue(any("verify failed" in p and "bones" in p for p in step.problems), step.problems)

    def test_layout_verdict(self) -> None:
        layout: dict[str, Any] = {
            "cells": [{"cell": [0, 0], "origin": [0.0, 0.0, 0.0]}, {"cell": [1, -1], "origin": [400.0, 400.0, 0.0]}],
            "assets": {"Block": 2, "HLOD_Kit": 1},
            "content": {"Block": "/Game/Block/SM_Block", "HLOD_Kit": "/Game/HLOD_Kit/SM_HLOD_Kit"}}
        exported: dict[str, Any] = {"name": "Level", "tips": [[50.0, 30.0, 80.0], [450.0, 330.0, 80.0]]}

        def reports(probes: list[list[float]], labels: tuple[str, str] = ("Level_0_0", "Level_1_-1"),
                    loads: bool = True, root: str | None = "STATIC", kit: str | None = "STATIC") -> list[dict[str, Any]]:
            assets: list[dict[str, Any]] = [{"name": "Block", "mesh": "/Game/Block/SM_Block", "loads": loads, "textures": {}},
                      {"name": "HLOD_Kit", "mesh": "/Game/HLOD_Kit/SM_HLOD_Kit", "loads": True, "textures": {"BC": True}}]
            first = {"label": labels[0], "location": [0.0, 0.0, 0.0], "mobility": root,
                     "components": [{"mesh": "/Game/Block/SM_Block", "count": 1, "probes": probes[:1],
                                     "mobility": "STATIC"},
                                    {"mesh": "/Game/HLOD_Kit/SM_HLOD_Kit", "count": 1, "mobility": kit}]}
            second = {"label": labels[1], "location": [400.0, 400.0, 0.0], "mobility": "STATIC",
                      "components": [{"mesh": "/Game/Block/SM_Block", "count": 1, "probes": probes[1:],
                                      "mobility": "STATIC"}]}
            return [{"step": "assets", "assets": assets}, {"step": "layout", "actors": [first, second]}]

        step = Step("import")
        check_layout(step, reports([[50.0, 30.0, 80.0], [450.01, 330.0, 80.0]]), exported, layout)
        self.assertEqual(step.problems, [])
        self.assertAlmostEqual(step.found["corner_error_cm"], 0.01, places=6)
        # Unreal turning a block the other way round puts its corner elsewhere.
        step = Step("import")
        check_layout(step, reports([[50.0, -30.0, 80.0], [450.0, 330.0, 80.0]]), exported, layout)
        self.assertTrue(any("block corners" in p for p in step.problems), step.problems)
        # A readback Unreal could not compute (NaN) is not a match.
        step = Step("import")
        check_layout(step, reports([[float("nan"), 30.0, 80.0], [450.0, 330.0, 80.0]]), exported, layout)
        self.assertTrue(any("block corners" in p for p in step.problems), step.problems)
        # A cell's actor missing, a mesh that did not import.
        step = Step("import")
        check_layout(step, reports([[50.0, 30.0, 80.0], [450.0, 330.0, 80.0]], labels=("Level_0_0", "Level_1_1")),
                     exported, layout)
        self.assertTrue(any(p.startswith("actors") for p in step.problems), step.problems)
        step = Step("import")
        check_layout(step, reports([[50.0, 30.0, 80.0], [450.0, 330.0, 80.0]], loads=False), exported, layout)
        self.assertTrue(any("did not import" in p for p in step.problems), step.problems)
        # A placement left out.
        step = Step("import")
        check_layout(step, reports([[50.0, 30.0, 80.0]]), exported, {**layout, "assets": {"Block": 3, "HLOD_Kit": 1}})
        self.assertTrue(any("instances by mesh" in p for p in step.problems), step.problems)
        # Movable instanced components, or a Movable root, are no HLOD source (Task 162): each must be Static.
        for root, kit, words in (("STATIC", "MOVABLE", "Level_0_0's /Game/HLOD_Kit/SM_HLOD_Kit instances are MOVABLE"),
                                 ("MOVABLE", "STATIC", "Level_0_0's root is MOVABLE"),
                                 ("STATIC", None, "Level_0_0's /Game/HLOD_Kit/SM_HLOD_Kit instances are None")):
            with self.subTest(root=root, kit=kit):
                step = Step("import")
                check_layout(step, reports([[50.0, 30.0, 80.0], [450.0, 330.0, 80.0]], root=root, kit=kit), exported,
                             layout)
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(words, step.problems[0])

    def test_lyra_needs_her_export(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            # Without --lyra the check is skipped, not failed.
            (step,) = lyra(out, out, True)
            self.assertTrue(step.skipped and not step.problems, step.record())
            # A folder without her export fails at once, naming what is missing; no Blender runs.
            (step,) = lyra(out, out, True, export=out)
            self.assertTrue(any("lyra.blend" in p for p in step.problems), step.problems)
            self.assertFalse((out / "lyra" / "lyra_roundtrip.log").exists())


class BuildAndTestTest(unittest.TestCase):
    def test_the_build_step_records_a_retry(self) -> None:
        """A build UBT had to run twice (it crashed) says so in its step, so that a crash that keeps
        coming back shows in the results."""
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "agent_build.log"
            for retried in (True, False):
                built = ue.UERun(6, log, [], [], 2.0, retried=retried)
                with self.subTest(retried=retried), \
                        mock.patch.object(ue, "make_project", return_value=Path(folder) / "P.uproject"), \
                        mock.patch.object(ue, "build_plugins", return_value=built):
                    steps, project = gap5.build_and_test(Path(folder), "BlenderAgent", ["Springs"])
                    self.assertIsNone(project)
                    self.assertIs(steps[0].found["retried"], retried)


class MainTest(unittest.TestCase):
    def test_a_check_that_raises_is_recorded_and_the_rest_run(self) -> None:
        def crashing(_out: Path, _project: Path, _render: bool) -> list[Step]:
            raise RuntimeError("the editor crashed")

        def passing(_out: Path, _project: Path, _render: bool) -> list[Step]:
            step = Step("made")
            step.end()
            return [step]

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch("ue.zen_listening", return_value=True), \
                mock.patch.dict(gap5.CHECKS, {"toon": crashing, "springs": passing}):
            code = gap5.main(["--only", "toon", "--only", "springs", "--out", folder])
            results = json.loads((Path(folder) / "results_ue.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertFalse(results["ok"])
        self.assertEqual(results["checks"]["toon"]["crashed"]["problems"], ["RuntimeError: the editor crashed"])
        self.assertTrue(results["checks"]["springs"]["made"]["ok"])


if __name__ == "__main__":
    unittest.main()
