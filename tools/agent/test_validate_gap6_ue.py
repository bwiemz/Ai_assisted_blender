# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of ``validate_gap6_ue``'s verdicts on the polished hero's export, gym and instance, with
no Blender or Unreal. Run with any Python 3.11+ that has numpy::

    python3 tools/agent/test_validate_gap6_ue.py
"""

import contextlib
import copy
import io
import json
import re
import tempfile
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import validate_gap5_ue as gap5  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it)
import validate_gap6_ue as gap6  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it)
from validate_gap5_ue import Step  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it)
from validate_gap6_ue import (  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it)
    ANIM_ACTION,
    ANIM_CHECKS,
    GAMEPLAY_KINDS,
    GAMEPLAY_QUERIES,
    GAMEPLAY_SIGHT_JITTER,
    GAMEPLAY_SIGHT_MARGIN,
    GAMEPLAY_SIGHT_SLACK,
    GAMEPLAY_STANDOFF,
    HAIR_MOTION,
    LIGHTING_JUDGED,
    LIGHTING_PRESETS,
    PLUGIN_TESTS,
    POLISH_ON,
    POLISH_OPS,
    POLISH_VIEWS,
    SMEAR_LEVEL,
    STRIP_ACTION,
    WORLD_LAYERS,
    anim,  # pyright: ignore[reportPrivateLocalImportUsage] (tools/agent/unreal's: importable only once validate_gap6_ue puts that folder on the path)
    fx,  # pyright: ignore[reportPrivateLocalImportUsage] (as anim)
    gameplay_queries,
    judge_anim,
    judge_cloth,
    judge_district,
    judge_fx,
    judge_gameplay,
    judge_lighting,
    judge_pcg,
    judge_perf,
    judge_polish_export,
    judge_polish_gym,
    judge_polish_instance,
    judge_post_outline,
    judge_ragdoll,
    judge_smear,
    judge_world,
    sight_pairs,
    ue,  # pyright: ignore[reportPrivateLocalImportUsage] (as anim)
)


def contract(**scalars: float) -> dict[str, Any]:
    """A toon contract with the polish on (``POLISH_ON``, then ``scalars``) and its PolishMask."""
    return {"scalars": {"Rim": 0.3, **POLISH_ON, **scalars}, "vectors": {"AOTintColor": [0.55, 0.45, 0.7, 1.0]},
            "flags": {"FaceSDF": False}, "textures": {"ILM": {"file": "T_Hero_ILM.png"},
                                                       "PolishMask": {"file": "T_Hero_PM.png"}}}


def exported(applied: dict[str, str] | None = None, failed: list[dict[str, Any]] | None = None,
             **texels: int) -> dict[str, Any]:
    """The polish case's printed record: every operator applied on the torso unless ``applied``,
    and T_Hero_PM's texels holding each effect (``texels`` replacing some)."""
    return {"applied": {op: "torso" for op, _ in POLISH_OPS} if applied is None else applied,
            "verify_failed": [{"check": "unreal import", "detail": "no project"}] if failed is None else failed,
            "mask_texels": {"wear": 900, "ao": 4000, "breakup": 5000, "gradient": 5200, **texels}}


def gym_result(views: tuple[str, ...] = POLISH_VIEWS, failing: str = "") -> dict[str, Any]:
    """``gym.run``'s result over ``views``, each passed but ``failing``."""
    return {"compare": [{"view": view, "iou": 0.5 if view == failing else 0.98, "share_delta": 0.02,
                         "passed": view != failing} for view in views], "sheet": "/tmp/sheet.png"}


#: Bright (worn) pixels per view, Blender's then Unreal's.
WORN = {"front": [107, 98], "three_quarter": [251, 240], "back": [3, 0]}


def instance_report(stale: bool = False, **scalars: float) -> dict[str, Any]:
    """check_toon_import's import report: MI_Hero holding ``contract()`` (then ``scalars``), its
    parent declaring every contract parameter (none of the polish's when ``stale``)."""
    held = contract(**scalars)
    scalar = [key for key in held["scalars"] if not (stale and key in POLISH_ON)]
    names = {"scalar": scalar, "vector": [] if stale else ["AOTintColor"], "static_switch": ["FaceSDF"],
             "texture": ["ILM"] if stale else ["ILM", "PolishMask"]}
    return {"step": "import", "instance": "/Game/Agent/Hero/MI_Hero.MI_Hero", "names": names,
            "values": {"scalars": held["scalars"], "vectors": held["vectors"], "flags": held["flags"],
                       "textures": {"ILM": "/Game/Agent/Hero/T_Hero_ILM.T_Hero_ILM",
                                    "PolishMask": "/Game/Agent/Hero/T_Hero_PM.T_Hero_PM"}}}


class PolishExportTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Every operator applied, verify failing only its Unreal check, the polish scalars on
        and PolishMask written: no problem, the scalars recorded."""
        step = Step("export")
        judge_polish_export(step, exported(), contract())
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["polish_scalars"], POLISH_ON)
        self.assertEqual(step.found["mask_texels"]["wear"], 900)

    def test_mask_without_an_effect(self) -> None:
        """A PolishMask with no texel of an effect (UVs that cannot carry it) is a problem naming it."""
        step = Step("export")
        judge_polish_export(step, exported(wear=0, gradient=0), contract())
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("wear", step.problems[0])
        self.assertIn("gradient", step.problems[0])

    def test_names_each_problem(self) -> None:
        """A missing operator, a verify failure, a polish scalar off and no PolishMask are each a problem."""
        held = contract(GradientTop=1.0)
        del held["textures"]["PolishMask"]
        step = Step("export")
        judge_polish_export(step, exported(applied={"edge_wear": "torso"}, failed=[{"check": "lods"}]), held)
        self.assertEqual(len(step.problems), 4, step.problems)
        text = " ".join(step.problems)
        for word in ("operators applied", "verify failed", "GradientTop", "PolishMask"):
            self.assertIn(word, text)


class PolishGymTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Every view passed and no shader error in the log: no problem, each view's numbers recorded."""
        step = Step("gym")
        judge_polish_gym(step, gym_result(), ["LogInit: Display: Engine started", "LogPython: AGENT_UE {}"], WORN)
        self.assertEqual(step.problems, [])
        self.assertEqual(sorted(step.found["views"]), sorted(POLISH_VIEWS))
        self.assertEqual(step.found["worn_pixels"], WORN)

    def test_wear_missing_in_unreal(self) -> None:
        """Worn pixels in Blender's shot but under half as many in Unreal's (a master without the
        polish) are a problem naming the view; a view Blender barely shows the wear in is not judged."""
        step = Step("gym")
        judge_polish_gym(step, gym_result(), [], {"front": [107, 0], "three_quarter": [251, 240], "back": [3, 0]})
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("front", step.problems[0])

    def test_failed_view_and_shader_error(self) -> None:
        """A view under the IoU bar and a shader compiler error are each a problem; another
        log's error is not."""
        lines = [("[2026.12.06-01.02.03:456][  0]LogShaderCompilers: Error: /Engine/Generated/Material.ush(12): "
                  "undeclared identifier 'PolishTex'"), "LogNet: Error: no network"]
        step = Step("gym")
        judge_polish_gym(step, gym_result(failing="back"), lines, WORN)
        self.assertEqual(len(step.problems), 2, step.problems)
        self.assertIn("back", step.problems[0])
        self.assertIn("PolishTex", step.problems[1])
        self.assertEqual(len(step.found["shader_errors"]), 1)

    def test_wrong_views(self) -> None:
        """Views other than ``POLISH_VIEWS`` compared are a problem."""
        step = Step("gym")
        judge_polish_gym(step, gym_result(views=("front",)), [], {"front": WORN["front"]})
        self.assertEqual(len(step.problems), 1, step.problems)


class PolishInstanceTest(unittest.TestCase):
    def test_passes(self) -> None:
        """MI_Hero holding every contract parameter: no problem, the polish values and mask recorded."""
        step = Step("instance")
        judge_polish_instance(step, [instance_report(), {"step": "done", "ok": True}], contract())
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["polish_values"], POLISH_ON)
        self.assertEqual(step.found["polish_mask"], "/Game/Agent/Hero/T_Hero_PM.T_Hero_PM")

    def test_polish_value_differs(self) -> None:
        """An instance whose EdgeWear differs from the contract's is a problem naming it."""
        step = Step("instance")
        judge_polish_instance(step, [instance_report(EdgeWear=0.0)], contract())
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("EdgeWear", step.problems[0])

    def test_stale_master(self) -> None:
        """An instance whose parent lacks the polish parameters (a master built before them) is a
        problem naming them, even with its values read back."""
        step = Step("instance")
        judge_polish_instance(step, [instance_report(stale=True)], contract())
        self.assertEqual(len(step.problems), 1, step.problems)
        for name in ("EdgeWear", "PolishMask", "AOTintColor"):
            self.assertIn(name, step.problems[0])

    def test_no_import(self) -> None:
        """No import report (the import failed) is a problem."""
        step = Step("instance")
        judge_polish_instance(step, [{"step": "import", "ok": False, "error": "RuntimeError: no MI"}], contract())
        self.assertEqual(len(step.problems), 1, step.problems)


def perf_report(tier: str = "T1", passed: bool = True, **changes: Any) -> dict[str, Any]:
    """``perf.report``'s result for a toon hero, measured in full (``changes`` replacing some)."""
    found: dict[str, Any] = {
        "passed": passed, "tier": tier, "kind": "skeletal",
        "levels": [{"lod": 0, "triangles": 30000, "sections": 3, "draw_calls": 6},
                   {"lod": 1, "triangles": 12000, "sections": 3, "draw_calls": 6}],
        "materials": [{"name": "MI_Lyra", "pixel_instructions": 310, "vertex_instructions": 180, "samplers": 7},
                      {"name": "MI_Lyra_Outline", "pixel_instructions": 60, "vertex_instructions": 150, "samplers": 1}],
        "dropped_overlays": [], "texture_memory_mb": 21.3, "textures": [], "nanite": False,
        "hlod": {"included": False, "layer": None, "error": None},
        "checks": [{"name": "draw_calls", "passed": True, "value": 6, "limit": 8},
                   {"name": "pixel_instructions", "passed": passed, "value": 310, "limit": 400 if passed else 300},
                   {"name": "texture_memory_mb", "passed": True, "value": 21.3, "limit": 64.0}],
        "path": "/tmp/perf.json", "log": "/tmp/editor.log"}
    found.update(changes)
    return found


class PerfTest(unittest.TestCase):
    def test_passes(self) -> None:
        """A report measured in full is no problem, and its numbers are recorded."""
        step = Step("lyra")
        judge_perf(step, perf_report(), "T1")
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["levels"][0]["draw_calls"], 6)
        self.assertEqual(step.found["texture_memory_mb"], 21.3)
        self.assertIs(step.found["passed"], True)

    def test_over_budget_is_recorded(self) -> None:
        """An asset over its tier's budget is a finding about the asset, recorded, not a problem with the run."""
        step = Step("kit")
        judge_perf(step, perf_report("T2", passed=False), "T2")
        self.assertEqual(step.problems, [])
        self.assertIs(step.found["passed"], False)
        self.assertEqual([c["name"] for c in step.found["checks"] if not c["passed"]], ["pixel_instructions"])

    def test_unmeasured_values_are_problems(self) -> None:
        """A check with no value, a material with no instructions (no shader compiled), no level, no
        texture memory or no HLOD reading is a problem, each named."""
        cases: list[tuple[dict[str, Any], str]] = [
            ({"checks": [{"name": "pixel_instructions", "passed": False, "value": None, "limit": 400}]},
             "pixel_instructions"),
            ({"materials": [{"name": "MI_Lyra", "pixel_instructions": 0, "vertex_instructions": 0, "samplers": 0}]},
             "MI_Lyra"),
            ({"levels": []}, "level"),
            ({"levels": [{"lod": 0, "triangles": 30000, "sections": 0, "draw_calls": 0}]}, "section"),
            ({"texture_memory_mb": 0.0}, "texture"),
            ({"hlod": {"included": None, "layer": None, "error": "no actor could be placed"}}, "HLOD"),
        ]
        for changes, named in cases:
            with self.subTest(changes=changes):
                step = Step("lyra")
                judge_perf(step, perf_report(**changes), "T1")
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(named, step.problems[0])

    def test_skinned_mesh_in_hlod_is_a_problem(self) -> None:
        """Unreal's HLOD builds never take a skinned mesh: a skeletal report saying "included" read
        something else (a component flag), and is a problem; a static one may say either."""
        step = Step("lyra")
        judge_perf(step, perf_report(hlod={"included": True, "layer": None, "error": None}), "T1")
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("HLOD", step.problems[0])
        kit = Step("kit")
        judge_perf(kit, perf_report("T2", kind="static", hlod={"included": True, "layer": None, "error": None}), "T2")
        self.assertEqual(kit.problems, [])

    def test_dropped_overlay_is_a_problem(self) -> None:
        """An overlay Unreal drops (no skeletal mesh usage) is a problem, named: the export's toon
        masters set that usage, so its outline must be drawn; so is a report with no such reading."""
        outline = "/Game/Lyra/MI_Lyra_Outline.MI_Lyra_Outline"
        for dropped, named in (([outline], "MI_Lyra_Outline"), (None, "None")):
            with self.subTest(dropped=dropped):
                step = Step("lyra")
                judge_perf(step, perf_report(dropped_overlays=dropped), "T1")
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(named, step.problems[0])
                self.assertEqual(step.found["dropped_overlays"], dropped)

    def test_wrong_tier(self) -> None:
        """A report for another tier than asked is a problem."""
        step = Step("kit")
        judge_perf(step, perf_report("T1"), "T2")
        self.assertEqual(len(step.problems), 1, step.problems)


def ragdoll_case(bodies: int = 12, joints: int = 11, **result: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """``roundtrip.run``'s result on Lyra, its readback (``bodies`` and ``joints`` read back) and
    her ragdoll JSON (12 bodies, 11 joints)."""
    run: dict[str, Any] = {"passed": True, "mismatches": [], "notes": [], "path": "/out/roundtrip/lyra/roundtrip.json",
                           **result}
    record: dict[str, Any] = {"physics": {"asset": "/Game/Lyra/SK_Lyra_PhysicsAsset.SK_Lyra_PhysicsAsset",
                          "bodies": [{"bone": f"b{i}"} for i in range(bodies)],
                          "joints": [{"bone": f"b{i + 1}"} for i in range(joints)]}}
    physics: dict[str, Any] = {"bodies": [{"bone": f"b{i}"} for i in range(12)],
                               "joints": [{"bone": f"b{i + 1}"} for i in range(11)]}
    return run, record, physics


class RagdollTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Every body and joint of the JSON read back, no mismatch: no problem, the counts recorded."""
        step = Step("lyra")
        judge_ragdoll(step, *ragdoll_case())
        self.assertEqual(step.problems, [])
        self.assertEqual((step.found["bodies"], step.found["joints"]), (12, 11))
        self.assertEqual((step.found["expected_bodies"], step.found["expected_joints"]), (12, 11))

    def test_mismatches_are_problems(self) -> None:
        """A round-trip mismatch is a problem naming its field."""
        step = Step("lyra")
        mismatch: dict[str, Any] = {"field": "physics.joints.calf_l.limits", "expected": {}, "got": {}}
        judge_ragdoll(step, *ragdoll_case(passed=False, mismatches=[mismatch]))
        self.assertEqual(len(step.problems), 1)
        self.assertIn("physics.joints.calf_l.limits", step.problems[0])

    def test_counts_are_the_jsons(self) -> None:
        """A readback with a body or joint fewer than the JSON's is a problem, whatever the verdict says."""
        for bodies, joints, named in ((11, 11, "bodies"), (12, 10, "joints")):
            with self.subTest(bodies=bodies, joints=joints):
                step = Step("lyra")
                judge_ragdoll(step, *ragdoll_case(bodies, joints))
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(named, step.problems[0])

    def test_no_physics_asset_is_a_problem(self) -> None:
        step = Step("lyra")
        run, _, physics = ragdoll_case()
        judge_ragdoll(step, run, {"physics": None}, physics)
        self.assertTrue(step.problems)


def cloth_case(**result: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """``roundtrip.run``'s ``result`` on Lyra with her coat as cloth, its readback (her slot's cloth
    bound at LOD 0, two of its four vertices free; the post-process Anim Blueprint set, both hair
    tips moved 3 cm and 2.5 cm), her cloth JSON and her springs JSON (two hair chains and a coat's)."""
    run: dict[str, Any] = {"passed": True, "mismatches": [], "notes": [], "path": "/out/cloth/lyra/roundtrip.json",
                           **result}
    record: dict[str, Any] = {
        "cloth": [{"name": "AgentToon_SK_Lyra_Cloth_0", "lod": 0, "section": 0, "material": "AgentToon_SK_Lyra",
                   "vertices": [[0.0, 0.0, 100.0]] * 4, "max_distance": [0.0, 0.0, 7.5, 15.0]}],
        "post_process": {"blueprint": "/Game/Lyra/ABP_Lyra_Post.ABP_Lyra_Post_C", "animation": "/Game/Lyra/A_Lyra_Slash",
                         "motion": {"hair_a_03_tip": 3.0, "hair_b_03_tip": 2.5, "coat_01_03_tip": 0.0}}}
    cloth: dict[str, Any] = {"format": "agent.cloth", "cloths": [{"material": "AgentToon_SK_Lyra", "preset": "coat", "lod": 0}]}
    springs: dict[str, Any] = {"springs": [{"name": "hair_a_01", "bones": ["hair_a_01", "hair_a_02", "hair_a_03_tip"]},
                                           {"name": "hair_b_01", "bones": ["hair_b_01", "hair_b_02", "hair_b_03_tip"]},
                                           {"name": "coat_01", "bones": ["coat_01", "coat_02", "coat_01_03_tip"]}]}
    return run, record, cloth, springs


class ClothTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Her slot's cloth bound with free vertices, the post-process Anim Blueprint set and every
        hair tip moved: no problem; what was read back recorded (the coat's tip is no hair)."""
        step = Step("lyra")
        judge_cloth(step, *cloth_case())
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["cloth"], [{"material": "AgentToon_SK_Lyra", "lod": 0, "section": 0,
                                                "vertices": 4, "free": 2, "max_distance": 15.0}])
        self.assertEqual(step.found["blueprint"], "/Game/Lyra/ABP_Lyra_Post.ABP_Lyra_Post_C")
        self.assertEqual(step.found["hair"], {"hair_a_03_tip": 3.0, "hair_b_03_tip": 2.5})

    def test_mismatches_are_problems(self) -> None:
        """A round-trip mismatch (a max distance off the JSON's by over 1e-3) is a problem naming its field."""
        step = Step("lyra")
        mismatch: dict[str, Any] = {"field": "cloth.AgentToon_SK_Lyra.max_distance", "expected": 7.5, "got": 7.6}
        judge_cloth(step, *cloth_case(passed=False, mismatches=[mismatch]))
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("cloth.AgentToon_SK_Lyra.max_distance", step.problems[0])

    def test_cloth_bound_elsewhere_or_not_at_all(self) -> None:
        """A cloth bound to no section, or at another LOD, is not the JSON's: a problem naming the slot."""
        for change in ({"section": -1}, {"lod": 1}, {"material": None}):
            with self.subTest(change=change):
                step = Step("lyra")
                run, record, cloth, springs = cloth_case()
                record["cloth"][0].update(change)
                judge_cloth(step, run, record, cloth, springs)
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn("AgentToon_SK_Lyra", step.problems[0])

    def test_no_free_vertex(self) -> None:
        """A cloth every vertex of which is pinned does not move: a problem."""
        step = Step("lyra")
        run, record, cloth, springs = cloth_case()
        record["cloth"][0]["max_distance"] = [0.0] * 4
        judge_cloth(step, run, record, cloth, springs)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("free", step.problems[0])

    def test_no_post_process_blueprint(self) -> None:
        """No post-process Anim Blueprint read back: a problem, and no play to judge."""
        nothing: dict[str, Any] = {"blueprint": None, "animation": None, "motion": {}}
        for held in (None, nothing):
            with self.subTest(post_process=held):
                step = Step("lyra")
                run, record, cloth, springs = cloth_case()
                record["post_process"] = held
                judge_cloth(step, run, record, cloth, springs)
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn("post-process", step.problems[0])

    def test_each_hair_tip_must_move(self) -> None:
        """A hair tip that moved HAIR_MOTION or less, or was not measured, is a problem naming it."""
        for motion, named in (({"hair_a_03_tip": HAIR_MOTION, "hair_b_03_tip": 2.5}, "hair_a_03_tip"),
                              ({"hair_a_03_tip": 3.0}, "hair_b_03_tip")):
            with self.subTest(motion=motion):
                step = Step("lyra")
                run, record, cloth, springs = cloth_case()
                record["post_process"]["motion"] = motion
                judge_cloth(step, run, record, cloth, springs)
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(named, step.problems[0])

    def test_no_hair_spring(self) -> None:
        """Springs with no hair chain leave nothing to judge the play by: a problem."""
        step = Step("lyra")
        run, record, cloth, springs = cloth_case()
        springs["springs"] = springs["springs"][2:]
        judge_cloth(step, run, record, cloth, springs)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("hair", step.problems[0])


def anim_setup(**changes: Any) -> dict[str, Any]:
    """``anim.setup``'s result on Lyra, the mannequin's walk retargeted to her (``changes`` replacing some)."""
    checks = [{"name": name, "passed": True, "value": value, "limit": limit} for name, value, limit in (
        ("ik_rig", "valid", "valid"), ("source_ik_rig", "valid", "valid"), ("retargeter", "ready", "ready"),
        ("clips", 1, "at least 1"), ("clip.Walk.retargeted", "RETARGETED", "RETARGETED"), ("clip.Walk.frames", 31, 31),
        ("clip.Walk.pelvis_path", 0.012, 0.05), ("clip.Walk.feet", 0, 0), ("control_rig.compiled", True, True),
        ("control_rig.rest", 0.0, 0.01), ("control_rig.ik.LeftLeg", 0.002, 0.1),
        *((name, True, True) for name in ANIM_CHECKS))]
    found: dict[str, Any] = {
        "passed": True, "name": "Lyra", "source": "Mannequin", "checks": checks,
        "clips": [{"action": "Walk", "path": "/Game/Lyra/Animations/Mannequin/A_Walk.A_Walk", "status": "RETARGETED",
                   "reason": "", "frames": 31, "source_frames": 31, "scale": 0.91,
                   "pelvis": {"error": 0.05, "extent": 4.1, "share": 0.012}, "feet": []}],
        "assets": {"ik_rig": "/Game/Lyra/IK_Lyra.IK_Lyra", "source_ik_rig": "/Game/Mannequin/IK_Mannequin.IK_Mannequin",
                   "retargeter": "/Game/Lyra/RTG_Mannequin_to_Lyra.RTG_Mannequin_to_Lyra",
                   "control_rig": "/Game/Lyra/CR_Lyra.CR_Lyra",
                   "clips": ["/Game/Lyra/Animations/Mannequin/A_Walk.A_Walk"]},
        "path": "/out/anim/lyra/anim.json", "log": "/tmp/editor.log"}
    found.update(changes)
    return found


class AnimTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Every check passed and the walk retargeted: no problem, the assets and checks recorded."""
        step = Step("setup")
        judge_anim(step, anim_setup(), ANIM_ACTION)
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["assets"]["retargeter"], "/Game/Lyra/RTG_Mannequin_to_Lyra.RTG_Mannequin_to_Lyra")
        self.assertEqual(step.found["clips"][0]["pelvis"]["share"], 0.012)
        self.assertEqual(len(step.found["checks"]), 11 + len(ANIM_CHECKS))

    def test_each_failed_check_is_a_problem(self) -> None:
        """A failed check (the pelvis off its path, a foot collapsed) is a problem naming it and its value."""
        found = anim_setup(passed=False)
        found["checks"][6] = {**found["checks"][6], "passed": False, "value": 0.2}
        found["checks"][7] = {**found["checks"][7], "passed": False, "value": 3}
        step = Step("setup")
        judge_anim(step, found, ANIM_ACTION)
        self.assertEqual(len(step.problems), 2, step.problems)
        self.assertIn("clip.Walk.pelvis_path: 0.2", step.problems[0])
        self.assertIn("clip.Walk.feet", step.problems[1])

    def test_walk_not_retargeted(self) -> None:
        """No retargeted clip of the walk (another clip only, or the walk skipped) is a problem naming it."""
        for status in ("RETARGETED", "SKIPPED"):
            with self.subTest(status=status):
                clip = {**anim_setup()["clips"][0], "status": status}
                if status == "RETARGETED":
                    clip["action"] = "Run"
                step = Step("setup")
                judge_anim(step, anim_setup(clips=[clip]), ANIM_ACTION)
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(ANIM_ACTION, step.problems[0])

    def test_locomotion_checks_missing(self) -> None:
        """A setup with no locomotion or motion-matching checks (run without ``locomotion``) is a
        problem naming the missing ones."""
        found = anim_setup()
        found["checks"] = [c for c in found["checks"] if not c["name"].startswith(("locomotion.", "motion."))]
        step = Step("setup")
        judge_anim(step, found, ANIM_ACTION)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("locomotion.play", step.problems[0])


def fx_result(kind: str, **changes: Any) -> dict[str, Any]:
    """``fx.build``'s result for ``kind``, every check passed (``changes`` replacing some)."""
    names = ["built", "compiled", "emitter", "renderer",
             *{"VAT": ["mesh", "material", "parameters"], "FLIPBOOK": ["sub_images", "material", "parameters"],
               "TRAIL": ["points"]}[kind], "shots", *(f"shot.{i}" for i in range(fx.SHOTS))]
    silhouettes = None
    if kind == "VAT":
        silhouettes = [{"time": (f + 0.5) / 24, "frame": f, "iou": 0.97, "passed": True} for f in (0, 5, 11)]
        names += [f"silhouette.{i}" for i in range(fx.SHOTS)]
    found: dict[str, Any] = {
        "passed": True, "kind": kind, "checks": [{"name": n, "passed": True, "value": 1, "limit": 1} for n in names],
        "system": "/Game/Fx/X/NS_X.NS_X", "shots": [{"time": 0.1, "lit": "/out/lit_00.png", "mask": None}] * fx.SHOTS,
        "silhouettes": silhouettes, "log": "/tmp/editor.log", "path": "/out/fx/X/fx.json"}
    found.update(changes)
    return found


class FxTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Every check passed (a VAT's silhouettes too): no problem, the system and checks recorded."""
        for kind in fx.KINDS:
            with self.subTest(kind=kind):
                step = Step(kind.lower())
                judge_fx(step, fx_result(kind), kind)
                self.assertEqual(step.problems, [])
                self.assertEqual(step.found["system"], "/Game/Fx/X/NS_X.NS_X")
                self.assertEqual(len(step.found["checks"]), len(fx_result(kind)["checks"]))

    def test_each_failed_check_is_a_problem(self) -> None:
        """A failed check (a silhouette off, the system not compiled) is a problem naming it and its value."""
        found = fx_result("VAT", passed=False)
        found["checks"][1] = {**found["checks"][1], "passed": False, "value": "Error"}
        found["checks"][-1] = {**found["checks"][-1], "passed": False, "value": 0.71, "limit": fx.VAT_IOU}
        step = Step("vat")
        judge_fx(step, found, "VAT")
        self.assertEqual(len(step.problems), 2, step.problems)
        self.assertIn("compiled: Error", step.problems[0])
        self.assertIn("silhouette.2: 0.71", step.problems[1])

    def test_vat_without_silhouettes(self) -> None:
        """A VAT judged outside Blender (no silhouettes) is a problem: the IoU is what the task asks."""
        found = fx_result("VAT", silhouettes=None)
        found["checks"] = [c for c in found["checks"] if not c["name"].startswith("silhouette.")]
        step = Step("vat")
        judge_fx(step, found, "VAT")
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("silhouette", step.problems[0])

    def test_wrong_kind(self) -> None:
        step = Step("trail")
        judge_fx(step, fx_result("FLIPBOOK"), "TRAIL")
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("FLIPBOOK", step.problems[0])


SMEAR_FRAMES = [9, 10, 11]


def smear_reports(values: list[float] | None = None, morphs: list[str] | None = None) -> list[dict[str, Any]]:
    """``check_combat_import``'s reports on Lyra's smeared export: her slash 16 frames from frame 1
    at 24 fps, its smear curve keyed each frame (``values``; default 1 on ``SMEAR_FRAMES``)."""
    if values is None:
        values = [1.0 if frame in SMEAR_FRAMES else 0.0 for frame in range(1, 17)]
    curves = {"smear": {"times": [k / 24 for k in range(len(values))], "values": values}}
    return [{"step": "sequences", "sequences": {STRIP_ACTION: {
                "path": "/Game/SmearLyra/Animations/A_Lyra_Slash", "root_motion": False, "length": 15 / 24,
                "notifies": [], "curves": curves}}},
            {"step": "morphs", "morphs": {"/Game/SmearLyra/SK_SmearLyra": ["Blink", "smear"] if morphs is None else morphs}},
            {"step": "montages", "plugin": True, "montages": {}}]


SMEAR = {"frames": SMEAR_FRAMES, "first": 1, "fps": 24.0, "action": STRIP_ACTION}


class SmearTest(unittest.TestCase):
    def test_passes(self) -> None:
        """The mesh has the smear morph target and the slash's curve is non-zero on exactly its frames."""
        step = Step("smear")
        judge_smear(step, smear_reports(), SMEAR)
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["frames_unreal"], SMEAR_FRAMES)

    def test_keys_thinned_between_frames(self) -> None:
        """Unreal may keep only the keys where the curve turns: it is read between them, frame by frame."""
        reports = smear_reports()
        reports[0]["sequences"][STRIP_ACTION]["curves"]["smear"] = {
            "times": [0.0, 7 / 24, 8 / 24, 10 / 24, 11 / 24, 15 / 24], "values": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]}
        step = Step("smear")
        judge_smear(step, reports, SMEAR)
        self.assertEqual(step.problems, [])

    def test_no_morph_target(self) -> None:
        step = Step("smear")
        judge_smear(step, smear_reports(morphs=["Blink"]), SMEAR)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("morph target", step.problems[0])

    def test_curve_on_other_frames(self) -> None:
        """A curve non-zero on a frame the smear is not (or zero on one it is) is a problem naming both sets."""
        values = [1.0 if frame in (10, 11, 12) else 0.0 for frame in range(1, 17)]
        step = Step("smear")
        judge_smear(step, smear_reports(values), SMEAR)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("[10, 11, 12]", step.problems[0])
        self.assertIn(str(SMEAR_FRAMES), step.problems[0])
        self.assertLess(SMEAR_LEVEL, 0.5)

    def test_no_curve(self) -> None:
        reports = smear_reports()
        reports[0]["sequences"][STRIP_ACTION]["curves"] = {}
        step = Step("smear")
        judge_smear(step, reports, SMEAR)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("no smear curve", step.problems[0])


def world_result(**changes: Any) -> dict[str, Any]:
    """``world.build``'s result for the district: every check passed."""
    names = ["made", "hlod_build", "read", "resolution", "extent", "location", "heights", "layers", "placements",
             "assigned", "hlod_setups", *(f"hlod.HL_{layer}" for layer in WORLD_LAYERS)]
    checks = [{"name": n, "passed": True, "value": 1, "limit": 1} for n in names]
    checks[names.index("placements")] = {"name": "placements", "passed": True, "value": 18, "limit": 18}
    found: dict[str, Any] = {"passed": True, "checks": checks, "map": "/Game/World/District/District",
                             "logs": {"make": "/m.log", "hlods": "/h.log", "read": "/r.log"},
                             "path": "/out/world/District/world.json"}
    found.update(changes)
    return found


WORLD_MADE = {"placements": 18, "buildings": 11, "lamps": 7}


class WorldTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Every check passed and the layout's placements all made: no problem, the level recorded."""
        step = Step("world")
        judge_world(step, world_result(), WORLD_MADE)
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["map"], "/Game/World/District/District")
        self.assertEqual(len(step.found["checks"]), len(world_result()["checks"]))

    def test_each_failed_check_is_a_problem(self) -> None:
        """A failed check (the extent off, no HLOD actor of a layer) is a problem naming it and its value."""
        found = world_result(passed=False)
        found["checks"][4] = {**found["checks"][4], "passed": False, "value": 0.03, "limit": 0.01}
        found["checks"][-1] = {**found["checks"][-1], "passed": False, "value": 0}
        step = Step("world")
        judge_world(step, found, WORLD_MADE)
        self.assertEqual(len(step.problems), 2, step.problems)
        self.assertIn("extent: 0.03", step.problems[0])
        self.assertIn("hlod.HL_Merged: 0", step.problems[1])

    def test_placements_not_the_layouts(self) -> None:
        """The level must hold the layout Blender wrote: its placement count is the plan's."""
        step = Step("world")
        judge_world(step, world_result(), {**WORLD_MADE, "placements": 19})
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("19", step.problems[0])

    def test_a_layer_without_actors(self) -> None:
        """Both HLOD layers must hold placements (buildings and lamps), so each gets its check."""
        found = world_result()
        found["checks"] = [c for c in found["checks"] if c["name"] != "hlod.HL_Instanced"]
        step = Step("world")
        judge_world(step, found, WORLD_MADE)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("hlod.HL_Instanced", step.problems[0])


def pcg_result(**changes: Any) -> dict[str, Any]:
    """``pcg.build``'s result for the exports: every check passed."""
    expected = {"layout": {"/Game/Crate/SM_Crate": 3, "/Game/Lamp/SM_Lamp": 4},
                "points": {"/Engine/BasicShapes/Cone": 90, "/Engine/BasicShapes/Cylinder": 30},
                "gameplay": {"/Engine/BasicShapes/Cube": 8, "/Engine/BasicShapes/Sphere": 4}}
    level = "/Game/PCG/Exports/Exports"
    checks = [{"name": "made", "passed": True, "value": level, "limit": level},
              *({"name": f"graph.{kind}", "passed": True, "value": {"generated": True, "meshes": meshes},
                 "limit": meshes} for kind, meshes in expected.items())]
    found: dict[str, Any] = {"passed": True, "checks": checks, "map": level,
                             "graphs": {kind: f"/Game/PCG/Exports/PCG_Exports_{kind.title()}" for kind in expected},
                             "log": "/out/pcg/Exports/pcg.log", "path": "/out/pcg/Exports/pcg.json"}
    found.update(changes)
    return found


#: What the pcg case's Blender side printed for ``pcg_result``'s files.
PCG_MADE = {"placements": 7, "scattered": 120, "ledges": 8, "grapple_points": 4}


class PcgTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Every check passed, each graph planned with its file's count: no problem, the level recorded."""
        step = Step("pcg")
        judge_pcg(step, pcg_result(), PCG_MADE)
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["map"], "/Game/PCG/Exports/Exports")
        self.assertEqual(sorted(step.found["graphs"]), ["gameplay", "layout", "points"])

    def test_each_failed_check_is_a_problem(self) -> None:
        """A failed check (a graph not generated) is a problem naming it and its value."""
        found = pcg_result(passed=False)
        found["checks"][2] = {**found["checks"][2], "passed": False, "value": {"generated": False, "meshes": {}}}
        step = Step("pcg")
        judge_pcg(step, found, PCG_MADE)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("graph.points: {'generated': False", step.problems[0])

    def test_a_graph_missing(self) -> None:
        """Each of the three graphs must be made, so each gets its check."""
        found = pcg_result()
        found["checks"] = [check for check in found["checks"] if check["name"] != "graph.gameplay"]
        step = Step("pcg")
        judge_pcg(step, found, PCG_MADE)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("no graph.gameplay", step.problems[0])

    def test_counts_not_the_files(self) -> None:
        """Each graph must be planned with the count Blender wrote: the scattered points, the ledges
        and grapple points together."""
        step = Step("pcg")
        judge_pcg(step, pcg_result(), {**PCG_MADE, "scattered": 121, "ledges": 9})
        self.assertEqual(len(step.problems), 2, step.problems)
        self.assertIn("graph.points was planned with 120 instances, not the file's 121", step.problems[0])
        self.assertIn("graph.gameplay was planned with 12 instances, not the file's 13", step.problems[1])


GAMEPLAY_FILE: dict[str, Any] = {
    "format": "AGENT_GAMEPLAY", "target": "UE5", "units": {"per_meter": 100.0},
    "ledges": [{"object": "Wall", "start": [0.0, 0.0, 100.0], "end": [200.0, 0.0, 100.0], "normal": [0.0, -1.0, 0.0]},
               {"object": "Roof", "start": [0.0, 500.0, 300.0], "end": [0.0, 700.0, 300.0], "normal": [-1.0, 0.0, 0.0]},
               {"object": "Shed", "start": [1000.0, 0.0, 250.0], "end": [1000.0, 100.0, 250.0],
                "normal": [1.0, 0.0, 0.0]}],
    "vaults": [{"object": "Crate", "start": [0.0, 300.0, 80.0], "end": [0.0, 400.0, 80.0], "normal": [1.0, 0.0, 0.0],
                "height": 80.0, "depth": 60.0}],
    "grapple_points": [{"position": [500.0, 0.0, 600.0], "normal": [0.0, 0.0, 1.0], "visible_from": 3},
                       {"position": [500.0, 400.0, 600.0], "normal": [0.0, 0.0, 1.0], "visible_from": 0}],
    "climbable": [{"object": "Wall", "faces": 4, "min": [0.0, 0.0, 0.0], "max": [200.0, 20.0, 100.0]}],
    "tags": [{"object": "Spawn", "kind": "spawn", "data": {"team": 1}, "location": [0.0, -1000.0, 0.0],
              "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0], "min": [-50.0, -1050.0, -50.0],
              "max": [50.0, -950.0, 50.0]}],
    "filepath": "/out/gameplay/gameplay/district_gameplay.json"}

VEHICLE_FILE: dict[str, Any] = {
    "format": "AGENT_VEHICLE", "target": "UE5", "units": {"per_meter": 100.0}, "armature": "Body_Rig",
    "forward": [0.0, 1.0, 0.0],
    "wheels": [{"slot": slot, "bone": f"wheel_{slot}", "position": [x, y, 33.0], "radius": 33.0, "width": 22.0}
               for slot, x, y in (("FL", 85.0, 135.0), ("FR", -85.0, 135.0), ("RL", 85.0, -135.0),
                                  ("RR", -85.0, -135.0))],
    "wheelbase": 270.0, "track_front": 170.0, "track_rear": 170.0, "mass": 1234.5678,
    "center_of_mass": [0.0, 5.0, 60.0], "filepath": "/out/gameplay/vehicle/car_vehicle.json"}

#: The file's markers each of ``gameplay_queries(GAMEPLAY_FILE)``'s queries finds nearest, in order: three
#: ledges, the vault, two grapple points, then nothing for the far query of each kind.
GAMEPLAY_NEAREST: list[tuple[str, int] | None] = [("ledges", 0), ("ledges", 1), ("ledges", 2), ("vaults", 0),
                                                   ("grapple_points", 0), ("grapple_points", 1), None, None, None]


def gameplay_answer(found: tuple[str, int] | None) -> dict[str, Any] | None:
    """What the traversal library answers when it finds ``found`` (the file's list and index)."""
    if found is None:
        return None
    key, index = found
    marker = GAMEPLAY_FILE[key][index]
    if key == "grapple_points":
        return {"position": list(marker["position"])}
    return {"object": marker["object"], "start": list(marker["start"]), "end": list(marker["end"])}


def gameplay_reports(**changes: Any) -> list[dict[str, Any]]:
    """``check_gameplay_import``'s reports on ``GAMEPLAY_FILE`` and ``VEHICLE_FILE``: all as the files
    say (``changes`` replacing a step's report)."""
    vehicle = copy.deepcopy({key: VEHICLE_FILE[key] for key in ("wheels", "forward", "mass", "center_of_mass")})
    found: dict[str, dict[str, Any] | None] = {
        "imported": {"step": "imported",
                     "gameplay": {"path": "/Game/GameplayCheck/district_gameplay", "class": "AgentGameplayData",
                                  "ledges": 3, "vaults": 1, "grapple_points": 2, "climbable": 1, "tagged": 1},
                     "vehicle": {"path": "/Game/GameplayCheck/car_vehicle", "class": "AgentVehicleData", **vehicle}},
        "queries": {"step": "queries", "answers": [gameplay_answer(found) for found in GAMEPLAY_NEAREST]},
        "vehicle": {"step": "vehicle", "applied": True,
                    "setups": [{"bone": wheel["bone"], "class": "AgentVehicleWheel"} for wheel in VEHICLE_FILE["wheels"]],
                    "mass": 1234.5677490234375, "override": True, "center_of_mass": [0.0, 5.0, 60.0]}}
    found.update(changes)
    return [report for report in found.values() if report is not None]


class GameplayQueriesTest(unittest.TestCase):
    def test_queries_and_their_answers(self) -> None:
        """Up to GAMEPLAY_QUERIES markers of each kind spread through its list, each asked about from
        GAMEPLAY_STANDOFF out along its normal, then one far query per kind: the file's nearest
        within reach recorded, by the library's measure (a segment's nearest point)."""
        queries = gameplay_queries(GAMEPLAY_FILE)
        self.assertEqual([q["kind"] for q in queries],
                         ["ledge", "ledge", "ledge", "vault", "grapple", "grapple", "ledge", "vault", "grapple"])
        self.assertEqual([q["reach"] for q in queries[:6]], [GAMEPLAY_KINDS[q["kind"]][2] for q in queries[:6]])
        np.testing.assert_allclose(queries[0]["location"], [100.0, -GAMEPLAY_STANDOFF, 100.0])
        np.testing.assert_allclose(queries[1]["location"], [-GAMEPLAY_STANDOFF, 600.0, 300.0])
        np.testing.assert_allclose(queries[4]["location"], [500.0, 0.0, 600.0 + GAMEPLAY_STANDOFF])
        for query in queries[:6]:
            self.assertAlmostEqual(query["nearest"], GAMEPLAY_STANDOFF, places=9)
        far = queries[6:]
        self.assertEqual([q["nearest"] for q in far], [None, None, None])
        # Beyond every marker by more than any reach.
        self.assertGreater(far[0]["location"][0], 1000.0 + max(reach for _key, _ends, reach in GAMEPLAY_KINDS.values()))

    def test_nearest_is_not_always_the_asked_marker(self) -> None:
        """A query near two markers records the nearer, whichever it was asked from."""
        markers = {**GAMEPLAY_FILE, "ledges": [
            {"object": "Low", "start": [0.0, 0.0, 100.0], "end": [200.0, 0.0, 100.0], "normal": [0.0, 0.0, 1.0]},
            {"object": "High", "start": [0.0, 0.0, 130.0], "end": [200.0, 0.0, 130.0], "normal": [0.0, -1.0, 0.0]}]}
        queries = gameplay_queries(markers)
        self.assertAlmostEqual(queries[0]["nearest"], 10.0, places=9)  # 40 cm above Low: High is 10 cm away
        self.assertAlmostEqual(queries[1]["nearest"], 40.0, places=9)  # 40 cm out from High: Low is 50 cm away
        self.assertEqual(sum(1 for q in queries if q["kind"] == "ledge"), 3)  # both, then the far one

    def test_kinds_without_markers_get_only_the_far_query(self) -> None:
        queries = gameplay_queries({**GAMEPLAY_FILE, "vaults": []})
        vaults = [q for q in queries if q["kind"] == "vault"]
        self.assertEqual(len(vaults), 1)
        self.assertIsNone(vaults[0]["nearest"])


#: The district's export and its sight pairs, as the Blender side prints them: a grapple point seen
#: from one eye, another hidden from its eye.
DISTRICT: dict[str, Any] = {
    "script": "/out/gameplay/district/import_District.py", "mesh": "/Game/District/SM_District",
    "bounds": {"min": [-100.0, -200.0, 0.0], "max": [900.0, 800.0, 1500.0]},
    "pairs": [{"point": [500.0, 0.0, 600.0], "eye": [500.0, -2000.0, 0.0], "seen": True},
              {"point": [500.0, 400.0, 600.0], "eye": [2500.0, 400.0, 600.0], "seen": False}]}

#: ``check_gameplay_import``'s sight report on ``DISTRICT``, all as Blender sees it.
SIGHT: dict[str, Any] = {"step": "sight", "bounds": DISTRICT["bounds"], "answers": [{"position": [500.0, 0.0, 600.0]},
                                                                                   None]}


def district_made(**changes: Any) -> dict[str, Any]:
    """The gameplay case's printed record: the district's markers, the car and the district's sight
    pairs (``changes`` replacing some)."""
    made: dict[str, Any] = {"gameplay": "/out/gameplay/gameplay/district_gameplay.json",
                            "vehicle": "/out/gameplay/vehicle/car_vehicle.json", "buildings": 66, "ledges": 1469,
                            "vaults": 1119, "grapple_points": 16, "climbable": 44, "tags": 1, "wheels": 4,
                            "forward": [1.0, 0.0, 0.0], "mass": 1405.4, "district": copy.deepcopy(DISTRICT)}
    made.update(changes)
    return made


class DistrictTest(unittest.TestCase):
    def test_passes(self) -> None:
        step = Step("export")
        judge_district(step, district_made())
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["sight_pairs"], {"seen": 1, "hidden": 1})

    def test_every_marker_kind_is_needed(self) -> None:
        """The district must hold ledges, vaults, grapple points, climbable walls and a tag (D117)."""
        for key in ("ledges", "vaults", "grapple_points", "climbable", "tags"):
            with self.subTest(key=key):
                step = Step("export")
                judge_district(step, district_made(**{key: 0}))
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(f"0 {key}", step.problems[0])

    def test_the_car(self) -> None:
        step = Step("export")
        judge_district(step, district_made(wheels=3, forward=[0.0, 1.0, 0.0]))
        self.assertEqual(len(step.problems), 2, step.problems)
        self.assertIn("3 wheels", step.problems[0])
        self.assertIn("+X", step.problems[1])

    def test_sight_pairs_of_both_kinds_are_needed(self) -> None:
        """Grapple sight is judged on the district only with an eye that sees a point and one that
        does not."""
        for kept, words in ((0, "no grapple point hidden"), (1, "no grapple point seen")):
            with self.subTest(words=words):
                district = {**DISTRICT, "pairs": [DISTRICT["pairs"][kept]]}
                step = Step("export")
                judge_district(step, district_made(district=district))
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(words, step.problems[0])
        step = Step("export")
        judge_district(step, district_made(district=None))
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("district", step.problems[0])


def boxes_cast(boxes: Sequence[tuple[Sequence[float], Sequence[float]]]) -> Callable[
        [Sequence[float], Sequence[float], float], tuple[float, bool] | None]:
    """A ray caster over solid boxes (each its lowest and highest corner): the nearest face a ray
    meets within ``distance``, and whether it meets it from inside (a back face)."""
    def cast(origin: Sequence[float], direction: Sequence[float], distance: float) -> tuple[float, bool] | None:
        best: tuple[float, bool] | None = None
        start, along = np.asarray(origin, dtype=np.float64), np.asarray(direction, dtype=np.float64)
        for low, high in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                near = (np.asarray(low) - start) / along
                far = (np.asarray(high) - start) / along
            enter = float(np.max(np.where(np.isnan(np.minimum(near, far)), -np.inf, np.minimum(near, far))))
            leave = float(np.min(np.where(np.isnan(np.maximum(near, far)), np.inf, np.maximum(near, far))))
            if leave < max(enter, 0.0):
                continue
            hit, back = (enter, False) if enter >= 0.0 else (leave, True)
            if hit <= distance and (best is None or hit < best[0]):
                best = (hit, back)
        return best
    return cast


class SightPairsTest(unittest.TestCase):
    #: A building 10 m a side and a tall wall 9 to 11 m west of it.
    BUILDING: tuple[tuple[float, ...], tuple[float, ...]] = ((0.0, 0.0, 0.0), (1000.0, 1000.0, 1000.0))
    WALL: tuple[tuple[float, ...], tuple[float, ...]] = ((-1100.0, -2000.0, -2000.0), (-900.0, 3000.0, 4000.0))

    def test_pairs_agree_with_the_world(self) -> None:
        """Each pair's eye is outside every solid, and the point is seen from it (nothing in the way
        until within the library's slack of it) or hidden (a front face well before it), the same
        from every eye ``GAMEPLAY_SIGHT_JITTER`` away; at most one of each per point, at most
        ``GAMEPLAY_QUERIES`` of each in all, at least one of each here."""
        cast = boxes_cast([self.BUILDING, self.WALL])
        points = [{"position": [1000.0, 500.0, 1000.0], "normal": [0.7071, 0.0, 0.7071], "visible_from": 1},
                  {"position": [0.0, 500.0, 1000.0], "normal": [-0.7071, 0.0, 0.7071], "visible_from": 1},
                  {"position": [500.0, 1000.0, 1000.0], "normal": [0.0, 0.7071, 0.7071], "visible_from": 1},
                  {"position": [500.0, 0.0, 1000.0], "normal": [0.0, -0.7071, 0.7071], "visible_from": 1}]
        pairs = sight_pairs(points, cast)
        seen = [pair for pair in pairs if pair["seen"]]
        hidden = [pair for pair in pairs if not pair["seen"]]
        self.assertTrue(1 <= len(seen) <= GAMEPLAY_QUERIES, pairs)
        self.assertTrue(1 <= len(hidden) <= GAMEPLAY_QUERIES, pairs)
        for kind in (seen, hidden):
            at = [tuple(pair["point"]) for pair in kind]
            self.assertEqual(len(at), len(set(at)), "two pairs of a kind at one point")
        axes = [np.eye(3)[axis] * sign for axis in range(3) for sign in (1.0, -1.0)]
        for pair in pairs:
            point = np.asarray(pair["point"], dtype=np.float64)
            self.assertIn(pair["point"], [item["position"] for item in points])
            for offset in [np.zeros(3), *(GAMEPLAY_SIGHT_JITTER * axis for axis in axes)]:
                eye = np.asarray(pair["eye"], dtype=np.float64) + offset
                for axis in axes:  # outside: no ray from it meets a solid from inside
                    hit = cast(eye.tolist(), axis.tolist(), 1e7)
                    self.assertFalse(hit is not None and hit[1], f"{pair}: the eye is inside a solid")
                distance = float(np.linalg.norm(point - eye))
                hit = cast(eye.tolist(), ((point - eye) / distance).tolist(), distance)
                if pair["seen"]:
                    self.assertTrue(hit is None or hit[0] >= distance - GAMEPLAY_SIGHT_SLACK, (pair, hit))
                else:
                    self.assertTrue(hit is not None and not hit[1] and hit[0] <= distance - GAMEPLAY_SIGHT_MARGIN,
                                    (pair, hit))

    def test_no_points_no_pairs(self) -> None:
        self.assertEqual(sight_pairs([], boxes_cast([self.BUILDING])), [])


class GameplayTest(unittest.TestCase):
    def judged(self, reports: list[dict[str, Any]], district: dict[str, Any] | None = None) -> Step:
        step = Step("gameplay")
        judge_gameplay(step, reports, GAMEPLAY_FILE, VEHICLE_FILE, gameplay_queries(GAMEPLAY_FILE), district)
        return step

    def test_sight_on_the_district(self) -> None:
        """With the district given, Unreal's traversal library must answer each sight pair as Blender
        sees it, in the level where the district's mesh stands where Blender has it (D117)."""
        step = self.judged(gameplay_reports(sight=SIGHT), DISTRICT)
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["sight"], 2)
        cases: list[tuple[dict[str, Any] | None, str]] = [
            ({**SIGHT, "answers": [None, None]}, "sight pair 0"),
            ({**SIGHT, "answers": [SIGHT["answers"][0], {"position": [500.0, 400.0, 600.0]}]}, "sight pair 1"),
            ({**SIGHT, "answers": [SIGHT["answers"][0]]}, "1 answers to 2 sight pairs"),
            ({**SIGHT, "bounds": {"min": [-100.0, -200.0, 0.0], "max": [900.0, 805.0, 1500.0]}}, "the district stands"),
            (None, "no sight"),
        ]
        for report, words in cases:
            with self.subTest(words=words):
                step = self.judged(gameplay_reports(sight=report), DISTRICT)
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(words, step.problems[0])

    def test_passes(self) -> None:
        """Both files imported by the plugin's factories holding what they say, every query answered
        with the file's nearest, the vehicle set up with the file's wheels, mass and centre of mass."""
        step = self.judged(gameplay_reports())
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["counts"], {"ledges": 3, "vaults": 1, "grapple_points": 2, "climbable": 1,
                                                "tagged": 1})
        self.assertEqual(step.found["queries"], 9)

    def test_counts_not_the_files(self) -> None:
        reports = gameplay_reports()
        reports[0]["gameplay"]["ledges"] = 2
        step = self.judged(reports)
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("ledges: 2, the file has 3", step.problems[0])

    def test_imported_by_another_factory(self) -> None:
        """A JSON file the engine's own factory took (a data table) is a problem naming the class."""
        reports = gameplay_reports()
        reports[0]["gameplay"] = {"path": "/Game/GameplayCheck/district_gameplay", "class": "DataTable"}
        step = self.judged(reports)
        self.assertTrue(step.problems)
        self.assertIn("DataTable", step.problems[0])

    def test_a_farther_marker(self) -> None:
        """An answer that is not the file's nearest is a problem naming the query and both distances."""
        answers = [gameplay_answer(found) for found in GAMEPLAY_NEAREST]
        answers[0] = gameplay_answer(("ledges", 1))
        step = self.judged(gameplay_reports(queries={"step": "queries", "answers": answers}))
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("ledge query 0", step.problems[0])
        self.assertIn("Roof", step.problems[0])

    def test_an_answer_not_in_the_file(self) -> None:
        """An answer at the right distance but no marker of the file's is a problem too."""
        answers = [gameplay_answer(found) for found in GAMEPLAY_NEAREST]
        answers[4] = {"position": [500.0, 0.0, 680.0]}  # 40 cm above the query, as the nearest is below it
        step = self.judged(gameplay_reports(queries={"step": "queries", "answers": answers}))
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("grapple query 4", step.problems[0])

    def test_found_where_nothing_is_in_reach(self) -> None:
        answers = [gameplay_answer(found) for found in GAMEPLAY_NEAREST]
        answers[7] = gameplay_answer(("vaults", 0))
        step = self.judged(gameplay_reports(queries={"step": "queries", "answers": answers}))
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("vault query 7", step.problems[0])
        self.assertIn("nothing", step.problems[0])

    def test_answers_missing(self) -> None:
        step = self.judged(gameplay_reports(queries={"step": "queries", "answers": []}))
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("0 answers to 9 queries", step.problems[0])
        step = self.judged(gameplay_reports(queries=None, vehicle=None))
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("reported ['imported']", step.problems[0])

    def test_vehicle_asset_not_the_files(self) -> None:
        reports = gameplay_reports()
        reports[0]["vehicle"]["wheels"][2] = {**reports[0]["vehicle"]["wheels"][2], "radius": 30.0}
        reports[0]["vehicle"]["center_of_mass"] = [0.0, 5.0, 61.0]
        step = self.judged(reports)
        self.assertEqual(len(step.problems), 2, step.problems)
        self.assertIn("wheel 2", step.problems[0])
        self.assertIn("center_of_mass", step.problems[1])

    def test_vehicle_set_up_wrong(self) -> None:
        """The component's setups must be the file's wheel bones in order, each a UAgentVehicleWheel,
        its mass the file's (as a float) and its centre of mass override on at the file's."""
        setups = [{"bone": wheel["bone"], "class": "AgentVehicleWheel"} for wheel in VEHICLE_FILE["wheels"]]
        cases: list[tuple[dict[str, Any], str]] = [
            ({"applied": False}, "apply_to"),
            ({"setups": setups[::-1]}, "wheel_RR"),
            ({"setups": [*setups[:3], {"bone": "wheel_RR", "class": "ChaosVehicleWheel"}]}, "ChaosVehicleWheel"),
            ({"mass": 1500.0}, "mass"),
            ({"override": False}, "override"),
            ({"center_of_mass": [0.0, 5.0, -90.0]}, "center_of_mass"),
        ]
        for change, words in cases:
            with self.subTest(change=change):
                vehicle = {**gameplay_reports()[2], **change}
                step = self.judged(gameplay_reports(vehicle=vehicle))
                self.assertEqual(len(step.problems), 1, step.problems)
                self.assertIn(words, step.problems[0])

    def test_the_check_failed(self) -> None:
        """The script's own error is a problem with its words."""
        step = self.judged([*gameplay_reports(), {"step": "import", "ok": False, "error": "RuntimeError: no folder"}])
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("no folder", step.problems[0])


class PluginTestsTest(unittest.TestCase):
    def test_every_plugin_test_is_expected(self) -> None:
        """The cases expect exactly the automation tests the plugins' C++ declares: a test added
        to a plugin must be added to ``PLUGIN_TESTS``, or every case's exact-set check fails."""
        plugins = Path(__file__).resolve().parent / "unreal" / "Plugins"
        declared = {name for source in plugins.rglob("*.cpp")
                    for name in re.findall(r'AUTOMATION_TEST\(\s*\w+\s*,\s*"BlenderAgent\.([^"]+)"',
                                           source.read_text(encoding="utf-8"))}
        self.assertTrue(declared)
        self.assertEqual(sorted(PLUGIN_TESTS), sorted(declared))

    def test_gap5_cases_take_the_later_tests(self) -> None:
        """Gap list 5's combat and roundtrip cases run every test the plugin declares: the later gap
        lists' tests, running and passing beside theirs, fail neither; one of theirs missing does."""
        folder = Path(tempfile.mkdtemp())
        log = folder / "tests.log"
        _ = log.write_text("", encoding="utf-8")
        every = {f"BlenderAgent.{name}": "Success" for name in PLUGIN_TESTS}
        past = RuntimeError("past the tests")

        def onward(*_args: object, **_kwargs: object) -> None:
            raise past

        def run(case: str, results: dict[str, str]) -> list[Step]:
            with mock.patch.object(ue, "make_project", return_value=folder / "P.uproject"), \
                    mock.patch.object(ue, "build_plugins", return_value=ue.UERun(0, log, [], [], 1.0)), \
                    mock.patch.object(ue, "run_automation", return_value=ue.UERun(0, log, [], [], 1.0)), \
                    mock.patch.object(ue, "automation_results", return_value=results), \
                    mock.patch.object(gap5, "export_combat", return_value={"script": "import_Hero.py"}), \
                    mock.patch.object(ue, "run_script", onward), mock.patch.object(gap5, "roundtrip_case", onward):
                return gap5.combat(folder, folder / "P", False) if case == "combat" else \
                    gap5.roundtrip(folder, folder / "P", False)

        for case in ("combat", "roundtrip"):
            with self.subTest(case=case):
                with self.assertRaises(RuntimeError) as raised:  # on to the case's own steps
                    _ = run(case, every)
                self.assertIs(raised.exception, past)
                missing = {name: result for name, result in every.items() if name != "BlenderAgent.Montage.Sections"}
                problems = [p for step in run(case, missing) for p in step.problems]
                self.assertTrue(any("Montage.Sections" in p for p in problems), problems)
                failing = {**every, "BlenderAgent.Gameplay.Query": "Fail"}
                problems = [p for step in run(case, failing) for p in step.problems]
                self.assertTrue(any("Gameplay.Query" in p for p in problems), problems)


class AnimChecksTest(unittest.TestCase):
    def test_every_locomotion_check_is_expected(self) -> None:
        """The anim case requires exactly the locomotion and motion-matching checks ``anim.evaluate``
        makes when asked for locomotion: a check added there must be added to ``ANIM_CHECKS``."""
        states = {state: state for state in anim.LOCOMOTION_STATES}
        made = [c["name"] for c in anim.evaluate({"format": anim.ANIM_FORMAT}, locomotion=states)["checks"]
                if str(c["name"]).startswith(("locomotion.", "motion."))]
        self.assertTrue(made)
        self.assertEqual(sorted(ANIM_CHECKS), sorted(made))


def outline_reports(errors: tuple[str, ...] = (), scalars: tuple[str, ...] = ("DepthThreshold", "NormalThreshold", "Width"),
                    built: bool = True, done: bool = True, pixel_instructions: int = 140) -> list[dict[str, Any]]:
    """build_toon_master's reports: M_AgentPostOutline with ``errors``, its ``scalars`` and its
    count of pixel shader instructions."""
    material = {"step": "material", "name": "M_AgentPostOutline", "path": "/Game/BlenderAgent/M_AgentPostOutline",
                "errors": list(errors), "pixel_instructions": pixel_instructions,
                "parameters": {"scalar": list(scalars), "vector": ["Color"], "texture": [], "static_switch": []}}
    return [*([material] if built else []), {"step": "done", "ok": done}]


TURNTABLE = tuple(f"az{azimuth}el10" for azimuth in range(0, 360, 45))


def lighting_found(preset: str, *, iou: float = 0.98, share: float = 0.05, applied: list[str] | None = None,
                   views: tuple[str, ...] = TURNTABLE, failed: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The lighting case's printed record for ``preset``: the gym over ``views``, each at ``iou``
    and ``share``, the lighting staged as asked unless ``applied`` says otherwise."""
    compare = [{"view": view, "iou": iou, "share_delta": share, "shares_blender": [0.5, 0.3, 0.2],
                "shares_ue": [0.5, 0.3, 0.2], "passed": iou >= 0.95 and share <= 0.15} for view in views]
    return {"preset": preset, "manifest": "/out/hero/manifest.json",
            "verify_failed": [{"check": "unreal import", "detail": "no project"}] if failed is None else failed,
            "gym": {"compare": compare, "sheet": f"/out/{preset}/gym_sheet.png", "path": f"/out/{preset}/gym.json",
                    "log": f"/out/{preset}/editor.log", "staged": {"directional_lights": 2},
                    "applied": [] if applied is None else applied}}


class LightingTest(unittest.TestCase):
    def test_presets(self) -> None:
        self.assertEqual(LIGHTING_PRESETS, ("toon_day", "toon_dusk", "toon_interior"))
        self.assertEqual(LIGHTING_JUDGED, "toon_day")

    def test_post_outline_compiles(self) -> None:
        step = Step("post_outline")
        judge_post_outline(step, outline_reports())
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["M_AgentPostOutline"]["pixel_instructions"], 140)

    def test_post_outline_faults(self) -> None:
        for reports, words in ((outline_reports(errors=("[SM6] error X3004: undeclared identifier 'Ink'",)), "compile"),
                               (outline_reports(scalars=("Width",)), "DepthThreshold"),
                               (outline_reports(built=False), "not built"),
                               (outline_reports(done=False), "did not finish"),
                               (outline_reports(pixel_instructions=0), "no pixel shader")):
            with self.subTest(words=words):
                step = Step("post_outline")
                judge_post_outline(step, reports)
                self.assertIn(words, " ".join(step.problems))

    def test_post_outline_shaders_in_the_log(self) -> None:
        """A shader compiler error naming M_AgentPostOutline in the build's log fails it, though
        recompile_material reported none (D110); one about another material is not its own."""
        ours = ("[2026.12.08-10.00.00:000][  0]LogShaderCompilers: Error: Errors compiling global shader "
                "/Game/BlenderAgent/M_AgentPostOutline: error X3004: undeclared identifier 'Ink'")
        theirs = "[2026.12.08-10.00.00:000][  0]LogShaderCompilers: Error: /Game/Other/M_Other: error X3000"
        step = Step("post_outline")
        judge_post_outline(step, outline_reports(), log_lines=["LogInit: Display: fine", ours])
        self.assertEqual(len(step.problems), 1, step.problems)
        self.assertIn("compile", step.problems[0])
        step = Step("post_outline")
        judge_post_outline(step, outline_reports(), log_lines=[theirs])
        self.assertEqual(step.problems, [])

    def test_day_passes(self) -> None:
        step = Step("toon_day")
        judge_lighting(step, lighting_found("toon_day"), judged=True, log_lines=["LogInit: Display: fine"])
        self.assertEqual(step.problems, [])
        self.assertEqual(sorted(step.found["views"]), sorted(TURNTABLE))
        self.assertEqual(step.found["staged"], {"directional_lights": 2})

    def test_shares_judged_under_the_day_only(self) -> None:
        """A share delta over ``gym.PASS_SHARE_DELTA`` fails ``toon_day``; under the other rigs it is
        recorded, not judged (their light is not Blender's TOON)."""
        step = Step("toon_day")
        judge_lighting(step, lighting_found("toon_day", share=0.2), judged=True, log_lines=[])
        self.assertIn("share delta", " ".join(step.problems))
        step = Step("toon_dusk")
        judge_lighting(step, lighting_found("toon_dusk", share=0.4), judged=False, log_lines=[])
        self.assertEqual(step.problems, [])
        self.assertEqual(step.found["views"]["az0el10"]["share_delta"], 0.4)

    def test_faults_fail_every_rig(self) -> None:
        shader = "[2026.12.07-10.00.00:000][  0]LogShaderCompilers: Error: M_AgentPostOutline: undeclared identifier"
        for found, lines, words in ((lighting_found("toon_dusk", iou=0.5), [], "IoU"),
                                    (lighting_found("toon_dusk", applied=["rim diffuse_scale is 1.0, not 0.0"]), [],
                                     "rim diffuse_scale"),
                                    (lighting_found("toon_dusk"), [shader], "shader"),
                                    (lighting_found("toon_dusk", views=TURNTABLE[:4]), [], "8"),
                                    (lighting_found("toon_dusk", failed=[{"check": "lods", "detail": "none"}]), [],
                                     "verify")):
            with self.subTest(words=words):
                step = Step("toon_dusk")
                judge_lighting(step, found, judged=False, log_lines=lines)
                self.assertIn(words, " ".join(step.problems))
        step = Step("toon_interior")
        judge_lighting(step, {"preset": "toon_interior", "error": "RuntimeError: Unreal shot nothing"}, judged=False,
                       log_lines=[])
        self.assertIn("Unreal shot nothing", " ".join(step.problems))


class ClothCaseTest(unittest.TestCase):
    def test_cloth_case_imports_apart(self) -> None:
        """The cloth case imports Lyra's copy as ``CLOTH_NAME``, into a folder of its own, so that no
        later case re-imports Lyra over a mesh carrying its cloth."""
        self.assertNotEqual(gap6.CLOTH_NAME, "Lyra")
        self.assertIn(f'data["name"] = {gap6.CLOTH_NAME!r}', gap6.cloth_main())


class MainTest(unittest.TestCase):
    def test_a_check_that_raises_is_recorded_and_the_rest_run(self) -> None:
        def crashing(_out: Path, _project: Path) -> list[Step]:
            raise RuntimeError("the editor crashed")

        def passing(_out: Path, _project: Path) -> list[Step]:
            step = Step("made")
            step.end()
            return [step]

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch("ue.zen_listening", return_value=True), \
                mock.patch.dict(gap6.CHECKS, {"anim": crashing, "cloth": passing}):
            code = gap6.main(["--only", "anim", "--only", "cloth", "--out", folder])
            results = json.loads((Path(folder) / "results_ue.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertFalse(results["ok"])
        self.assertEqual(results["checks"]["anim"]["crashed"]["problems"], ["RuntimeError: the editor crashed"])
        self.assertTrue(results["checks"]["cloth"]["made"]["ok"])

    def test_a_run_that_ends_early_says_so(self) -> None:
        """The last run's results never pass for this one's: a run that stops early (no Zen) or is
        cut short (a check raising past the runner) leaves results that say it did not finish, with
        the checks done by then; a run that ends says it finished."""
        def passing(_out: Path, _project: Path) -> list[Step]:
            step = Step("made")
            step.end()
            return [step]

        def interrupted(_out: Path, _project: Path) -> list[Step]:
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            results = Path(folder) / "results_ue.json"
            _ = results.write_text(json.dumps({"ok": True, "checks": {"old": {}}}), encoding="utf-8")
            with mock.patch("ue.zen_listening", return_value=False):
                self.assertEqual(gap6.main(["--out", folder]), 2)
            self.assertEqual(json.loads(results.read_text(encoding="utf-8")), {"ok": False, "finished": False, "checks": {}})
            with mock.patch("ue.zen_listening", return_value=True), \
                    mock.patch.dict(gap6.CHECKS, {"anim": passing, "cloth": interrupted}), \
                    self.assertRaises(KeyboardInterrupt):
                _ = gap6.main(["--only", "anim", "--only", "cloth", "--out", folder])
            cut = json.loads(results.read_text(encoding="utf-8"))
            self.assertEqual((cut["ok"], cut["finished"], sorted(cut["checks"])), (False, False, ["anim"]))
            with mock.patch("ue.zen_listening", return_value=True), mock.patch.dict(gap6.CHECKS, {"anim": passing}):
                self.assertEqual(gap6.main(["--only", "anim", "--out", folder]), 0)
            done = json.loads(results.read_text(encoding="utf-8"))
            self.assertEqual((done["ok"], done["finished"]), (True, True))


if __name__ == "__main__":
    _ = unittest.main()
