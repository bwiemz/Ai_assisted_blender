# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of ``validate_gap6_ue``'s verdicts on the polished hero's export, gym and instance, with
no Blender or Unreal. Run with any Python 3.11+ that has numpy::

    python3 tools/agent/test_validate_gap6_ue.py
"""

import unittest
from typing import Any

from validate_gap5_ue import Step  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it)
from validate_gap6_ue import (  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it)
    POLISH_ON,
    POLISH_OPS,
    POLISH_VIEWS,
    judge_polish_export,
    judge_polish_gym,
    judge_polish_instance,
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


if __name__ == "__main__":
    _ = unittest.main()
