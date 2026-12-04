# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of ``validate_gap5_ue``'s verdicts on Unreal's logs, materials and screenshots, with no
Blender or Unreal. Run with any Python 3.11+ that has numpy::

    python3 tools/agent/test_validate_gap5_ue.py
"""

import unittest

import numpy as np
import numpy.typing as npt
from validate_gap5_ue import (  # pyright: ignore[reportImplicitRelativeImport] (run as a script beside it; tools/agent on extraPaths would shadow the stdlib's typing with tools/agent/typing)
    Step,
    check_master,
    judge_render,
    note_errors,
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


class VerdictTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
