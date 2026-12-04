# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of ``validate_gap4_mcp``'s verdict on a character's job, with no Blender or server. Run
with the server's venv (``validate_gap4_mcp`` imports ``mcp_smoke``, which needs it)::

    PYTHONPATH=tools/agent/mcp_server ~/BlenderAgent/install/mcp_server/.venv/bin/python \\
        tools/agent/test_validate_gap4_mcp.py
"""

import unittest

from validate_gap4_mcp import job_problems

REFUSAL = ("RuntimeError: 'rig' failed: ValueError: the left shoulder came out above the neck: long hair "
           "(or a cape, or clothing) beside the arm was taken for it; give markers_from_mesh the body mesh alone")
OK = {"status": "ok", "seconds": 1.0}
EVERY = {f"lyra_{step}": OK for step in ("ingest", "walk", "poses", "match")}
#: Lyra's steps as the T83 run recorded them: the rig refused, so no walk or poses.
REFUSED = {**EVERY, "lyra_ingest": {"status": "failed", "error": REFUSAL},
           "lyra_walk": {"status": "skipped", "reason": f"no rig ({REFUSAL})"},
           "lyra_poses": {"status": "skipped", "reason": f"no rig ({REFUSAL})"}}


class JobProblemsTest(unittest.TestCase):
    def test_passes(self) -> None:
        """Every step ok, the known rig refusal, and a match with no concept image to match pass."""
        for what, steps in (
            ("every step ok", EVERY),
            ("the known rig refusal", REFUSED),
            ("no concept image", {**EVERY, "lyra_match": {"status": "skipped", "reason": "no concept image"}}),
        ):
            with self.subTest(what=what):
                self.assertEqual(job_problems("lyra", steps), [])

    def test_fails(self) -> None:
        """Any other failure or skip fails, naming the step."""
        for what, steps, step in (
            ("an ingest failing at another step",
             {**REFUSED, "lyra_ingest": {"status": "failed", "error": "RuntimeError: 'check' failed: ValueError: x"}},
             "lyra_ingest"),
            ("another rig error",
             {**REFUSED, "lyra_ingest": {"status": "failed", "error": "RuntimeError: 'rig' failed: KeyError: 'pelvis'"}},
             "lyra_ingest"),
            ("a failed walk", {**EVERY, "lyra_walk": {"status": "failed", "error": "ValueError: x"}}, "lyra_walk"),
            ("a walk skipped though rigged", {**EVERY, "lyra_walk": {"status": "skipped", "reason": "no rig"}},
             "lyra_walk"),
            ("a missing GLB", {**REFUSED, "lyra_ingest": {"status": "skipped", "reason": "no Lyra_raw.glb"}},
             "lyra_ingest"),
            ("a match with no final mesh", {**REFUSED, "lyra_match": {"status": "skipped", "reason": "no final mesh"}},
             "lyra_match"),
            ("a missing step", {k: v for k, v in REFUSED.items() if k != "lyra_match"}, "lyra_match: missing"),
        ):
            with self.subTest(what=what):
                problems = job_problems("lyra", steps)
                self.assertTrue(any(p.startswith(step) for p in problems), problems)

    def test_no_steps(self) -> None:
        """A job that returned no steps (it failed, or returned something else) fails."""
        self.assertEqual(job_problems("lyra", None), ["the job returned NoneType, not its steps"])


if __name__ == "__main__":
    _ = unittest.main()
