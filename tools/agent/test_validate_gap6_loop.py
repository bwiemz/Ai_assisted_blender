# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUninitializedInstanceVariable=false

"""
Checks of ``validate_gap6_loop``'s cases, rounds, replay and measures, in Blender (it imports
``bpy``)::

    blender -b --factory-startup --python-exit-code 1 \\
        --python tools/agent/test_bootstrap.py -- tools/agent/test_validate_gap6_loop.py
"""

import json
import os
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import validate_gap6_loop as vloop  # pyright: ignore[reportImplicitRelativeImport] (run beside it: test_bootstrap puts tools/agent on sys.path)
from agent import critique as rubric
from agent import gate, parts

AFTER = {"ab": {"winner": "right"}, "ba": {"winner": "left"}}
#: Each question's answer for a sound part (a waiting critique does not tell its critic).
PASSING = {question.id: question.passing for question in rubric.RUBRIC}


def dome() -> vloop.Target:
    """A new file holding an icosphere: its upper half the part ``dome``, the rest ``base``; a T3 prop."""
    _ = bpy.ops.wm.read_homefile(use_empty=True)
    bm = bmesh.new()
    _ = bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.0)
    mesh = bpy.data.meshes.new("Ball")
    try:
        bm.to_mesh(mesh)
    finally:
        bm.free()
    ball = bpy.data.objects.new("Ball", mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(ball)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    _ = parts.assign(ball, ["dome" if z > 0.0 else "base" for z in centres.reshape(-1, 3)[:, 2]])
    _ = gate.tag_asset(ball, tier="T3", kind="prop")
    return vloop.Target(objects=("Ball",), tier="T3", kind="prop", obj="Ball", part="dome")


def critique(item: Mapping[str, Any], *flaw: tuple[str, str, int]) -> dict[str, Any]:
    """An answer to a waiting critique: every question as for a sound part, and the flaw given, if any."""
    return {"answers": {q["id"]: PASSING[q["id"]] for q in cast(list[dict[str, Any]], item["questions"])},
            "critique": [{"part": part, "defect": defect, "severity": severity} for part, defect, severity in flaw]}


class ValidateGap6LoopTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    out: Path
    old: str | None

    @override
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.old = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(self.out / "labels")

    @override
    def tearDown(self) -> None:
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        _ = bpy.ops.wm.read_homefile(use_empty=True)
        self.tmp.cleanup()

    def run_case(self, defect: str, answers: list[Any]) -> dict[str, Any]:
        return vloop.run_case(vloop.Case("c01", "Ball", defect), dome, answers, self.out / "cases" / "c01",
                              max_tries=3, size=64, compare_size=64)

    def test_cases_are_shuffled_and_complete(self) -> None:
        """Every asset with every defect once (two also with inconsistent_back), the same ids every run,
        and ids that follow neither the assets' nor the defects' order."""
        found = vloop.cases()
        self.assertEqual(found, vloop.cases())
        pairs = [(case.asset, case.defect) for case in found]
        expected = [(asset, defect) for asset in vloop.ASSETS for defect in vloop.DEFECTS]
        expected += [(asset, "inconsistent_back") for asset in vloop.REGENERATED]
        self.assertEqual(sorted(pairs), sorted(expected))
        self.assertEqual([case.id for case in found], [f"c{n:02d}" for n in range(1, len(expected) + 1)])
        self.assertNotEqual(pairs, expected)
        self.assertNotEqual([asset for asset, _defect in pairs], sorted((a for a, _d in pairs), key=vloop.ASSETS.index))

    def test_chosen_cases(self) -> None:
        """--cases picks cases by id, in id order, each as cases() has it; an unknown id is refused."""
        found = vloop.chosen("c07,c02")
        self.assertEqual([case.id for case in found], ["c02", "c07"])
        self.assertEqual(found, [case for case in vloop.cases() if case.id in ("c02", "c07")])
        self.assertEqual(vloop.chosen(None), vloop.cases())
        with self.assertRaisesRegex(ValueError, "c99"):
            _ = vloop.chosen("c02,c99")

    def test_made_cases(self) -> None:
        """``made``: every made piece broken every way and once not at all, shuffled; a piece is made
        once, as fine as asked, of two parts, closed, and the same each time."""
        found = vloop.cases(made=True)
        expected = [(asset, defect) for asset in vloop.MADE for defect in (*vloop.DEFECTS, vloop.SOUND)]
        self.assertEqual(sorted((case.asset, case.defect) for case in found), sorted(expected))
        self.assertEqual(vloop.chosen("c03", made=True), [found[2]])
        target = vloop.open_target("RoofEdge", self.out, self.out)
        self.assertEqual((target.obj, target.part, target.kind), ("RoofEdge", "base", "modular"))
        obj = bpy.data.objects["RoofEdge"]
        self.assertEqual(set(parts.names(obj).values()), {"base", "top"})
        mesh = cast(bpy.types.Mesh, obj.data)
        size = max(obj.dimensions[:])
        longest = max((mesh.vertices[a].co - mesh.vertices[b].co).length for a, b in (e.vertices for e in mesh.edges))
        self.assertLessEqual(longest, 1.5 * vloop._FINE * size)  # pyright: ignore[reportPrivateUsage]
        made = (self.out / "made" / "RoofEdge.blend").stat().st_mtime_ns
        self.assertEqual(vloop.open_target("RoofEdge", self.out, self.out), target)
        self.assertEqual((self.out / "made" / "RoofEdge.blend").stat().st_mtime_ns, made)

    def test_sound_case(self) -> None:
        """A sound case breaks nothing; found clean, its loop ends clean, and the summary counts it apart
        from the defects."""
        first = self.run_case(vloop.SOUND, [])["waiting"]
        done = self.run_case(vloop.SOUND, [critique(first)])
        outcome = done["outcome"]
        self.assertEqual((outcome["loop_status"], outcome["kept"], outcome["changed"]), ("clean", 0, 0.0))
        summary = vloop.summarize({"c01": done})
        self.assertEqual(summary["sound"], {"cases": 1, "unchanged": 1, "clean": 1})
        self.assertEqual(summary["overall"]["cases"], 0)
        self.assertIn("Sound assets", vloop.report(summary, {"c01": done}))

    def test_answers_so_far_in_round_order(self) -> None:
        """Each case's answers come in its rounds' order; a round it was not answered in adds none."""
        def round_of(number: int, ids: list[str], answers: dict[str, Any] | None) -> None:
            folder = self.out / "rounds" / f"{number:02d}"
            folder.mkdir(parents=True)
            _ = (folder / "items.json").write_text(json.dumps({"items": [{"id": i} for i in ids]}))
            if answers is not None:
                _ = (folder / "answers.json").write_text(json.dumps(answers))

        round_of(1, ["c01", "c02"], {"c01": "a1"})
        round_of(2, ["c01", "c02"], {"c01": "a2", "c02": "b1"})
        self.assertEqual(vloop.answers_so_far(self.out), {"c01": ["a1", "a2"], "c02": ["b1"]})
        round_of(3, ["c01"], None)
        with self.assertRaisesRegex(ValueError, "round 03 has no answers.json"):
            _ = vloop.answers_so_far(self.out)
        _ = (self.out / "rounds" / "03" / "answers.json").write_text(json.dumps({"c09": "x"}))
        with self.assertRaisesRegex(ValueError, "c09"):
            _ = vloop.answers_so_far(self.out)

    def test_residual(self) -> None:
        """What is left of the change the defect made to the renders, and whether at most half is."""
        good = np.zeros((2, 8, 8, 4), np.uint8)
        broken = good.copy()
        broken[0, :4] = 200
        half = good.copy()
        half[0, :2] = 200
        undone = vloop.residual(good, broken, good)
        self.assertEqual((undone["visible"], undone["residual"], undone["fixed"]), (True, 0.0, True))
        self.assertEqual(undone["changed"], 0.25)
        self.assertEqual((vloop.residual(good, broken, broken)["residual"], vloop.residual(good, broken, broken)["fixed"]),
                         (1.0, False))
        self.assertEqual((vloop.residual(good, broken, half)["residual"], vloop.residual(good, broken, half)["fixed"]),
                         (0.5, True))
        unseen = vloop.residual(good, good, good)
        self.assertEqual((unseen["visible"], unseen["residual"], unseen["fixed"]), (False, None, False))

    def test_case_waits_then_ends_clean(self) -> None:
        """No answer: the case waits on the first packet; a refused answer is asked again, with the
        refusal; a critique that finds the broken part sound is asked again, closer; the same answer
        then ends the loop, inconclusive and not clean, and the case is measured."""
        first = self.run_case("lumpy", [])
        self.assertEqual(first["state"], "waiting")
        item = first["waiting"]
        self.assertEqual((item["id"], item["kind"], item["part"], item["refused"]), ("c01", "critique", "dome", None))
        self.assertTrue(Path(item["pictures"]["sheet"]).is_file())
        self.assertTrue(item["questions"])
        off_part = critique(item, ("base", "lumpy", 1))
        again = self.run_case("lumpy", [off_part])
        self.assertEqual((again["state"], again["waiting"]["kind"]), ("waiting", "critique"))
        self.assertIn("part", again["waiting"]["refused"])
        closer = self.run_case("lumpy", [off_part, critique(item)])
        self.assertEqual((closer["state"], closer["waiting"]["kind"]), ("waiting", "critique"))
        self.assertNotEqual(closer["waiting"]["asked"], item["asked"])
        done = self.run_case("lumpy", [off_part, critique(item), critique(closer["waiting"])])
        self.assertEqual(done["state"], "done")
        outcome = done["outcome"]
        self.assertEqual((outcome["loop_status"], outcome["tries"], outcome["refused"], outcome["looked_again"]),
                         ("inconclusive", 0, 1, 1))
        self.assertTrue(outcome["visible"])
        self.assertEqual((outcome["residual"], outcome["fixed"], outcome["regressed"]), (1.0, False, []))
        self.assertGreaterEqual(outcome["silhouette_good"], 0.95)
        self.assertTrue(Path(outcome["compare"]).is_file())

    def test_case_keeps_a_won_step(self) -> None:
        """A flaw on the part waits on its pair; a win in both orders is kept and the next packet waits."""
        first = self.run_case("lumpy", [])["waiting"]
        flaw = critique(first, ("dome", "lumpy", 2))
        paired = self.run_case("lumpy", [flaw])
        self.assertEqual(paired["waiting"]["kind"], "pair")
        self.assertTrue(all(Path(p).is_file() for p in paired["waiting"]["pictures"].values()))
        self.assertEqual(sorted(paired["waiting"]["pictures"]), ["ab", "ba"])
        kept = self.run_case("lumpy", [flaw, AFTER])
        self.assertEqual(kept["waiting"]["kind"], "critique")
        self.assertIs(kept["log"][-1]["kept"], True)
        done = self.run_case("lumpy", [flaw, AFTER, critique(first), critique(first)])  # the second: a closer look
        self.assertEqual((done["outcome"]["tries"], done["outcome"]["kept"]), (1, 1))
        self.assertTrue(done["outcome"]["named"])
        self.assertIsNotNone(done["outcome"]["residual"])

    def test_regeneration_is_counted_not_made(self) -> None:
        """inconsistent_back asks for the loop's paid regeneration: counted, not made, at no cost; the
        loop judges the part unchanged (take_regeneration), the harness answers its pair a tie, and
        the loop goes on from its base."""
        first = self.run_case("inconsistent_back", [])["waiting"]
        asked = critique(first, ("dome", "inconsistent_back", 2))
        waiting = self.run_case("inconsistent_back", [asked])
        self.assertEqual(waiting["waiting"]["kind"], "critique")
        self.assertIs(waiting["log"][-1]["went_on"], True)
        done = self.run_case("inconsistent_back", [asked, critique(first), critique(first)])["outcome"]
        self.assertEqual((done["regenerations"], done["paid_calls"], done["credits"]), (1, 0, 0.0))

    def test_own_part_renames_a_shared_part_after_its_mesh(self) -> None:
        """A part name another of the asset's meshes has is renamed on the broken mesh, after the
        mesh (a loop polishes one mesh's part); a name of its own is kept."""
        _ = dome()
        ball = bpy.data.objects["Ball"]
        other = cast(bpy.types.Object, ball.copy())
        other.data = cast(bpy.types.Mesh, ball.data).copy()
        other.name = "Block_0.Facade 2"
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(other)
        self.assertEqual(vloop.own_part([ball, other], other, "dome"), "block_0_facade_2_dome")
        self.assertEqual(sorted(parts.names(other).values()), ["base", "block_0_facade_2_dome"])
        self.assertEqual(sorted(parts.names(ball).values()), ["base", "dome"])
        self.assertEqual(vloop.own_part([ball, other], ball, "dome"), "dome")

    def test_replay_checks_each_question(self) -> None:
        """Each waiting question carries its identity (``asked``: its kind, questions and pictures);
        an answer replayed onto a question other than the one it answered is refused by name,
        while answers from rounds written before identities replay unchecked (D50)."""
        first = self.run_case("lumpy", [])["waiting"]
        self.assertEqual(first["asked"], self.run_case("lumpy", [])["waiting"]["asked"])  # the same question again
        flaw = critique(first, ("dome", "lumpy", 2))
        paired = self.run_case("lumpy", [flaw])["waiting"]
        self.assertNotEqual(paired["asked"], first["asked"])
        kept = vloop.run_case(vloop.Case("c01", "Ball", "lumpy"), dome, [flaw, AFTER], self.out / "cases" / "c01",
                              max_tries=3, size=64, compare_size=64, asked=[first["asked"], paired["asked"]])
        self.assertEqual(kept["waiting"]["kind"], "critique")
        with self.assertRaisesRegex(ValueError, "c01.*answer 2.*another question"):
            _ = vloop.run_case(vloop.Case("c01", "Ball", "lumpy"), dome, [flaw, AFTER], self.out / "cases" / "c01",
                               max_tries=3, size=64, compare_size=64, asked=[first["asked"], first["asked"]])
        unchecked = vloop.run_case(vloop.Case("c01", "Ball", "lumpy"), dome, [flaw, AFTER], self.out / "cases" / "c01",
                                   max_tries=3, size=64, compare_size=64, asked=[None, None])
        self.assertEqual(unchecked["waiting"]["kind"], "critique")
        # A round's identities come back beside its answers, in the same order.
        folder = vloop.write_round(self.out, 1, [first])
        _ = (folder / "answers.json").write_text(json.dumps({"c01": flaw}))
        self.assertEqual(vloop.asked_so_far(self.out), {"c01": [first["asked"]]})
        self.assertEqual(vloop.answers_so_far(self.out), {"c01": [flaw]})

    def test_write_round_copies_pictures(self) -> None:
        """A round's items name pictures in its own folder only, each under its case's id."""
        waiting = self.run_case("lumpy", [])["waiting"]
        folder = vloop.write_round(self.out, 1, [waiting])
        held = json.loads((folder / "items.json").read_text())
        self.assertEqual(folder, self.out / "rounds" / "01")
        item = held["items"][0]
        self.assertEqual(item["pictures"], {"sheet": "c01_sheet.png"})
        self.assertTrue((folder / "c01_sheet.png").is_file())
        self.assertNotIn(str(self.out / "cases"), json.dumps(held))
        self.assertIn("lumpy", held["defects"])


if __name__ == "__main__":
    _ = unittest.main()
