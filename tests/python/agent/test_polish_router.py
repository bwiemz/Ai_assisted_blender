# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The defect router (agent.polish.router): a fixed table from a critique's defect to operators."""

import unittest
from typing import Any

from agent import critique, polish
from agent.polish import router


def flaw(defect: str, severity: int = 2, part: str = "lid") -> dict[str, Any]:
    """A critique's one flaw, as ``agent.critique.submit`` gives it."""
    return {"part": part, "defect": defect, "severity": severity}


class PolishRouterTest(unittest.TestCase):
    def test_table_ops_exist(self) -> None:
        """Every defect a critique may name has a row, and every name in it is an operator or REGENERATE."""
        self.assertEqual(set(router.TABLE), set(critique.DEFECTS))
        for defect, ops in router.TABLE.items():
            with self.subTest(defect=defect):
                self.assertTrue(ops)
                for op in ops:
                    self.assertTrue(op == router.REGENERATE or op in polish.OPERATORS, op)
                    if op != router.REGENERATE:
                        self.assertIn(defect, polish.OPERATORS[op].defects)
        self.assertEqual(router.TABLE["proportion_drift"], ("adjust_proportion_lattice", "part_scale", "part_translate"))
        self.assertEqual(router.TABLE["inconsistent_back"], (router.REGENERATE,))

    def test_route_severity_scales(self) -> None:
        """Severity 1, 2 and 3 move each strengthened parameter a third, two thirds and all the way
        from its default to its bound (``high`` up, ``low`` down, a count rounded), one that is not
        (``none``) keeping its default."""
        for severity in (1, 2, 3):
            with self.subTest(severity=severity):
                steps = router.route(flaw("lumpy", severity), tried=["refit_sides"])
                self.assertEqual([step["op"] for step in steps], ["smooth_lumps", "recalc_weighted_normals"])
                lumps = steps[0]["params"]
                self.assertAlmostEqual(lumps["strength"], 0.5 + severity / 3 * 0.5)
                self.assertEqual(lumps["iterations"], round(3 + severity / 3 * 17))
                self.assertIsInstance(lumps["iterations"], int)
                self.assertEqual(lumps["curvature_max"], 1.0)
                self.assertEqual(steps[0]["part"], "lid")
                self.assertEqual(steps[0]["attempt"], "smooth_lumps")
                creases = router.route(flaw("melted_edges", severity), tried=["recut_edges"])[0]["params"]
                self.assertAlmostEqual(creases["angle"], 40.0 - severity / 3 * 20.0)
                self.assertAlmostEqual(creases["pull"], severity / 3 * 0.5)
        self.assertEqual(router.route(flaw("lumpy", 3), tried=["refit_sides"])[0]["params"]["strength"], 1.0)
        # Every step's parameters are ones its operator takes.
        for defect in critique.DEFECTS:
            for step in router.route(flaw(defect, 3)):
                if step["op"] != router.REGENERATE:
                    names = {p.name for p in polish.OPERATORS[step["op"]].params}
                    self.assertEqual(set(step["params"]), names, step)
                    for p in polish.OPERATORS[step["op"]].params:
                        _ = p.check(step["params"][p.name])

    def test_route_direction(self) -> None:
        """``proportion_drift`` made smaller scales below 1; with no direction the lattice goes above
        1 first, then below 1 once ``adjust_proportion_lattice:+`` is tried; its taper (not signed)
        stays at its default. Each call gives one of these signed attempts."""
        smaller = router.route(flaw("proportion_drift"), direction="smaller")
        self.assertEqual([step["attempt"] for step in smaller], ["adjust_proportion_lattice:-"])
        for axis in ("scale_x", "scale_y", "scale_z"):
            self.assertLess(smaller[0]["params"][axis], 1.0)
        scale = router.route(flaw("proportion_drift"), tried=["adjust_proportion_lattice:-"], direction="smaller")
        self.assertEqual([step["attempt"] for step in scale], ["part_scale:-"])
        self.assertLess(scale[0]["params"]["factor"], 1.0)
        larger = router.route(flaw("proportion_drift"), direction="larger")
        self.assertGreater(larger[0]["params"]["scale_x"], 1.0)
        either = router.route(flaw("proportion_drift"))
        self.assertEqual([step["attempt"] for step in either], ["adjust_proportion_lattice:+"])
        self.assertGreater(either[0]["params"]["scale_x"], 1.0)
        self.assertEqual(either[0]["params"]["taper"], 0.0)
        then = router.route(flaw("proportion_drift"), tried=["adjust_proportion_lattice:+"])
        self.assertEqual([step["attempt"] for step in then], ["adjust_proportion_lattice:-"])
        self.assertLess(then[0]["params"]["scale_x"], 1.0)
        self.assertEqual([step["attempt"] for step in router.route(
            flaw("proportion_drift"), tried=["adjust_proportion_lattice:+", "adjust_proportion_lattice:-"])],
            ["part_scale:+"])
        # An operator's own name marks every attempt of it tried.
        self.assertEqual(router.route(flaw("proportion_drift"), tried=["adjust_proportion_lattice"])[0]["attempt"],
                         "part_scale:+")

    def test_route_one_sign_per_call(self) -> None:
        """One ``route`` never gives both ways of a signed operator: applied together they cancel
        (scale 1.25 then 0.8 is 1), so the step would compare the part with itself (G56 review)."""
        for defect in critique.DEFECTS:
            for severity in (1, 2, 3):
                tried: list[str] = []
                while steps := router.route(flaw(defect, severity), tried=tried):
                    with self.subTest(defect=defect, severity=severity, tried=list(tried)):
                        ops = [step["op"] for step in steps]
                        self.assertEqual(len(ops), len(set(ops)), steps)
                    tried += [step["attempt"] for step in steps]

    def test_route_one_signed_attempt_per_call(self) -> None:
        """One ``route`` gives at most one signed attempt: two shape changes in one step compound
        (a lattice scale times a part scale overshoots at severity 3) and spend each other's
        attempt unjudged (Phase B review)."""
        signed = {name for name, op in polish.OPERATORS.items() if any(p.stronger == "both" for p in op.params)}
        for defect in critique.DEFECTS:
            for direction in (None, *router.DIRECTIONS):
                tried: list[str] = []
                while steps := router.route(flaw(defect, 3), tried=tried, direction=direction):
                    with self.subTest(defect=defect, direction=direction, tried=list(tried)):
                        self.assertLessEqual(sum(step["op"] in signed for step in steps), 1, steps)
                    tried += [step["attempt"] for step in steps]

    def test_route_keeps_authored_normals(self) -> None:
        """``keep_normals`` leaves out the operators that replace the part's custom normals
        (``SETS_NORMALS``): a face shaded by its proxy's normals keeps them."""
        self.assertEqual(set(router.SETS_NORMALS), {"transfer_normal_cage", "recalc_weighted_normals"})
        flaw = {"part": "face", "defect": "face_artifact", "severity": 2}
        self.assertEqual([s["op"] for s in router.route(flaw)], ["transfer_normal_cage", "recalc_weighted_normals"])
        self.assertEqual([s["op"] for s in router.route(flaw, keep_normals=True)], ["fix_normals"])
        lumpy = {"part": "face", "defect": "lumpy", "severity": 2}
        self.assertEqual([s["op"] for s in router.route(lumpy, keep_normals=True)], ["refit_sides"])
        self.assertEqual(router.route(flaw, tried=["fix_normals"], keep_normals=True), [])
        self.assertIsNone(router.next_attempt(flaw, ["fix_normals"], keep_normals=True))

    def test_route_exhausts(self) -> None:
        """Once every attempt of a defect's operators is tried there is nothing left: ``route``
        gives none and ``next_attempt`` None. REGENERATE comes alone, until tried."""
        self.assertEqual([s["attempt"] for s in router.route(flaw("bad_topology"))],
                         ["relax_topology", "clean_part_topology"])
        self.assertEqual([s["attempt"] for s in router.route(flaw("bad_topology"), tried=["relax_topology"])],
                         ["clean_part_topology"])
        done = ["relax_topology", "clean_part_topology"]
        self.assertEqual(router.route(flaw("bad_topology"), tried=done), [])
        self.assertIsNone(router.next_attempt(flaw("bad_topology"), done))
        self.assertEqual(router.next_attempt(flaw("bad_topology"), done[:1]), router.route(flaw("bad_topology"), tried=done[:1]))
        again = router.route(flaw("inconsistent_back", 3))
        self.assertEqual(again, [{"op": router.REGENERATE, "params": {}, "part": "lid", "attempt": router.REGENERATE}])
        self.assertIsNone(router.next_attempt(flaw("melted_subpart"), [router.REGENERATE]))

    def test_tried_names_attempts(self) -> None:
        """An attempt in ``tried`` that is not one of the defect's (a misspelling, or another
        defect's operator) is refused by name, with the nearest, rather than ignored (D40); every
        attempt and operator name of the defect, and REGENERATE where it routes there, is taken."""
        with self.assertRaisesRegex(ValueError, "smooth_lump'.*smooth_lumps"):
            _ = router.route(flaw("lumpy"), tried=["smooth_lump"])
        with self.assertRaisesRegex(ValueError, "part_scale:\\+"):
            _ = router.route(flaw("lumpy"), tried=["part_scale:+"])
        with self.assertRaisesRegex(ValueError, "REGENERATE"):
            _ = router.route(flaw("lumpy"), tried=[router.REGENERATE])
        self.assertEqual([s["attempt"] for s in router.route(
            flaw("proportion_drift"), tried=["adjust_proportion_lattice", "part_scale:+"])], ["part_scale:-"])
        self.assertEqual(router.route(flaw("melted_subpart"), tried=[router.REGENERATE]), [])
        self.assertEqual([s["op"] for s in router.route(flaw("lumpy"), tried=["recalc_weighted_normals"],
                                                         keep_normals=True)], ["refit_sides"])

    def test_rivals(self) -> None:
        """Operators that do the same job are never applied together: ``route`` gives one of a
        lumpy or melted part's rivals at a time, ``rivals`` all those untried, a variant an attempt
        of its own; a defect without rivals has none."""
        for defect, first in (("lumpy", "refit_sides"), ("melted_edges", "recut_edges")):
            with self.subTest(defect=defect):
                found = router.rivals(flaw(defect))
                self.assertEqual({step["op"] for step in found}, set(router.RIVALS[defect]))
                self.assertEqual([step["attempt"] for step in found if step["op"] == first],
                                 [f"{first}:{variant}" for variant, _params in router.VARIANTS[first]])
                self.assertEqual(len({str(sorted(step["params"].items())) for step in found}), len(found))
                for step in found:
                    for p in polish.OPERATORS[step["op"]].params:
                        _ = p.check(step["params"][p.name])
                tried: list[str] = []
                while steps := router.route(flaw(defect), tried=tried):
                    self.assertLessEqual(sum(step["op"] in router.RIVALS[defect] for step in steps), 1, steps)
                    tried += [step["attempt"] for step in steps]
                self.assertLessEqual({step["attempt"] for step in found}, set(tried))
                self.assertEqual(router.rivals(flaw(defect), tried=tried), [])
                self.assertNotIn(first, [step["op"] for step in router.rivals(flaw(defect), tried=[first])])
        larger = [step["attempt"] for step in router.rivals(flaw("proportion_drift"), direction="larger")]
        self.assertEqual(larger, ["adjust_proportion_lattice:+", "part_scale:+", "part_translate:+"])
        self.assertEqual(router.rivals(flaw("plastic")), [])
        self.assertEqual(router.rivals(flaw("inconsistent_back")), [])

    def test_route_reach(self) -> None:
        """At severity 3 clean_part_topology welds within 0.3 mm, fills holes of up to 16 sides and
        bakes AO at 64 samples: those parameters' ``reach``, not their bounds (D41); severity 1
        and 2 move a third and two thirds of the way there."""
        for severity, distance, sides, samples in ((1, 1e-4 + 2e-4 / 3, 11, 43), (2, 1e-4 + 4e-4 / 3, 13, 53),
                                                   (3, 3e-4, 16, 64)):
            with self.subTest(severity=severity):
                steps = router.route(flaw("bad_topology", severity), tried=["relax_topology"])
                self.assertEqual(steps[0]["op"], "clean_part_topology")
                params = steps[0]["params"]
                self.assertAlmostEqual(params["distance"], distance)
                self.assertEqual(params["max_sides"], sides)
                self.assertEqual(params["ao_samples"], samples)

        def run(obj: Any, region: Any, params: Any) -> None:
            _ = obj, region, params

        for bad in (polish.Param("x", 0.0, 1.0, 0.5, "fraction", reach=0.4),
                    polish.Param("x", 0.0, 1.0, 0.5, "fraction", reach=1.5),
                    polish.Param("x", 0.0, 1.0, 0.5, "fraction", stronger="low", reach=0.6),
                    polish.Param("x", 0.0, 1.0, 0.5, "fraction", stronger="both", reach=0.8),
                    polish.Param("x", 0.0, 0.0, "A", "choice", ("A", "B"), stronger="none", reach=0.0)):
            with self.subTest(param=bad), self.assertRaisesRegex(ValueError, "reach"):
                _ = polish.register(polish.Operator("probe_reach", ("lumpy",), (bad,), "GEOMETRY", run))
        self.assertNotIn("probe_reach", polish.OPERATORS)

    def test_count_moves_at_least_one(self) -> None:
        """A count the router strengthens moves at least one step from its default at any
        severity: bevel_hard_edges' segments are 3 at severity 1, not 2.33 rounded back to its
        default 2 (D42); counts that move further round as before."""
        bevel = next(s for s in router.route(flaw("melted_edges", 1)) if s["op"] == "bevel_hard_edges")
        self.assertEqual(bevel["params"]["segments"], 3)
        self.assertEqual(router.route(flaw("lumpy", 2), tried=["refit_sides"])[0]["params"]["iterations"], 14)

    def test_unknown_defect_named(self) -> None:
        """An unknown defect, a severity other than 1 to 3, an unknown direction or a malformed
        critique or ``tried`` is refused by name."""
        with self.assertRaisesRegex(ValueError, "lumpi.*lumpy"):
            _ = router.route(flaw("lumpi"))
        for bad, name in ((flaw("lumpy", 4), "severity"), (flaw("lumpy", 0), "severity"),
                          ({"part": "lid", "defect": "lumpy"}, "severity"), ({**flaw("lumpy"), "extra": 1}, "extra")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                _ = router.route(bad)
        with self.assertRaisesRegex(ValueError, "direction"):
            _ = router.route(flaw("lumpy"), direction="up")
        with self.assertRaisesRegex(TypeError, "critique"):
            _ = router.route(["lumpy"])  # pyright: ignore[reportArgumentType]  (an MCP caller's wrong type)
        with self.assertRaisesRegex(TypeError, "tried"):
            _ = router.route(flaw("lumpy"), tried="smooth_lumps")
        with self.assertRaisesRegex(TypeError, "severity"):
            _ = router.route(flaw("lumpy", True))  # a bool is no severity
        self.assertEqual(router.route({"part": "lid", "defect": "lumpy", "severity": 2.0})[0]["op"], "refit_sides")


if __name__ == "__main__":
    import sys

    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    _ = unittest.main()
