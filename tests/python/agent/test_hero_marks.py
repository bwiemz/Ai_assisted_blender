# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A character's proportions from landmarks marked on drawings (agent.hero.marks): several drawings of any size solved
together, limbs in another pose, wrong marks found."""

import math
import unittest
from collections.abc import Sequence
from typing import Any, ClassVar, cast, override

import bpy
import numpy as np
import numpy.typing as npt
from agent import hero, reference
from agent.hero import fit, marks, proportions, sliders

Floats = npt.NDArray[np.float64]
Drawing = dict[str, list[float]]
KNOWN = {"head_size": 0.6, "eye_size": 0.8, "eye_spacing": -0.4, "jaw_width": -0.6, "chin_length": 0.4, "waist": -0.5}
FACE = ("brow", "chin", "ear", "eye", "forehead", "jaw", "lip", "mouth", "nose")


def draw(at: dict[str, Floats], view: str, size: float, turn: float, corner: tuple[float, float], *, noise: float = 0.0,
         only: Sequence[str] | None = None) -> Drawing:
    """Where landmarks are in a drawing of ``size`` pixels per metre, turned ``turn`` degrees; y down."""
    angle = math.radians(turn)
    rng = np.random.default_rng(len(view))
    found: Drawing = {}
    for name, (x, y, z) in at.items():
        if only is not None and name.split("_")[0] not in only:
            continue
        a, b = math.cos(angle) * x - math.sin(angle) * y, math.sin(angle) * x + math.cos(angle) * y
        across = {"front": a, "back": -a, "right": b, "left": -b}[view]
        dx, dy = rng.normal(0.0, noise, 2) if noise else (0.0, 0.0)
        found[name] = [corner[0] + size * across + dx, corner[1] - size * z + dy]
    return found


class MarksTest(unittest.TestCase):
    body: ClassVar[bpy.types.Object]
    target: ClassVar[dict[str, Floats]]

    @classmethod
    def landmarks(cls, values: dict[str, float]) -> dict[str, Floats]:
        keys = cast(bpy.types.Mesh, cls.body.data).shape_keys
        assert keys is not None
        found: dict[str, Floats] = {}
        for name, index in cast(dict[str, int], cast(Any, cls.body["agent_landmarks"]).to_dict()).items():
            base = np.array(keys.reference_key.points[index].co)
            found[name] = base + sum((value * (np.array(keys.key_blocks[key].points[index].co) - base)
                                      for key, value in values.items()), np.zeros(3))
        return found

    @override
    @classmethod
    def setUpClass(cls) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        cls.body = bpy.data.objects[hero.base_character(name="Hero", style="ANIME")["mesh"]]
        _ = sliders.build(cls.body)
        _ = proportions.set(cls.body, heads_tall=4.0)
        _ = proportions.set(cls.body, {"legs": 0.75, "shoulders": 0.8})
        cls.target = cls.landmarks(KNOWN)
        _ = proportions.set(cls.body, dict.fromkeys(proportions.PARTS, 1.0))

    @override
    def tearDown(self) -> None:
        _ = proportions.set(self.body, dict.fromkeys(proportions.PARTS, 1.0))
        _ = sliders.set(self.body, dict.fromkeys(sliders.ranges(), 0.0))

    def sheet(self, noise: float = 0.0) -> dict[str, Drawing]:
        """The figure from the front, its arms hanging, from the side, and its face drawn larger."""
        at = dict(self.target)
        for side, out in (("_L", 1.0), ("_R", -1.0)):
            shoulder, elbow, wrist = (at[name + side] for name in ("shoulder", "elbow", "wrist"))
            down = np.array([out * 0.15, 0.0, -math.sqrt(1.0 - 0.15 ** 2)])
            at["elbow" + side] = shoulder + np.linalg.norm(elbow - shoulder) * down
            at["wrist" + side] = at["elbow" + side] + np.linalg.norm(wrist - elbow) * down
        return {"front": draw(at, "front", 600.0, 4.0, (500.0, 1100.0), noise=noise),
                "right": draw(at, "right", 450.0, -3.0, (1500.0, 1000.0), noise=noise),
                "front/face": draw(at, "front", 2000.0, 0.0, (3000.0, 4000.0), noise=noise, only=FACE)}

    def far(self, found: dict[str, Any]) -> float:
        """The mean distance of the landmarks from the target's, with the size and place taken out, in shares of the height."""
        _ = proportions.set(self.body, found["proportions"])
        mine = self.landmarks(found["values"])
        a = np.array([mine[name] for name in self.target])
        b = np.array(list(self.target.values()))
        a, b = a - a.mean(axis=0), b - b.mean(axis=0)
        a *= (a * b).sum() / (a * a).sum()
        return np.linalg.norm(a - b, axis=1).mean().item() / np.ptp(b[:, 2]).item()

    def test_finds_the_figure(self) -> None:
        found = marks.fit(self.body, self.sheet())
        self.assertLess(found["after"], 0.002)
        self.assertGreater(found["before"], 0.02)
        self.assertLess(self.far(found), 0.003)
        self.assertEqual(found["doubtful"], {})
        self.assertEqual(sorted(found["unused"]["right"]), ["elbow_L", "elbow_R", "wrist_L", "wrist_R"])
        legs, head = (found["proportions"][name] for name in ("legs", "head"))
        wanted = proportions.set(self.body, heads_tall=4.0)["proportions"]
        self.assertAlmostEqual(legs / head / (0.75 / wanted["head"]), 1.0, delta=0.25)
        self.assertAlmostEqual(found["drawings"]["front"]["yaw"], 4.0, delta=1.0)
        ratio = found["drawings"]["front/face"]["pixels_per_metre"] / found["drawings"]["front"]["pixels_per_metre"]
        self.assertAlmostEqual(ratio, 2000.0 / 600.0, delta=0.05)

    def test_marks_a_pixel_out(self) -> None:
        self.assertLess(self.far(marks.fit(self.body, self.sheet(noise=1.0))), 0.004)

    def test_finds_wrong_marks(self) -> None:
        sheet = self.sheet(noise=0.5)
        sheet["right"]["chin"][0] += 50.0
        sheet["front"]["wrist_L"][1] += 70.0
        found = marks.fit(self.body, sheet)
        self.assertIn("chin", found["doubtful"]["right"])
        self.assertIn("wrist_L", found["doubtful"]["front"])
        self.assertLessEqual(sum(len(names) for names in found["doubtful"].values()), 3)
        self.assertLess(self.far(found), 0.008)

    def test_leaves_the_character_alone(self) -> None:
        before = self.landmarks({}), dict(sliders.get(self.body)), proportions.get(self.body)
        _ = marks.fit(self.body, self.sheet())
        np.testing.assert_array_equal(np.array(list(self.landmarks({}).values())), np.array(list(before[0].values())))
        self.assertEqual(sliders.get(self.body), before[1])
        self.assertEqual(proportions.get(self.body), before[2])

    def test_from_a_figure_already_built(self) -> None:
        """Starting from a character with its proportions and sliders set finds the same figure."""
        _ = proportions.set(self.body, heads_tall=7.0)
        _ = sliders.set(self.body, {"jaw_width": 0.5})
        self.assertLess(self.far(marks.fit(self.body, self.sheet())), 0.004)

    def test_only_the_sliders(self) -> None:
        found = marks.fit(self.body, self.sheet(), build=False, keys=["head_size", "eye_size"])
        self.assertEqual(set(found["values"]), {"head_size", "eye_size"})
        self.assertEqual(set(found["proportions"].values()), {1.0})

    def test_a_side_view_that_looks_the_other_way(self) -> None:
        sheet = self.sheet()
        sheet["right"] = {name: [2000.0 - x, y] for name, (x, y) in sheet["right"].items()}
        found = marks.fit(self.body, sheet)
        self.assertTrue(found["drawings"]["right"]["mirrored"])
        self.assertLess(self.far(found), 0.003)

    def test_the_outline_keeps_to_the_marks(self) -> None:
        """A hat in the outline makes the head larger, but not with the head marked."""
        cut = reference.silhouette([self.body], "front", origin="TOP", size=256)
        rows, columns = np.nonzero(cut)
        top = int(rows.min())
        cut[max(0, top - 22):top + 4, int(columns.mean()) - 14:int(columns.mean()) + 14] = True
        plain = {"front": draw(self.landmarks({}), "front", 600.0, 0.0, (500.0, 1100.0))}
        given: dict[str, Any] = {"keys": ["head_size", "leg_length"], "budget": 40, "yaw_range": 0.0, "origin": "TOP"}
        misled = fit.to_concept(self.body, {"front": cut}, **given)["values"]
        kept = fit.to_concept(self.body, {"front": cut}, marks=plain, **given)["values"]
        self.assertLess(abs(kept["head_size"]) + abs(kept["leg_length"]),
                        abs(misled["head_size"]) + abs(misled["leg_length"]))

    def test_refuses(self) -> None:
        good = self.sheet()["front"]
        swapped = {name[:-1] + {"L": "R", "R": "L"}[name[-1]] if name[-2:] in ("_L", "_R") else name: point
                   for name, point in good.items()}
        cases: list[tuple[Any, type[Exception], str]] = [
            ({}, ValueError, "at least one"),
            ([], TypeError, "marks"),
            ({"front": {"chin": [1.0, 2.0]}}, ValueError, "at least 3"),
            ({"front": {**good, "chinn": [0.0, 0.0]}}, ValueError, "chin"),
            ({"front": {**good, "chin": [0.0]}}, TypeError, "chin"),
            ({"front": {**good, "chin": [0.0, math.inf]}}, ValueError, "chin"),
            ({"sideways": good}, ValueError, "sideways"),
            ({"front": swapped}, ValueError, "swapped"),
            ({"front": {name: [x, -y] for name, (x, y) in good.items()}}, ValueError, "upside down")]
        for given, error, text in cases:
            with self.subTest(text=text), self.assertRaisesRegex(error, text):
                _ = marks.fit(self.body, given)
        with self.assertRaisesRegex(ValueError, "head_sizes"):
            _ = marks.fit(self.body, {"front": good}, keys=["head_sizes"])
        self.assertIn("chin", marks.names(self.body))


if __name__ == "__main__":
    unittest.main()
