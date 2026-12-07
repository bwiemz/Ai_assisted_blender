# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""Fitting the hero's sliders to a concept sheet (agent.hero.fit.to_concept) and measuring the hero
(agent.hero.measure): known sliders are recovered from their own silhouettes, an eye box recovers
the eye size, and the base measures its height."""

import os
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, cast, override
from unittest import mock

import bpy
import numpy as np
import numpy.typing as npt
from agent import hero, reference, snapshot
from agent.hero import fit, sliders

Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
VIEWS = ("front", "right")
SIZE = 512
EYES = {side: [f"eye_{part}_{side}" for part in ("inner", "outer", "top", "bottom")] for side in ("L", "R")}


class HeroFitTest(unittest.TestCase):
    """One base character with its sliders, shared: every test leaves the sliders at 0."""

    built: ClassVar[dict[str, Any]]
    labels: ClassVar[tempfile.TemporaryDirectory[str]]
    old_labels: ClassVar[str | None]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        cls.labels = tempfile.TemporaryDirectory()
        cls.old_labels = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(cls.labels.name) / "labels")
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        cls.built = dict(hero.base_character())
        _ = sliders.build(bpy.data.objects[cast(str, cls.built["mesh"])])

    @classmethod
    @override
    def tearDownClass(cls) -> None:
        if cls.old_labels is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = cls.old_labels
        cls.labels.cleanup()

    @property
    def obj(self) -> bpy.types.Object:
        return bpy.data.objects[cast(str, self.built["mesh"])]

    def concept(self, values: dict[str, float]) -> dict[str, Mask]:
        """The hero's silhouettes with ``values`` set (top row first), the sliders reset after."""
        _ = sliders.set(self.obj, values)
        try:
            return {view: reference.silhouette([self.obj], view, origin="TOP", size=SIZE) for view in VIEWS}
        finally:
            _ = sliders.set(self.obj, dict.fromkeys(values, 0.0))

    def box(self, names: list[str], values: dict[str, float], view: str) -> list[float]:
        """Landmarks ``names`` with ``values`` set, projected as ``snapshot`` frames ``view``: their box."""
        mesh = self.obj.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        marks = cast(dict[str, int], self.built["landmarks"])
        blocks = mesh.shape_keys.key_blocks

        def co(block: str) -> Floats:
            found = np.zeros(len(mesh.vertices) * 3)
            blocks[block].data.foreach_get("co", found)
            return found.reshape(-1, 3)

        basis = co("Basis")
        shaped = basis + sum((value * (co(name) - basis) for name, value in values.items()), np.zeros_like(basis))
        _ = sliders.set(self.obj, values)
        try:
            low, high = snapshot.bounds([self.obj])
        finally:
            _ = sliders.set(self.obj, dict.fromkeys(values, 0.0))
        view_matrix, projection = snapshot.view_matrices(low, high, view)
        clip = np.array(projection @ view_matrix)
        points = np.c_[shaped[[marks[n] for n in names]], np.ones(len(names))] @ clip.T
        xs, ys = (points[:, 0] + 1.0) * 0.5 * SIZE, (1.0 - points[:, 1]) * 0.5 * SIZE
        return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    def test_fit_recovers_known_sliders(self) -> None:
        """Six known sliders, fitted from neutral to their own silhouettes: IoU at least 0.97 per
        view and each value within 25 % of its range; the hero's sliders are left as they were,
        the candidates are the best distinct sets, and the renders stay within the budget."""
        known = {"head_size": 0.6, "leg_length": -0.5, "arm_length": 0.6, "shoulder_width": -0.5, "neck_length": 0.5,
                 "build_weight": 0.4}
        concept = self.concept(known)
        before = dict(sliders.get(self.obj))
        result = fit.to_concept(self.obj, cast(Any, concept), origin="TOP", keys=list(known))
        self.assertEqual(sorted(result), ["candidates", "history", "iou", "region_iou", "values", "yaws"])
        self.assertEqual(dict(sliders.get(self.obj)), before)
        for view in VIEWS:
            self.assertGreaterEqual(result["iou"][view], 0.97, view)
        ranges = sliders.ranges()
        values = cast(dict[str, float], result["values"])
        self.assertEqual(sorted(values), sorted(known))
        for name, value in known.items():
            low, high = ranges[name]
            self.assertLessEqual(abs(values[name] - value), 0.25 * (high - low), (name, values[name]))
        self.assertEqual(result["region_iou"], {})
        candidates = cast(list[dict[str, Any]], result["candidates"])
        self.assertEqual(len(candidates), 4)
        self.assertEqual(candidates[0]["values"], values)
        scores = [float(c["score"]) for c in candidates]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len({tuple(sorted(c["values"].items())) for c in candidates}), 4)
        history = cast(list[dict[str, Any]], result["history"])
        self.assertLessEqual(history[-1]["renders"], 300)
        # The tries since the yaw last changed (a start entry, key None) are the candidates' pool; a
        # try within the least gain of the best may score a hair higher without being kept.
        last = max(k for k, step in enumerate(history) if step["key"] is None)
        self.assertAlmostEqual(max(float(step["score"]) for step in history[last:]), scores[0], delta=1e-6)

    def counted(self, renders: list[int]) -> tuple[Callable[..., Any], Callable[..., Any]]:
        """Wrappers of reference's and fit's silhouette render that count into ``renders``."""
        def counting(original: Callable[..., Any]) -> Callable[..., Any]:
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                renders[0] += 1
                return original(*args, **kwargs)
            return wrapper
        # The render align calls, and the same function as fit imported it for the search: the
        # count is taken where the renders are made, not as to_concept reports it.
        render = cast(Callable[..., Any], reference._buffer)  # pyright: ignore[reportPrivateUsage]
        return counting(render), counting(render)

    def test_budget_counts_every_render(self) -> None:
        """A small budget is kept to, counting align's renders and the search's as they are made."""
        concept = self.concept({"head_size": 0.6, "leg_length": -0.5})
        renders = [0]
        aligned, searched = self.counted(renders)
        with mock.patch.object(reference, "_buffer", aligned), mock.patch.object(fit, "_buffer", searched):
            result = fit.to_concept(self.obj, cast(Any, concept), origin="TOP", keys=["head_size", "leg_length"],
                                    budget=60)
        self.assertLessEqual(renders[0], 60)
        self.assertGreaterEqual(renders[0], cast(list[dict[str, Any]], result["history"])[-1]["renders"])

    def test_error_restores_sliders(self) -> None:
        """A render failing mid-search leaves the hero's sliders as they were."""
        concept = self.concept({"head_size": 0.6})
        _ = sliders.set(self.obj, {"leg_length": 0.25})
        try:
            before = dict(sliders.get(self.obj))
            renders = [0]
            _aligned, searched = self.counted(renders)

            def failing(*args: Any, **kwargs: Any) -> Any:
                if renders[0] >= 5:
                    raise RuntimeError("render failed")
                return searched(*args, **kwargs)

            with mock.patch.object(fit, "_buffer", failing), self.assertRaisesRegex(RuntimeError, "render failed"):
                _ = fit.to_concept(self.obj, cast(Any, concept), origin="TOP", keys=["head_size"], budget=80)
            self.assertEqual(dict(sliders.get(self.obj)), before)
        finally:
            _ = sliders.set(self.obj, {"leg_length": 0.0})

    def test_yaw_range_holds_a_straight_view(self) -> None:
        """A sheet drawn straight on: yaw_range 0 keeps the hero unturned, at one align render a view."""
        concept = self.concept({"head_size": 0.6})
        renders = [0]
        aligned, searched = self.counted(renders)
        with mock.patch.object(reference, "_buffer", aligned), mock.patch.object(fit, "_buffer", searched):
            result = fit.to_concept(self.obj, cast(Any, concept), views=("front",), origin="TOP", keys=["head_size"],
                                    budget=12, yaw_range=0)
        self.assertEqual(result["yaws"], {"front": 0.0})
        self.assertLessEqual(renders[0], 12)
        self.assertGreater(len(cast(list[dict[str, Any]], result["history"])), 1)
        # Turning is still searched by default, at 15 renders a view.
        with self.assertRaisesRegex(ValueError, "budget"):
            _ = fit.to_concept(self.obj, cast(Any, concept), views=("front",), origin="TOP", keys=["head_size"],
                               budget=12)

    def test_regions_improve_face_keys(self) -> None:
        """With eye boxes marked on the concept, eye_size is recovered within 15 % of its range."""
        known = {"eye_size": 0.7}
        concept = self.concept(known)
        regions = {"front": {f"eye_{side}": self.box(names, known, "front") for side, names in EYES.items()}}
        result = fit.to_concept(self.obj, cast(Any, concept), origin="TOP", regions=cast(Any, regions),
                                keys=["eye_size", "head_size"], budget=120)
        low, high = sliders.ranges()["eye_size"]
        self.assertLessEqual(abs(result["values"]["eye_size"] - 0.7), 0.15 * (high - low), result["values"])
        for side in ("L", "R"):
            self.assertGreater(result["region_iou"]["front"][f"eye_{side}"], 0.9)

    def test_refuses(self) -> None:
        """Bad arguments are refused naming what is wrong, and the sliders are left as they were."""
        concept = cast(Any, self.concept({}))
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"obj": "Hero"}, TypeError, "obj"),
            ({"concept": None}, ValueError, "concept"),
            ({"views": ("front", "back")}, ValueError, "back"),
            ({"views": "front"}, TypeError, "views"),
            ({"keys": ["eye_size", "eye_sizze"]}, ValueError, "eye_sizze"),
            ({"regions": {"front": {"eyebrow": [0, 0, 4, 4]}}}, ValueError, "eyebrow"),
            ({"regions": {"front": {"eye_L": [5, 0, 4, 4]}}}, ValueError, "eye_L"),
            ({"regions": {"back": {"eye_L": [0, 0, 4, 4]}}}, ValueError, "back"),
            ({"budget": 20}, ValueError, "budget"),
            ({"top_k": 0}, ValueError, "top_k"),
            ({"seed": 1.5}, TypeError, "seed"),
            ({"yaw_range": -1.0}, ValueError, "yaw_range"),
            ({"yaw_range": "none"}, TypeError, "yaw_range"),
        ]
        before = dict(sliders.get(self.obj))
        for change, error, pattern in cases:
            arguments: dict[str, Any] = {"obj": self.obj, "concept": concept, "origin": "TOP", "keys": ["head_size"],
                                         **change}
            with self.subTest(change=repr(change)), self.assertRaisesRegex(error, pattern):
                _ = fit.to_concept(arguments.pop("obj"), arguments.pop("concept"), **arguments)
        self.assertEqual(dict(sliders.get(self.obj)), before)


class HeroMeasureTest(unittest.TestCase):
    """The base character's measurements."""

    labels: ClassVar[tempfile.TemporaryDirectory[str]]
    old_labels: ClassVar[str | None]
    obj: ClassVar[bpy.types.Object]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        cls.labels = tempfile.TemporaryDirectory()
        cls.old_labels = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(cls.labels.name) / "labels")
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        cls.obj = bpy.data.objects[cast(str, hero.base_character(height=1.65)["mesh"])]
        _ = sliders.build(cls.obj)

    @classmethod
    @override
    def tearDownClass(cls) -> None:
        if cls.old_labels is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = cls.old_labels
        cls.labels.cleanup()

    def test_measure(self) -> None:
        """The base at 1.65 m measures 1.65 +- 0.005 m and 6-8 heads tall; its girths are
        plausible (waist the narrowest), and a heavier build widens the waist."""
        found = hero.measure(self.obj)
        self.assertEqual(sorted(found), sorted(("height", "head_height", "heads_tall", "chest", "waist", "hip",
                                                "shoulder_width", "arm_length", "leg_length")))
        self.assertAlmostEqual(found["height"], 1.65, delta=0.005)
        self.assertTrue(6.0 <= found["heads_tall"] <= 8.0, found["heads_tall"])
        self.assertAlmostEqual(found["heads_tall"], found["height"] / found["head_height"], places=6)
        self.assertTrue(0.6 < found["chest"] < 1.2 and 0.45 < found["waist"] < 1.0 and 0.7 < found["hip"] < 1.3, found)
        self.assertLess(found["waist"], min(found["chest"], found["hip"]))
        self.assertTrue(0.2 < found["shoulder_width"] < 0.45 and 0.4 < found["arm_length"] < 0.7
                        and 0.6 < found["leg_length"] < 0.95, found)
        _ = sliders.set(self.obj, {"build_weight": 1.0})
        try:
            heavier = hero.measure(self.obj)
        finally:
            _ = sliders.set(self.obj, {"build_weight": 0.0})
        self.assertGreater(heavier["waist"], found["waist"] + 0.01)
        self.assertEqual(hero.measure(self.obj), found)

    def test_measure_refuses(self) -> None:
        """A mesh without the base's landmarks, or something that is not a mesh object, is refused."""
        plain = bpy.data.objects.new("Plain", bpy.data.meshes.new("Plain"))
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = hero.measure(plain)
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = hero.measure(cast(Any, 3))


if __name__ == "__main__":
    _ = unittest.main()
