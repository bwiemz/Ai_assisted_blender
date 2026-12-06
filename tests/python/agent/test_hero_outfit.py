# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""Dressing the hero (agent.hero.outfit.fit): garments sized from its measurements, and hair, a
skirt and a belt each stamped with parts and bound to the hero's rig."""

import inspect
import math
import os
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import checkpoint, garment, hero, parts
from agent.hero import outfit

Floats = npt.NDArray[np.float64]


def world(obj: bpy.types.Object) -> Floats:
    """``obj``'s evaluated vertices in world space."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = cast(bpy.types.Mesh, evaluated.data)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def top_loop_length(obj: bpy.types.Object) -> float:
    """The length of ``obj``'s highest open edge loop, as evaluated in world space."""
    points = world(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(cast(bpy.types.Mesh, obj.data))
        edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.is_boundary]
    finally:
        bm.free()
    neighbours: dict[int, list[int]] = {}
    for a, b in edges:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    loops: list[set[int]] = []
    seen: set[int] = set()
    for first in neighbours:
        if first in seen:
            continue
        loop: set[int] = set()
        stack = [first]
        while stack:
            vertex = stack.pop()
            if vertex not in loop:
                loop.add(vertex)
                stack.extend(neighbours[vertex])
        seen |= loop
        loops.append(loop)
    top = max(loops, key=lambda loop: float(points[sorted(loop), 2].mean()))
    return sum(float(np.linalg.norm(points[a] - points[b])) for a, b in edges if a in top)


def guides(body: bpy.types.Object, marks: dict[str, int]) -> list[list[list[float]]]:
    """Sixteen guides round the head, from the scalp down and out."""
    co = world(body)
    centre: Floats = (co[marks["ear_top_L"]] + co[marks["ear_top_R"]]) / 2.0
    rise: Floats = co[marks["crown"]] - centre
    radius = float(np.linalg.norm(rise))
    lines: list[list[list[float]]] = []
    for k in range(16):
        angle = 2.0 * math.pi * k / 16.0
        out = np.array([math.cos(angle), math.sin(angle), 0.9])
        out /= np.linalg.norm(out)
        root = centre + out * radius
        lines.append([(root + out * 0.02 * step - np.array([0.0, 0.0, 0.06 * step])).tolist() for step in range(5)])
    return lines


class HeroOutfitTest(unittest.TestCase):
    """One hero dressed in hair, a skirt and a belt round the skirt, shared by the tests."""

    built: ClassVar[dict[str, Any]]
    result: ClassVar[dict[str, Any]]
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
        body = bpy.data.objects[cast(str, cls.built["mesh"])]
        spec = {"hair": {"guides": guides(body, cast(dict[str, int], cls.built["landmarks"])), "kind": "CLUMP"},
                "garments": [{"template": "skirt"}],
                "details": [{"generator": "belt", "on": "Skirt"}]}
        cls.result = dict(outfit.fit(body, spec))

    @classmethod
    @override
    def tearDownClass(cls) -> None:
        if cls.old_labels is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = cls.old_labels
        cls.labels.cleanup()

    @property
    def body(self) -> bpy.types.Object:
        return bpy.data.objects[cast(str, self.built["mesh"])]

    @property
    def rig(self) -> bpy.types.Object:
        return bpy.data.objects[cast(str, self.built["armature"])]

    def made(self, part: str) -> bpy.types.Object:
        """The outfit object holding part ``part``."""
        found = [name for name, held in cast(dict[str, list[str]], self.result["parts"]).items() if part in held]
        self.assertEqual(len(found), 1, (part, self.result["parts"]))
        return bpy.data.objects[found[0]]

    def test_outfit_sizes_from_measurements(self) -> None:
        """The skirt's waist, as draped, is within 3 % of the hero's waist plus the skirt's ease."""
        self.assertEqual(sorted(self.result), ["measurements", "objects", "parts"])
        measured = hero.measure(self.body)
        self.assertEqual(self.result["measurements"], measured)
        ease = cast(float, inspect.signature(garment.skirt).parameters["ease"].default)
        target = measured["waist"] + ease
        found = top_loop_length(self.made("skirt"))
        self.assertLessEqual(abs(found - target), 0.03 * target, (found, target))

    def test_outfit_parts(self) -> None:
        """The skirt, the belt and the hair hold their parts and are bound to the hero's rig: an
        Armature modifier on it, parented to it, every vertex weighted to its bones."""
        objects = cast(list[str], self.result["objects"])
        self.assertEqual(sorted(self.result["parts"]), sorted(objects))
        hair = self.made("hair_back")
        self.assertIn("hair_bangs", cast(dict[str, list[str]], self.result["parts"])[hair.name])
        bones = {bone.name for bone in cast(bpy.types.Armature, self.rig.data).bones if bone.use_deform}
        for obj in (self.made("skirt"), self.made("belt"), hair):
            with self.subTest(obj=obj.name):
                self.assertEqual(sorted(set(parts.names(obj).values())), self.result["parts"][obj.name])
                modifiers = [m for m in obj.modifiers if isinstance(m, bpy.types.ArmatureModifier)]
                self.assertEqual([m.object for m in modifiers], [self.rig])
                self.assertIs(obj.parent, self.rig)
                groups = {g.index for g in obj.vertex_groups if g.name in bones}
                mesh = cast(bpy.types.Mesh, obj.data)
                totals = np.array([sum(e.weight for e in v.groups if e.group in groups) for v in mesh.vertices])
                np.testing.assert_allclose(totals, 1.0, atol=1e-3)
        self.assertIn("buckle", self.result["parts"][self.made("belt").name])
        chains = [name for name in bones if name.startswith("hair")]
        self.assertGreaterEqual(len(chains), 16)

    def test_refuses(self) -> None:
        """Bad specs are refused naming what is wrong, before anything is made; a generator that
        refuses its arguments rolls the file back."""
        cases: list[tuple[object, type[Exception], str]] = [
            ([], TypeError, "spec"),
            ({"hats": []}, ValueError, "hats"),
            ({"garments": [{"template": "skrit"}]}, ValueError, "skrit"),
            ({"garments": {"template": "skirt"}}, TypeError, "garments"),
            ({"garments": [{"template": "sleeve"}]}, ValueError, "sleeves are not fitted"),
            ({"garments": [{"template": "skirt"}, {"template": "skirt"}]}, ValueError, "Skirt"),
            ({"hair": {"kind": "CLUMP"}}, ValueError, "guides"),
            ({"details": [{"generator": "scarf"}]}, ValueError, "scarf"),
            ({"details": [{"generator": "belt", "on": "Cape"}]}, ValueError, "Cape"),
            ({"details": [{"generator": "ruffle_on_edge"}]}, ValueError, "ruffle_on_edge"),
            ({"accessories": [{"object": "Nowhere"}]}, ValueError, "Nowhere"),
            ({"accessories": [{"object": self.body.name, "bone": "tail_01"}]}, ValueError, "tail_01"),
        ]
        before = sorted(o.name for o in bpy.data.objects)
        for spec, error, pattern in cases:
            with self.subTest(spec=repr(spec)), self.assertRaisesRegex(error, pattern):
                _ = outfit.fit(self.body, cast(Any, spec))
        with self.assertRaisesRegex(TypeError, "body"):
            _ = outfit.fit(cast(Any, "Hero"), {})
        refused: Callable[[], object] = lambda: outfit.fit(self.body, {"garments": [{"template": "skirt",
                                                                                     "length": -1.0}]})
        with self.assertRaises(checkpoint.RolledBack):
            _ = refused()
        self.assertEqual(sorted(o.name for o in bpy.data.objects), before)


if __name__ == "__main__":
    _ = unittest.main()
