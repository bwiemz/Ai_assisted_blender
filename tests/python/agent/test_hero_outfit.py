# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""Dressing the hero (agent.hero.outfit.fit): garments sized from its measurements, and hair, a
skirt and a belt each stamped with parts and bound to the hero's rig."""

import contextlib
import inspect
import math
import os
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, cast, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import checkpoint, garment, hero, parts
from agent._outline import outline_off
from agent.hero import outfit
from agent.hero.fit import _positions as hero_positions  # pyright: ignore[reportPrivateUsage]  (the positions fit reads)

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
        self.assertEqual(set(self.result["measurements"]), set(measured))
        for name, value in measured.items():  # dressed now, and measured as it was without its clothes
            self.assertAlmostEqual(self.result["measurements"][name], value, places=5, msg=name)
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
                self.bound(obj)
        self.assertIn("buckle", self.result["parts"][self.made("belt").name])
        chains = [name for name in bones if name.startswith("hair")]
        self.assertGreaterEqual(len(chains), 16)

    def bound(self, obj: bpy.types.Object) -> None:
        """``obj`` is deformed by the hero's rig, parented to it, every vertex weighted to its bones."""
        bones = {bone.name for bone in cast(bpy.types.Armature, self.rig.data).bones if bone.use_deform}
        modifiers = [m for m in obj.modifiers if isinstance(m, bpy.types.ArmatureModifier)]
        self.assertEqual([m.object for m in modifiers], [self.rig])
        self.assertIs(obj.parent, self.rig)
        groups = {g.index for g in obj.vertex_groups if g.name in bones}
        mesh = cast(bpy.types.Mesh, obj.data)
        totals = np.array([sum(e.weight for e in v.groups if e.group in groups) for v in mesh.vertices])
        np.testing.assert_allclose(totals, 1.0, atol=1e-3)

    def test_posed_hero_dressed_at_rest(self) -> None:
        """A posed hero is dressed at rest, where measure sizes the garments: the landmarks the
        garments are placed round are the rest pose's, and the pose is as it was after."""
        pose = self.rig.pose
        assert pose is not None
        root = next(bone for bone in pose.bones if bone.parent is None)
        seen: list[Floats] = []

        def positions() -> Floats:
            """The body's positions as fit reads them (its outline off)."""
            with contextlib.ExitStack() as cleanup:
                _ = outline_off(self.body, cleanup)
                return hero_positions(self.body)

        _ = garment.untuck(self.body)  # it is dressed as it is without its clothes
        rest = positions()

        def dress(hero_at: Any, *_args: object) -> list[bpy.types.Object]:
            seen.append(np.array(hero_at.co))
            return []

        root.location = (0.0, 0.0, 0.2)
        posed = root.location.copy()
        try:
            with mock.patch.object(outfit, "_dress", dress):
                _ = outfit.fit(self.body, {"garments": [{"template": "skirt", "name": "Posed"}]})
            self.assertEqual(root.location, posed)
        finally:
            root.location = (0.0, 0.0, 0.0)
        self.assertEqual(len(seen), 1)
        root.location = (0.0, 0.0, 0.2)
        try:
            self.assertGreater(float(np.abs(positions() - rest).max()), 0.1)  # the pose does move the landmarks
        finally:
            root.location = (0.0, 0.0, 0.0)
        np.testing.assert_allclose(seen[0], rest, atol=1e-5)

    def test_leaves_no_stand_in(self) -> None:
        """The stand-in body is gone after dressing, and the hero's outline is shown again."""
        self.assertEqual([o.name for o in bpy.data.objects if o.name.startswith("_agent_outfit")], [])
        self.assertEqual([m.name for m in bpy.data.meshes if m.name.startswith("_agent_outfit")], [])
        outline = self.body.modifiers.get("AgentOutline")
        self.assertIsNotNone(outline)
        assert outline is not None
        self.assertTrue(outline.show_viewport)

    def test_pants_top_and_details(self) -> None:
        """Pants (each leg's panels on its leg, fronts in front) under a cropped top with a belt
        round it, a bow on the body, buttons on the top, and two accessories: every object bound,
        each detail to what it is on, the accessory with a bone wholly to that bone."""
        for name, height in (("Hat", 1.7), ("Charm", 0.9)):
            cube = bpy.data.objects.new(name, bpy.data.meshes.new(name))
            bm = bmesh.new()
            _ = bmesh.ops.create_cube(bm, size=0.04)
            bm.to_mesh(cast(bpy.types.Mesh, cube.data))
            bm.free()
            cube.location = (0.16 if name == "Charm" else 0.0, -0.05, height)
            cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(cube)
        spec = {"garments": [{"template": "pants"}, {"template": "top", "name": "Crop", "length": 0.2}],
                "details": [{"generator": "belt", "on": "Crop"},
                            {"generator": "bow", "location": (0.0, -0.17, 1.02)},
                            {"generator": "buttons", "on": "Crop", "points": [(0.0, -0.2, 1.25), (0.0, -0.2, 1.2)]}],
                "accessories": [{"object": "Hat", "bone": "head"}, {"object": "Charm"}]}
        bound: list[tuple[str, str]] = []
        original = garment.bind_to_avatar

        def spy(obj: bpy.types.Object, avatar: bpy.types.Object, armature: bpy.types.Object) -> dict[str, int]:
            bound.append((obj.name, avatar.name))
            return original(obj, avatar, armature)

        with mock.patch.object(outfit, "bind_to_avatar", spy):
            result = outfit.fit(self.body, spec)
        made: list[bpy.types.Object] = [bpy.data.objects[n] for n in cast(list[str], result["objects"])]
        pants, crop, belt, bow, buttons, hat, charm = made
        made_parts = cast(dict[str, list[str]], result["parts"])
        self.assertEqual((pants.name, crop.name, hat.name, charm.name), ("Pants", "Crop", "Hat", "Charm"))
        self.assertEqual(dict(bound), {"Pants": "_agent_outfit_torso", "Crop": "_agent_outfit_torso",
                                       belt.name: "Crop", bow.name: "_agent_outfit_torso", buttons.name: "Crop",
                                       "Charm": "_agent_outfit_torso"})
        co = world(pants)
        groups = {g.name: g.index for g in pants.vertex_groups}

        def middle(panel: str) -> Floats:
            members = [v.index for v in cast(bpy.types.Mesh, pants.data).vertices
                       if any(e.group == groups[panel] for e in v.groups)]
            return co[members].mean(axis=0)

        for side, sign in (("r", -1.0), ("l", 1.0)):
            self.assertGreater(sign * float(middle(f"front_{side}")[0]), 0.03, side)
            self.assertLess(float(middle(f"front_{side}")[1]), float(middle(f"back_{side}")[1]), side)
        for obj in (pants, crop, belt, bow, buttons, hat, charm):
            with self.subTest(obj=obj.name):
                self.bound(obj)
                self.assertTrue(made_parts[obj.name])
        bones = {bone.name for bone in cast(bpy.types.Armature, self.rig.data).bones}
        names = {g.index: g.name for g in hat.vertex_groups if g.name in bones}
        weights = {tuple((names[e.group], round(e.weight, 6)) for e in v.groups if e.group in names)
                   for v in cast(bpy.types.Mesh, hat.data).vertices}
        self.assertEqual(weights, {(("head", 1.0),)})

    def test_length_scale_and_what_it_goes_over(self) -> None:
        """Pants at half length keep their crotch and end at the knee; a garment put on later goes
        over the ones it is told are worn."""
        made: list[Floats] = []
        for name, share in (("Long", 1.0), ("Short", 0.5)):
            result = outfit.fit(self.body, {"garments": [{"template": "pants", "name": name, "length_scale": share}]})
            made.append(world(bpy.data.objects[cast(list[str], result["objects"])[0]]))
        long, short = made
        self.assertAlmostEqual(float(long[:, 2].max()), float(short[:, 2].max()), delta=0.04)
        self.assertAlmostEqual(float(np.ptp(short[:, 2]) / np.ptp(long[:, 2])), 0.5, delta=0.1)

        layers: list[tuple[list[str], int]] = []
        original = outfit.drape

        def spy(obj: bpy.types.Object, avatar: bpy.types.Object, **settings: Any) -> Any:
            layers.append(([worn.name for worn in settings["colliders"]], settings["layer"]))
            return original(obj, avatar, **settings)

        with mock.patch.object(outfit, "drape", spy):
            _ = outfit.fit(self.body, {"garments": [{"template": "top", "name": "Over", "over": ["Short"]}]})
        self.assertEqual(layers, [(["Short"], 1)])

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
            ({"accessories": [{"object": "Belt", "bone": "tail_01"}]}, ValueError, "tail_01"),
            ({"accessories": [{"object": self.body.name}]}, ValueError, "the hero's body"),
            ({"accessories": [{"object": "Belt"}, {"object": "Belt"}]}, ValueError, "twice"),
            ({"accessories": [{"object": "Belt", "bone": "root"}]}, ValueError, "deform"),
            ({"garments": [{"template": "skirt", "drape": None}]}, TypeError, "drape"),
            ({"garments": [{"template": "skirt", "drape": {"layer": 2}}]}, ValueError, "layer"),
            ({"garments": [{"template": "skirt", "clearance": "x"}]}, TypeError, "clearance"),
            ({"garments": [{"template": "skirt", "edge_length": 0.0}]}, ValueError, "edge_length"),
            ({"garments": [{"template": "skirt", "length_scale": 0.0}]}, ValueError, "length_scale"),
            ({"garments": [{"template": "skirt", "over": "Skirt"}]}, TypeError, "over"),
            ({"garments": [{"template": "skirt", "over": ["Cape"]}]}, ValueError, "Cape"),
            ({"details": [{"generator": "belt", "width": None}]}, TypeError, "width"),
            ({"hair": {"guides": [[[0, 0, 1.6], [0, 0, 1.5]]], "bone": "hat"}}, ValueError, "hat"),
            ({"hair": {"guides": [[[0, 0, 1.6], [0, 0, 1.5]]], "bones_per_chain": 0}}, ValueError, "bones_per_chain"),
            ({"hair": {"guides": [[[0, 0, 1.6], [0, 0, 1.5]]], "prefix": ""}}, ValueError, "prefix"),
        ]
        before = sorted(o.name for o in bpy.data.objects)
        meshes = sorted(m.name for m in bpy.data.meshes)
        root = cast(bpy.types.Armature, self.rig.data).bones["root"]
        deforms = root.use_deform
        root.use_deform = False
        try:
            for spec, error, pattern in cases:
                with self.subTest(spec=repr(spec)), self.assertRaisesRegex(error, pattern):
                    _ = outfit.fit(self.body, cast(Any, spec))
        finally:
            cast(bpy.types.Armature, self.rig.data).bones["root"].use_deform = deforms
        with self.assertRaisesRegex(TypeError, "body"):
            _ = outfit.fit(cast(Any, "Hero"), {})
        refused: Callable[[], object] = lambda: outfit.fit(self.body, {"garments": [{"template": "skirt",
                                                                                     "length": -1.0}]})
        with self.assertRaises(checkpoint.RolledBack):
            _ = refused()
        self.assertEqual(sorted(o.name for o in bpy.data.objects), before)
        self.assertEqual(sorted(m.name for m in bpy.data.meshes), meshes)


if __name__ == "__main__":
    _ = unittest.main()
