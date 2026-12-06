# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""The hero's shape-key library (agent.hero.sliders): 50-100 keys with ranges and symmetry, each
moving only its region, mirrored keys mirrored, none adding a self-intersection at its extremes,
and a slider API that clamps and names what it refuses."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar, cast, override

import bpy
import numpy as np
import numpy.typing as npt
from agent import health, hero, parts
from agent.hero import sliders
from mathutils.kdtree import KDTree

Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
REQUIRED = ("eye_tilt", "eye_size", "eye_spacing", "eye_height", "brow_ridge", "brow_height", "cheek_fullness",
            "cheekbone_height", "jaw_taper", "jaw_width", "chin_length", "nose_profile", "nose_length", "nose_bridge",
            "mouth_width", "lip_fullness", "head_size", "head_width", "ear_size", "neck_length", "neck_width",
            "shoulder_width", "chest", "waist", "hips", "arm_length", "leg_length", "torso_length")
#: The stored keys whose extremes press the source's touching toes harder (MPFB's data).
TOES_PRESSED = ("build_height", "build_height_low")
GROUPS = ("face", "eye", "brow", "nose", "mouth", "jaw", "cheek", "ear", "head", "neck", "torso", "arm", "leg", "build")


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(obj: bpy.types.Object, key: str | None = None) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    if key is None:
        mesh.vertices.foreach_get("co", co)
    else:
        keys = mesh.shape_keys
        assert keys is not None
        keys.key_blocks[key].data.foreach_get("co", co)
    return co.reshape(-1, 3)


def part_verts(obj: bpy.types.Object, names: list[str]) -> Mask:
    mesh = mesh_of(obj)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    inside = np.zeros(len(mesh.vertices), dtype=bool)
    for name in names:
        for face in parts.faces_of(obj, name).tolist():
            inside[corners[starts[face]:starts[face] + totals[face]]] = True
    return inside


def entries() -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], json.loads(sliders.KEYS_FILE.read_text()))


def intersecting_pairs(obj: bpy.types.Object) -> set[tuple[int, int]]:
    report = health.report(obj, evaluated=True, check_uv=False, max_pairs=1_000_000)
    found = cast(dict[str, Any], report["self_intersections"])
    pairs = {(min(a, b), max(a, b)) for a, b in cast(list[list[int]], found["sample"])}
    assert len(pairs) == found["pairs"], "the sample must list every pair"
    return pairs


class HeroSlidersTest(unittest.TestCase):
    """One base character with the library built, shared: tests that change values reset them."""

    built: ClassVar[dict[str, Any]]
    library: ClassVar[dict[str, Any]]
    fresh: ClassVar[dict[str, float]]
    basis: ClassVar[Floats]
    twin: ClassVar[npt.NDArray[np.int64]]
    scale: ClassVar[float]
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
        obj = bpy.data.objects[cast(str, cls.built["mesh"])]
        cls.library = dict(sliders.build(obj))
        keys = mesh_of(obj).shape_keys
        assert keys is not None
        cls.fresh = {block.name: block.value for block in keys.key_blocks}
        cls.basis = positions(obj, "Basis")
        tree = KDTree(len(cls.basis))
        for i, point in enumerate(cls.basis.tolist()):
            tree.insert(point, i)
        tree.balance()
        twin = np.zeros(len(cls.basis), dtype=np.int64)
        for i, (x, y, z) in enumerate(cls.basis.tolist()):
            _co, j, gap = tree.find((-x, y, z))
            assert j is not None and gap is not None and gap < 1e-6, (i, gap)
            twin[i] = j
        cls.twin = twin
        cls.scale = float(np.ptp(cls.basis[:, 2])) / sliders.BASE_HEIGHT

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

    def landmark(self, names: list[str]) -> Floats:
        marks = cast(dict[str, int], self.built["landmarks"])
        return self.basis[[marks[n] for n in names]].mean(axis=0)

    def support(self, region: dict[str, Any]) -> Mask:
        """The vertices a key's region (its left-side definition) may move: a coarse bound of its own."""
        marks = cast(dict[str, int], self.built["landmarks"])
        co = self.basis
        if "landmarks" in region:
            names = cast(list[str], region["landmarks"])
            centres = (self.landmark(names)[None, :] if region.get("center") == "MEAN"
                       else co[[marks[n] for n in names]])
            reach = float(cast(list[float], region["radius"])[1]) * self.scale
            distance = np.linalg.norm(co[:, None, :] - centres[None, :, :], axis=2).min(axis=1)
            allowed = distance <= reach + 1e-9
        elif "parts" in region:
            core = part_verts(self.obj, cast(list[str], region["parts"]))
            tree = KDTree(int(core.sum()))
            for i, point in zip(np.nonzero(core)[0].tolist(), co[core].tolist(), strict=True):
                tree.insert(point, i)
            tree.balance()
            reach = float(cast(list[float], region["radius"])[1]) * self.scale
            allowed = np.array([cast(float, tree.find(point)[2]) <= reach + 1e-9 for point in co.tolist()])
        else:
            start, end = (self.landmark(cast(list[str], ends)) for ends in region["between"])
            allowed = (co - start) @ (end - start) > 0.0
        if "within" in region:
            allowed &= part_verts(self.obj, cast(list[str], region["within"]))
        return cast(Mask, allowed)

    def keys_of(self, entry: dict[str, Any]) -> list[tuple[str, Mask]]:
        """Each key an entry makes, with the vertices it may move."""
        name, symmetry = cast(str, entry["name"]), cast(str, entry["symmetry"])
        if entry["region"] is None:
            return [(name, np.ones(len(self.basis), dtype=bool))]
        left = self.support(cast(dict[str, Any], entry["region"]))
        if symmetry == "MIRROR":
            return [(name, left | left[self.twin])]
        if symmetry == "PAIR":
            return [(f"{name}_L", left), (f"{name}_R", left[self.twin])]
        return [(name, left)]

    def test_key_count(self) -> None:
        """50-100 keys, the required ones and every build key among them, each with its range as
        its slider's and at 0 when built, in the brief's groups; the topology is kept, and building
        again changes nothing."""
        names = cast(list[str], self.library["keys"])
        self.assertTrue(50 <= len(names) <= 100, len(names))
        self.assertEqual(len(set(names)), len(names))
        self.assertTrue(set(REQUIRED) <= set(names), sorted(set(REQUIRED) - set(names)))
        self.assertEqual(len([n for n in names if n.startswith("build_")]), 20)
        groups = cast(dict[str, list[str]], self.library["groups"])
        self.assertTrue(set(groups) <= set(GROUPS), sorted(groups))
        self.assertEqual(sorted(n for members in groups.values() for n in members), sorted(names))
        ranges = sliders.ranges()
        self.assertEqual(sorted(ranges), sorted(names))
        keys = mesh_of(self.obj).shape_keys
        assert keys is not None
        for name in names:
            with self.subTest(key=name):
                block = keys.key_blocks[name]
                low, high = ranges[name]
                self.assertLess(low, high)
                self.assertEqual((block.slider_min, block.slider_max, self.fresh[name]), (low, high, 0.0))
        self.assertEqual(hero.topology_hash(self.obj), self.built["topology"])
        before = {name: positions(self.obj, name) for name in names}
        again = sliders.build(self.obj)
        self.assertEqual(again["keys"], names)
        self.assertEqual(len(keys.key_blocks), len({b.name for b in keys.key_blocks}))
        self.assertFalse([b.name for b in keys.key_blocks if b.name.split(".")[0] in names and "." in b.name])
        for name in names:
            np.testing.assert_array_equal(positions(self.obj, name), before[name])

    def test_key_locality(self) -> None:
        """Each authored key moves some vertex, and none outside its region by more than 1e-6."""
        for entry in entries():
            for name, allowed in self.keys_of(entry):
                with self.subTest(key=name):
                    moved = np.linalg.norm(positions(self.obj, name) - self.basis, axis=1) > 1e-6
                    self.assertTrue(moved.any(), "moves nothing")
                    stray = np.nonzero(moved & ~allowed)[0]
                    self.assertEqual(len(stray), 0, stray[:10].tolist())

    def test_symmetry(self) -> None:
        """A MIRROR key moves each vertex's mirror twin by its move mirrored (within 1e-5); a PAIR's
        right key is its left key mirrored."""
        mirror = np.array((-1.0, 1.0, 1.0))
        checked = 0
        for entry in entries():
            name = cast(str, entry["name"])
            if entry["symmetry"] == "MIRROR":
                move = positions(self.obj, name) - self.basis
                np.testing.assert_allclose(move[self.twin], move * mirror, atol=1e-5, err_msg=name)
                checked += 1
            elif entry["symmetry"] == "PAIR":
                left = positions(self.obj, f"{name}_L") - self.basis
                right = positions(self.obj, f"{name}_R") - self.basis
                np.testing.assert_allclose(right[self.twin], left * mirror, atol=1e-5, err_msg=name)
        self.assertGreater(checked, 10)

    def test_extremes_no_self_intersection(self) -> None:
        """No key at its least or its most adds a self-intersecting face pair to the rest pose's
        (the closed lips press together and the toes touch in the source meshes), except that
        MPFB's height targets (stored, not authored here) press the toes of one foot together
        harder."""
        obj = self.obj
        keys = mesh_of(obj).shape_keys
        assert keys is not None
        rest = intersecting_pairs(obj)
        feet = [frozenset(parts.faces_of(obj, name).tolist()) for name in ("foot_L", "foot_R")]
        added: dict[str, int] = {}
        for name, (low, high) in sliders.ranges().items():
            block = keys.key_blocks[name]
            try:
                for value in (low, high):
                    block.value = value
                    new = {(a, b) for a, b in intersecting_pairs(obj) - rest
                           if name not in TOES_PRESSED or not any(a in foot and b in foot for foot in feet)}
                    if new:
                        added[f"{name}={value:g}"] = len(new)
            finally:
                block.value = 0.0
        self.assertEqual(added, {})

    def test_set_clamps_and_names(self) -> None:
        """set clamps each value to its range and reports what it clamped; get reads the values;
        unknown names, bad values and a mesh without the library are refused, changing nothing."""
        obj = self.obj
        try:
            result = sliders.set(obj, {"eye_size": 5.0, "nose_length": -0.25, "build_weight": -1.0,
                                       "mouth_corner_height_R": 0.5})
            self.assertEqual(sorted(result), ["applied", "clamped"])
            self.assertEqual(result["applied"], {"eye_size": 1.0, "nose_length": -0.25, "build_weight": 0.0,
                                                 "mouth_corner_height_R": 0.5})
            self.assertEqual(result["clamped"], {"eye_size": 5.0, "build_weight": -1.0})
            values = sliders.get(obj)
            self.assertEqual(sorted(values), sorted(sliders.ranges()))
            self.assertEqual((values["eye_size"], values["nose_length"], values["chest"]), (1.0, -0.25, 0.0))
            self.assertEqual(sliders.ranges()["build_weight"], (0.0, 1.0))
            for bad, error, pattern in ((({"eye_size": 0.2, "eye_sizze": 1.0, "nosee": 0.0}), ValueError,
                                         "eye_sizze, nosee"),
                                        ({"eye_size": True}, TypeError, "eye_size"),
                                        ({"eye_size": float("nan")}, ValueError, "eye_size"),
                                        ({3: 1.0}, TypeError, "values"),
                                        ("eye_size", TypeError, "values")):
                with self.subTest(values=repr(bad)), self.assertRaisesRegex(error, pattern):
                    _ = sliders.set(obj, cast(Any, bad))
                self.assertEqual(sliders.get(obj)["eye_size"], 1.0)
            plain = bpy.data.objects.new("Plain", bpy.data.meshes.new("Plain"))
            with self.assertRaisesRegex(ValueError, "sliders.build"):
                _ = sliders.set(plain, {"eye_size": 0.5})
            with self.assertRaisesRegex(TypeError, "obj"):
                _ = sliders.get(cast(Any, "Hero"))
        finally:
            _ = sliders.set(obj, dict.fromkeys(sliders.ranges(), 0.0))

    def test_build_refuses(self) -> None:
        """build refuses a mesh without the base's landmarks, and a shape key of a library name it
        did not make, adding no key."""
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = sliders.build(cast(Any, None))
        plain = bpy.data.objects.new("Plain", bpy.data.meshes.new("Plain"))
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = sliders.build(plain)
        other = bpy.data.objects[cast(str, hero.base_character(name="Other")["mesh"])]
        _ = other.shape_key_add(name="chest", from_mix=False)
        keys = mesh_of(other).shape_keys
        assert keys is not None
        before = [b.name for b in keys.key_blocks]
        with self.assertRaisesRegex(ValueError, "chest"):
            _ = sliders.build(other)
        self.assertEqual([b.name for b in keys.key_blocks], before)


if __name__ == "__main__":
    _ = unittest.main()
