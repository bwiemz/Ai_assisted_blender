# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Numbers no float or count can hold: an int like 10**400 (JSON carries one exactly) is refused
with a TypeError or ValueError that names the argument, never an OverflowError, numpy's "maximum
allowed size" or a division by zero.
"""

import ast
import importlib
import math
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import override

import agent
import bpy
import numpy as np
from agent import (
    _numbers,
    dense,
    hardsurface,
    image,
    job,
    normals,
    reference,
    scene_scale,
    snapshot,
    terrain,
    uv,
)
from agent.foliage import growth
from agent.foliage import mesh as foliage_mesh
from agent.garment import pattern as garment_pattern
from agent.mocap import cleanup

drape = importlib.import_module("agent.garment.drape")

HUGE = 10**400  # past the float range
ABSURD = 10**5000  # past the 4300 digits Python prints of an int

AGENT = Path(agent.__file__).parent
#: The modules that may call math.isfinite: on floats they computed themselves, in inner loops.
ALLOWED = {"_numbers.py", "_seams.py"}


def cube() -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    assert obj is not None
    return obj


def action() -> bpy.types.Action:
    data = bpy.data.armatures.new("Arm")
    obj = bpy.data.objects.new("Arm", data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _ = bpy.ops.object.mode_set(mode='EDIT')
    bone = data.edit_bones.new("root")
    bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    pose = obj.pose
    assert pose is not None
    for frame in (1, 10):
        _ = pose.bones["root"].keyframe_insert("location", frame=frame)
    assert obj.animation_data is not None and obj.animation_data.action is not None
    return obj.animation_data.action


def species() -> growth.Species:
    return next(iter(growth.SPECIES.values()))


class HelpersTest(unittest.TestCase):
    def test_finite(self) -> None:
        for value, expected in ((1.0, True), (3, True), (np.float32(2.0), True), (np.int64(4), True),
                                (HUGE, False), (-HUGE, False), (math.inf, False), (math.nan, False)):
            with self.subTest(value=_numbers.shown(value)):
                self.assertIs(_numbers.finite(value), expected)

    def test_number(self) -> None:
        self.assertEqual(_numbers.number(np.float32(0.5), "x", low=0.0, high=1.0), 0.5)
        for value, error, message in ((HUGE, ValueError, "x must be finite"), (ABSURD, ValueError, "x must be finite"),
                                      ("1", TypeError, "x must be a number"), (True, TypeError, "x must be a number"),
                                      (2.0, ValueError, "x must be at most 1"), (0.0, ValueError, "x must be over 0")):
            with self.subTest(value=_numbers.shown(value)), self.assertRaisesRegex(error, message):
                _ = _numbers.number(value, "x", low=0.0, high=1.0, above=True)

    def test_whole(self) -> None:
        self.assertEqual(_numbers.whole(np.int32(7), "n", low=1), 7)
        self.assertEqual(_numbers.whole(_numbers.MOST_INT, "n", low=0), _numbers.MOST_INT)
        for value, error, message, high in ((HUGE, ValueError, "n must be at most 2147483647", None),
                                            (ABSURD, ValueError, "n must be at most 2147483647", None),
                                            (65, ValueError, "n must be at most 64", 64), (0, ValueError, "at least 1", 64),
                                            (2.0, TypeError, "whole number", None), (True, TypeError, "whole number", None)):
            with self.subTest(value=_numbers.shown(value)), self.assertRaisesRegex(error, message):
                _ = _numbers.whole(value, "n", low=1, high=high)

    def test_shown(self) -> None:
        self.assertEqual(_numbers.shown(0.25), "0.25")
        self.assertEqual(_numbers.shown("a"), "'a'")
        self.assertEqual(_numbers.shown(HUGE), "an int of 401 digits")
        self.assertEqual(_numbers.shown(-ABSURD), "an int of 5001 digits")


class SourceTest(unittest.TestCase):
    def test_no_math_isfinite_outside_the_allowed_modules(self) -> None:
        """math.isfinite raises OverflowError for an int like 10**400: number checks use _numbers.finite."""
        found: list[str] = []
        for path in sorted(AGENT.rglob("*.py")):
            if path.name in ALLOWED:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "math.isfinite":
                    found.append(f"{path.relative_to(AGENT)}:{node.lineno}")
        self.assertEqual(found, [])


class PublicCallsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def check(self, rows: list[tuple[str, Callable[[], object]]]) -> None:
        for arg, call in rows:
            with self.subTest(arg=arg), self.assertRaisesRegex((TypeError, ValueError), arg):
                _ = call()

    def test_floats_past_the_float_range(self) -> None:
        sheet = np.zeros((8, 8, 4), dtype=np.float32)
        self.check([
            ("width", lambda: hardsurface.chamfer(cube(), width=HUGE)),
            ("weight", lambda: hardsurface.weighted_normals(cube(), weight=HUGE)),
            ("cell_size", lambda: terrain.generate(16, cell_size=HUGE)),
            ("warp", lambda: terrain.generate(16, warp=HUGE)),
            ("density", lambda: terrain.scatter(terrain.generate(16), np.ones((16, 16)), density=HUGE)),
            ("min_distance", lambda: terrain.scatter(terrain.generate(16), np.ones((16, 16)), density=1.0,
                                                     min_distance=HUGE)),
            ("max_stretch", lambda: uv.auto_seams(cube(), max_stretch=HUGE)),
            ("px_per_m", lambda: uv.set_texel_density(cube(), HUGE, 1024)),
            ("px_per_m", lambda: uv.unwrap(cube(), px_per_m=HUGE)),
            ("factor", lambda: dense.smooth(cube(), None, factor=HUGE)),
            ("fraction", lambda: job.progress(HUGE)),
            ("default", lambda: normals.paint_attribute(cube(), "Col", {}, default=HUGE)),
            ("tolerance", lambda: reference.split_sheet(sheet, origin="TOP", tolerance=HUGE)),
            ("tolerance", lambda: scene_scale.dedupe_meshes([cube()], tolerance=HUGE)),
            ("tolerance", lambda: scene_scale.to_collection_instances([cube()], tolerance=HUGE)),
            ("height", lambda: growth.grow(species(), height=HUGE)),
            ("edge_length", lambda: garment_pattern.build_pattern([], edge_length=HUGE)),
            ("gravity", lambda: drape.drape(cube(), cube(), gravity=HUGE)),
            ("bark_texel_density", lambda: foliage_mesh.build_tree(growth.grow(species()), bark_texel_density=HUGE)),
            ("min_radius", lambda: foliage_mesh.build_tree(growth.grow(species()), min_radius=HUGE)),
            ("beta", lambda: cleanup.smooth(action(), beta=HUGE)),
            ("cutoff", lambda: cleanup.smooth(action(), cutoff=HUGE)),
        ])

    def test_counts_past_what_can_be_made(self) -> None:
        square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        self.check([
            ("segments", lambda: hardsurface.chamfer(cube(), segments=HUGE)),
            ("size_px", lambda: image.text(np.zeros((32, 32, 4), dtype=np.float32), "a", (0, 0), origin="TOP",
                                           size_px=HUGE)),
            ("sides", lambda: agent.hair.strands([[(0.0, 0.0, 1.0), (0.0, 0.0, 0.5)]], kind="CLUMP", sides=HUGE)),
            ("segments", lambda: agent.shapes.arch(1.0, 1.0, 0.2, segments=HUGE)),
            ("tiers", lambda: agent.shapes.roof(square, kind="PAGODA", tiers=HUGE)),
            ("balusters", lambda: agent.shapes.railing([(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)], balusters=HUGE)),
            ("segments", lambda: agent.shapes.lathe([(0.1, 0.0), (0.2, 1.0)], segments=HUGE)),
            ("sides", lambda: agent.shapes.tube([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)], 0.1, sides=HUGE)),
            ("size", lambda: snapshot.sheet([{"objects": [cube()], "label": "a"}], size=HUGE)),
            ("directions", lambda: uv.visibility(cube(), directions=HUGE)),
            ("size", lambda: uv.visibility(cube(), size=HUGE)),
            ("texture_size", lambda: uv.set_texel_density(cube(), 100.0, HUGE)),
            ("texture_size", lambda: uv.unwrap(cube(), texture_size=HUGE)),
            ("iterations", lambda: dense.smooth(cube(), None, iterations=HUGE)),
        ])

    def test_ints_too_long_to_print_still_name_their_argument(self) -> None:
        self.check([
            ("cell_size", lambda: terrain.generate(16, cell_size=ABSURD)),
            ("angle", lambda: agent.shapes.lathe([(0.1, 0.0), (0.2, 1.0)], angle=ABSURD)),
            ("segments", lambda: agent.shapes.lathe([(0.1, 0.0), (0.2, 1.0)], segments=ABSURD)),
            ("width", lambda: agent.hair.strands([[(0.0, 0.0, 1.0), (0.0, 0.0, 0.5)]], width=ABSURD)),
            ("fraction", lambda: job.progress(ABSURD)),
        ])


if __name__ == "__main__":
    _ = unittest.main()
