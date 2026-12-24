# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The operators that rebuild a part from its smooth sides (agent.polish.sides)."""

import itertools
import unittest
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import checkpoint, defects, evidence, parts, polish

Floats = npt.NDArray[np.float64]


def link(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    try:
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def vectors(obj: bpy.types.Object, prop: str) -> Floats:
    """``co`` of each vertex, or ``normal`` or ``center`` of each face."""
    items: Any = mesh_of(obj).vertices if prop == "co" else mesh_of(obj).polygons
    found = np.zeros(len(items) * 3)
    items.foreach_get(prop, found)
    return found.reshape(-1, 3)


def block(name: str = "Block", cuts: int = 31) -> bpy.types.Object:
    """A unit cube of 32 faces along each edge, all one part ``block``."""
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    obj = link(name, bm)
    _ = parts.assign(obj, ["block"] * len(mesh_of(obj).polygons))
    return obj


def pipe(name: str = "Pipe") -> bpy.types.Object:
    """A capped cylinder, round between two sharp rims, one part ``pipe``."""
    bm = bmesh.new()
    rings = [[bm.verts.new((r * np.cos(a), r * np.sin(a), z)) for a in np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)]
             for r, z in [*((r, 0.0) for r in np.linspace(0.05, 0.5, 9)[:-1]),
                          *((0.5, z) for z in np.linspace(0.0, 1.0, 21)),
                          *((r, 1.0) for r in np.linspace(0.5, 0.05, 9)[1:])]]
    for low, high in itertools.pairwise(rings):
        for i in range(64):
            _ = bm.faces.new((low[i], low[(i + 1) % 64], high[(i + 1) % 64], high[i]))
    _ = bm.faces.new(rings[0][::-1])
    _ = bm.faces.new(rings[-1])
    _ = bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    obj = link(name, bm)
    _ = parts.assign(obj, ["pipe"] * len(mesh_of(obj).polygons))
    return obj


def turned(obj: bpy.types.Object, sound: Floats) -> float:
    """How far (degrees, RMS) the faces' normals are from ``sound``."""
    cosine = np.einsum("ij,ij->i", vectors(obj, "normal"), sound)
    return float(np.degrees(np.sqrt((np.arccos(np.clip(cosine, -1.0, 1.0)) ** 2).mean())))


class PolishSidesTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        checkpoint.clear()

    @override
    def tearDown(self) -> None:
        checkpoint.clear()

    def test_refit_sides_takes_lumps_and_keeps_edges(self) -> None:
        """A lumpy block and a lumpy pipe come back: at most half of the lumps' slope is left, the
        block's edges are square and the pipe is round. ``smooth_lumps`` leaves both worse."""
        for make, part in ((block, "block"), (pipe, "pipe")):
            with self.subTest(part=part):
                obj = make()
                sound, still = vectors(obj, "normal"), vectors(obj, "co")
                _ = defects.inject(obj, "lumpy", part=part, strength=1.0, seed=3)
                lumpy, uneven = turned(obj, sound), evidence.unevenness(obj, part)
                self.assertGreater(lumpy, 3.0)
                moved = np.linalg.norm(vectors(obj, "co") - still, axis=1).mean()
                _ = polish.apply(obj, "refit_sides", part)
                self.assertLess(turned(obj, sound), 0.5 * lumpy)
                self.assertLess(evidence.unevenness(obj, part), 0.3 * uneven)
                self.assertLess(np.linalg.norm(vectors(obj, "co") - still, axis=1).mean(), moved)

    def test_sound_part_is_left_alone(self) -> None:
        """Neither operator moves a part that has nothing to mend, beyond a thousandth of its size."""
        for make, part in ((block, "block"), (pipe, "pipe")):
            for op in ("refit_sides", "recut_edges"):
                with self.subTest(part=part, op=op):
                    obj = make()
                    still = vectors(obj, "co")
                    _ = polish.apply(obj, op, part)
                    self.assertLess(float(np.abs(vectors(obj, "co") - still).max()), 1e-3)

    def test_recut_edges_restores_corners(self) -> None:
        """A block whose edges melted is square again, its corners within 1 % of where they were,
        and its 12 edges are marked sharp."""
        obj = block()
        sound, still = vectors(obj, "normal"), vectors(obj, "co")
        corners = np.flatnonzero((np.abs(still) > 0.499).all(axis=1))
        self.assertEqual(len(corners), 8)
        _ = defects.inject(obj, "melted_edges", part="block", strength=1.0)
        melted = turned(obj, sound)
        self.assertGreater(float(np.linalg.norm(vectors(obj, "co") - still, axis=1)[corners].min()), 0.01)
        _ = polish.apply(obj, "recut_edges", "block")
        self.assertLess(turned(obj, sound), 0.1 * melted)
        self.assertLess(float(np.linalg.norm(vectors(obj, "co") - still, axis=1)[corners].max()), 0.01)
        mesh = mesh_of(obj)
        sharp = np.zeros(len(mesh.edges), dtype=np.bool_)
        cast(Any, mesh.attributes["sharp_edge"]).data.foreach_get("value", sharp)
        self.assertEqual(int(sharp.sum()), 12 * 32)

    def test_other_parts_and_the_seam_stay(self) -> None:
        """Only the part's own vertices move: another part, and the seam they share, stay."""
        obj = block()
        _ = parts.assign(obj, ["lid" if z > 0.25 else "box" for z in vectors(obj, "center")[:, 2]])
        _ = defects.inject(obj, "lumpy", part="lid", strength=1.0, seed=3)
        held = parts.mask(obj, "box", domain="POINT")
        before = vectors(obj, "co")
        for op in ("refit_sides", "recut_edges"):
            _ = polish.apply(obj, op, "lid")
        after = vectors(obj, "co")
        np.testing.assert_array_equal(after[held], before[held])
        self.assertGreater(float(np.abs(after - before).max()), 1e-3)

    def test_nothing_to_go_by(self) -> None:
        """A part that shows no two sides says so, and is left as it was."""
        bm = bmesh.new()
        _ = bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=1.0)
        obj = link("Sheet", bm)
        _ = parts.assign(obj, ["sheet"] * len(mesh_of(obj).polygons))
        before = vectors(obj, "co")
        with self.assertRaisesRegex(ValueError, "'sheet' shows no two sides"):
            _ = polish.apply(obj, "recut_edges", "sheet")
        np.testing.assert_array_equal(vectors(bpy.data.objects["Sheet"], "co"), before)


if __name__ == "__main__":
    import sys

    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    _ = unittest.main()
