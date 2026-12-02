# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest builds fixtures in setUp(), not __init__, so instance attributes set there are expected:
# pyright: reportUninitializedInstanceVariable=false

"""CPU raster views and multi-view contact sheets."""

import os
import struct
import tempfile
import unittest
from typing import Any, override

import agent
import bpy
import numpy as np

BACKGROUND = np.array([46, 46, 46, 255], dtype=np.uint8)


def add_cube(**kwargs: Any) -> tuple[bpy.types.Object, bpy.types.Mesh]:
    """Add a cube with ``primitive_cube_add`` and return the new object and its mesh."""
    bpy.ops.mesh.primitive_cube_add(**kwargs)
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    return obj, obj.data


class SnapshotTest(unittest.TestCase):
    cube: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.cube, _mesh = add_cube()

    def test_clay_front(self) -> None:
        px = agent.snapshot.view_pixels([self.cube], "front", "CLAY", size=64)
        self.assertEqual(px.shape, (64, 64, 4))
        self.assertFalse(np.array_equal(px[32, 32], BACKGROUND))
        self.assertTrue(np.array_equal(px[0, 0], BACKGROUND))

    def test_normal_front(self) -> None:
        px = agent.snapshot.view_pixels([self.cube], "front", "NORMAL", size=64)
        r, g, b = (int(v) for v in px[32, 32, :3])
        self.assertLessEqual(abs(r - 128), 3)
        self.assertLessEqual(g, 3)
        self.assertLessEqual(abs(b - 128), 3)

    def test_wire(self) -> None:
        plain = agent.snapshot.view_pixels([self.cube], "three_quarter", "CLAY", size=64)
        wired = agent.snapshot.view_pixels(
            [self.cube], "three_quarter", "CLAY", size=64, wire=True)
        darker = wired[:, :, :3].astype(int).sum(axis=2) < plain[:, :, :3].astype(int).sum(axis=2) - 30
        self.assertGreater(int(darker.sum()), 10)
        # Lines are blended, not opaque: shading stays visible underneath.
        self.assertFalse(np.any(np.all(wired[:, :, :3] == 0, axis=2)))

    def test_islands_differ_between_objects(self) -> None:
        other, _mesh = add_cube(location=(3.0, 0.0, 0.0))
        px = agent.snapshot.view_pixels([self.cube, other], "front", "ISLANDS", size=64)
        # Both cubes are island 0 of their own mesh; they must still get different colours.
        a = px[32, 12, :3].astype(int)
        b = px[32, 51, :3].astype(int)
        self.assertGreater(int(np.abs(a - b).max()), 40)

    def test_float_attribute_ramp(self) -> None:
        mesh = self.cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        attr = mesh.attributes.new("side", 'FLOAT', 'POINT')
        assert isinstance(attr, bpy.types.FloatAttribute)
        attr.data.foreach_set("value", [1.0 if v.co.x > 0 else 0.0 for v in mesh.vertices])
        # A subdivided cube so the ramp has room to vary across the front face.
        mod = self.cube.modifiers.new("sub", 'SUBSURF')
        assert isinstance(mod, bpy.types.SubsurfModifier)
        mod.levels = 3
        px = agent.snapshot.view_pixels([self.cube], "front", "ATTRIBUTE", size=64, attribute="side")
        # Subdivision shrinks the cube to about +-0.83, so sample well inside the silhouette.
        left, right = px[32, 22, :3].astype(int), px[32, 42, :3].astype(int)
        self.assertGreater(left[2], left[0])    # -X side: bluish
        self.assertGreater(right[0], right[2])  # +X side: reddish

    def test_missing_attribute(self) -> None:
        with self.assertRaises(ValueError):
            agent.snapshot.view_pixels([self.cube], "front", "ATTRIBUTE", size=16, attribute="nope")

    def test_occlusion_between_objects(self) -> None:
        near, near_mesh = add_cube(location=(0.0, -3.0, 0.0), scale=(0.3, 0.3, 0.3))
        cube_mesh = self.cube.data
        assert isinstance(cube_mesh, bpy.types.Mesh)
        for mesh, rgba in ((cube_mesh, (1.0, 0.0, 0.0, 1.0)), (near_mesh, (0.0, 1.0, 0.0, 1.0))):
            col = mesh.color_attributes.new("col", 'FLOAT_COLOR', 'POINT')
            assert isinstance(col, bpy.types.FloatColorAttribute)
            col.data.foreach_set("color", list(rgba) * len(mesh.vertices))
        for order in ([self.cube, near], [near, self.cube]):
            px = agent.snapshot.view_pixels(order, "front", "ATTRIBUTE", size=64, attribute="col")
            centre, side = px[32, 32, :3].astype(int), px[32, 22, :3].astype(int)
            self.assertGreater(centre[1], centre[0], "near (green) cube must hide the big one")
            self.assertGreater(side[0], side[1], "big (red) cube visible beside the near one")

    def test_multiview_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sheet.png")
            result = agent.snapshot.multiview(
                [self.cube], views=("front", "right", "top"), modes=("CLAY", "NORMAL"),
                size=64, filepath=path)
            self.assertEqual((result["width"], result["height"]), (192, 128))
            self.assertTrue(os.path.exists(path))
            with open(path, "rb") as f:
                header = f.read(24)
            self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", header[16:24]), (192, 128))  # IHDR width, height
            self.assertEqual(result["cells"][0], ["front", "CLAY"])
            self.assertEqual(result["cells"][3], ["front", "NORMAL"])
