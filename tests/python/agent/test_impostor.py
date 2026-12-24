# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.export.impostor``: octahedral impostor atlases of an object, and their card."""

import math
import os
import shutil
import tempfile
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import bmesh
import bpy
import numpy as np
from agent import snapshot
from agent.export import impostor
from agent.image import read as read_pixels
from mathutils import Euler, Matrix

#: Linear base colours.
RED, BLUE = (0.7, 0.05, 0.03), (0.04, 0.1, 0.6)


def encoded(linear: Sequence[float]) -> np.ndarray:
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


def material(name: str, colour: Sequence[float]) -> bpy.types.Material:
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    tree = made.node_tree
    assert tree is not None
    principled = next(n for n in tree.nodes if isinstance(n, bpy.types.ShaderNodeBsdfPrincipled))
    inputs = principled.inputs
    assert inputs is not None
    cast(Any, inputs["Base Color"]).default_value = (*colour, 1.0)
    return made


def piece(name: str, make: Callable[[bmesh.types.BMesh], object], colour: Sequence[float],
          matrix: Matrix) -> bpy.types.Object:
    bm = bmesh.new()
    _ = make(bm)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material(name, colour))
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = matrix
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


def subject() -> list[bpy.types.Object]:
    """A red 1 m box with a blue cone leaning off its +X side: no view of it is symmetric."""
    box = piece("Box", lambda bm: bmesh.ops.create_cube(bm, size=1.0), RED, Matrix.Identity(4))
    cone = piece("Cone", lambda bm: bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.3,
                                                           radius2=0.0, depth=1.2), BLUE,
                 Matrix.LocRotScale((0.7, 0.0, 0.3), Euler((0.0, math.radians(30.0), 0.0)), None))
    layer = bpy.context.view_layer
    assert layer is not None
    layer.update()
    return [box, cone]


def tile(path: str, cell: int, column: int, row: int) -> np.ndarray:
    pixels = read_pixels(path, origin="BOTTOM")
    return pixels[row * cell:(row + 1) * cell, column * cell:(column + 1) * cell]


class ImpostorTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_impostor_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_gbuffer_direction(self) -> None:
        """A view given by its direction draws as the named view along it does."""
        objects = subject()
        for view, direction in (("front", (0.0, -1.0, 0.0)), ("top", (0.0, 0.0, 1.0)), ("left", (-1.0, 0.0, 0.0))):
            with self.subTest(view=view):
                named = snapshot.gbuffer(objects, view, size=64)
                along = snapshot.gbuffer(objects, size=64, direction=direction)
                np.testing.assert_array_equal(along.tri, named.tri)
                np.testing.assert_allclose(along.depth, named.depth)
        with self.assertRaisesRegex(ValueError, "direction"):
            _ = snapshot.gbuffer(objects, size=64, direction=(0.0, 0.0, 0.0))
        with self.assertRaisesRegex((TypeError, ValueError), "direction"):
            _ = snapshot.gbuffer(objects, size=64, direction=(1.0, "x", 0.0))  # pyright: ignore[reportArgumentType]

    def test_impostor_views(self) -> None:
        for hemisphere, frames, size in ((True, 8, 512), (False, 9, 576)):
            with self.subTest(hemisphere=hemisphere):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                objects = subject()
                out = self.folder / ("hemisphere" if hemisphere else "sphere")
                result = impostor.octahedral(objects, frames=frames, size=size, hemisphere=hemisphere,
                                             out_dir=str(out), name="Prop")
                self.assertEqual((result["frames"], result["hemisphere"]), (frames, hemisphere))
                files = result["files"]
                self.assertEqual(sorted(files), ["BaseColor", "Depth", "Normal"])
                self.assertEqual(sorted(p.name for p in out.iterdir()),
                                 ["Prop_BaseColor.png", "Prop_Depth.png", "Prop_Normal.png"])
                views = result["views"]
                self.assertEqual(len(views), frames * frames)
                for view in views:
                    self.assertAlmostEqual(float(np.linalg.norm(view["direction"])), 1.0, places=9)
                    if hemisphere:
                        self.assertGreaterEqual(view["direction"][2], -1e-12)
                front = next(v for v in views if np.allclose(v["direction"], (0.0, -1.0, 0.0), atol=1e-9))
                column, row = front["cell"]
                cell = size // frames
                base = tile(files["BaseColor"], cell, column, row)
                drawn = base[..., 3] > 0.5
                direct = snapshot.gbuffer(objects, "front", size=cell)
                expected = direct.tri >= 0
                iou = float((drawn & expected).sum()) / float((drawn | expected).sum())
                self.assertGreaterEqual(iou, 0.95)
                # Each object's own colour, as the eye sees it (sRGB).
                for index, colour in ((direct.names.index("Box"), RED), (direct.names.index("Cone"), BLUE)):
                    where = direct.mask(index) & drawn
                    np.testing.assert_allclose(base[where][:, :3].mean(axis=0), encoded(colour), atol=0.02)
                # World normals, toward the camera: the box's front face faces -Y.
                normal = tile(files["Normal"], cell, column, row)[..., :3] * 2.0 - 1.0
                np.testing.assert_allclose(np.linalg.norm(normal[drawn], axis=1), 1.0, atol=0.02)
                self.assertTrue(np.all(normal[drawn] @ np.array((0.0, -1.0, 0.0)) > -0.02))
                facing = direct.mask(direct.names.index("Box")) & drawn & (normal[..., 1] < -0.9)
                self.assertGreater(int(facing.sum()), cell * cell // 20)
                for index, tables in enumerate(direct.meshes):  # the leaning cone's too
                    where = direct.mask(index) & drawn
                    corner = direct.corner_values(index, tables.corner_normals)[where]
                    world = corner @ np.linalg.inv(tables.matrix_world[:3, :3])
                    world /= np.linalg.norm(world, axis=1, keepdims=True)
                    world[world[:, 1] > 0.0] *= -1.0
                    close = np.einsum("ij,ij->i", world, normal[where]) > 0.99
                    self.assertGreater(float(close.mean()), 0.95, tables.name)
                # Depth: 1 at the bounding sphere's near side, 0 at its far side.
                centre, radius = np.array(result["centre"]), float(result["radius"])
                world = direct.world_positions()
                depth = tile(files["Depth"], cell, column, row)[..., 0]
                both = drawn & expected
                wanted = 0.5 * (1.0 + (world[both] - centre) @ np.array((0.0, -1.0, 0.0)) / radius)
                np.testing.assert_allclose(depth[both], wanted, atol=0.01)
                # The card: a quad the bounding sphere's size at its centre, keeping the record.
                card = result["card"]
                self.assertEqual(card.name, "Prop")
                mesh = card.data
                assert isinstance(mesh, bpy.types.Mesh)
                self.assertEqual((len(mesh.vertices), len(mesh.polygons)), (4, 1))
                np.testing.assert_allclose(card.matrix_world.translation, centre, atol=1e-6)
                np.testing.assert_allclose(card.dimensions.x, 2.0 * radius, rtol=1e-6)
                record = card["agent_impostor"].to_dict()
                self.assertEqual((record["frames"], bool(record["hemisphere"])), (frames, hemisphere))
                self.assertEqual(sorted(record["files"]), ["BaseColor", "Depth", "Normal"])
                self.assertEqual(sorted(o.name for o in bpy.data.objects), ["Box", "Cone", "Prop"])

    def test_impostor_bad_input(self) -> None:
        objects = subject()
        out = self.folder / "bad"
        cases: list[tuple[dict[str, Any], str]] = [
            ({"objects": []}, "objects"), ({"objects": "Box"}, "objects"), ({"frames": 1}, "frames"),
            ({"frames": 2.5}, "frames"), ({"size": 130}, "multiple"), ({"size": 64, "frames": 8}, "pixels"),
            ({"hemisphere": "yes"}, "hemisphere"), ({"name": ""}, "name"), ({"out_dir": ""}, "out_dir"),
        ]
        for options, message in cases:
            arguments: dict[str, Any] = {"objects": objects, "frames": 4, "size": 128, "out_dir": str(out),
                                         "name": "Prop", **options}
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = impostor.octahedral(arguments.pop("objects"), **arguments)
            self.assertFalse(out.exists())
            self.assertEqual(sorted(o.name for o in bpy.data.objects), ["Box", "Cone"])

    def test_failed_move_keeps_out_dir(self) -> None:
        """A move into out_dir failing part way (the depth map's) puts back what the earlier moves
        replaced and takes out what they added: out_dir is as it was, and no card is left."""
        objects = subject()
        out = self.folder / "kept"
        out.mkdir()
        (out / "Prop_BaseColor.png").write_bytes(b"old")
        count = len(bpy.data.objects)

        def failing(real: Callable[..., Any]) -> Callable[..., Any]:
            def call(source: Any, target: Any, *rest: Any) -> Any:
                if Path(target).parent == out and Path(target).name == "Prop_Depth.png":
                    raise OSError("disk full")
                return real(source, target, *rest)
            return call

        with mock.patch("os.replace", side_effect=failing(os.replace)), \
                mock.patch("shutil.move", side_effect=failing(shutil.move)), \
                self.assertRaisesRegex(OSError, "disk full"):
            _ = impostor.octahedral(objects, frames=8, size=256, out_dir=str(out), name="Prop")
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["Prop_BaseColor.png"])
        self.assertEqual((out / "Prop_BaseColor.png").read_bytes(), b"old")
        self.assertEqual(len(bpy.data.objects), count)

    def test_a_folder_in_the_way_is_refused(self) -> None:
        """A folder where a map's file goes is refused, naming it, before any file moves: the
        folder and what it holds stay, and no card is left."""
        objects = subject()
        out = self.folder / "blocked"
        (out / "Prop_Normal.png").mkdir(parents=True)
        (out / "Prop_Normal.png" / "keep.txt").write_text("mine", encoding="utf-8")
        count = len(bpy.data.objects)
        with self.assertRaisesRegex(IsADirectoryError, "Prop_Normal.png"):
            _ = impostor.octahedral(objects, frames=8, size=256, out_dir=str(out), name="Prop")
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["Prop_Normal.png"])
        self.assertEqual((out / "Prop_Normal.png" / "keep.txt").read_text(encoding="utf-8"), "mine")
        self.assertEqual(len(bpy.data.objects), count)


if __name__ == "__main__":
    unittest.main()
