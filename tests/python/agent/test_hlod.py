# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.export.hlod``: one textured proxy for a cluster of objects."""

import shutil
import tempfile
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import _agent
import bmesh
import bpy
import numpy as np
from agent import kit, snapshot, style
from agent.export import hlod, triangle_count
from agent.image import read as read_pixels
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

#: Linear base colours: brick, slate blue, concrete.
COLOURS = {"Tower": (0.6, 0.25, 0.12), "Dome": (0.08, 0.2, 0.6), "Silo": (0.7, 0.7, 0.62)}


def link(obj: bpy.types.Object) -> bpy.types.Object:
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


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


def piece(name: str, make: Callable[[bmesh.types.BMesh], object], at: Sequence[float]) -> bpy.types.Object:
    bm = bmesh.new()
    _ = make(bm)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material(name, COLOURS[name]))
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(at)
    return link(obj)


def cluster() -> list[bpy.types.Object]:
    """A 2 m tower (768 triangles) with a dome sunk into its top (5120) and a 3 m silo against its
    side (192): overlapping, as a building's parts are."""

    def tower(bm: bmesh.types.BMesh) -> None:
        _ = bmesh.ops.create_cube(bm, size=2.0)
        _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=7, use_grid_fill=True)

    def dome(bm: bmesh.types.BMesh) -> object:
        return bmesh.ops.create_icosphere(bm, subdivisions=5, radius=0.9)

    def silo(bm: bmesh.types.BMesh) -> object:
        return bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=48, radius1=0.5, radius2=0.5,
                                     depth=3.0)

    return [piece("Tower", tower, (0.0, 0.0, 1.0)), piece("Dome", dome, (0.0, 0.0, 2.0)),
            piece("Silo", silo, (1.4, 0.0, 1.5))]


def flatten(matrix: Matrix) -> list[float]:
    return [value for row in matrix for value in row]


def coverage(objects: Sequence[bpy.types.Object], lo: Sequence[float], hi: Sequence[float],
             size: int = 256) -> np.ndarray:
    """Which pixels of a front view framed on ``lo``..``hi`` the objects cover."""
    view, projection = snapshot.view_matrices(lo, hi, "front")
    depth = np.full(size * size, np.inf, dtype=np.float32)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        assert mesh is not None
        try:
            to_view = view @ evaluated.matrix_world
            _ = _agent.raster_view(mesh, flatten(projection @ to_view), size, size, "DEPTH",
                                   view_matrix=flatten(to_view), depth_buffer=depth)
        finally:
            evaluated.to_mesh_clear()
    return np.isfinite(depth).reshape(size, size)


def encoded(linear: Sequence[float]) -> np.ndarray:
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


def baked_image(proxy: bpy.types.Object) -> bpy.types.Image:
    made = proxy.active_material
    assert made is not None and made.node_tree is not None
    node = next(n for n in made.node_tree.nodes if isinstance(n, bpy.types.ShaderNodeTexImage))
    assert node.image is not None
    return node.image


def colour_error(proxy: bpy.types.Object, sources: Sequence[bpy.types.Object]) -> float:
    """The area-weighted mean CIE76 colour difference between the proxy's baked colour at each
    face's centre and the colour of the nearest source there."""
    mesh = proxy.data
    assert isinstance(mesh, bpy.types.Mesh)
    pixels = read_pixels(baked_image(proxy), origin="BOTTOM")
    height, width = pixels.shape[:2]
    layer = mesh.uv_layers.active
    assert layer is not None
    corner_uv = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", corner_uv)
    corner_uv = corner_uv.reshape(-1, 2)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    trees = [(BVHTree.FromObject(s, depsgraph), s.matrix_world.copy(), s.matrix_world.inverted()) for s in sources]
    found: list[np.ndarray] = []
    wanted: list[np.ndarray] = []
    areas: list[float] = []
    for polygon in mesh.polygons:
        start, total = polygon.loop_start, polygon.loop_total
        u, v = corner_uv[start:start + total].mean(axis=0)
        texel = pixels[min(int(v * height), height - 1), min(int(u * width), width - 1), :3]
        centre = proxy.matrix_world @ polygon.center
        nearest = min(range(len(sources)), key=lambda k: (trees[k][1] @ cast(Vector, trees[k][0].find_nearest(
            trees[k][2] @ centre)[0]) - centre).length)
        found.append(texel.astype(np.float64))
        wanted.append(encoded(COLOURS[sources[nearest].name]))
        areas.append(polygon.area)
    lab = style._lab  # pyright: ignore[reportPrivateUsage] (the package's own conversion)
    difference = np.linalg.norm(lab(np.array(found)) - lab(np.array(wanted)), axis=1)
    return float(np.average(difference, weights=areas))


class HLODTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_hlod_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_hlod_proxy(self) -> None:
        sources = cluster()
        source_triangles = sum(triangle_count(cast(bpy.types.Mesh, s.data)) for s in sources)
        self.assertEqual(source_triangles, 768 + 5120 + 192)
        lo, hi = snapshot.bounds(sources)
        proxy = hlod.merge_proxy(sources, ratio=0.1, bake_size=512)
        self.assertEqual(proxy.name, "HLOD")
        scene = bpy.context.scene
        assert scene is not None
        self.assertIn(proxy.name, scene.objects)
        mesh = proxy.data
        assert isinstance(mesh, bpy.types.Mesh)
        triangles = triangle_count(mesh)
        self.assertAlmostEqual(triangles / (0.1 * source_triangles), 1.0, delta=0.05)
        self.assertEqual(len(mesh.materials), 1)
        self.assertEqual(proxy["agent_hlod"].to_dict(),
                         {"sources": ["Tower", "Dome", "Silo"], "ratio": 0.1, "triangles": triangles,
                          "source_triangles": source_triangles})
        # The sources as they were, and nothing else made.
        self.assertEqual(sorted(o.name for o in bpy.data.objects), ["Dome", "HLOD", "Silo", "Tower"])
        self.assertEqual(sorted(m.name for m in bpy.data.meshes), ["Dome", "HLOD", "Silo", "Tower"])
        for source in sources:
            self.assertEqual([m.name if m else None for m in cast(bpy.types.Mesh, source.data).materials], [source.name])
        # Its shape: the front silhouettes match.
        before, after = coverage(sources, lo, hi), coverage([proxy], lo, hi)
        iou = float((before & after).sum()) / float((before | after).sum())
        self.assertGreaterEqual(iou, 0.9)
        # Its colour: the sources' colours baked into its own UVs, packed into the file.
        image = baked_image(proxy)
        self.assertIsNotNone(image.packed_file)
        size = [0, 0]
        image.size.foreach_get(size)
        self.assertEqual(size, [512, 512])
        self.assertLess(colour_error(proxy, sources), 5.0)
        # Again, into a folder: named the Blender way.
        again = hlod.merge_proxy(sources, ratio=0.05, bake_size=64, out_dir=str(self.folder))
        self.assertEqual(again.name, "HLOD.001")
        self.assertTrue((self.folder / "HLOD_001_base_color.png").is_file())

    def test_hlod_proxy_of_thin_kit_pieces(self) -> None:
        """Modular kit pieces, few triangles and thin (a 25 cm wall), keep their shape: the voxels
        are finer than the thinnest piece, not only as coarse as the triangle budget allows."""
        wall = kit.piece("WALL_WINDOW", name="Wall")
        pillar = kit.piece("PILLAR", name="Pillar")
        pillar.location = Vector((-0.6, 0.0, 0.0))
        lo, hi = snapshot.bounds([wall, pillar])
        proxy = hlod.merge_proxy([wall, pillar], ratio=0.25, bake_size=64)
        got_lo, got_hi = snapshot.bounds([proxy])
        np.testing.assert_allclose(got_lo, lo, atol=0.1)
        np.testing.assert_allclose(got_hi, hi, atol=0.1)

    def test_hlod_ignores_flat_noise(self) -> None:
        """A flat card whose thin axis is float noise (2 um, not 0) does not set the voxel size: the
        thinnest extent kept is the wall's 25 cm (the noise would force the most triangles)."""
        wall = kit.piece("WALL_WINDOW", name="Wall")
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=2.0)
        bmesh.ops.scale(bm, vec=(1.0, 1.0, 1e-6), verts=list(bm.verts))
        mesh = bpy.data.meshes.new("Card")
        bm.to_mesh(mesh)
        bm.free()
        card = link(bpy.data.objects.new("Card", mesh))
        card.location = Vector((2.0, -2.0, 0.0))
        # The private helper is wrapped, not replaced: the test reads the thickness it was given.
        remesh = hlod._remeshed  # pyright: ignore[reportPrivateUsage]
        with mock.patch.object(hlod, "_remeshed", wraps=remesh) as remeshed:
            _ = hlod.merge_proxy([wall, card], ratio=0.25, bake_size=64)
        self.assertAlmostEqual(remeshed.call_args.args[2], 0.25, places=5)

    def test_hlod_failure_leaves_the_file(self) -> None:
        """A call failing at its very last step (keeping the texture) leaves no proxy, mesh, image or
        material behind, and nothing in out_dir."""
        sources = cluster()
        out = self.folder / "textures"
        with mock.patch.object(hlod, "_publish", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk full"):
            _ = hlod.merge_proxy(sources, ratio=0.05, bake_size=64, out_dir=str(out))
        self.assertEqual(sorted(o.name for o in bpy.data.objects), ["Dome", "Silo", "Tower"])
        self.assertEqual(sorted(m.name for m in bpy.data.meshes), ["Dome", "Silo", "Tower"])
        self.assertEqual(sorted(m.name for m in bpy.data.materials), ["Dome", "Silo", "Tower"])
        self.assertEqual(len(bpy.data.images), 0)
        self.assertFalse(out.exists())

    def test_hlod_bad_input(self) -> None:
        sources = cluster()
        empty = link(bpy.data.objects.new("Empty", None))
        cases: list[tuple[dict[str, Any], str]] = [
            ({"objects": []}, "objects"), ({"objects": [*sources, empty]}, "Empty"),
            ({"objects": "Tower"}, "objects"), ({"ratio": 0.0}, "ratio"), ({"ratio": 1.5}, "ratio"),
            ({"ratio": "0.1"}, "ratio"), ({"ratio": float("nan")}, "ratio"), ({"bake_size": 0}, "bake_size"),
            ({"bake_size": 8.5}, "bake_size"), ({"name": ""}, "name"), ({"name": 4}, "name"),
            ({"out_dir": 5}, "out_dir"),
        ]
        for options, message in cases:
            arguments: dict[str, Any] = {"objects": sources, **options}
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = hlod.merge_proxy(arguments.pop("objects"), **arguments)
            self.assertEqual(sorted(o.name for o in bpy.data.objects), ["Dome", "Empty", "Silo", "Tower"])
            self.assertEqual(sorted(m.name for m in bpy.data.meshes), ["Dome", "Silo", "Tower"])


if __name__ == "__main__":
    unittest.main()
