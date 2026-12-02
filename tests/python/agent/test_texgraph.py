# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Texture graphs: ``agent.texgraph`` evaluation, the op library, outputs and packages."""

import json
import math
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from typing import Any, override

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from agent import texgraph

F32 = npt.NDArray[np.float32]
SIZE = 64

# A source node for each input kind; flood fills get compact islands here (test_tex2d checks
# islands that wrap all the way round the tile).
SOURCES: dict[str, dict[str, Any]] = {
    "gray": {"op": "noise", "scale": 4, "octaves": 3, "seed": 1},
    "color": {"op": "gradient_map", "input": "src_gray",
              "stops": [[0.0, 0.1, 0.2, 0.3], [0.5, 0.9, 0.4, 0.1], [1.0, 0.2, 0.8, 0.6]]},
    "normal": {"op": "height_to_normal", "input": "src_gray"},
    "pattern": {"op": "shape", "shape": "bell"},
    "islands": {"op": "tiles", "shape": "disc", "x_count": 4, "y_count": 4, "scale": 0.7},
}
# Fields that make an op do something worth checking (defaults are often the identity).
OVERRIDES: dict[str, dict[str, Any]] = {
    # A quarter turn and whole tilings map the tile onto itself, so the result tiles.
    "transform": {"tiling": [2.0, 3.0], "rotation": 90.0, "translate": [0.1, 0.2]},
    "tile_sampler": {"rotation_random": 90.0, "scale_random": 0.5, "position_random": 0.5, "mask_probability": 0.3,
                     "luminance_random": 0.5, "row_offset": 0.5},
    "tiles": {"rotation_random": 45.0, "position_random": 0.3},
    "directional_blur": {"angle": 30.0, "length": 0.05},
    "directional_warp": {"angle": 60.0, "intensity": 0.1},
    "warp": {"intensity": 0.05},
    "slope_blur": {"intensity": 0.02, "mode": "MAX"},
    "levels": {"in_low": 0.2, "in_high": 0.8, "gamma": 2.0},
    "curve": {"points": [[0.0, 1.0], [0.5, 0.2], [1.0, 0.7]]},
    "blend": {"mode": "overlay", "opacity": 0.7},
    "hsl": {"hue": 0.3, "saturation": -0.2, "lightness": 0.1},
    "flood_fill_gradient": {"angle_random": 90.0},
    "edge_detect": {"width": 0.03},
    "bevel": {"width": 0.05},
    "cells": {"kind": "F2F1"},
    "gradient": {"mirror": True, "repeat": 2},
    "input": {"name": "photo"},
}


def graph_for(name: str) -> dict[str, Any]:
    """A graph whose output is op ``name``, fed from ``SOURCES``."""
    item = texgraph.OPS[name]
    nodes: dict[str, Any] = {"src_gray": SOURCES["gray"]}
    node: dict[str, Any] = {"op": name, **OVERRIDES.get(name, {})}
    for spec in item.inputs:
        kind = "islands" if name.startswith("flood_fill") else spec.kind if spec.kind != "any" else "gray"
        nodes[f"src_{kind}"] = SOURCES[kind]
        node[spec.name] = f"src_{kind}"
    nodes["out"] = node
    return {"nodes": nodes, "outputs": {"out": "out"}}


def islands(mask: F32) -> int:
    size = mask.shape[0]
    return int(_agent.tex_flood_fill(np.ascontiguousarray(mask, dtype=np.float32), size, size)["count"])


def read_png(path: Path) -> F32:
    image = bpy.data.images.load(str(path))
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
        size = np.zeros(2, dtype=np.int32)
        image.size.foreach_get(size)
        pixels = np.zeros(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(int(size[1]), int(size[0]), 4)
    finally:
        bpy.data.images.remove(image)


class GraphTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_every_op_tiles(self) -> None:
        photo = np.random.default_rng(0).random((SIZE, SIZE)).astype(np.float32)
        self.assertGreaterEqual(len(texgraph.OPS), 35)
        for name in sorted(texgraph.OPS):
            with self.subTest(op=name):
                graph = graph_for(name)
                base = texgraph.evaluate(graph, size=SIZE, inputs={"photo": photo})["out"]
                shifted = texgraph.evaluate(graph, size=SIZE, inputs={"photo": photo}, offset=(0.5, 0.5))["out"]
                self.assertEqual(base.shape[:2], (SIZE, SIZE))
                self.assertTrue(np.isfinite(base).all())
                rolled = np.roll(base, (-SIZE // 2, -SIZE // 2), axis=(0, 1))
                np.testing.assert_allclose(shifted, rolled, atol=1e-4, err_msg=f"{name} does not tile")

    def test_ops_change_their_input(self) -> None:
        """Guard the tiling test against ops that do nothing (which would tile trivially)."""
        for name in ("transform", "warp", "directional_warp", "directional_blur", "slope_blur", "blur",
                     "height_to_ao", "edge_detect", "bevel", "flood_fill_random"):
            with self.subTest(op=name):
                graph = graph_for(name)
                out = texgraph.evaluate(graph, size=SIZE)["out"]
                source = texgraph.evaluate({**graph, "outputs": {"src": next(iter(graph["nodes"]))}}, size=SIZE)["src"]
                if out.shape == source.shape:
                    self.assertGreater(float(np.abs(out - source).mean()), 1e-3)

    def test_params_drive_output(self) -> None:
        graph = {
            "params": {"bricks_per_row": {"default": 3, "min": 1, "max": 16, "doc": "bricks across"}},
            "nodes": {"bricks": {"op": "bricks", "x_count": "$bricks_per_row", "y_count": 4, "gap": 0.03,
                                 "bevel": 0.0}},
            "outputs": {"mask": "bricks"},
        }
        for count in (2, 3, 5):
            with self.subTest(count=count):
                mask = texgraph.evaluate(graph, size=128, params={"bricks_per_row": count})["mask"]
                self.assertEqual(islands(mask), count * 4)
        self.assertEqual(islands(texgraph.evaluate(graph, size=128)["mask"]), 12, "the default")

    def test_cycle_and_unknown_op_raise(self) -> None:
        noise = {"op": "noise"}
        cases: list[tuple[dict[str, Any], dict[str, Any], str]] = [
            ({"nodes": {"a": {"op": "blur", "input": "b"}, "b": {"op": "invert", "input": "a"}, "n": noise},
              "outputs": {"x": "n"}}, {}, "cycle: (a -> b -> a|b -> a -> b)"),
            ({"nodes": {"a": {"op": "nosie"}}, "outputs": {"x": "a"}}, {}, "closest: 'noise'"),
            ({"nodes": {"a": {"op": "noise", "scael": 3}}, "outputs": {"x": "a"}}, {}, "closest: 'scale'"),
            ({"nodes": {"a": {"op": "blur", "input": "missing"}}, "outputs": {"x": "a"}}, {}, "unknown node"),
            ({"nodes": {"a": {"op": "blur"}}, "outputs": {"x": "a"}}, {}, "needs its 'input'"),
            ({"nodes": {"a": noise}, "outputs": {"x": "b"}}, {}, "output 'x': unknown node"),
            ({"nodes": {"a": {"op": "noise", "scale": "$s"}}, "outputs": {"x": "a"}}, {}, "unknown param 's'"),
            ({"params": {"s": {"default": 4, "min": 1, "max": 8}}, "nodes": {"a": {"op": "noise", "scale": "$s"}},
              "outputs": {"x": "a"}}, {"s": 20}, "outside"),
            ({"params": {"s": {"default": 4}}, "nodes": {"a": noise}, "outputs": {"x": "a"}}, {"t": 1}, "unknown param"),
            ({"nodes": {"a": {"op": "cells", "kind": "F3"}}, "outputs": {"x": "a"}}, {}, "not one of"),
            ({"nodes": {"a": {"op": "input", "name": "nope"}}, "outputs": {"x": "a"}}, {}, "no input image"),
            ({"nodes": {}, "outputs": {"x": "a"}}, {}, "non-empty"),
        ]
        for graph, params, needle in cases:
            with self.subTest(needle=needle), self.assertRaisesRegex(ValueError, needle):
                _ = texgraph.evaluate(graph, size=16, params=params)
        with self.assertRaisesRegex(TypeError, "whole number"):
            _ = texgraph.evaluate({"nodes": {"a": {"op": "noise", "scale": 2.5}}, "outputs": {"x": "a"}}, size=16)
        with self.assertRaisesRegex(ValueError, "size"):
            _ = texgraph.evaluate({"nodes": {"a": noise}, "outputs": {"x": "a"}}, size=4)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            bad = np.full((16, 16), np.nan, dtype=np.float32)
            _ = texgraph.evaluate({"nodes": {"a": {"op": "input", "name": "x"}}, "outputs": {"x": "a"}}, size=16,
                                  inputs={"x": bad})

    def test_normal_from_height_matches_analytic(self) -> None:
        size, waves, depth = 256, 4, 0.02
        u = (np.arange(size) + 0.5) / size
        along_u = np.tile(0.5 + 0.5 * np.sin(2.0 * math.pi * waves * u), (size, 1)).astype(np.float32)
        graph = {"nodes": {"h": {"op": "input", "name": "along_u"},
                           "hv": {"op": "input", "name": "along_v"},
                           "gl": {"op": "height_to_normal", "input": "h", "depth": depth},
                           "dx": {"op": "height_to_normal", "input": "hv", "depth": depth, "format": "DIRECTX"}},
                 "outputs": {"gl": "gl", "dx": "dx"}}
        out = texgraph.evaluate(graph, size=size, inputs={"along_u": along_u,
                                                          "along_v": np.ascontiguousarray(along_u.T)})
        # Height 1 spans `depth` tiles, so the surface's slope is depth * dh/du.
        slope = depth * 0.5 * 2.0 * math.pi * waves * np.cos(2.0 * math.pi * waves * u)
        expected = np.stack([-slope, np.zeros(size), np.ones(size)], axis=1)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        got = out["gl"][0].astype(np.float64) * 2.0 - 1.0
        got /= np.linalg.norm(got, axis=1, keepdims=True)
        angles = np.degrees(np.arccos(np.clip(np.sum(got * expected, axis=1), -1.0, 1.0)))
        self.assertLess(float(angles.max()), 2.0)
        self.assertGreater(float(np.abs(got[:, 0]).max()), 0.1, "the test slope is not trivially flat")
        # The same slope along v shows in green; OpenGL's green would be -slope, DirectX flips it.
        green = out["dx"][:, 0, 1].astype(np.float64) * 2.0 - 1.0
        np.testing.assert_allclose(green, -expected[:, 0], atol=0.02)

    def test_size_independent_ops_look_the_same_at_any_size(self) -> None:
        """Lengths are in tiles: the same graph at 4x the size, averaged back down, matches."""
        # Smooth relief: a crease (a bevel's ridge) has unbounded curvature at any size.
        graph = {"nodes": {"height": {"op": "noise", "scale": 4, "octaves": 2},
                           "normal": {"op": "height_to_normal", "input": "height", "depth": 0.05},
                           "curvature": {"op": "normal_to_curvature", "input": "normal"}},
                 "outputs": {"curvature": "curvature"}}
        small = texgraph.evaluate(graph, size=128)
        large = texgraph.evaluate(graph, size=512)

        def down(image: F32) -> F32:
            return image.reshape(128, 4, 128, 4).mean(axis=(1, 3))

        contrast = [float(np.abs(c - 0.5).mean()) for c in (small["curvature"], large["curvature"])]
        self.assertGreater(contrast[0], 0.01, "the relief shows")
        self.assertAlmostEqual(contrast[1] / contrast[0], 1.0, delta=0.1)  # per pixel, it would be 1/4
        self.assertLess(float(np.abs(down(large["curvature"]) - small["curvature"]).mean()), 0.005)
        # A stamped shape is drawn at the stamp's own resolution: one square across 0.6 of a 512
        # image keeps edges about a pixel wide (a fixed 64-pixel pattern would smear them ~5 wide).
        one = texgraph.evaluate({"nodes": {"t": {"op": "tiles", "shape": "square", "x_count": 1, "y_count": 1,
                                                 "scale": 0.6}}, "outputs": {"t": "t"}}, size=512)["t"]
        soft = int(((one > 0.02) & (one < 0.98)).sum())
        perimeter = 4.0 * 0.6 * 512
        self.assertLess(soft, 2.5 * perimeter)
        self.assertGreater(int((one >= 0.98).sum()), 0.9 * (0.6 * 512) ** 2)

    def test_long_graphs_hold_only_the_images_still_needed(self) -> None:
        size, length = 512, 30
        nodes: dict[str, Any] = {"n0": {"op": "noise", "scale": 4}}
        for i in range(1, length):
            nodes[f"n{i}"] = {"op": "invert", "input": f"n{i - 1}"}
        graph = {"nodes": nodes, "outputs": {"out": f"n{length - 1}", "first": "n0"}}
        image_bytes = size * size * 4
        tracemalloc.start()
        try:
            out = texgraph.evaluate(graph, size=size)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 10 * image_bytes, f"peak {peak / image_bytes:.1f} images for a {length}-node chain")
        np.testing.assert_allclose(out["out"], 1.0 - out["first"], atol=1e-6, err_msg="an odd number of inverts")

    def test_describe_ops_lists_every_op(self) -> None:
        text = texgraph.describe_ops()
        for name in texgraph.OPS:
            self.assertIn(f"  {name}(", text)


class OutputTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_examples_evaluate(self) -> None:
        self.assertEqual(set(texgraph.EXAMPLES), {"stone_tiles", "wood_planks", "anime_grass"})
        for name in texgraph.EXAMPLES:
            with self.subTest(example=name):
                graph = texgraph.load_example(name)
                maps = texgraph.evaluate(graph, size=256)
                self.assertTrue({"basecolor", "normal", "height", "roughness", "metallic"} <= set(maps))
                for key, image in maps.items():
                    self.assertTrue(np.isfinite(image).all(), key)
                    self.assertEqual(image.shape[:2], (256, 256))
                base = maps["basecolor"]
                self.assertEqual(base.shape, (256, 256, 3))
                self.assertGreater(float(base.std()), 0.02, "not a flat colour")
                self.assertTrue(0.0 <= float(base.min()) and float(base.max()) <= 1.0)
                normal = maps["normal"].astype(np.float64) * 2.0 - 1.0
                np.testing.assert_allclose(np.linalg.norm(normal, axis=2), 1.0, atol=1e-3)
                # Each example's parameters change it.
                params = graph["params"]
                first = next(iter(params))
                spec = params[first]
                other = spec["max"] if spec["default"] != spec["max"] else spec["min"]
                if isinstance(spec["default"], int):
                    other = int(other)
                changed = texgraph.evaluate(graph, size=256, params={first: other})
                self.assertFalse(all(np.array_equal(changed[k], maps[k]) for k in maps), f"param {first!r}")

    def test_write_outputs_and_material(self) -> None:
        maps = texgraph.evaluate(texgraph.load_example("wood_planks"), size=64)
        with tempfile.TemporaryDirectory() as tmp:
            paths = texgraph.write_outputs(maps, tmp)
            self.assertEqual(set(paths), set(maps))
            back = read_png(paths["height"])
            np.testing.assert_allclose(back[:, :, 0], np.clip(maps["height"], 0.0, 1.0), atol=2e-5,
                                       err_msg="bottom row first, 16 bits")
            with self.assertRaisesRegex(ValueError, "bit_depth"):
                _ = texgraph.write_outputs(maps, Path(tmp) / "bad", bit_depth=12)
            self.assertFalse((Path(tmp) / "bad").exists() and any((Path(tmp) / "bad").iterdir()))
            from_files = texgraph.to_material(paths, "WoodFiles")
            self.check_material(from_files, set(maps))
        from_arrays = texgraph.to_material(maps, "WoodArrays", tiling=2.0)
        self.check_material(from_arrays, set(maps))
        images = [n for n in self.tree(from_arrays).nodes if isinstance(n, bpy.types.ShaderNodeTexImage)]
        for node in images:
            assert node.image is not None
            self.assertTrue(node.image.packed_file is not None, "array maps are packed into the file")

    @staticmethod
    def tree(material: bpy.types.Material) -> bpy.types.NodeTree:
        assert material.node_tree is not None
        return material.node_tree

    def check_material(self, material: bpy.types.Material, keys: set[str]) -> None:
        tree = self.tree(material)
        bsdf = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        linked = {socket.name for socket in bsdf.inputs if socket.is_linked}
        self.assertTrue({"Base Color", "Roughness", "Metallic", "Normal"} <= linked)
        spaces: dict[str, str] = {}
        for node in tree.nodes:
            if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image is not None:
                settings = node.image.colorspace_settings
                assert settings is not None
                spaces[node.label] = str(settings.name)
                self.assertEqual(node.extension, 'REPEAT')
        self.assertEqual(set(spaces), keys)
        self.assertEqual(spaces["basecolor"], "sRGB")
        self.assertEqual(spaces["normal"], "Non-Color")
        output = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
        self.assertTrue(output.inputs["Displacement"].is_linked, "height drives displacement")

    def test_package(self) -> None:
        graph = texgraph.load_example("stone_tiles")
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = texgraph.export_package(graph, tmp, presets={"big": {"stone_count": 10}}, size=128)
            folder = Path(tmp)
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["size"], 128)
            self.assertEqual(set(manifest["runtime_sliders"]), set(texgraph.SLIDERS))
            self.assertEqual(set(manifest["rebake_params"]), set(graph["params"]))
            # graph.json evaluates to the same maps, and the PNGs hold them.
            saved = json.loads((folder / "graph.json").read_text())
            again = texgraph.evaluate(saved, size=128)
            original = texgraph.evaluate(graph, size=128)
            for key in original:
                np.testing.assert_array_equal(again[key], original[key])
            height = read_png(folder / manifest["maps"]["default"]["height"])[:, :, 0]
            np.testing.assert_allclose(height, np.clip(original["height"], 0.0, 1.0), atol=2e-5)
            big = read_png(folder / manifest["maps"]["big"]["height"])[:, :, 0]
            self.assertGreater(float(np.abs(big - height).mean()), 1e-3, "the preset differs")
            # MaterialX: valid against the standard libraries, with the six sliders.
            valid, message = texgraph.validate_materialx(folder / "material.mtlx")
            self.assertTrue(valid, message)
            import MaterialX as mx  # pyright: ignore[reportMissingImports]

            doc = mx.createDocument()
            mx.readFromXmlFile(doc, str(folder / "material.mtlx"))
            graphs = doc.getNodeGraphs()
            self.assertEqual(len(graphs), 1)
            self.assertEqual({i.getName() for i in graphs[0].getInputs()}, set(texgraph.SLIDERS))
            self.assertEqual(len(doc.getMaterialNodes()), 1)
            files = {i.getValueString() for n in graphs[0].getNodes("image") for i in n.getInputs()
                     if i.getName() == "file"}
            for relative in files:
                self.assertTrue((folder / relative).is_file(), relative)
            # Each engine's set, its maps where they belong.
            expected = {
                "UE5": {"BC", "N", "ORM", "H"},
                "UNITY": {"Albedo", "Normal", "MaskMap", "Height"},
                "GODOT": {"albedo", "normal", "orm", "height"},
            }
            for engine, names in expected.items():
                self.assertEqual(set(manifest["engines"][engine]), names, engine)
                for relative in manifest["engines"][engine].values():
                    self.assertTrue((folder / relative).is_file(), relative)
            normal = read_png(folder / manifest["maps"]["default"]["normal"])
            ue_normal = read_png(folder / manifest["engines"]["UE5"]["N"])
            np.testing.assert_allclose(ue_normal[:, :, 1], 1.0 - normal[:, :, 1], atol=1.0 / 255 + 1e-4,
                                       err_msg="DirectX green is flipped")
            mask_map = read_png(folder / manifest["engines"]["UNITY"]["MaskMap"])
            roughness = np.clip(original["roughness"], 0.0, 1.0)
            np.testing.assert_allclose(mask_map[:, :, 3], 1.0 - roughness, atol=1.0 / 255 + 1e-4,
                                       err_msg="smoothness is 1 - roughness")
            self.assertFalse(any(p.name.startswith(".texgraph-") for p in folder.iterdir()), "staging removed")

    def test_material_leaves_nothing_behind_when_it_fails(self) -> None:
        maps = texgraph.evaluate(texgraph.load_example("wood_planks"), size=32)
        materials, images = len(bpy.data.materials), len(bpy.data.images)
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({**maps, "roughness": np.zeros((16, 16), dtype=np.float32)}, ValueError, "differ in size"),
            ({**maps, "roughness": np.zeros((32, 32, 7), dtype=np.float32)}, ValueError, "shape"),
            ({**maps, "extra": "/nonexistent/folder/missing.png"}, RuntimeError, "missing"),
        ]
        for bad, error, needle in cases:
            with self.subTest(needle=needle), self.assertRaisesRegex(error, needle):
                _ = texgraph.to_material(bad, "Broken")
            self.assertEqual((len(bpy.data.materials), len(bpy.data.images)), (materials, images))
        with tempfile.TemporaryDirectory() as tmp:
            paths = texgraph.write_outputs({"roughness": np.zeros((16, 16), dtype=np.float32)}, tmp)
            loaded = bpy.data.images.load(str(paths["roughness"]))  # someone else's image, already loaded
            with self.assertRaisesRegex(ValueError, "differ in size"):
                _ = texgraph.to_material({"basecolor": maps["basecolor"], "roughness": paths["roughness"]}, "Mixed")
            self.assertIn(loaded, list(bpy.data.images), "an image that was there before stays")
            self.assertEqual(len(bpy.data.materials), materials)

    def test_package_names_that_collide_or_go_stale(self) -> None:
        graph = texgraph.load_example("anime_grass")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "pkg"
            for presets in ({"wet 1": {"blades": 20}, "wet_1": {"blades": 30}}, {"default!": {}, "default?": {}}):
                with self.subTest(presets=list(presets)), self.assertRaisesRegex(ValueError, "both be written"):
                    _ = texgraph.export_package(graph, target, size=32, presets=presets, engines=())
            twin = {**graph, "outputs": {**graph["outputs"], "base color": graph["outputs"]["basecolor"],
                                         "base_color": graph["outputs"]["basecolor"]}}
            with self.assertRaisesRegex(ValueError, "outputs .* both be written"):
                _ = texgraph.export_package(twin, target, size=32, engines=())
            self.assertFalse(target.exists())
            # A failure while writing removes the folder it made.
            from agent.texgraph import package

            original = package._materialx  # pyright: ignore[reportPrivateUsage]

            def broken(*_args: object) -> object:
                raise RuntimeError("MaterialX failed")

            package._materialx = broken  # pyright: ignore[reportPrivateUsage]
            try:
                with self.assertRaisesRegex(RuntimeError, "MaterialX failed"):
                    _ = texgraph.export_package(graph, target, size=32, engines=())
            finally:
                package._materialx = original  # pyright: ignore[reportPrivateUsage]
            self.assertFalse(target.exists())
            # Exporting again replaces the package's own files and keeps everything else.
            _ = texgraph.export_package(graph, target, size=32, presets={"dry": {"blades": 20}}, engines=("GODOT",))
            (target / "notes.txt").write_text("mine")
            (target / "maps" / "dry" / "keep.txt").write_text("mine too")
            manifest = json.loads(texgraph.export_package(graph, target, size=32, presets={"wet": {"blades": 30}},
                                                          engines=("UE5",)).read_text())
            self.assertEqual(set(manifest["maps"]), {"default", "wet"})
            self.assertFalse((target / "maps" / "dry" / "height.png").exists(), "the dropped preset's maps go")
            self.assertTrue((target / "maps" / "dry" / "keep.txt").exists(), "with files the package never listed")
            self.assertFalse((target / "engines" / "GODOT").exists(), "a dropped engine's folder goes when empty")
            self.assertTrue((target / "notes.txt").exists())
            for files in manifest["maps"].values():
                for relative in files.values():
                    self.assertTrue((target / relative).is_file(), relative)

    def test_reexport_deletes_only_its_own_files(self) -> None:
        """A tampered package.json cannot steer the clean-up at files the exporter did not write."""
        graph = texgraph.load_example("anime_grass")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "pkg"
            _ = texgraph.export_package(graph, target, size=32, engines=())
            outside = root / "outside.txt"
            _ = outside.write_text("theirs")
            notes = target / "notes.txt"
            _ = notes.write_text("mine")
            victim = root / "victim.png"
            _ = victim.write_bytes(b"not ours")
            link = target / "maps" / "old" / "height.png"
            link.parent.mkdir(parents=True)
            link.symlink_to(victim)  # a map replaced by a link: neither it nor its target may go
            linked_folder = target / "maps" / "elsewhere"
            linked_folder.symlink_to(root, target_is_directory=True)
            manifest = json.loads((target / "package.json").read_text())
            manifest["maps"]["old"] = {"height": "maps/old/height.png", "a": "../outside.txt", "b": "notes.txt",
                                       "c": "maps/x/../../notes.txt", "d": "/etc/hostname",
                                       "e": "maps/elsewhere/victim.png"}
            _ = (target / "package.json").write_text(json.dumps(manifest))
            _ = texgraph.export_package(graph, target, size=32, engines=())
            for path in (outside, notes, victim, link):
                self.assertTrue(path.exists() or path.is_symlink(), path)
            self.assertTrue(link.is_symlink())
            # A package.json this exporter did not write cleans up nothing.
            stale = target / "maps" / "gone" / "height.png"
            stale.parent.mkdir()
            _ = stale.write_bytes(b"png")
            manifest = json.loads((target / "package.json").read_text())
            del manifest["generator"]
            manifest["maps"]["gone"] = {"height": "maps/gone/height.png"}
            _ = (target / "package.json").write_text(json.dumps(manifest))
            _ = texgraph.export_package(graph, target, size=32, engines=())
            self.assertTrue(stale.exists())

    def test_package_refuses_bad_input_without_writing(self) -> None:
        graph = texgraph.load_example("anime_grass")
        with tempfile.TemporaryDirectory() as tmp:
            cases: list[tuple[dict[str, Any], str]] = [
                ({"engines": ("UE6",)}, "closest: 'UE5'"),
                ({"presets": {"default": {}}}, "default"),
                ({"presets": {"big": {"blades": 99}}}, "outside"),
            ]
            for kwargs, needle in cases:
                with self.subTest(needle=needle), self.assertRaisesRegex(ValueError, needle):
                    _ = texgraph.export_package(graph, tmp, size=32, **kwargs)
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
