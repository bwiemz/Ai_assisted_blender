# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Style guides as data and the checks against them: ``agent.style``."""

import base64
import json
import os
import shutil
import tempfile
import tracemalloc
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import agent
import agent._mcp
import bmesh
import bpy
import mocap_rigs
import numpy as np
import numpy.typing as npt
from agent import style

#: Four colours (sRGB 0-1) and the shares of the test image each fills, largest first.
FOUR = ((0.80, 0.15, 0.15), (0.15, 0.60, 0.25), (0.20, 0.30, 0.85), (0.95, 0.85, 0.20))
SHARES = (0.4, 0.3, 0.2, 0.1)
#: The cube's palette colour, and the colour one of its faces is recoloured to (far from it).
SKIN, OFF = (0.85, 0.62, 0.52), (0.10, 0.55, 0.90)


def lab(rgb: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """CIE Lab (D65) of sRGB 0-1 colours: written out here, independently of the module's."""
    c = np.asarray(rgb, dtype=np.float64)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.2126729, 0.0193339], [0.3575761, 0.7151522, 0.1191920],
                             [0.1804375, 0.0721750, 0.9503041]])
    t = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack((116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])), axis=-1)


def checks(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["name"]: c for c in result["checks"]}


def colour_image(name: str, colours: Sequence[Sequence[float]]) -> bpy.types.Image:
    """A 1-row image with one pixel per colour (sRGB), packed so nothing reads a file."""
    image = bpy.data.images.new(name, len(colours), 1, alpha=True)
    pixels = np.array([[*c, 1.0] for c in colours], dtype=np.float32)
    image.pixels.foreach_set(cast(Sequence[float], cast(object, pixels.ravel())))
    image.pack()
    return image


def toon_cube(off_face: bool) -> bpy.types.Object:
    """A 12-triangle toon cube whose shading is its base colour exactly (white shadow tint, no rim
    or specular): SKIN, or with ``off_face`` its front (-Y) face OFF."""
    mesh = bpy.data.meshes.new("Cube")
    built = bmesh.new()
    bmesh.ops.create_cube(built, size=1.0)
    built.to_mesh(mesh)
    built.free()
    obj = bpy.data.objects.new("Cube", mesh)
    bpy.context.scene.collection.objects.link(obj)
    uv = mesh.uv_layers.new(name="UVMap")
    assert uv is not None
    for polygon in mesh.polygons:
        u = 0.25 if off_face and polygon.normal.y < -0.5 else 0.75
        for index in polygon.loop_indices:
            uv.data[index].uv = (u, 0.5)
    image = colour_image("cube_colours", (OFF, SKIN))
    _ = agent.toon.setup(obj, base_color=image.name, shadow_tint=(1.0, 1.0, 1.0, 1.0), rim=0.0)
    return obj


def guide(**rules: Any) -> style.Guide:
    return style.Guide(name="test", palette=(SKIN,), classes={"prop": style.ClassRules(**rules)})


class PaletteTest(unittest.TestCase):
    def test_palette_from_images(self) -> None:
        rows = [np.tile(np.array([*colour, 1.0]), (int(share * 100), 40, 1)) for colour, share in zip(FOUR, SHARES)]
        picture = np.concatenate(rows[::-1], axis=0)  # the order in the picture must not matter
        found = style.palette_from_images([picture], k=4, origin="TOP")
        self.assertEqual(len(found), 4)
        for got, want in zip(found, FOUR, strict=True):
            self.assertLess(float(np.linalg.norm(lab(got) - lab(want))), 1.0, (got, want))
        # Transparent pixels are left out; uint8 arrays are read as 0-255.
        clear = picture.copy()
        clear[: int(SHARES[3] * 100), :, 3] = 0.0  # the yellow rows, at the top
        three = style.palette_from_images([(clear * 255).astype(np.uint8)], k=3, origin="TOP", seed=3)
        self.assertEqual(len(three), 3)
        self.assertLess(float(np.linalg.norm(lab(three[0]) - lab(FOUR[0]))), 1.0)

    def test_palette_bad_input(self) -> None:
        picture = np.ones((4, 4, 3))
        with self.assertRaisesRegex(ValueError, "origin"):
            _ = style.palette_from_images([picture])
        with self.assertRaisesRegex(ValueError, "k"):
            _ = style.palette_from_images([picture], k=0, origin="TOP")
        with self.assertRaisesRegex(TypeError, "images"):
            _ = style.palette_from_images("not a list", origin="TOP")
        with self.assertRaisesRegex(ValueError, "opaque"):
            _ = style.palette_from_images([np.zeros((4, 4, 4))], origin="TOP")


class GuideFileTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="agent_style_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_guide_round_trip_and_errors(self) -> None:
        made = style.Guide(name="Silver Coast", palette=(SKIN, OFF), palette_tolerance=10.0, palette_share=0.9,
                           classes={"hero": style.ClassRules(triangles=(20000, 60000), heads_tall=(6.5, 7.5),
                                                             value_shares=(0.5, 0.35, 0.15), value_tolerance=0.15),
                                    "prop": style.ClassRules(triangles=(None, 5000), outline_width=(0.001, 0.004))})
        path = self.folder / "guide.json"
        style.save(made, str(path))
        self.assertEqual(style.load(str(path)), made)
        written = json.loads(path.read_text())
        self.assertEqual(written["classes"]["prop"]["triangles"], [None, 5000])

        written["classes"]["prop"]["triangle"] = [1, 2]
        _ = path.write_text(json.dumps(written))
        with self.assertRaisesRegex(ValueError, "triangle"):
            _ = style.load(str(path))
        _ = path.write_text(json.dumps({"name": "x", "palette": [[1, 0, 0]], "classes": {}, "colours": []}))
        with self.assertRaisesRegex(ValueError, "colours"):
            _ = style.load(str(path))
        _ = path.write_text(json.dumps({"name": "x", "palette": [[1, 0]], "classes": {}}))
        with self.assertRaisesRegex(ValueError, "palette"):
            _ = style.load(str(path))
        with self.assertRaisesRegex(ValueError, "triangles"):
            _ = style.ClassRules(triangles=(5000, 100))


class CheckTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_check_triangles_and_palette(self) -> None:
        cube = toon_cube(off_face=False)
        result = style.check([cube], guide(triangles=(100, 5000)), "prop")
        found = checks(result)
        self.assertEqual(set(found), {"triangles", "texel_density", "palette", "value_shares", "outline_width",
                                      "heads_tall", "eye_height_ratio"})
        self.assertIs(found["triangles"]["passed"], False)
        self.assertEqual(found["triangles"]["value"], 12)  # the outline shell is not counted
        self.assertIs(found["palette"]["passed"], True, found["palette"])
        self.assertGreater(found["palette"]["value"], 0.99)
        self.assertIsNone(found["texel_density"]["passed"])  # no rule: not checked
        self.assertIs(result["passed"], False)

        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        cube = toon_cube(off_face=True)
        found = checks(style.check([cube], guide(), "prop", views=("front", "right", "top")))
        self.assertIs(found["palette"]["passed"], False, found["palette"])
        self.assertLess(found["palette"]["value"], 0.75)  # the front face: a third of what is drawn

    def test_check_rules(self) -> None:
        cube = toon_cube(off_face=False)
        rules = style.ClassRules(triangles=(1, 100), outline_width=(0.001, 0.003), value_shares=(1.0, 0.0, 0.0))
        found = checks(style.check([cube], style.Guide(name="t", palette=(SKIN,), classes={"prop": rules}), "prop"))
        self.assertIs(found["triangles"]["passed"], True)
        self.assertIs(found["outline_width"]["passed"], True)  # ToonSettings' 2 mm
        self.assertIs(found["value_shares"]["passed"], True, found["value_shares"])  # SKIN is light (L* 71)

    def test_heads_tall(self) -> None:
        body = mocap_rigs.Body(head=0.254)  # the neck ends at 1.65 m: 1.904 / 0.254 = 7.5 heads
        rig = mocap_rigs.build("Rig", mocap_rigs.ue, body)
        mesh = bpy.data.meshes.new("Body")
        built = bmesh.new()
        bmesh.ops.create_cube(built, size=1.0)
        bmesh.ops.scale(built, vec=(0.4, 0.3, 1.904), verts=list(built.verts))
        bmesh.ops.translate(built, vec=(0.0, 0.0, 0.952), verts=list(built.verts))
        built.to_mesh(mesh)
        built.free()
        obj = bpy.data.objects.new("Body", mesh)
        bpy.context.scene.collection.objects.link(obj)
        rules = style.ClassRules(heads_tall=(7.0, 8.0))
        found = checks(style.check([obj, rig], style.Guide(name="t", palette=(SKIN,), classes={"hero": rules}),
                                   "hero"))
        self.assertAlmostEqual(found["heads_tall"]["value"], 7.5, delta=0.2)
        self.assertIs(found["heads_tall"]["passed"], True)
        self.assertIsNone(found["eye_height_ratio"]["passed"])  # no landmarks: skipped

    def test_heads_from_the_chin(self) -> None:
        """With a ``face`` group the head runs from its lowest point (the chin), not from the head
        bone's root, which sits at the neck joint on most rigs."""
        body = mocap_rigs.Body(head=0.254)  # the head bone starts at 1.65 m
        rig = mocap_rigs.build("Rig", mocap_rigs.ue, body)
        rings = (0.0, 1.60, 1.904)  # feet, chin, crown
        corners = ((-0.2, -0.15), (0.2, -0.15), (0.2, 0.15), (-0.2, 0.15))
        points = [(x, y, z) for z in rings for x, y in corners]
        sides = [(r * 4 + i, r * 4 + (i + 1) % 4, r * 4 + 4 + (i + 1) % 4, r * 4 + 4 + i)
                 for r in range(2) for i in range(4)]
        mesh = bpy.data.meshes.new("Body")
        mesh.from_pydata(points, [], [*sides, (3, 2, 1, 0), (8, 9, 10, 11)])
        obj = bpy.data.objects.new("Body", mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.vertex_groups.new(name="face").add(list(range(4, 12)), 1.0, 'REPLACE')
        rules = style.ClassRules(heads_tall=(5.0, 9.0))
        found = checks(style.check([obj, rig], style.Guide(name="t", palette=(SKIN,), classes={"hero": rules}),
                                   "hero"))
        self.assertAlmostEqual(found["heads_tall"]["value"], 1.904 / (1.904 - 1.60), places=2)
        self.assertIn("'face'", found["heads_tall"]["detail"])

    def test_unmeasured_rule_fails_the_asset(self) -> None:
        """A rule the asset cannot be measured against does not pass it: its check says None and
        the asset is not passed."""
        cube = toon_cube(off_face=False)
        result = style.check([cube], guide(heads_tall=(5.0, 9.0)), "prop")
        self.assertIsNone(checks(result)["heads_tall"]["passed"])  # no head bone, no face group
        self.assertIs(result["passed"], False)
        self.assertEqual(result["unmeasured"], ["heads_tall"])
        result = style.check([cube], guide(), "prop")  # only the palette, always set, which passes
        self.assertIs(result["passed"], True, result)
        self.assertEqual(result["unmeasured"], [])

    def test_check_refuses_edit_mode(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        _ = bpy.ops.object.mode_set(mode='EDIT')
        self.addCleanup(bpy.ops.object.mode_set, mode='OBJECT')
        with self.assertRaisesRegex(ValueError, "Edit mode"):
            _ = style.check([cube], guide(), "prop")
        concept = np.zeros((64, 64, 4))
        concept[16:48, 16:48] = 1.0
        with self.assertRaisesRegex(ValueError, "Edit mode"):
            _ = style.compare([cube], concept, origin="TOP", size=64)

    def test_texel_density_at_the_texture_area(self) -> None:
        """A non-square texture counts at the side of the square of its area, on the toon's own
        UV map."""
        _ = bpy.ops.mesh.primitive_cube_add(calc_uvs=True)
        cube = bpy.context.active_object
        assert cube is not None
        mesh = cast(bpy.types.Mesh, cube.data)
        image = colour_image("strip", [SKIN] * 64)  # 64 x 1: the area of an 8 x 8 square
        _ = agent.toon.setup(cube, base_color=image.name)
        at_8 = agent.uv.texel_density(cube, 8)["median"]
        found = checks(style.check([cube], guide(texel_density=(1.0, 1e6)), "prop"))
        self.assertAlmostEqual(found["texel_density"]["value"][cube.name], at_8, delta=0.01)
        big = mesh.uv_layers.new(name="Big")
        assert big is not None
        uv = np.empty(len(mesh.loops) * 2)
        big.uv.foreach_get("vector", uv)
        big.uv.foreach_set("vector", uv * 2.0)
        _ = agent.toon.setup(cube, base_color=image.name, uv_map="Big")
        found = checks(style.check([cube], guide(texel_density=(1.0, 1e6)), "prop"))
        self.assertAlmostEqual(found["texel_density"]["value"][cube.name], 2.0 * at_8, delta=0.02)

    def test_pixels_are_measured_in_chunks(self) -> None:
        """Memory for the palette and value checks does not grow with pixels times palette colours."""
        pixels = np.random.default_rng(0).random((2_000_000, 3))
        palette = tuple((i / 8.0, 0.5, 0.5) for i in range(8))
        the_guide = style.Guide(name="t", palette=palette, classes={"prop": style.ClassRules()})
        tracemalloc.start()
        try:
            found = style._check_palette(pixels, the_guide, ("front",))  # pyright: ignore[reportPrivateUsage]
            shares = style._value_shares(pixels)  # pyright: ignore[reportPrivateUsage]
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 100 * 2**20, f"{peak / 2**20:.0f} MiB")
        self.assertTrue(0.0 <= found["value"] <= 1.0)
        self.assertAlmostEqual(sum(shares), 1.0)

    def test_eye_height_ratio(self) -> None:
        head = agent.retopo.anime_head(subdivisions=0)
        rules = style.ClassRules(eye_height_ratio=(0.01, 0.5), heads_tall=(0.5, 2.0))
        found = checks(style.check([head], style.Guide(name="t", palette=(SKIN,), classes={"hero": rules}), "hero"))
        value = found["eye_height_ratio"]["value"]
        self.assertTrue(0.02 < value < 0.3, value)
        self.assertIs(found["eye_height_ratio"]["passed"], True)
        self.assertIsNotNone(found["heads_tall"]["value"])  # from the face group, without an armature

    def test_check_odd_objects(self) -> None:
        empty_mesh = bpy.data.objects.new("Nothing", bpy.data.meshes.new("Nothing"))
        bpy.context.scene.collection.objects.link(empty_mesh)
        marker = bpy.data.objects.new("Marker", None)
        bpy.context.scene.collection.objects.link(marker)
        _ = bpy.ops.mesh.primitive_cube_add()
        bare = bpy.context.active_object
        assert bare is not None
        mesh = cast(bpy.types.Mesh, bare.data)
        while mesh.uv_layers:
            mesh.uv_layers.remove(mesh.uv_layers[0])
        rules = style.ClassRules(triangles=(1, 10), texel_density=(100.0, 2000.0), outline_width=(0.0, 1.0),
                                 value_shares=(0.3, 0.4, 0.3), heads_tall=(5.0, 9.0), eye_height_ratio=(0.1, 0.2))
        the_guide = style.Guide(name="t", palette=(SKIN,), classes={"prop": rules})
        found = checks(style.check([empty_mesh, marker, bare], the_guide, "prop"))
        self.assertEqual(found["triangles"]["value"], 12)
        self.assertIsNone(found["texel_density"]["passed"])  # no UVs and no texture
        self.assertIsNone(found["outline_width"]["passed"])  # nothing is toon
        self.assertIsNone(found["heads_tall"]["passed"])
        found = checks(style.check([empty_mesh, marker], the_guide, "prop"))
        self.assertIsNone(found["palette"]["passed"])  # nothing drawn
        with self.assertRaisesRegex(ValueError, "asset_class"):
            _ = style.check([bare], the_guide, "hero")
        with self.assertRaisesRegex(ValueError, "objects"):
            _ = style.check([], the_guide, "prop")
        with self.assertRaisesRegex(ValueError, "objects"):
            _ = style.check(["No such object"], the_guide, "prop")
        with self.assertRaisesRegex(TypeError, "guide"):
            _ = style.check([bare], {"name": "t"}, "prop")  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "views"):
            _ = style.check([bare], the_guide, "prop", views=("sideways",))


def toon_head() -> bpy.types.Object:
    """A toon anime head in a warm skin colour (hue matters to the palette score)."""
    head = agent.retopo.anime_head(subdivisions=1)
    _ = agent.toon.setup(head, base_color=(0.85, 0.45, 0.35, 1.0))
    return head


class CompareTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_compare_self(self) -> None:
        head = toon_head()
        concept = agent.snapshot.view_pixels([head], "front", "TOON", size=512)
        result = style.compare([head], concept, origin="BOTTOM")
        for key in ("palette", "values", "proportions", "line_weight", "overall"):
            self.assertTrue(0.0 <= result[key] <= 1.0, (key, result[key]))
        self.assertGreaterEqual(result["overall"], 0.95, result)
        self.assertGreater(result["detail"]["model_line_share"], 0.0)  # the outline is seen as line work

    def test_compare_recoloured(self) -> None:
        head = toon_head()
        concept = agent.snapshot.view_pixels([head], "front", "TOON", size=512)
        recoloured = np.ascontiguousarray(concept[..., [2, 0, 1, 3]])  # hue turned 120°
        result = style.compare([head], recoloured, origin="BOTTOM")
        self.assertLess(result["palette"], 0.6, result)
        self.assertGreaterEqual(result["proportions"], 0.9, result)
        # The same figure on a clear background is cut by its alpha.
        clear = concept.copy()
        clear[np.all(concept == concept[0, 0], axis=2)] = 0
        self.assertGreaterEqual(style.compare([head], clear, origin="BOTTOM")["proportions"], 0.9)

    def test_compare_keeps_white_inside_a_keyed_figure(self) -> None:
        """On a white page, white inside the figure (a shirt, eye whites) is figure: the keyed cut
        measures what the alpha cut does."""
        head = toon_head()
        concept = agent.snapshot.view_pixels([head], "front", "TOON", size=512)
        background = np.all(concept == concept[0, 0], axis=2)
        rows, columns = np.nonzero(~background)
        middle_row, middle_column = int(rows.mean()), int(columns.mean())
        patched = concept.copy()
        patched[..., :3] = (patched[..., :3] * 0.4).astype(np.uint8)  # a dark figure: only the patch is light
        patched[middle_row - 40:middle_row + 40, middle_column - 50:middle_column + 50, :3] = 255
        on_white, clear = patched.copy(), patched.copy()
        on_white[background] = 255
        clear[background] = 0
        keyed = style.compare([head], on_white, origin="BOTTOM")["detail"]
        cut = style.compare([head], clear, origin="BOTTOM")["detail"]
        self.assertGreater(cut["concept_values"][0], 0.05)
        self.assertAlmostEqual(keyed["concept_values"][0], cut["concept_values"][0], delta=0.01)

    def test_compare_degenerate_input(self) -> None:
        head = toon_head()
        sliver = np.zeros((64, 400, 4))
        sliver[30, 50:350] = 1.0  # 1 pixel tall, 300 wide
        with self.assertRaisesRegex(ValueError, "concept"):
            _ = style.compare([head], sliver, origin="TOP", size=64)
        _ = bpy.ops.mesh.primitive_plane_add(size=1.0)  # seen edge-on from the front: no pixel
        plane = bpy.context.active_object
        assert plane is not None
        concept = np.zeros((64, 64, 4))
        concept[16:48, 16:48] = 1.0
        with self.assertRaisesRegex(ValueError, "objects"):
            _ = style.compare([plane], concept, origin="TOP", size=64)

    def test_compare_bad_input(self) -> None:
        head = toon_head()
        concept = agent.snapshot.view_pixels([head], "front", "TOON", size=128)
        with self.assertRaisesRegex(ValueError, "origin"):
            _ = style.compare([head], concept)
        with self.assertRaisesRegex(ValueError, "figure"):
            _ = style.compare([head], np.full((64, 64, 4), 255, dtype=np.uint8), origin="TOP")
        with self.assertRaisesRegex(ValueError, "view"):
            _ = style.compare([head], concept, origin="BOTTOM", view="sideways")
        with self.assertRaisesRegex(TypeError, "concept"):
            _ = style.compare([head], 5, origin="TOP")  # pyright: ignore[reportArgumentType]
        empty = bpy.data.objects.new("Nothing", None)
        bpy.context.scene.collection.objects.link(empty)
        with self.assertRaisesRegex(ValueError, "objects"):
            _ = style.compare([empty], concept, origin="BOTTOM")


class McpTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_style_mcp_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_toon_snapshot(self) -> None:
        cube = toon_cube(off_face=False)
        result = agent._mcp.toon_snapshot([cube.name], views=["front", "right"], size=64, light=[1.0, 0.0, 0.0])
        png = base64.b64decode(result["png_base64"])
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertEqual((result["width"], result["height"]), (128, 64))
        self.assertEqual(result["cells"], [["front", "TOON"], ["right", "TOON"]])
        with self.assertRaisesRegex(TypeError, "light"):  # toon's contract for a light that is not 3 numbers
            _ = agent._mcp.toon_snapshot([cube.name], light=[1.0, 0.0])
        sharp = agent._mcp.toon_snapshot([cube.name], views=["front"], size=64, light=[1.0, 0.0, 0.0], aa=1)
        smooth = agent._mcp.toon_snapshot([cube.name], views=["front"], size=64, light=[1.0, 0.0, 0.0])  # aa=2
        self.assertEqual((sharp["width"], smooth["width"]), (64, 64))
        self.assertNotEqual(sharp["png_base64"], smooth["png_base64"])
        with self.assertRaisesRegex(ValueError, "aa"):
            _ = agent._mcp.toon_snapshot([cube.name], aa=9)

    def test_style_check(self) -> None:
        cube = toon_cube(off_face=False)
        path = self.folder / "guide.json"
        style.save(guide(triangles=(1, 100)), str(path))
        result = agent._mcp.style_check([cube.name], str(path), "prop")
        self.assertIs(result["passed"], True, result)
        self.assertEqual([c["name"] for c in result["checks"]], list(style.CHECKS))
        with self.assertRaisesRegex(ValueError, "guide_path"):
            _ = agent._mcp.style_check([cube.name], str(self.folder / "missing.json"), "prop")
        with self.assertRaisesRegex(ValueError, "asset_class"):
            _ = agent._mcp.style_check([cube.name], str(path), "hero")


class StyleMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors in ``agent.style`` (G27 and the Phase A review)."""

    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_style_minor_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_save_mode_link_and_folder(self) -> None:
        """save writes a file anyone may read (as open() would), writes through a link to its
        target, and names a folder given as the path."""
        made = style.Guide(name="g", palette=(SKIN,))
        path = self.folder / "guide.json"
        style.save(made, str(path))
        mask = os.umask(0)
        _ = os.umask(mask)
        self.assertEqual(path.stat().st_mode & 0o777, 0o666 & ~mask)
        target = self.folder / "real.json"
        style.save(made, str(target))
        link = self.folder / "link.json"
        link.symlink_to(target)
        style.save(style.Guide(name="h", palette=(SKIN,)), str(link))
        self.assertTrue(link.is_symlink())
        self.assertEqual(json.loads(target.read_text())["name"], "h")
        with self.assertRaisesRegex(ValueError, "path"):
            style.save(made, str(self.folder))

    def test_load_names_the_file_and_class(self) -> None:
        path = self.folder / "bad.json"
        _ = path.write_text(json.dumps({"name": "x", "palette": [[1, 0, 0]],
                                        "classes": {"hero": {"triangles": ["a", 5]}}}))
        with self.assertRaisesRegex(ValueError, r"bad\.json.*hero.*triangles"):
            _ = style.load(str(path))
        _ = path.write_text(json.dumps({"name": "x", "palette": [[1, 0, 0]], "palette_share": "most"}))
        with self.assertRaisesRegex(ValueError, r"bad\.json.*palette_share"):
            _ = style.load(str(path))

    def test_mcp_size_and_relative_guide(self) -> None:
        cube = toon_cube(off_face=False)
        for wrong in ("64", None, 64.5):
            with self.subTest(size=wrong), self.assertRaisesRegex(TypeError, "size"):
                _ = agent._mcp.toon_snapshot([cube.name], size=cast(Any, wrong))
        style.save(guide(), str(self.folder / "guide.json"))
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(self.folder / "scene.blend"))
        result = agent._mcp.style_check([cube.name], "//guide.json", "prop")  # beside the .blend, as style.load reads it
        self.assertIn("passed", result)

    def test_bad_pictures_and_landmarks_are_named(self) -> None:
        with self.assertRaisesRegex(ValueError, r"images\[0\]"):
            _ = style.palette_from_images([np.full((4, 4, 3), np.nan)], origin="TOP")
        with self.assertRaisesRegex(ValueError, r"images\[1\]"):
            _ = style.palette_from_images([np.zeros((4, 4, 3)), np.full((4, 4, 3), np.inf)], origin="TOP")
        cube = toon_cube(off_face=False)
        cube["agent_landmarks"] = "not a table"
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = style.check([cube], guide(eye_height_ratio=(0.1, 0.3)), "prop")

    def test_palette_has_no_empty_colour(self) -> None:
        """A cluster k-means leaves empty is not returned as a colour with no share."""
        points = np.array([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])

        def lopsided(found: np.ndarray, _k: int, _rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            return np.array([[50.0, 0.0, 0.0], [90.0, 0.0, 0.0]]), np.zeros(len(found), dtype=np.int64)

        with mock.patch.object(style, "_kmeans", lopsided):
            centres, shares = style._palette(points, 2, np.random.default_rng(0))  # pyright: ignore[reportPrivateUsage] (the clustering step under test)
        self.assertEqual(len(centres), 1)
        self.assertTrue(bool((shares > 0.0).all()))

    def test_palette_k_has_a_ceiling(self) -> None:
        with self.assertRaisesRegex(ValueError, "k"):
            _ = style.palette_from_images([np.zeros((4, 4, 3))], k=1000, origin="TOP")

    def test_heads_tall_measures_the_posed_chin(self) -> None:
        """The chin is taken where the mesh is, as the top and bottom are: a shape key that lowers
        the head lowers both."""
        mesh = bpy.data.meshes.new("figure")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 0, 0.8), (1, 0, 0.8), (0, 0, 1), (1, 0, 1)], [],
                         [(0, 1, 3, 2), (2, 3, 5, 4)])
        obj = bpy.data.objects.new("figure", mesh)
        bpy.context.scene.collection.objects.link(obj)
        face = obj.vertex_groups.new(name="face")
        face.add([2, 3, 4, 5], 1.0, 'REPLACE')
        _ = obj.shape_key_add(name="Basis")
        down = obj.shape_key_add(name="Down", from_mix=False)
        for index in (2, 3, 4, 5):
            cast(bpy.types.ShapeKeyPoint, cast(object, down.data[index])).co.z -= 0.1
        down.value = 1.0
        result = checks(style.check([obj], guide(heads_tall=(1.0, 10.0)), "prop"))["heads_tall"]
        self.assertAlmostEqual(result["value"], 0.9 / 0.2, places=2)  # rest chin: 0.9 / 0.1


if __name__ == "__main__":
    _ = unittest.main()
