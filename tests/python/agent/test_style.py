# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Style guides as data and the checks against them: ``agent.style``."""

import base64
import json
import shutil
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast, override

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


if __name__ == "__main__":
    _ = unittest.main()
