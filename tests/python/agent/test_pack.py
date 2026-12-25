# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Channel packing, normal-map conversion and engine texture sets (``agent.texture.pack``)."""

import math
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import override

import agent
import bpy
import numpy as np
import numpy.typing as npt
from agent.texture import LayerStack, convert_normal, export_texture_set, pack
from agent.texture._png import staged_writes, write_png

Pixels = npt.NDArray[np.float64]

LSB8 = 1 / 255
LSB16 = 1 / 65535


def decode(path: str | Path) -> tuple[Pixels, int, int]:
    """A PNG written by ``write_png``: values bottom row first, bit depth, channels."""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height, depth, colour = struct.unpack(">IIBB", data[16:26])
    idat, pos = b"", 8
    while pos < len(data):
        (length,), kind = struct.unpack(">I", data[pos:pos + 4]), data[pos + 4:pos + 8]
        if kind == b"IDAT":
            idat += data[pos + 8:pos + 8 + length]
        pos += 12 + length
    channels = {0: 1, 4: 2, 2: 3, 6: 4}[colour]
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, -1)
    rows = raw[:, 1:].copy()
    step = channels * depth // 8
    for y, kind in enumerate(raw[:, 0].tolist()):  # undo each row's filter (sums of bytes, modulo 256)
        assert kind in (0, 1, 2), kind
        if kind == 1:
            rows[y] = np.cumsum(rows[y].reshape(-1, step), axis=0, dtype=np.uint8).ravel()
        elif kind == 2 and y > 0:
            rows[y] += rows[y - 1]
    values = rows.view(">u2") if depth == 16 else rows
    return values.reshape(height, width, channels)[::-1] / (2 ** depth - 1), depth, channels


class PackTestCase(unittest.TestCase):
    folder: tempfile.TemporaryDirectory[str]
    out: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = tempfile.TemporaryDirectory()
        self.out = Path(self.folder.name)

    @override
    def tearDown(self) -> None:
        self.folder.cleanup()


class PackTest(PackTestCase):
    def test_orm_from_constants(self) -> None:
        path = pack({"ao": 0.1, "roughness": 0.5, "metallic": 0.9}, "ORM", str(self.out / "orm.png"), size=4)
        self.assertEqual(path, str(self.out / "orm.png"))
        pixels, depth, channels = decode(path)
        self.assertEqual((pixels.shape, depth, channels), ((4, 4, 3), 8, 3))
        np.testing.assert_allclose(pixels, np.broadcast_to([0.1, 0.5, 0.9], (4, 4, 3)), atol=LSB8)
        # (width, height), and RMA's order.
        pixels, _, _ = decode(pack({"ao": 0.1, "roughness": 0.5, "metallic": 0.9}, "RMA", str(self.out / "rma.png"),
                                   size=(8, 2)))
        self.assertEqual(pixels.shape, (2, 8, 3))
        np.testing.assert_allclose(pixels[0, 0], [0.5, 0.9, 0.1], atol=LSB8)
        self.assertEqual(len(bpy.data.images), 0)

    def test_components_invert_alpha_and_16_bit(self) -> None:
        rng = np.random.default_rng(7)
        tex = rng.random((16, 8, 4))
        tex[:4, :, 0] = 0.0  # becomes the alpha below: RGB must survive alpha 0
        rough = rng.random((16, 8))
        path = pack({"tex": tex, "rough": rough}, {"R": "tex.A", "G": "rough", "B": "tex.G", "A": "tex.R"},
                    str(self.out / "packed.png"), bit_depth=16, invert={"G"})
        pixels, depth, channels = decode(path)
        self.assertEqual((depth, channels), (16, 4))
        expected = np.stack((tex[..., 3], 1.0 - rough, tex[..., 1], tex[..., 0]), axis=2)
        np.testing.assert_allclose(pixels, expected, atol=2 * LSB16)
        # Back through the file (Blender reads it): unchanged, RGB under zero alpha included.
        again = pack({"p": path}, {"R": "p.R", "G": "p.G", "B": "p.B", "A": "p.A"}, str(self.out / "again.png"),
                     bit_depth=16)
        np.testing.assert_allclose(decode(again)[0], pixels, atol=LSB16 / 2)
        # A grey + alpha array: its first component is the grey.
        grey = pack({"g": np.stack((rough, tex[..., 0]), axis=2)}, {"G": "g"}, str(self.out / "grey.png"))
        np.testing.assert_allclose(decode(grey)[0][..., 1], rough, atol=LSB8)
        np.testing.assert_array_equal(decode(grey)[0][..., [0, 2]], 0.0)
        self.assertEqual(len(bpy.data.images), 0)

    def test_sizes(self) -> None:
        small, large = np.full((4, 4), 0.25), np.full((8, 8), 0.75)
        with self.assertRaises(ValueError):
            _ = pack({"a": small, "b": large}, {"R": "a", "G": "b"}, str(self.out / "x.png"))
        with self.assertRaises(ValueError):  # nothing gives a size
            _ = pack({"a": 0.5}, {"R": "a"}, str(self.out / "x.png"))
        pixels, _, _ = decode(pack({"a": small, "b": large}, {"R": "a", "G": "b"}, str(self.out / "x.png"), size=8))
        self.assertEqual(pixels.shape, (8, 8, 3))
        np.testing.assert_allclose(pixels[..., :2], np.broadcast_to([0.25, 0.75], (8, 8, 2)), atol=LSB8)
        # Bilinear between texel centres, edges clamped: two texels 0 and 1 across four.
        ramp = np.array([[0.0, 1.0]])
        pixels, _, _ = decode(pack({"r": ramp}, {"R": "r"}, str(self.out / "ramp.png"), size=(4, 1), bit_depth=16))
        np.testing.assert_allclose(pixels[0, :, 0], [0.0, 0.25, 0.75, 1.0], atol=LSB16)
        pixels, _, _ = decode(pack({"r": ramp}, {"R": "r"}, str(self.out / "near.png"), size=(4, 1), resample="NEAREST"))
        np.testing.assert_array_equal(pixels[0, :, 0], [0.0, 0.0, 1.0, 1.0])
        grid = np.array([[0.0, 1.0], [0.5, 0.25]])  # 2 to 3: texel centres pick 0, 1, 1 on both axes
        pixels, _, _ = decode(pack({"g": grid}, {"R": "g"}, str(self.out / "grid.png"), size=3, resample="NEAREST",
                                   bit_depth=16))
        np.testing.assert_allclose(pixels[..., 0], grid[[0, 1, 1]][:, [0, 1, 1]], atol=LSB16)
        # Source names with dots.
        pixels, _, _ = decode(pack({"my.map": np.stack((small, small * 2), axis=2)}, {"R": "my.map", "G": "my.map.A"},
                                   str(self.out / "dots.png")))
        np.testing.assert_allclose(pixels[0, 0, :2], [0.25, 0.5], atol=LSB8)
        # Unused sources do not count.
        _ = pack({"a": small, "b": large}, {"R": "a"}, str(self.out / "y.png"))

    def test_convert_normal(self) -> None:
        normal = np.zeros((4, 8, 3))
        normal[..., 0] = 0.25
        normal[..., 1] = np.linspace(0.0, 1.0, 8)[None, :]
        normal[..., 2] = 0.9
        for depth in (16, 8):
            src = write_png(self.out / f"n{depth}.png", normal, bit_depth=depth)
            dst = convert_normal(str(src), str(self.out / f"n{depth}_dx.png"))
            pixels, written_depth, channels = decode(dst)
            self.assertEqual((written_depth, channels), (depth, 3))
            lsb = LSB16 if depth == 16 else LSB8
            np.testing.assert_allclose(pixels[..., 0], 0.25, atol=lsb)
            np.testing.assert_allclose(pixels[..., 1], 1.0 - normal[..., 1], atol=lsb)
            np.testing.assert_allclose(pixels[..., 2], 0.9, atol=lsb)
            back = convert_normal(dst, str(self.out / f"n{depth}_gl.png"), to="OPENGL")
            np.testing.assert_allclose(decode(back)[0], decode(src)[0], atol=lsb / 2)
        with self.assertRaises(ValueError):
            _ = convert_normal(str(src), str(self.out / "x.png"), to="VULKAN")
        with self.assertRaises(ValueError):
            _ = convert_normal(str(self.out / "missing.png"), str(self.out / "x.png"))

    def test_udim(self) -> None:
        for tile, (ao, rough) in {1001: (0.2, 0.4), 1002: (0.6, 0.8)}.items():
            _ = write_png(self.out / f"ao.{tile}.png", np.full((4, 4), ao))
            _ = write_png(self.out / f"rough.{tile}.png", np.full((4, 4), rough))
        _ = write_png(self.out / "metal.png", np.full((4, 4), 1.0))  # one file for every tile
        sources = {"ao": str(self.out / "ao.<UDIM>.png"), "roughness": str(self.out / "rough.<UDIM>.png"),
                   "metallic": str(self.out / "metal.png")}
        path = pack(sources, "ORM", str(self.out / "orm.<UDIM>.png"))
        self.assertEqual(path, str(self.out / "orm.<UDIM>.png"))
        np.testing.assert_allclose(decode(self.out / "orm.1001.png")[0][0, 0], [0.2, 0.4, 1.0], atol=LSB8)
        np.testing.assert_allclose(decode(self.out / "orm.1002.png")[0][0, 0], [0.6, 0.8, 1.0], atol=LSB8)
        self.assertFalse((self.out / "orm.1003.png").exists())
        with self.assertRaises(ValueError):  # the output needs <UDIM> too
            _ = pack(sources, "ORM", str(self.out / "orm.png"))
        with self.assertRaises(ValueError):  # and only with tiled sources
            _ = pack({"ao": 0.1, "roughness": 0.5, "metallic": 0.9}, "ORM", str(self.out / "c.<UDIM>.png"), size=4)
        (self.out / "rough.1002.png").unlink()
        with self.assertRaises(ValueError):  # a source missing a tile
            _ = pack(sources, "ORM", str(self.out / "orm2.<UDIM>.png"))
        _ = write_png(self.out / "rough.1002.png", np.full((8, 8), 0.5))  # now the second tile's sizes differ
        with self.assertRaises(ValueError):
            _ = pack(sources, "ORM", str(self.out / "orm3.<UDIM>.png"))
        self.assertFalse(list(self.out.glob("orm3*")))  # nor the first tile, written before the failure
        with self.assertRaises(ValueError):  # no tiles at all
            _ = pack({"a": str(self.out / "none.<UDIM>.png")}, {"R": "a"}, str(self.out / "z.<UDIM>.png"))

    def test_bad_input(self) -> None:
        out = str(self.out / "x.png")
        constants = {"ao": 0.1, "roughness": 0.5, "metallic": 0.9}
        bad_layouts: list[object] = ["OMR", {}, {"X": "ao"}, {"R": "gloss"}, {"R": "ao.Q"}, {"R": "ao.RG"}, {"RG": "ao"},
                                     {"": "ao"}]
        for layout in bad_layouts:
            with self.assertRaises(ValueError, msg=str(layout)):
                _ = pack(constants, layout, out, size=4)  # pyright: ignore[reportArgumentType]
        bad: list[dict[str, object]] = [
            {"bit_depth": 12}, {"filepath": str(self.out / "x.jpg")}, {"invert": {"A"}}, {"size": 0},
            {"size": (1, 2, 3)}, {"size": True}, {"size": 2.0}, {"size": "64"}, {"resample": "CUBIC"}, {"sources": {**constants, "ao": math.nan}},
            {"sources": {**constants, "ao": np.full((2, 2), np.inf)}}, {"sources": {**constants, "ao": np.zeros((2, 2, 5))}},
            {"sources": {**constants, "ao": str(self.out / "missing.png")}},
            {"filepath": str(self.out / "<UDIM>" / "x.png")},
        ]
        for kwargs in bad:
            arguments: dict[str, object] = {"sources": constants, "layout": "ORM", "filepath": out, "size": 4, **kwargs}
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = pack(**arguments)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _ = pack(constants, "ORM", out, size=4, invert="G")
        (self.out / "text.png").write_text("not an image")
        with self.assertRaises(ValueError):
            _ = pack({**constants, "ao": str(self.out / "text.png")}, "ORM", out)
        self.assertFalse(Path(out).exists())
        self.assertEqual(len(bpy.data.images), 0)


class StagedWritesTest(PackTestCase):
    def test_all_or_nothing(self) -> None:
        _ = (self.out / "a.png").write_text("old")
        with self.assertRaises(RuntimeError), staged_writes() as stage:
            _ = stage(self.out / "a.png").write_text("new")
            _ = stage(self.out / "b.png").write_text("new")
            raise RuntimeError("injected")
        self.assertEqual(sorted(path.name for path in self.out.iterdir()), ["a.png"])  # no temporaries
        self.assertEqual((self.out / "a.png").read_text(), "old")
        with staged_writes() as stage:
            _ = stage(self.out / "a.png").write_text("first")
            _ = stage(self.out / "a.png").write_text("second")  # the same file again
            _ = stage(self.out / "b.png").write_text("b")
            self.assertFalse((self.out / "b.png").exists())  # not until the block ends
        self.assertEqual(sorted(path.name for path in self.out.iterdir()), ["a.png", "b.png"])
        self.assertEqual((self.out / "a.png").read_text(), "second")


class TextureSetTest(PackTestCase):
    def baked(self, size: int = 8) -> dict[str, str]:
        rng = np.random.default_rng(3)
        maps: dict[str, str] = {}
        for channel, shape, depth in (("base_color", (size, size, 3), 8), ("normal", (size, size, 3), 16),
                                      ("roughness", (size, size), 16), ("metallic", (size, size), 16),
                                      ("specular_mask", (size, size), 16), ("shadow_threshold", (size, size), 16)):
            maps[channel] = str(write_png(self.out / "baked" / f"{channel}.png", rng.random(shape), bit_depth=depth))
        return maps

    def test_ue_anime_writes_four_files(self) -> None:
        baked = self.baked()
        files = export_texture_set(baked, str(self.out / "set"), "Hero Face", preset="UE_ANIME")
        self.assertEqual(sorted(files), ["BC", "ILM", "N", "ORM"])
        self.assertEqual(sorted(p.name for p in (self.out / "set").iterdir()),
                         ["T_Hero_Face_BC.png", "T_Hero_Face_ILM.png", "T_Hero_Face_N.png", "T_Hero_Face_ORM.png"])
        base_color = decode(baked["base_color"])[0]
        np.testing.assert_array_equal(decode(files["BC"])[0], base_color)  # the sRGB bytes as baked
        self.assertEqual(decode(files["BC"])[1:], (8, 3))
        normal, depth, _ = decode(files["N"])
        self.assertEqual(depth, 16)
        np.testing.assert_allclose(normal[..., 1], 1.0 - decode(baked["normal"])[0][..., 1], atol=LSB16)
        orm, depth, channels = decode(files["ORM"])
        self.assertEqual((depth, channels), (8, 3))
        np.testing.assert_allclose(orm[..., 0], 1.0)  # no AO baked: the default
        np.testing.assert_allclose(orm[..., 1], decode(baked["roughness"])[0][..., 0], atol=LSB8 / 2 + LSB16)
        np.testing.assert_allclose(orm[..., 2], decode(baked["metallic"])[0][..., 0], atol=LSB8 / 2 + LSB16)
        ilm, depth, channels = decode(files["ILM"])
        self.assertEqual((depth, channels), (8, 4))
        np.testing.assert_allclose(ilm[..., 0], decode(baked["specular_mask"])[0][..., 0], atol=LSB8 / 2 + LSB16)
        np.testing.assert_allclose(ilm[..., 1], decode(baked["shadow_threshold"])[0][..., 0], atol=LSB8 / 2 + LSB16)
        np.testing.assert_allclose(ilm[..., 3], 0.0)  # ramp_id's default

        # With a face SDF: a fifth map, 16-bit grey from its first component.
        sdf = np.zeros((8, 8, 3))
        sdf[..., 0] = np.linspace(0.0, 1.0, 8)[None, :]
        baked["face_sdf"] = str(write_png(self.out / "baked" / "sdf.png", sdf))
        files = export_texture_set(baked, str(self.out / "set"), "Hero Face", preset="UE_ANIME")
        self.assertEqual(sorted(files), ["BC", "ILM", "N", "ORM", "SDF"])
        pixels, depth, channels = decode(files["SDF"])
        self.assertEqual((depth, channels), (16, 1))
        np.testing.assert_allclose(pixels[..., 0], sdf[..., 0], atol=LSB16)
        # UE_STANDARD: three, with no SDF or ILM even when given the maps.
        files = export_texture_set(baked, str(self.out / "std"), "Hero", preset="UE_STANDARD")
        self.assertEqual(sorted(files), ["BC", "N", "ORM"])
        self.assertEqual(len(list((self.out / "std").iterdir())), 3)
        self.assertEqual(len(bpy.data.images), 0)

    def test_defaults_only_follow_the_base_colour(self) -> None:
        _ = write_png(self.out / "bc.1001.png", np.full((8, 16, 3), 0.5), bit_depth=8)
        _ = write_png(self.out / "bc.1002.png", np.full((4, 4, 3), 0.5), bit_depth=8)
        files = export_texture_set({"base_color": str(self.out / "bc.<UDIM>.png")}, str(self.out / "set"), "Rock",
                                   preset="UE_ANIME")
        self.assertEqual(sorted(files), ["BC", "ILM", "ORM"])  # no normal given: no N
        self.assertEqual(files["ORM"], str(self.out / "set" / "T_Rock_ORM.<UDIM>.png"))
        first, second = decode(self.out / "set" / "T_Rock_ORM.1001.png")[0], decode(self.out / "set" / "T_Rock_ORM.1002.png")[0]
        self.assertEqual((first.shape, second.shape), ((8, 16, 3), (4, 4, 3)))
        np.testing.assert_allclose(first[0, 0], [1.0, 0.5, 0.0], atol=LSB8)
        np.testing.assert_allclose(decode(self.out / "set" / "T_Rock_ILM.1002.png")[0][0, 0], [0.0, 0.5, 0.0, 0.0],
                                   atol=LSB8)
        self.assertTrue((self.out / "set" / "T_Rock_BC.1002.png").is_file())

    def test_bad_input(self) -> None:
        baked = self.baked(4)
        out = str(self.out / "set")
        with self.assertRaises(ValueError):
            _ = export_texture_set(baked, out, "Hero", preset="UNITY")
        with self.assertRaises(ValueError):
            _ = export_texture_set({**baked, "basecolor": baked["base_color"]}, out, "Hero")
        with self.assertRaises(ValueError):
            _ = export_texture_set({k: v for k, v in baked.items() if k != "base_color"}, out, "Hero")
        for name in ("", "  ", "../", "//"):
            with self.assertRaises(ValueError, msg=name):
                _ = export_texture_set(baked, out, name)
        broken = {**baked, "normal": str(self.out / "missing.png")}
        with self.assertRaises(ValueError):  # BC is done before the normal fails: neither is written
            _ = export_texture_set(broken, out, "Hero")
        self.assertFalse(Path(out).exists() and list(Path(out).iterdir()))
        files = export_texture_set(baked, out, "../../escape")
        for path in files.values():
            self.assertEqual(Path(path).parent, Path(out))

    def test_from_a_bake(self) -> None:
        bpy.ops.mesh.primitive_plane_add(size=2.0)
        obj = bpy.context.active_object
        assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
        material = bpy.data.materials.new("Mat")
        obj.data.materials.append(material)
        stack = LayerStack.create(material, ("base_color", "roughness", "metallic", "normal"))
        _ = stack.add_fill("Paint", {"base_color": (0.2, 0.4, 0.6), "roughness": 0.3, "metallic": 1.0,
                                     "normal": (0.0, 0.6, 0.8)})
        baked = agent.texture.bake_channels(obj, size=16, out_dir=str(self.out / "baked"))
        files = export_texture_set(baked, str(self.out / "set"), obj.name)
        np.testing.assert_array_equal(decode(files["BC"])[0], decode(baked["base_color"])[0])
        np.testing.assert_allclose(decode(files["ORM"])[0][8, 8], [1.0, 0.3, 1.0], atol=LSB8)
        np.testing.assert_allclose(decode(files["N"])[0][8, 8], [0.5, 0.2, 0.9], atol=0.01)  # +Y up, flipped


if __name__ == "__main__":
    unittest.main()
