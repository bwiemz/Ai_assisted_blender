# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""``agent.image``: is an image framed for image-to-3D, before any paid call; pixels read, written and hashed as stored."""

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from agent import image
from agent.texture._png import write_png


def picture(size: int, box: tuple[int, int, int, int], *, alpha: bool = True,
            background: npt.NDArray[np.float32] | None = None) -> npt.NDArray[np.float32]:
    """A ``size`` square, top row first, with an opaque red box ``(x0, y0, x1, y1)``."""
    pixels = np.zeros((size, size, 4), dtype=np.float32)
    if alpha:
        pixels[..., :3] = 0.5
    else:
        pixels[...] = 1.0
        if background is not None:
            pixels[..., :3] = background
    x0, y0, x1, y1 = box
    pixels[y0:y1, x0:x1] = (0.8, 0.1, 0.1, 1.0)
    return pixels


class FramingTest(unittest.TestCase):
    def framing(self, pixels: npt.NDArray[np.float32], **options: object) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.png"
            image.write(path, pixels, origin="TOP")
            return dict(image.framing(path, **options))  # pyright: ignore[reportArgumentType] (options are the keyword arguments under test)

    def test_framing(self) -> None:
        centred = self.framing(picture(1024, (300, 200, 724, 824)))
        self.assertTrue(centred["ok"], centred)
        self.assertEqual(centred["problems"], [])
        self.assertIs(centred["alpha"], True)
        self.assertEqual(centred["bbox"], [300, 200, 724, 824])
        self.assertAlmostEqual(float(centred["subject_share"]), 624 / 1024, places=3)  # pyright: ignore[reportArgumentType] (a float in the result)
        self.assertEqual(centred["size"], [1024, 1024])

        cut = self.framing(picture(1024, (0, 300, 400, 700)))
        self.assertEqual(cut["problems"], ["touches_edge"])
        self.assertFalse(cut["ok"])

        small = self.framing(picture(256, (80, 80, 176, 176)))
        self.assertEqual(small["problems"], ["too_small"])

        tiny = self.framing(picture(1024, (480, 480, 560, 560)))
        self.assertEqual(tiny["problems"], ["too_small_subject"])
        huge = self.framing(picture(1024, (40, 40, 984, 984)))
        self.assertEqual(huge["problems"], ["too_large_subject"])

        # Bottom-first rows: the box is counted from the bottom.
        flipped = self.framing(picture(1024, (300, 100, 724, 400)), origin="BOTTOM")
        self.assertEqual(flipped["bbox"], [300, 624, 724, 924])

    def test_framing_without_alpha(self) -> None:
        plain = self.framing(picture(1024, (300, 200, 724, 824), alpha=False))
        self.assertTrue(plain["ok"], plain)
        self.assertIs(plain["alpha"], False)
        self.assertEqual(plain["bbox"], [300, 200, 724, 824])
        noise = np.random.default_rng(0).random((1024, 1024, 3), dtype=np.float32)
        busy = self.framing(picture(1024, (300, 200, 724, 824), alpha=False, background=noise))
        self.assertIn("no_alpha_and_busy_background", cast("list[str]", busy["problems"]))
        # There the subject is not told from what is behind it: nothing is said of the edges.
        self.assertNotIn("touches_edge", cast("list[str]", busy["problems"]))
        # A backdrop that grows darker to one side and below, with a speck of noise at the edge.
        down, across = np.mgrid[0.0:1.0:1024j, 0.0:1.0:1024j].astype(np.float32)
        shaded = np.repeat((0.9 - 0.2 * down - 0.15 * across)[..., None], 3, axis=2)
        shaded[500, 0] = 0.1
        graded = self.framing(picture(1024, (300, 200, 724, 824), alpha=False, background=shaded))
        self.assertTrue(graded["ok"], graded)
        self.assertEqual(graded["bbox"], [300, 200, 724, 824])
        empty = self.framing(np.zeros((1024, 1024, 4), dtype=np.float32))
        self.assertEqual(empty["problems"], ["no_subject"])
        self.assertIsNone(empty["bbox"])

    def test_framing_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "margin"):
            self.framing(picture(1024, (300, 200, 724, 824)), margin=0.7)
        with self.assertRaisesRegex(ValueError, "min_share"):
            self.framing(picture(1024, (300, 200, 724, 824)), min_share=0.95)
        with self.assertRaisesRegex(TypeError, "min_size"):
            self.framing(picture(1024, (300, 200, 724, 824)), min_size="big")
        with self.assertRaisesRegex(ValueError, "not a file"):
            image.framing("/nonexistent/input.png")


class StoredTest(unittest.TestCase):
    """Pixels as an image stores them, against what ``Image.pixels`` says."""

    def made(self, *, is_float: bool, width: int = 37, height: int = 23) -> bpy.types.Image:
        made = bpy.data.images.new("Stored", width, height, alpha=True, float_buffer=is_float)
        self.addCleanup(bpy.data.images.remove, made)
        values = np.random.default_rng(5).random(width * height * 4, dtype=np.float32)
        made.pixels.foreach_set(values)  # pyright: ignore[reportArgumentType] (takes any buffer)
        return made

    @staticmethod
    def said(source: bpy.types.Image) -> npt.NDArray[np.float32]:
        pixels: Any = source.pixels
        out = np.empty(len(pixels), dtype=np.float32)
        pixels.foreach_get(out)
        return out.reshape(source.size[1], source.size[0], 4)

    def test_read(self) -> None:
        for is_float in (False, True):
            with self.subTest(is_float=is_float):
                source = self.made(is_float=is_float)
                data, channels, stored_float = _agent.image_read(source, 5, 3, 11, 7)
                self.assertEqual((channels, stored_float), (4, is_float))
                part = np.frombuffer(data, dtype=np.float32 if is_float else np.uint8).reshape(7, 11, 4)
                levels = part if is_float else part * np.float32(1.0 / 255.0)
                np.testing.assert_array_equal(levels, self.said(source)[3:10, 5:16])
                np.testing.assert_array_equal(image.read(source, origin="BOTTOM"), self.said(source))
                np.testing.assert_array_equal(image.read(source, origin="TOP"), self.said(source)[::-1])

    def test_write(self) -> None:
        for is_float in (False, True):
            with self.subTest(is_float=is_float):
                source = self.made(is_float=is_float)
                wanted = self.said(source).copy()
                ones = np.ones((4, 6, 4), dtype=np.float32) if is_float else np.full((4, 6, 4), 255, dtype=np.uint8)
                _agent.image_write(source, 30, 18, 6, 4, ones)
                wanted[18:22, 30:36] = 1.0
                np.testing.assert_array_equal(self.said(source), wanted)
                self.assertTrue(source.is_dirty)

    def test_refuses(self) -> None:
        source = self.made(is_float=False)
        for x, y, width, height in ((-1, 0, 2, 2), (0, 0, 38, 2), (36, 0, 2, 2), (0, 22, 1, 2), (0, 0, 0, 1)):
            with self.subTest(x=x, y=y, width=width, height=height), self.assertRaises(ValueError):
                _agent.image_read(source, x, y, width, height)
        with self.assertRaises(ValueError):
            _agent.image_write(source, 0, 0, 2, 2, np.zeros(15, dtype=np.uint8))
        with self.assertRaises((TypeError, ValueError)):
            _agent.image_write(source, 0, 0, 2, 2, np.zeros(16, dtype=np.float32))
        with self.assertRaises(TypeError):
            _agent.image_read(bpy.context.scene, 0, 0, 1, 1)

    def test_hash(self) -> None:
        source = self.made(is_float=False)
        first = _agent.image_hash(source)
        self.assertEqual(first, _agent.image_hash(source))
        self.assertEqual(first, _agent.image_hash(self.made(is_float=False)))
        self.assertNotEqual(first, _agent.image_hash(self.made(is_float=False, width=23, height=37)))
        old = np.frombuffer(_agent.image_read(source, 9, 9, 1, 1)[0], dtype=np.uint8)
        _agent.image_write(source, 9, 9, 1, 1, old ^ 1)
        self.assertNotEqual(first, _agent.image_hash(source))
        _agent.image_write(source, 9, 9, 1, 1, old)
        self.assertEqual(first, _agent.image_hash(source))


class PngTest(unittest.TestCase):
    """A PNG written in bands is the picture, whatever its size, channels, depth and content."""

    def back(self, pixels: npt.NDArray[np.float32], bit_depth: int) -> npt.NDArray[np.float32]:
        with tempfile.TemporaryDirectory() as folder:
            return image.read(write_png(Path(folder) / "out.png", pixels, bit_depth=bit_depth), origin="BOTTOM")

    def test_bands(self) -> None:
        across, up = np.meshgrid(np.linspace(0.0, 1.0, 700, dtype=np.float32), np.linspace(0.0, 1.0, 1100, dtype=np.float32))
        pictures = {
            "smooth": np.stack([across, up, across * up], axis=-1),
            "noise": np.random.default_rng(1).random((1100, 700, 3), dtype=np.float32),
            "flat": np.full((1100, 700, 3), 0.25, dtype=np.float32),
        }
        for name, pixels in pictures.items():
            for bit_depth, whole in ((8, 255), (16, 65535)):
                with self.subTest(picture=name, bit_depth=bit_depth):
                    found = self.back(pixels, bit_depth)
                    self.assertEqual(found.shape, (1100, 700, 4))
                    self.assertLessEqual(float(np.abs(found[..., :3] - pixels).max()), 0.5 / whole + 1e-6)

    def test_channels(self) -> None:
        for channels in (1, 3, 4):
            for shape in ((1, 1), (1, 300), (300, 1), (65, 130)):
                with self.subTest(channels=channels, shape=shape):
                    pixels = np.random.default_rng(channels).random((*shape, channels), dtype=np.float32)
                    if channels == 4:
                        pixels[..., 3] = 1.0
                    found = self.back(pixels, 8)[..., :min(channels, 3)]
                    self.assertLessEqual(float(np.abs(found - pixels[..., :3]).max()), 0.5 / 255 + 1e-6)

    def test_the_old_file_stays_when_it_fails(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out.png"
            write_png(path, np.zeros((4, 4)))
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "finite"):
                write_png(path, np.array([[0.0, np.nan]]))
            self.assertEqual(path.read_bytes(), before)
