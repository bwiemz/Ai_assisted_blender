# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""``agent.image.framing``: is an image framed for image-to-3D, before any paid call."""

import tempfile
import unittest
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from agent import image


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
