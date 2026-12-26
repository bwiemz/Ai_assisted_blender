# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Tiling 2D texture kernels and noise in space: ``_agent.noise_at``, ``_agent.tex_noise``, ``tex_tile_sample``, ``tex_flood_fill``,
``tex_slope_blur`` and ``tex_distance``."""

import itertools
import math
import unittest
from typing import Any

import _agent
import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
KINDS = ("PERLIN", "CELLS_F1", "CELLS_F2", "CELLS_F2F1", "CELL_ID")


def image(data: bytes, width: int, height: int, channels: int = 1) -> F32:
    shape = (height, width) if channels == 1 else (height, width, channels)
    return np.frombuffer(data, dtype=np.float32).reshape(shape)


def noise(width: int, height: int, **kwargs: Any) -> F32:
    return image(_agent.tex_noise(width, height, **kwargs), width, height)


def disc(size: int, radius: float = 0.4) -> F32:
    ys, xs = np.mgrid[0:size, 0:size]
    centre = (size - 1) / 2.0
    return (np.hypot(xs - centre, ys - centre) <= radius * size).astype(np.float32)


def islands(mask: F32, **kwargs: Any) -> dict[str, Any]:
    height, width = mask.shape
    result = _agent.tex_flood_fill(np.ascontiguousarray(mask, dtype=np.float32), width, height, **kwargs)
    result["ids"] = np.frombuffer(result["ids"], dtype=np.int32).reshape(height, width)
    result["random"] = image(result["random"], width, height)
    result["bbox_uv"] = image(result["bbox_uv"], width, height, 2)
    result["size"] = image(result["size"], width, height)
    return result


def wrapped_distance(mask: F32) -> F32:
    """Brute force: each pixel's distance to the nearest mask pixel over the tile's copies."""
    height, width = mask.shape
    seeds = np.argwhere(mask > 0.5)
    ys, xs = np.mgrid[0:height, 0:width]
    best = np.full((height, width), np.inf)
    for sy, sx in seeds:
        dx = np.abs(xs - sx)
        dy = np.abs(ys - sy)
        dx = np.minimum(dx, width - dx)
        dy = np.minimum(dy, height - dy)
        best = np.minimum(best, np.hypot(dx, dy))
    return best.astype(np.float32)


class NoiseAt(unittest.TestCase):
    """``_agent.noise_at``: noise at any places of space."""

    def at(self, points: Any, seed: int = 0) -> Any:
        return np.frombuffer(_agent.noise_at(np.ascontiguousarray(points, dtype=np.float64), seed))

    def test_it_is_smooth_and_between_0_and_1(self) -> None:
        points = np.random.default_rng(1).uniform(-50.0, 50.0, (200_000, 3))
        values = self.at(points)
        self.assertEqual(values.shape, (200_000,))
        self.assertGreaterEqual(float(values.min()), 0.0)
        self.assertLessEqual(float(values.max()), 1.0)
        self.assertGreater(float(values.std()), 0.1)
        near = self.at(points + 1e-4)
        self.assertLess(float(np.abs(near - values).max()), 1e-3)

    def test_the_same_again_and_another_with_another_seed(self) -> None:
        points = np.random.default_rng(2).uniform(-1e6, 1e6, (5000, 3))
        np.testing.assert_array_equal(self.at(points, 7), self.at(points, 7))
        self.assertLess(abs(float(np.corrcoef(self.at(points, 7), self.at(points, 8))[0, 1])), 0.1)
        # A place has its value whatever is asked with it.
        np.testing.assert_array_equal(self.at(points[4000:], 7), self.at(points, 7)[4000:])

    def test_what_is_no_place_is_refused(self) -> None:
        self.assertEqual(len(self.at(np.empty((0, 3)))), 0)
        for wrong in (np.full((2, 3), np.nan), np.full((2, 3), 1e13)):
            with self.assertRaises(ValueError):
                _ = self.at(wrong)
        with self.assertRaises((ValueError, TypeError)):
            _ = _agent.noise_at(np.zeros(4), 0)


class NoiseTest(unittest.TestCase):
    def test_noise_is_periodic(self) -> None:
        for kind in KINDS:
            with self.subTest(kind=kind):
                a = noise(256, 256, kind=kind, scale=8, octaves=3, seed=4)
                self.assertTrue(np.isfinite(a).all())
                np.testing.assert_array_equal(a, noise(256, 256, kind=kind, scale=8, octaves=3, seed=4))
                self.assertGreater(float(np.abs(a - noise(256, 256, kind=kind, scale=8, octaves=3, seed=5)).mean()),
                                   0.01)
                # The tile's edge lies on a lattice line of every octave, so compare it with the
                # interior lines that do too (every 256 / 8 pixels): cell ids change across all of
                # them, smooth noise across none. One line is a small sample of a few cells, so
                # average over seeds.
                lines = range(32, 256, 32)
                seam: list[float] = []
                inner: list[float] = []
                for seed in range(16):
                    b = noise(256, 256, kind=kind, scale=8, octaves=3, seed=seed)
                    seam += [float(np.abs(b[:, 0] - b[:, -1]).mean()), float(np.abs(b[0] - b[-1]).mean())]
                    inner += [float(np.abs(b[:, k] - b[:, k - 1]).mean()) for k in lines]
                    inner += [float(np.abs(b[k] - b[k - 1]).mean()) for k in lines]
                self.assertLessEqual(float(np.mean(seam)), 1.25 * float(np.mean(inner)))

    def test_offset_rolls_the_tile(self) -> None:
        for kind in KINDS:
            with self.subTest(kind=kind):
                base = noise(128, 64, kind=kind, scale=4, octaves=2, seed=1)
                shifted = noise(128, 64, kind=kind, scale=4, octaves=2, seed=1, offset=(0.5, 0.25))
                rolled = np.roll(base, (-16, -64), axis=(0, 1))
                close = np.abs(shifted - rolled) < 1e-4
                # A cell id can flip where a pixel lands exactly on a cell border; nothing else may.
                self.assertGreaterEqual(float(close.mean()), 0.999 if kind == "CELL_ID" else 1.0)

    def test_perlin_range(self) -> None:
        a = noise(256, 256, kind="PERLIN", scale=16, octaves=1)
        self.assertGreaterEqual(float(a.min()), 0.0)
        self.assertLessEqual(float(a.max()), 1.0)
        self.assertAlmostEqual(float(a.mean()), 0.5, delta=0.05)
        ids = noise(64, 64, kind="CELL_ID", scale=4)
        self.assertLessEqual(len(np.unique(ids)), 16, "one value per cell")


class TileSamplerTest(unittest.TestCase):
    def sample(self, size: int = 256, **kwargs: Any) -> F32:
        pattern = disc(32)
        return image(_agent.tex_tile_sample(size, size, pattern, 32, 32, **kwargs), size, size)

    def test_tile_sampler_count_and_wrap(self) -> None:
        plain = self.sample(x_count=4, y_count=4)
        found = islands(plain)
        self.assertEqual(found["count"], 16)
        sizes = np.unique(np.round(found["size"][plain > 0.5], 6))
        self.assertEqual(len(sizes), 1, "16 equal blobs")
        # Half a cell over: every blob in the first column straddles the left/right edge.
        moved = self.sample(x_count=4, y_count=4, offset=(0.125, 0.0))
        self.assertGreater(float(moved[:, 0].max()), 0.5)
        self.assertGreater(float(moved[:, -1].max()), 0.5)
        self.assertEqual(islands(moved)["count"], 16)
        np.testing.assert_allclose(moved, np.roll(plain, -32, axis=1), atol=1e-5)
        dropped = islands(self.sample(x_count=16, y_count=16, scale=0.8, mask_probability=0.5, seed=3))
        self.assertGreater(dropped["count"], 256 * 0.35)
        self.assertLess(dropped["count"], 256 * 0.65)

    def test_randomness_and_blends(self) -> None:
        jittered = self.sample(x_count=8, y_count=8, scale=0.7, scale_random=0.5, rotation_random=math.pi,
                               position_random=0.2, luminance_random=0.5, seed=9)
        self.assertGreater(len(np.unique(np.round(jittered[jittered > 0], 3))), 2, "luminances vary")
        added = self.sample(x_count=4, y_count=4, scale=2.0, blend="ADD")
        self.assertAlmostEqual(float(added.max()), 4.0, delta=0.01, msg="stamps twice the cell overlap four deep")
        maxed = self.sample(x_count=4, y_count=4, scale=2.0, blend="MAX")
        self.assertAlmostEqual(float(maxed.max()), 1.0, places=5)
        bricks = self.sample(x_count=4, y_count=4, row_offset=0.5)
        np.testing.assert_allclose(bricks[64:128], np.roll(self.sample(x_count=4, y_count=4)[64:128], 32, axis=1),
                                   atol=1e-5, err_msg="odd rows shift half a cell")

    def test_stamps_bigger_than_the_tile_and_far_offsets(self) -> None:
        # One stamp three tiles wide wraps onto itself; the same pixels in every run.
        big = self.sample(size=64, x_count=1, y_count=1, scale=3.0, blend="ADD")
        np.testing.assert_array_equal(big, self.sample(size=64, x_count=1, y_count=1, scale=3.0, blend="ADD"))
        self.assertGreater(float(big.max()), 1.5, "it overlaps itself")
        # Whole-tile shifts change nothing, however far (the centre is wrapped before any int cast).
        plain = self.sample(x_count=4, y_count=4)
        far: list[dict[str, Any]] = [{"row_offset": 1e6}, {"offset": (1e6, -1e6)}, {"row_offset": -4e5}]
        for kwargs in far:
            with self.subTest(**kwargs):
                np.testing.assert_allclose(self.sample(x_count=4, y_count=4, **kwargs), plain, atol=1e-4)
        with self.assertRaises(ValueError):
            _ = self.sample(x_count=4, y_count=4, offset=(2e6, 0.0))
        # Work past the cap is refused up front, not ground through: one stamp 16 tiles across an
        # 8192 image would visit about 3e10 pixels.
        with self.assertRaisesRegex(ValueError, "2\\^32"):
            _ = self.sample(size=8192, x_count=1, y_count=1, scale=16.0)


class FloodFillTest(unittest.TestCase):
    def test_flood_fill_wraps(self) -> None:
        mask = np.zeros((64, 64), dtype=np.float32)
        mask[:4, :4] = mask[:4, -4:] = mask[-4:, :4] = mask[-4:, -4:] = 1.0  # one square cut by both edges
        mask[20:30, 20:24] = 1.0
        mask[40:44, 40:50] = 1.0
        found = islands(mask, seed=2)
        self.assertEqual(found["count"], 3)
        ids = found["ids"]
        self.assertEqual({int(ids[0, 0]), int(ids[63, 63]), int(ids[0, 63]), int(ids[63, 0])}, {0})
        self.assertTrue((ids[mask < 0.5] == -1).all())
        # The corner island's box is 8 x 8, continuous across the edges.
        uv = found["bbox_uv"]
        self.assertAlmostEqual(float(uv[0, -4, 0]), 0.5 / 8.0, places=6)
        self.assertAlmostEqual(float(uv[0, 3, 0]), 7.5 / 8.0, places=6)
        self.assertAlmostEqual(float(found["size"][0, 0]), 64.0 / 4096.0, places=7)
        again = islands(mask, seed=2)
        np.testing.assert_array_equal(again["ids"], ids)
        np.testing.assert_array_equal(again["random"], found["random"])
        other = islands(mask, seed=3)
        self.assertFalse(np.array_equal(other["random"], found["random"]))
        # Rolling the mask with a matching domain offset keeps each island's value, though the
        # islands are found in another order.
        rolled = islands(np.roll(mask, (-8, -16), axis=(0, 1)), seed=2, offset=(16 / 64, 8 / 64))
        np.testing.assert_array_equal(rolled["random"], np.roll(found["random"], (-8, -16), axis=(0, 1)))
        per_island = {int(i): float(found["random"][ids == i][0]) for i in range(3)}
        for i, value in per_island.items():
            self.assertTrue((found["random"][ids == i] == value).all(), "one random value per island")

    def test_islands_winding_round_the_tile_keep_their_values_when_shifted(self) -> None:
        size = 64
        stripes = np.zeros((size, size), dtype=np.float32)
        stripes[10:14] = 1.0  # winds round along x only
        stripes[40:42, :] = 1.0
        stripes[30:50, 20:24] = 1.0  # joins the second stripe: still winds along x
        mortar = np.ones((size, size), dtype=np.float32)
        mortar[np.arange(size) % 16 > 2] = 0.0  # rows of bricks...
        mortar[:, np.arange(size) % 16 <= 2] = 1.0  # ...and joints: one island winding both ways
        diagonal = (((np.arange(size)[:, None] + np.arange(size)[None, :]) % 32) < 4).astype(np.float32)
        for name, mask in (("stripes", stripes), ("mortar", mortar), ("diagonal", diagonal)):
            with self.subTest(mask=name):
                found = islands(mask, seed=5)
                inside = found["ids"] >= 0
                self.assertTrue(((found["bbox_uv"][inside] > 0.0) & (found["bbox_uv"][inside] < 1.0)).all())
                self.assertEqual(len(np.unique(found["random"][inside])), found["count"], "one value per island")
                for dy, dx in ((0, 7), (13, 0), (21, 37)):
                    rolled = islands(np.roll(mask, (-dy, -dx), axis=(0, 1)), seed=5, offset=(dx / size, dy / size))
                    for key in ("random", "bbox_uv", "size"):
                        np.testing.assert_array_equal(rolled[key], np.roll(found[key], (-dy, -dx), axis=(0, 1)),
                                                      err_msg=f"{key} after a ({dx}, {dy}) shift")
        # Along a winding axis the box is the whole tile from its own edge: u is the pixel's place.
        found = islands(stripes)
        np.testing.assert_allclose(found["bbox_uv"][11, :, 0], (np.arange(size) + 0.5) / size, atol=1e-6)
        np.testing.assert_allclose(found["bbox_uv"][10:14, 5, 1], (np.arange(4) + 0.5) / 4, atol=1e-6)

    def test_diagonal_joins_corners(self) -> None:
        mask = np.eye(16, dtype=np.float32)
        self.assertEqual(islands(mask)["count"], 16)
        self.assertEqual(islands(mask, diagonal=True)["count"], 1, "and the diagonal wraps round to itself")


class SlopeBlurTest(unittest.TestCase):
    def test_slope_blur_moves_along_gradient(self) -> None:
        size = 128
        xs = np.arange(size, dtype=np.float32)
        slope = np.tile(np.sin(2.0 * np.pi * xs / size), (size, 1)).astype(np.float32)
        line = np.zeros((size, size), dtype=np.float32)
        line[:, 16] = 1.0  # where the slope rises towards +x
        for intensity, lit, dark in ((0.01, 12, 20), (-0.01, 20, 12)):
            with self.subTest(intensity=intensity):
                out = image(_agent.tex_slope_blur(line, slope, size, size, intensity=intensity, samples=16, mode="MAX"),
                            size, size)
                self.assertGreater(float(out[:, lit].min()), 0.5, "streaked downhill (uphill if negative)")
                self.assertEqual(float(out[:, dark].max()), 0.0)
        flat = np.zeros_like(slope)
        np.testing.assert_allclose(image(_agent.tex_slope_blur(line, flat, size, size, intensity=0.5), size, size),
                                   line, atol=1e-6, err_msg="no slope, no change")
        # Displacements far past the tile (a cliff in the slope at the largest intensity) are
        # bounded rather than overflowing the sample coordinates.
        cliff = np.zeros_like(slope)
        cliff[:, size // 2:] = 1e30
        out = image(_agent.tex_slope_blur(line, cliff, size, size, intensity=1e3, samples=4), size, size)
        self.assertTrue(np.isfinite(out).all())

    def test_channels_and_modes(self) -> None:
        size = 32
        rng = np.random.default_rng(0)
        gray = rng.random((size, size), dtype=np.float32)
        slope = rng.random((size, size), dtype=np.float32)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        for mode in ("BLUR", "MIN", "MAX"):
            with self.subTest(mode=mode):
                one = image(_agent.tex_slope_blur(gray, slope, size, size, intensity=0.002, mode=mode), size, size)
                three = image(_agent.tex_slope_blur(rgb, slope, size, size, intensity=0.002, mode=mode), size, size, 3)
                for c in range(3):
                    np.testing.assert_allclose(three[:, :, c], one, atol=1e-6)
        low = image(_agent.tex_slope_blur(gray, slope, size, size, intensity=0.002, mode="MIN"), size, size)
        high = image(_agent.tex_slope_blur(gray, slope, size, size, intensity=0.002, mode="MAX"), size, size)
        self.assertTrue((low <= gray + 1e-6).all() and (high >= gray - 1e-6).all())


class DistanceTest(unittest.TestCase):
    def test_distance_wraps(self) -> None:
        mask = np.zeros((48, 64), dtype=np.float32)
        mask[0, 0] = 1.0
        out = image(_agent.tex_distance(mask, 64, 48), 64, 48)
        self.assertAlmostEqual(float(out[47, 63]), math.sqrt(2.0), places=5)
        self.assertAlmostEqual(float(out[24, 32]), math.hypot(24, 32), places=4)
        rng = np.random.default_rng(1)
        sparse = (rng.random((48, 64)) > 0.995).astype(np.float32)
        np.testing.assert_allclose(image(_agent.tex_distance(sparse, 64, 48), 64, 48), wrapped_distance(sparse),
                                   atol=1e-3)
        capped = image(_agent.tex_distance(sparse, 64, 48, max_distance=3.0), 64, 48)
        np.testing.assert_allclose(capped, np.minimum(wrapped_distance(sparse), 3.0), atol=1e-3)

    def test_empty_mask_gets_the_limit(self) -> None:
        empty = np.zeros((16, 32), dtype=np.float32)
        np.testing.assert_allclose(image(_agent.tex_distance(empty, 32, 16), 32, 16), math.hypot(8, 16), atol=1e-4)
        np.testing.assert_allclose(image(_agent.tex_distance(empty, 32, 16, max_distance=5.0), 32, 16), 5.0)


class BadInputTest(unittest.TestCase):
    def test_bad_sizes(self) -> None:
        mask = np.zeros(16, dtype=np.float32)
        pattern = np.ones(4, dtype=np.float32)
        calls: list[tuple[str, Any]] = [
            ("width and height", lambda: _agent.tex_noise(0, 4)),
            ("width and height", lambda: _agent.tex_noise(4, 20000)),
            ("more than", lambda: _agent.tex_noise(16384, 8192)),
            ("kind.*PERLIN", lambda: _agent.tex_noise(4, 4, kind="perlin")),
            ("scale", lambda: _agent.tex_noise(4, 4, scale=0)),
            ("octaves", lambda: _agent.tex_noise(4, 4, octaves=13)),
            ("roughness", lambda: _agent.tex_noise(4, 4, roughness=math.nan)),
            ("offset", lambda: _agent.tex_noise(4, 4, offset=(0.0,))),
            ("mask: expected 16", lambda: _agent.tex_flood_fill(np.zeros(15, dtype=np.float32), 4, 4)),
            ("mask: expected 16", lambda: _agent.tex_distance(np.zeros(17, dtype=np.float32), 4, 4)),
            ("max_distance", lambda: _agent.tex_distance(mask, 4, 4, max_distance=-1.0)),
            ("pattern: expected 6", lambda: _agent.tex_tile_sample(4, 4, pattern, 2, 3)),
            ("x_count", lambda: _agent.tex_tile_sample(4, 4, pattern, 2, 2, x_count=0)),
            ("blend.*ALPHA", lambda: _agent.tex_tile_sample(4, 4, pattern, 2, 2, blend="OVER")),
            ("mask_probability", lambda: _agent.tex_tile_sample(4, 4, pattern, 2, 2, mask_probability=2.0)),
            ("image: expected", lambda: _agent.tex_slope_blur(np.zeros(80, dtype=np.float32), mask, 4, 4)),
            ("slope: expected 16", lambda: _agent.tex_slope_blur(mask, np.zeros(8, dtype=np.float32), 4, 4)),
            ("samples", lambda: _agent.tex_slope_blur(mask, mask, 4, 4, samples=0)),
            ("mode.*BLUR", lambda: _agent.tex_slope_blur(mask, mask, 4, 4, mode="AVERAGE")),
        ]
        for needle, call in calls:
            with self.subTest(needle=needle), self.assertRaisesRegex(ValueError, needle):
                call()
        with self.assertRaises(TypeError):
            _agent.tex_flood_fill(mask.astype(np.float64), 4, 4)

    def test_one_pixel_images(self) -> None:
        for w, h in itertools.product((1, 3), (1, 2)):
            with self.subTest(size=(w, h)):
                self.assertEqual(len(noise(w, h, kind="CELLS_F1")), h)
                one = np.ones(w * h, dtype=np.float32)
                self.assertEqual(islands(one.reshape(h, w))["count"], 1)
                np.testing.assert_array_equal(image(_agent.tex_distance(one, w, h), w, h), 0.0)



class MaskFillHolesTest(unittest.TestCase):
    @staticmethod
    def filled(mask: np.ndarray) -> np.ndarray:
        height, width = mask.shape
        return np.frombuffer(_agent.mask_fill_holes(np.ascontiguousarray(mask), width, height), np.bool_).reshape(mask.shape)

    def test_fills_what_the_border_does_not_reach(self) -> None:
        rows = ("#########", "#...#...#", "#.#.#.#..", "#...#...#", "#########")
        mask = np.array([[c == "#" for c in row] for row in rows])
        expected = np.ones_like(mask)
        expected[1:4, 5:8] = mask[1:4, 5:8]  # the right ring is open at its side
        expected[2, 8] = False
        np.testing.assert_array_equal(self.filled(mask), expected)
        diagonal = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.bool_)
        self.assertTrue(self.filled(diagonal)[1, 1])  # a corner is no way through

    def test_matches_a_flood_from_outside(self) -> None:
        rng = np.random.default_rng(3)
        for _trial in range(60):
            mask = rng.random(tuple(rng.integers(1, 30, 2))) < rng.choice([0.3, 0.5, 0.7])
            outside = np.pad(np.zeros_like(mask), 1, constant_values=True)
            free = np.pad(~mask, 1, constant_values=True)
            while True:  # one step at a time
                grown = outside.copy()
                grown[1:] |= outside[:-1]
                grown[:-1] |= outside[1:]
                grown[:, 1:] |= outside[:, :-1]
                grown[:, :-1] |= outside[:, 1:]
                grown &= free
                if np.array_equal(grown, outside):
                    break
                outside = grown
            np.testing.assert_array_equal(self.filled(mask), ~outside[1:-1, 1:-1])

    def test_refuses_bad_sizes(self) -> None:
        for width, height in ((0, 4), (4, 0), (5, 4), (-4, -4)):
            with self.assertRaises(ValueError):
                _ = _agent.mask_fill_holes(np.zeros(16, np.bool_), width, height)


if __name__ == "__main__":
    unittest.main()
