# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""``_agent.cloud_light``: a cloud with a body, and the light in it."""

import sys
import unittest
from typing import Any

import _agent
import numpy as np
import numpy.typing as npt
from agent.hand import _cloud

F32 = npt.NDArray[np.float32]
WIDE, TALL, HALF = 360, 200, 60.0


def cloud(sun: tuple[float, float, float] = (0.6, 0.6, 0.5), *, each: int = 4, middle: float = 0.5 * TALL, **told: Any) -> tuple[F32, F32, F32]:
    """A cloud on a level line across a picture: how much it covers, how much sun and how much sky it has."""
    x, y = np.meshgrid(np.arange(WIDE // each + 2) * each, np.arange(TALL // each + 2) * each)
    places = np.stack([(x - 30.0) / HALF, (y - middle) / HALF, np.full(x.shape, HALF)], axis=-1).astype(np.float32)
    suns = np.broadcast_to(np.array(sun, dtype=np.float32), places.shape)
    given: dict[str, Any] = {"span": (WIDE - 60.0) / HALF, "seed": 3, **told}
    data = _agent.cloud_light(WIDE, TALL, each, places, np.ascontiguousarray(suns), **given)
    values = np.frombuffer(data, dtype=np.float32).reshape(TALL, WIDE, 3)
    return values[..., 0], values[..., 1], values[..., 2]


class CloudLight(unittest.TestCase):
    def test_it_lies_along_its_line(self) -> None:
        for seed in range(6):
            with self.subTest(seed=seed):
                values = cloud(seed=seed, much=0.8)
                for each in values:
                    self.assertTrue(np.isfinite(each).all())
                    self.assertGreaterEqual(float(each.min()), 0.0)
                    self.assertLessEqual(float(each.max()), 1.0)
                rows, columns = np.nonzero(values[0] > 0.0)
                self.assertGreater(len(rows), 0.1 * WIDE * TALL)
                # Nothing is cut off straight where the picture of it ends.
                self.assertLessEqual(float(np.abs(rows - 0.5 * TALL).max()), 1.5 * HALF + 1.0)
                self.assertGreater(int(columns.min()), 0)
                self.assertLess(int(columns.max()), WIDE - 1)

    def test_the_same_again_and_another_with_another_seed(self) -> None:
        first = cloud()
        for a, b in zip(first, cloud(), strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(float(np.abs(first[0] - cloud(seed=4)[0]).mean()), 0.05)
        # The net the light is found on is no more than that: the cloud is the same on a finer one.
        self.assertLess(float(np.abs(first[0] - cloud(each=2)[0]).mean()), 0.002)

    def test_it_is_bright_on_the_side_of_the_sun(self) -> None:
        for sun, left, above in (((1.0, 0.0, 0.05), False, None), ((-1.0, 0.0, 0.05), True, None), ((0.0, 1.0, 0.05), None, True),
                                 ((0.0, -1.0, 0.05), None, False)):
            with self.subTest(sun=sun):
                cover, lit, _sky = cloud(sun, much=0.8, flat=0.0)
                rows, columns = np.nonzero(cover > 0.5)
                bright = lit[rows, columns] > np.percentile(lit[rows, columns], 75)
                if left is not None:
                    # Lumps throw shade on those behind them: more of the light is on their side towards it, all along the cloud.
                    self.assertEqual(float(columns[bright].mean()) < float(columns[~bright].mean()), left)
                else:
                    self.assertEqual(float(rows[bright].mean()) < float(rows[~bright].mean()), above)

    def test_from_the_front_it_is_all_lit_and_from_behind_it_has_a_dark_body(self) -> None:
        light = []
        for before in (1.0, -1.0):
            cover, lit, _sky = cloud((0.0, 0.0, before), much=0.8)
            light.append(float(lit[cover > 0.9].mean()))
        self.assertGreater(light[0], light[1] + 0.3)

    def test_what_it_is_told_changes_it(self) -> None:
        shares = [float(cloud(much=much)[0].mean()) for much in (0.2, 0.6, 1.0)]
        self.assertLess(shares[0], shares[1])
        self.assertLess(shares[1], shares[2])

        def rough(cover: F32) -> float:
            """How long its outline is for what it covers."""
            inside = cover > 0.5
            return float((inside[1:] != inside[:-1]).sum() + (inside[:, 1:] != inside[:, :-1]).sum()) / float(np.sqrt(inside.sum()))

        seeds = range(4)
        self.assertGreater(np.mean([rough(cloud(crisp=1.0, seed=k)[0]) for k in seeds]), np.mean([rough(cloud(crisp=0.0, seed=k)[0]) for k in seeds]))
        self.assertGreater(np.mean([rough(cloud(size=4.0, seed=k)[0]) for k in seeds]), np.mean([rough(cloud(size=1.0, seed=k)[0]) for k in seeds]))
        # A foot that is cut off reaches less far down.
        self.assertLess(np.mean([np.nonzero(cloud(flat=1.0, seed=k)[0] > 0.5)[0].max() for k in seeds]),
                        np.mean([np.nonzero(cloud(flat=0.0, seed=k)[0] > 0.5)[0].max() for k in seeds]))

    def test_the_sun_is_gathered_on_its_side(self) -> None:
        """Where it found a gap deep in the shade there was a bright stain, and a large cloud was spotted all over."""
        def about(values: F32, far: int) -> F32:
            """The mean of all within ``far`` of each, without those so near the edge that some are missing."""
            total = np.pad(np.cumsum(np.cumsum(values, axis=0, dtype=np.float64), axis=1), ((1, 0), (1, 0)))
            wide = 2 * far + 1
            return ((total[wide:, wide:] - total[:-wide, wide:] - total[wide:, :-wide] + total[:-wide, :-wide]) / wide ** 2).astype(np.float32)

        stains = []
        for seed in range(8):
            for across in (0.7, -0.7):
                cover, lit, _sky = cloud((across, 0.7, 0.1), much=0.9, seed=seed)
                within = about(cover, 12)
                deep = within > 0.9
                stains.append(float((lit[12:-12, 12:-12] > about(lit * cover, 12) / np.maximum(within, 1e-3) + 0.15)[deep].mean()))
        self.assertLess(float(np.mean(stains)), 0.05, stains)

    def test_light_that_begins_at_no_edge_is_taken_back(self) -> None:
        """A patch of light alone in the shade is a stain, with all of its half-light; the lit side, and a patch that reaches the edge, stay."""
        y, x = np.mgrid[0:400, 0:600].astype(np.float32)
        cover = (np.hypot((x - 300.0) / 280.0, (y - 200.0) / 180.0) < 1.0).astype(np.float32)
        side = np.clip((x - 440.0) / 60.0, 0.0, 1.0)
        alone, reaching = (np.clip(1.3 - np.hypot(x - at[0], y - at[1]) / 40.0, 0.0, 1.0) for at in ((220.0, 220.0), (300.0, 30.0)))
        found = _cloud._islands(np.maximum(np.maximum(side, alone), reaching).astype(np.float32), cover, 4, (600, 400))
        self.assertEqual(found.shape, cover.shape)
        self.assertGreater(float(found[alone > 0.15].min()), 0.6)
        self.assertLess(float(found[(side > 0.15) & (cover > 0.5)].max()), 0.01)
        self.assertLess(float(found[reaching > 0.15].max()), 0.01)
        self.assertEqual(float(_cloud._islands(np.zeros_like(cover), cover, 4, (600, 400)).max()), 0.0)

    def test_no_dots_stand_out_of_its_light(self) -> None:
        """Each texel begins its look elsewhere. Where one met a lump that the next one had strode over, there were lines of dots."""
        for seed in range(4):
            with self.subTest(seed=seed):
                cover, lit, _sky = cloud((0.3, 0.9, 0.05), much=1.0, crisp=0.0, size=0.8, seed=seed)
                full = cover > 0.98
                thick = full[1:-1, 1:-1] & full[1:-1, :-2] & full[1:-1, 2:] & full[:-2, 1:-1] & full[2:, 1:-1]
                around = np.stack([lit[1:-1, :-2], lit[1:-1, 2:], lit[:-2, 1:-1], lit[2:, 1:-1]])[:, thick]
                here = lit[1:-1, 1:-1][thick]
                self.assertGreater(len(here), 1000)
                self.assertEqual(int(((here > around.max(axis=0) + 0.05) | (here < around.min(axis=0) - 0.05)).sum()), 0)

    def test_what_makes_no_sense_is_refused(self) -> None:
        good = np.ones((18, 18, 3), dtype=np.float32)
        given: dict[str, Any] = {"each": 4, "places": good, "suns": 0.5 * good, "span": 1.0}
        self.assertEqual(len(_agent.cloud_light(64, 64, **given)), 64 * 64 * 3 * 4)
        for wrong, word in (({"much": 2.0}, "much"), ({"soft": 0.0}, "soft"), ({"span": float("nan")}, "span"), ({"size": -1.0}, "size"),
                            ({"crisp": -0.1}, "crisp"), ({"each": 0}, "each")):
            asked: dict[str, Any] = {**given, **wrong}
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, word):
                _ = _agent.cloud_light(64, 64, **asked)
        for places, suns, word in ((good[:-1], good * 0.5, "places"), (good, good[:-1], "suns"), (good * np.nan, good * 0.5, "places"),
                                   (good * (1, 1, 0), good * 0.5, "places"), (good, good * 3, "suns")):
            with self.subTest(word=word), self.assertRaisesRegex((ValueError, TypeError), word):
                _ = _agent.cloud_light(64, 64, 4, np.ascontiguousarray(places, dtype=np.float32), np.ascontiguousarray(suns, dtype=np.float32), span=1.0)


if __name__ == "__main__":
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
