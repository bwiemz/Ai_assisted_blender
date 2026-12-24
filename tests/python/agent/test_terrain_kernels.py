# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Native terrain kernels: droplet hydraulic erosion, thermal erosion and D8 flow accumulation."""

import math
import time
import unittest

import _agent
import numpy as np
import numpy.typing as npt

Heights = npt.NDArray[np.float32]


def cone(size: int, *, slope: float = 0.5, noise: float = 0.25, seed: int = 1) -> Heights:
    """A cone peaking in the middle, ``slope`` metres down per cell, with a little noise."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    middle = (size - 1) / 2.0
    heights = slope * (middle - np.hypot(x - middle, y - middle))
    heights += np.random.default_rng(seed).uniform(-noise, noise, heights.shape)
    return np.ascontiguousarray(heights, dtype=np.float32)


def floats(raw: bytes, shape: tuple[int, ...]) -> Heights:
    return np.frombuffer(raw, dtype=np.float32).reshape(shape)


def top_share(flow: npt.NDArray[np.float32]) -> float:
    """The share of all the flow that the busiest 5% of cells carry."""
    ordered = np.sort(flow.reshape(-1))[::-1]
    return float(ordered[:len(ordered) // 20].sum() / ordered.sum())


def steepest(heights: Heights, cell_size: float = 1.0) -> float:
    """The steepest slope (rise over run) between neighbouring cells, diagonals included."""
    worst = 0.0
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = heights[max(dy, 0):heights.shape[0], max(dx, 0):heights.shape[1] + min(dx, 0)]
        b = heights[:heights.shape[0] - dy, max(-dx, 0):heights.shape[1] - max(dx, 0)]
        run = cell_size * math.hypot(dx, dy)
        worst = max(worst, float(np.abs(a.astype(np.float64) - b).max()) / run)
    return worst


class HydraulicTest(unittest.TestCase):
    def test_hydraulic_conserves_mass(self) -> None:
        heights = cone(129)
        start = heights.copy()
        result = _agent.terrain_hydraulic(heights, 129, 129, droplets=20000, seed=3)
        erosion, deposition = floats(result["erosion"], (129, 129)), floats(result["deposition"], (129, 129))
        moved = float(erosion.sum(dtype=np.float64))
        self.assertGreater(moved, 10.0)
        lost = float(start.sum(dtype=np.float64) - heights.sum(dtype=np.float64))
        self.assertGreater(result["sediment_left"], 0.0, "droplets run off the cone's edges")
        self.assertLess(abs(lost - result["sediment_left"]), 1e-3 * moved)
        # The maps account for every change.
        np.testing.assert_allclose(heights - start, deposition - erosion, atol=1e-3)
        self.assertGreaterEqual(float(erosion.min()), 0.0)
        self.assertGreaterEqual(float(deposition.min()), 0.0)

    def test_hydraulic_carves_channels(self) -> None:
        """
        Water gathers into the gullies erosion cuts. Flow is measured the same way before and
        after: droplets that follow the slope closely (low inertia) and erode nothing, and D8.
        """
        size = 257

        def concentration(heights: Heights) -> tuple[float, float]:
            walk = _agent.terrain_hydraulic(heights.copy(), size, size, droplets=100000, erode=0.0, inertia=0.05,
                                            seed=99)
            walked = floats(walk["flow"], (size, size)).reshape(-1)
            routed = floats(_agent.terrain_flow(heights, size, size), (size, size)).reshape(-1)
            return top_share(walked), top_share(routed)

        before = cone(size)
        heights = before.copy()
        result = _agent.terrain_hydraulic(heights, size, size, seed=5)  # one droplet per cell
        walk_before, d8_before = concentration(before)
        walk_after, d8_after = concentration(heights)
        print(f"top 5% of cells carry {walk_before:.0%} -> {walk_after:.0%} of the walked flow, "
              f"{d8_before:.0%} -> {d8_after:.0%} of the D8 flow")
        self.assertGreater(walk_after, 0.3)
        self.assertGreater(walk_after, 1.8 * walk_before)
        self.assertGreater(d8_after, d8_before + 0.1)
        erosion = floats(result["erosion"], (size, size))
        self.assertGreater(float(erosion.sum()), 0.0)
        # Erosion is bounded by the steps droplets take: nothing leaves the original range.
        self.assertGreaterEqual(float(heights.min()), float(before.min()) - 1e-3)
        self.assertLessEqual(float(heights.max()), float(before.max()) + 1e-3)

    def test_stable_with_any_settings(self) -> None:
        for kwargs in ({"radius": 0}, {"radius": 1}, {"evaporate": 0.0, "max_steps": 256}, {"friction": 0.0},
                       {"capacity": 100.0, "erode": 1.0, "deposit": 1.0}, {"inertia": 0.99, "gravity": 100.0}):
            heights = cone(129)
            start = heights.copy()
            _ = _agent.terrain_hydraulic(heights, 129, 129, droplets=50000, seed=4,
                                         **kwargs)  # pyright: ignore[reportArgumentType]
            self.assertTrue(np.isfinite(heights).all(), str(kwargs))
            self.assertGreaterEqual(float(heights.min()), float(start.min()) - 1e-3, str(kwargs))
            self.assertLessEqual(float(heights.max()), float(start.max()) + 1e-3, str(kwargs))

    def test_scaling_heights_and_cells_together_scales_the_result(self) -> None:
        small = cone(65)
        large = small * 2.0
        a = _agent.terrain_hydraulic(small, 65, 65, droplets=3000, seed=2)
        b = _agent.terrain_hydraulic(large, 65, 65, cell_size=2.0, droplets=3000, seed=2)
        np.testing.assert_array_equal(large, small * 2.0)
        np.testing.assert_array_equal(floats(b["erosion"], (65, 65)), floats(a["erosion"], (65, 65)) * 2.0)
        self.assertAlmostEqual(b["sediment_left"], a["sediment_left"] * 2.0, places=3)

    def test_deterministic(self) -> None:
        # 300 x 300 with 30 steps is a 5 x 5 grid of tiles, run on several threads.
        runs = []
        for seed in (7, 7, 8):
            heights = cone(300, slope=0.3)
            result = _agent.terrain_hydraulic(heights, 300, 300, droplets=40000, max_steps=30, seed=seed)
            runs.append((heights, result["flow"]))
        np.testing.assert_array_equal(runs[0][0], runs[1][0])
        self.assertEqual(runs[0][1], runs[1][1])
        self.assertFalse(np.array_equal(runs[0][0], runs[2][0]))
        thermal = []
        for _ in range(2):
            heights = cone(200, slope=2.0)
            _ = _agent.terrain_thermal(heights, 200, 200, iterations=20)
            thermal.append(heights)
        np.testing.assert_array_equal(thermal[0], thermal[1])


class ThermalTest(unittest.TestCase):
    def test_thermal_limits_slope(self) -> None:
        heights = np.zeros((64, 64), dtype=np.float32)
        heights[24:40, 24:40] = 30.0  # a block with vertical walls
        start = heights.copy()
        talus_angle = 35.0
        result = _agent.terrain_thermal(heights, 64, 64, talus_angle=talus_angle, iterations=20000, strength=0.5)
        self.assertLess(result["iterations"], 20000, "settles before the limit")
        self.assertLessEqual(steepest(heights), math.tan(math.radians(talus_angle + 1.0)))
        self.assertAlmostEqual(float(heights.sum(dtype=np.float64)), float(start.sum(dtype=np.float64)), delta=0.05)
        talus = floats(result["talus"], (64, 64))
        self.assertGreater(float(talus[20:44, 20:44].sum()), 100.0, "scree piles round the block's foot")
        self.assertEqual(float(talus[:4, :4].max()), 0.0, "far from the block nothing moves")
        self.assertGreater(result["moved"], 0.0)

    def test_settles_high_up(self) -> None:
        # The same block on a plateau 2000 m up: float32 heights there are 0.0001 m apart, too
        # coarse for a fixed settling tolerance, and the run must still end once settled.
        heights = np.full((64, 64), 2000.0, dtype=np.float32)
        heights[24:40, 24:40] += 30.0
        result = _agent.terrain_thermal(heights, 64, 64, talus_angle=35.0, iterations=50000, strength=0.5)
        self.assertLess(result["iterations"], 50000)
        self.assertLessEqual(steepest(heights), math.tan(math.radians(36.0)))

    def test_cell_size_sets_the_slope(self) -> None:
        # The same 1 m step is a 45 degree slope at 1 m cells and a gentle one at 10 m cells.
        for cell_size, moves in ((1.0, True), (10.0, False)):
            heights = np.zeros((16, 16), dtype=np.float32)
            heights[:, 8:] = 1.0
            result = _agent.terrain_thermal(heights, 16, 16, cell_size=cell_size, talus_angle=30.0)
            self.assertEqual(result["moved"] > 0.0, moves, f"cell size {cell_size}")


class FlowTest(unittest.TestCase):
    def test_flow_on_ramp(self) -> None:
        width, height = 40, 30
        x = np.arange(width, dtype=np.float32)
        heights = np.ascontiguousarray(np.broadcast_to((width - 1 - x) * 0.1, (height, width)), dtype=np.float32)
        heights[15, 20] -= 2.0  # a pit: filled before routing, so it does not swallow the water
        area = floats(_agent.terrain_flow(heights, width, height), (height, width))
        self.assertAlmostEqual(float(area[:, -1].sum()), width * height, delta=1e-3)
        for row in (*range(10), *range(21, 30)):
            np.testing.assert_array_equal(area[row], x + 1.0, err_msg=f"row {row}")
        self.assertGreaterEqual(float(area[15, 20]), 21.0, "the pit passes its water on")
        scaled = floats(_agent.terrain_flow(heights, width, height, cell_size=2.0), (height, width))
        np.testing.assert_allclose(scaled, area * 4.0)

    def test_flow_gathers_into_valleys(self) -> None:
        # Two slopes meeting in a valley along x = 20 that falls toward y = 0.
        y, x = np.mgrid[0:40, 0:41].astype(np.float32)
        heights = np.ascontiguousarray(np.abs(x - 20.0) * 0.5 + y * 0.1, dtype=np.float32)
        area = floats(_agent.terrain_flow(heights, 41, 40), (40, 41))
        self.assertGreater(float(area[1, 20]), 0.5 * 41 * 40, "most of the map drains down the valley")
        self.assertLess(float(area[20, 5]), 10.0)
        spread = floats(_agent.terrain_flow(heights, 41, 40, exponent=4.0), (40, 41))
        self.assertGreater(float(spread[1, 20]), 0.5 * 41 * 40, "spread flow gathers in the valley too")

    def test_spread_flow_is_smooth_on_open_slopes(self) -> None:
        # A smooth slope falling 25 degrees off the -X axis: D8 can only send water west or
        # south-west, so it gathers in parallel lines; multiple flow directions spread it evenly.
        size = 96
        y, x = np.mgrid[0:size, 0:size].astype(np.float64)
        angle = math.radians(25.0)
        heights = np.ascontiguousarray(0.3 * (x * math.cos(angle) + y * math.sin(angle)), dtype=np.float32)
        lines = floats(_agent.terrain_flow(heights, size, size), (size, size))[30:70, 50]
        spread = floats(_agent.terrain_flow(heights, size, size, exponent=4.0), (size, size))[30:70, 50]
        self.assertGreater(float(lines.std() / lines.mean()), 0.1)
        self.assertLess(float(spread.std() / spread.mean()), 0.03)
        # No water lost: on a rough ramp whose level west edge is the only outlet, it all
        # arrives there.
        width, height = 64, 48
        noise = np.random.default_rng(2).uniform(-0.05, 0.05, (height, width))
        noise[:, 0] = 0.0
        ramp = np.ascontiguousarray(np.arange(width) * 0.3 + noise, dtype=np.float32)
        for exponent in (1.0, 4.0, 8.0):
            area = floats(_agent.terrain_flow(ramp, width, height, exponent=exponent), (height, width))
            self.assertAlmostEqual(float(area[:, 0].sum(dtype=np.float64)), width * height, delta=0.05)
        # The exponent sets how widely: 1 spreads the water, 8 gathers more of it into channels.
        busiest = {exponent: float(np.percentile(
            floats(_agent.terrain_flow(ramp, width, height, exponent=exponent), (height, width)), 99))
            for exponent in (1.0, 8.0)}
        self.assertGreater(busiest[8.0], 1.1 * busiest[1.0])
        for bad in (-1.0, 21.0, math.nan):
            with self.assertRaises(ValueError):
                _ = _agent.terrain_flow(ramp, width, height, exponent=bad)


class ArgumentTest(unittest.TestCase):
    def test_drainage_leads_every_cell_off_the_map(self) -> None:
        heights = cone(65, noise=1.5, seed=3)
        size = heights.shape[0]
        found = _agent.terrain_drainage(heights, size, size, cell_size=2.0)
        filled = floats(found["filled"], heights.shape)
        receiver = np.frombuffer(found["receiver"], dtype=np.int32)
        area = floats(found["area"], heights.shape)
        self.assertTrue((filled >= heights - 1e-4).all(), "filling never digs")
        flat = filled.reshape(-1)
        rim = np.zeros(heights.shape, dtype=np.bool_)
        rim[[0, -1]] = rim[:, [0, -1]] = True
        leaving = receiver < 0
        self.assertTrue(rim.reshape(-1)[leaving].all(), "water leaves at the map's edge only")
        inside = np.flatnonzero(~leaving)
        self.assertTrue((flat[receiver[inside]] <= flat[inside] + 1e-6).all(), "water never runs up")
        at = np.arange(size * size)
        for _ in range(size * size):  # follow it all down: no loops
            onward = receiver[at]
            if (onward < 0).all():
                break
            at = np.where(onward < 0, at, onward)
        self.assertTrue(leaving[at].all())
        self.assertAlmostEqual(float(area.reshape(-1)[leaving].sum()), size * size * 4.0, delta=1.0)
        with self.assertRaises(ValueError):
            _ = _agent.terrain_drainage(heights, size, size + 1)
        with self.assertRaises(ValueError):
            _ = _agent.terrain_drainage(heights, size, size, cell_size=0.0)

    def test_bad_arguments(self) -> None:
        good = np.zeros((8, 8), dtype=np.float32)
        hydraulic, thermal, flow = _agent.terrain_hydraulic, _agent.terrain_thermal, _agent.terrain_flow
        for function in (hydraulic, thermal, flow):
            with self.assertRaises(ValueError):
                _ = function(np.zeros(63, dtype=np.float32), 8, 8)
            with self.assertRaises(ValueError):
                _ = function(np.zeros(8, dtype=np.float32), 8, 1)
            with self.assertRaises(ValueError):
                _ = function(np.full((8, 8), np.nan, dtype=np.float32), 8, 8)
            with self.assertRaises(ValueError):
                _ = function(good.copy(), 8, 8, cell_size=0.0)
            with self.assertRaises(TypeError):
                _ = function(good.astype(np.float64), 8, 8)
        frozen = good.copy()
        frozen.flags.writeable = False
        for function in (hydraulic, thermal):  # these write the heights
            with self.assertRaises(TypeError):
                _ = function(frozen, 8, 8)
        self.assertEqual(len(flow(frozen, 8, 8)), 8 * 8 * 4)
        for kwargs in ({"radius": 40}, {"max_steps": 0}, {"droplets": -1}, {"inertia": 1.0}, {"erode": 1.5},
                       {"evaporate": -0.1}, {"friction": 1.0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = hydraulic(good.copy(), 8, 8, **kwargs)  # pyright: ignore[reportArgumentType]
        # Runs that would take minutes, with no way to interrupt them, are refused.
        big = np.zeros((256, 256), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "minutes"):
            _ = hydraulic(big, 256, 256, droplets=1 << 30, max_steps=1024, radius=32)
        with self.assertRaisesRegex(ValueError, "minutes"):
            _ = thermal(big, 256, 256, iterations=1000000)
        for kwargs in ({"talus_angle": 90.0}, {"iterations": 0}, {"strength": 0.0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = thermal(good.copy(), 8, 8, **kwargs)  # pyright: ignore[reportArgumentType]


class SpeedTest(unittest.TestCase):
    def test_a_2049_square_terrain_erodes_in_seconds(self) -> None:
        size = 2049
        heights = cone(size, slope=0.15, noise=0.5)
        start = time.perf_counter()
        _ = _agent.terrain_hydraulic(heights, size, size, seed=1)  # one droplet per cell
        hydraulic = time.perf_counter() - start
        _ = _agent.terrain_thermal(heights, size, size, iterations=50)
        thermal = time.perf_counter() - start - hydraulic
        _ = _agent.terrain_flow(heights, size, size)
        total = time.perf_counter() - start
        print(f"2049^2: hydraulic {hydraulic:.1f} s, thermal {thermal:.1f} s, flow {total - hydraulic - thermal:.1f} s")
        self.assertLess(total, 30.0)


if __name__ == "__main__":
    unittest.main()
