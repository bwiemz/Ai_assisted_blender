# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

"""
What was made is brought into the free part of the view (``agent_bridge.framing``), whichever way it is seen from.
"""

import itertools
import unittest
from typing import override

import addon_utils
import bpy
import numpy as np

FREE = np.array([-0.94, 0.55, -1.0, 0.9])  # the toolbar at the left, the sidebar at the right, a header at the top
SCALE = np.array([2.78, 4.4])  # a lens of 50 mm in a wide view


class FramingTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_all_of_it_fills_the_free_part(self) -> None:
        from agent_bridge.framing import fitted, inside

        rng = np.random.default_rng(3)
        for (size, perspective, at) in itertools.product((0.02, 1.7, 400.0), (True, False), (0.0, 1e4)):
            for shape in ((1.0, 1.0, 1.0), (1.0, 0.02, 0.02), (0.02, 1.0, 1.0), (0.1, 0.1, 2.0)):
                with self.subTest(size=size, perspective=perspective, at=at, shape=shape):
                    points = at + size * np.array(shape) * (rng.random((60, 3)) - 0.5)
                    place, distance = fitted(points, SCALE, FREE, perspective=perspective)
                    now = SCALE if perspective else SCALE / distance
                    self.assertTrue(inside(points - place, distance, now, FREE, perspective=perspective))
                    # Not from needlessly far: least full is a pole that points at the eye, as its far end is small.
                    away = distance - (points - place)[:, 2:] if perspective else 1.0
                    seen = np.ptp((points - place)[:, :2] * now / away, axis=0) / (FREE[[1, 3]] - FREE[[0, 2]])
                    self.assertGreater(seen.max(), 0.6 if shape[2] < 2.0 else 0.45)

    def test_what_is_seen_and_what_not(self) -> None:
        from agent_bridge.framing import inside

        for point, seen in (((0.0, 0.0, 0.0), True), ((2.4, 0.0, 0.0), False), ((-2.4, 0.0, 0.0), True),
                            ((0.0, 2.1, 0.0), False), ((0.0, 0.0, 10.5), False), ((2.4, 0.0, -20.0), True)):
            with self.subTest(point):  # from 10 m: under the sidebar, over the edge, behind the eye, farther off
                self.assertEqual(inside(np.array([point]), 10.0, SCALE, FREE, perspective=True), seen)

    def test_without_a_window_nothing_happens(self) -> None:
        from agent_bridge.framing import bring_into_view

        obj = bpy.data.objects.new("Empty", None)
        self.assertFalse(bring_into_view(bpy.context, [obj]))


if __name__ == "__main__":
    unittest.main()
