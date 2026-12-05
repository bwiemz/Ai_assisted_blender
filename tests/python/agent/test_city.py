# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Cities: ``agent.city``'s road networks, the blocks between their roads and the lots in a block."""

import json
import time
import unittest
from typing import Any

import numpy as np
import numpy.typing as npt
from agent import city

Floats = npt.NDArray[np.float64]


def area(poly: Floats) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def to_segments(points: Floats, a: Floats, b: Floats) -> Floats:
    """Each point's distance (rows) to each segment ab (columns)."""
    ab = b - a
    t = np.clip(np.einsum("pmk,mk->pm", points[:, None, :] - a[None], ab) / np.sum(ab * ab, axis=1), 0.0, 1.0)
    return np.linalg.norm(points[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2)


def connected(graph: city.RoadGraph) -> bool:
    links: dict[int, set[int]] = {k: set() for k in range(len(graph.nodes))}
    for road in graph.edges:
        links[road.a].add(road.b)
        links[road.b].add(road.a)
    seen, todo = {0}, [0]
    while todo:
        for other in links[todo.pop()] - seen:
            seen.add(other)
            todo.append(other)
    return len(seen) == len(graph.nodes)


def on_boundary(lot: Floats, block: Floats) -> bool:
    """Whether one of the lot's edges lies along the block's boundary."""
    mids = (lot + np.roll(lot, -1, axis=0)) / 2.0
    long = np.linalg.norm(np.roll(lot, -1, axis=0) - lot, axis=1) > 1e-3
    near = to_segments(mids, block, np.roll(block, -1, axis=0)).min(axis=1) < 1e-6
    return bool((long & near).any())


class RoadTest(unittest.TestCase):
    def test_grid_blocks(self) -> None:
        graph = city.road_network((0.0, 0.0, 400.0, 300.0), block=(80.0, 60.0))
        self.assertEqual(len(graph.nodes), 6 * 6)
        self.assertEqual({road.klass for road in graph.edges}, {"MAIN", "STREET"})
        found = city.blocks(graph)
        self.assertEqual(len(found), 5 * 5)
        a = graph.nodes[[road.a for road in graph.edges]]
        b = graph.nodes[[road.b for road in graph.edges]]
        half = np.array([road.width for road in graph.edges]) / 2.0
        for block in found:
            self.assertGreater(area(block), 0.0)  # counter-clockwise
            self.assertTrue((to_segments(block, a, b) >= half[None] - 1e-6).all())
        # A block between a MAIN road (x = 0) and STREETs: inset by each road's own half width.
        corner = min(found, key=lambda block: float(block.sum()))
        np.testing.assert_allclose(corner.min(axis=0), (8.0, 8.0), atol=1e-9)
        np.testing.assert_allclose(corner.max(axis=0), (75.0, 55.0), atol=1e-9)

    def test_graph_connected_organic(self) -> None:
        grid = city.road_network((0.0, 0.0, 640.0, 480.0), kind="GRID", jitter=0.2, seed=3)
        organic = city.road_network((0.0, 0.0, 640.0, 480.0), kind="ORGANIC", jitter=0.2, seed=3)
        self.assertLess(len(organic.edges), len(grid.edges))  # some roads taken out
        self.assertTrue(connected(organic))
        found = city.blocks(organic)
        self.assertLess(len(found), len(city.blocks(grid)))  # their blocks merged
        total = sum(area(block) for block in found)
        self.assertGreater(total, sum(area(block) for block in city.blocks(grid)))  # a removed road's ground joins its blocks
        self.assertLess(total, 640.0 * 480.0)
        again = city.road_network((0.0, 0.0, 640.0, 480.0), kind="ORGANIC", jitter=0.2, seed=3)
        self.assertEqual(again.to_dict(), organic.to_dict())  # the same seed, the same city
        radial = city.road_network((0.0, 0.0, 500.0, 500.0), kind="RADIAL", block=(80.0, 60.0))
        self.assertTrue(connected(radial))
        self.assertEqual(len(city.blocks(radial)), 8 * 3)  # 3 rings of 8

    def test_road_graph_dict(self) -> None:
        graph = city.road_network((0.0, 0.0, 300.0, 200.0), kind="ORGANIC", jitter=0.1, seed=1)
        again = city.RoadGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
        np.testing.assert_array_equal(again.nodes, graph.nodes)
        self.assertEqual(again.edges, graph.edges)
        square: dict[str, Any] = {"nodes": [[0, 0], [10, 0], [10, 10], [0, 10]],
                  "edges": [{"a": k, "b": (k + 1) % 4, "width": 2, "klass": "STREET"} for k in range(4)]}
        np.testing.assert_allclose(city.blocks(city.RoadGraph.from_dict(square))[0].min(axis=0), (1.0, 1.0))
        crossed = {**square, "edges": [*square["edges"], {"a": 0, "b": 2, "width": 2, "klass": "STREET"},
                                       {"a": 1, "b": 3, "width": 2, "klass": "STREET"}]}
        with self.assertRaisesRegex(ValueError, "edges.*cross"):
            city.RoadGraph.from_dict(crossed)
        with self.assertRaisesRegex(ValueError, r"edges\[0\].*b"):
            city.RoadGraph.from_dict({**square, "edges": [{"a": 0, "b": 9, "width": 2, "klass": "STREET"}]})
        with self.assertRaisesRegex(ValueError, r"edges\[1\].*width"):
            city.RoadGraph.from_dict({**square, "edges": [square["edges"][0], {**square["edges"][1], "width": -1}]})
        with self.assertRaisesRegex(TypeError, "nodes"):
            city.RoadGraph.from_dict({**square, "nodes": "four"})
        with self.assertRaisesRegex(ValueError, "nodes"):
            city.RoadGraph.from_dict({**square, "nodes": [[0, 0], [10, 0], [10, 10], [0, 10], [10, 0]]})

    def test_city_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "kind"):
            city.road_network((0.0, 0.0, 400.0, 300.0), kind="HEX")
        with self.assertRaisesRegex(ValueError, "bounds"):
            city.road_network((400.0, 0.0, 0.0, 300.0))
        with self.assertRaisesRegex(TypeError, "bounds"):
            city.road_network("everywhere")  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)
        with self.assertRaisesRegex(ValueError, "jitter"):
            city.road_network((0.0, 0.0, 400.0, 300.0), jitter=0.5)
        with self.assertRaisesRegex(ValueError, "widths"):
            city.road_network((0.0, 0.0, 400.0, 300.0), widths={"MAIN": 16.0})
        with self.assertRaisesRegex(ValueError, "block"):  # 100 km in 1 m blocks: 10**10 crossings
            city.road_network((0.0, 0.0, 1e5, 1e5), block=(1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "block"):  # no ring fits
            city.road_network((0.0, 0.0, 100.0, 100.0), kind="RADIAL", block=(80.0, 60.0))
        with self.assertRaisesRegex(ValueError, "frontage"):
            city.lots([(0, 0), (40, 0), (40, 30), (0, 30)], frontage=0.0)
        with self.assertRaisesRegex(ValueError, "frontage"):  # 10**8 lots
            city.lots([(0, 0), (1e4, 0), (1e4, 1e4), (0, 1e4)], frontage=1.0, depth=1.0)
        with self.assertRaisesRegex(ValueError, "block"):
            city.lots([(0, 0), (40, 0)])
        with self.assertRaisesRegex(TypeError, "graph"):
            city.blocks({"nodes": []})  # pyright: ignore[reportArgumentType]


class LotTest(unittest.TestCase):
    def test_lots_partition(self) -> None:
        rectangle = np.array([(8.0, 8.0), (75.0, 8.0), (75.0, 55.0), (8.0, 55.0)])
        l_shape = np.array([(0.0, 0.0), (60.0, 0.0), (60.0, 25.0), (25.0, 25.0), (25.0, 70.0), (0.0, 70.0)])
        slanted = np.array([(0.0, 0.0), (70.0, 10.0), (60.0, 50.0), (-5.0, 40.0)])
        for block in (rectangle, l_shape, slanted):
            with self.subTest(corners=len(block)):
                found = city.lots(block, frontage=12.0, seed=2)
                self.assertGreater(len(found), 4)
                for lot in found:
                    self.assertGreater(area(lot), 0.0)
                    self.assertTrue(on_boundary(lot, block), lot)
                self.assertAlmostEqual(sum(area(lot) for lot in found) / area(block), 1.0, delta=1e-3)
        found = city.lots(rectangle, frontage=12.0, depth=20.0, seed=2)
        sides = [np.ptp(lot, axis=0) for lot in found]
        self.assertTrue(all(min(side) <= 1.5 * 12.0 + 1e-9 for side in sides), sides)  # along the street
        self.assertTrue(all(max(side) <= 1.5 * 20.0 + 1e-9 for side in sides), sides)  # into the block
        self.assertEqual([lot.tolist() for lot in city.lots(rectangle, seed=5)],
                         [lot.tolist() for lot in city.lots(rectangle, seed=5)])

    def test_city_scale(self) -> None:
        started = time.perf_counter()
        graph = city.road_network((0.0, 0.0, 2000.0, 2000.0), kind="GRID")
        found = city.blocks(graph)
        count = sum(len(city.lots(block, seed=k)) for k, block in enumerate(found))
        elapsed = time.perf_counter() - started
        self.assertGreater(len(found), 500)
        self.assertGreater(count, 5 * len(found))
        self.assertLess(elapsed, 10.0, f"{len(found)} blocks, {count} lots in {elapsed:.1f} s")


if __name__ == "__main__":
    _ = unittest.main()
