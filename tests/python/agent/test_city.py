# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Cities: ``agent.city``'s road networks, the blocks between their roads and the lots in a block."""

import importlib
import itertools
import json
import math
import time
import tracemalloc
import unittest
from collections.abc import Callable
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
import numpy.typing as npt
from agent import building, city, terrain
from agent.city import layout
from mathutils import Vector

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


def least_angles(graph: city.RoadGraph) -> Floats:
    """Each crossing's least angle (radians) between two of its roads; 2 pi for a dead end."""
    nodes = np.asarray(graph.nodes, dtype=np.float64)
    headings: dict[int, list[float]] = {k: [] for k in range(len(nodes))}
    for road in graph.edges:
        dx, dy = (nodes[road.b] - nodes[road.a]).tolist()
        headings[road.a].append(math.atan2(dy, dx))
        headings[road.b].append(math.atan2(-dy, -dx))
    least = np.full(len(nodes), 2.0 * math.pi)
    for k, found in headings.items():
        if len(found) > 1:
            turns = sorted(found)
            least[k] = min([b - a for a, b in itertools.pairwise(turns)] + [2.0 * math.pi + turns[0] - turns[-1]])
    return least


def degrees(graph: city.RoadGraph) -> npt.NDArray[np.int64]:
    counts = np.zeros(len(graph.nodes), dtype=np.int64)
    for road in graph.edges:
        counts[road.a] += 1
        counts[road.b] += 1
    return counts


def gentle_share(graph: city.RoadGraph, rise: float) -> float:
    """The share of the roads' length that climbs under 8 % on the plane z = rise * x."""
    nodes = np.asarray(graph.nodes, dtype=np.float64)
    ends = np.array([(road.a, road.b) for road in graph.edges])
    along = nodes[ends[:, 1]] - nodes[ends[:, 0]]
    length = np.linalg.norm(along, axis=1)
    gentle = rise * np.abs(along[:, 0]) / length < 0.08
    return float(length[gentle].sum() / length.sum())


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
        self.assertTrue(connected(grid))
        organic = city.road_network((0.0, 0.0, 640.0, 480.0), kind="ORGANIC", seed=3)
        self.assertTrue(connected(organic))
        found = city.blocks(organic)
        self.assertTrue(found)
        self.assertLess(sum(area(block) for block in found), 640.0 * 480.0)
        again = city.road_network((0.0, 0.0, 640.0, 480.0), kind="ORGANIC", seed=3)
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
        with self.assertRaisesRegex(ValueError, "bounds"):  # no room for an ORGANIC network's first steps
            city.road_network((0.0, 0.0, 30.0, 400.0), kind="ORGANIC")
        flat = terrain.Heightfield(np.zeros((5, 5), dtype=np.float32), cell_size=100.0)
        with self.assertRaisesRegex(ValueError, "heightfield"):  # only ORGANIC roads follow the ground
            city.road_network((0.0, 0.0, 400.0, 300.0), kind="GRID", heightfield=flat)
        with self.assertRaisesRegex(TypeError, "heightfield"):
            city.road_network((0.0, 0.0, 400.0, 300.0), kind="ORGANIC", heightfield=np.zeros((5, 5)))  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)
        with self.assertRaisesRegex(ValueError, "bounds"):  # 100 km a side would grow some 10**6 crossings
            city.road_network((0.0, 0.0, 1e5, 1e5), kind="ORGANIC")


    def test_block_beside_close_crossing(self) -> None:
        loop = [[0.0, 0.0], [4.0, 0.0], [80.0, 0.0], [80.0, 60.0], [0.0, 60.0]]  # a crossing 4 m from a corner
        graph = city.RoadGraph.from_dict({"nodes": loop, "edges": [
            {"a": k, "b": (k + 1) % 5, "width": 10.0, "klass": "STREET"} for k in range(5)]})
        found = city.blocks(graph)
        self.assertEqual(len(found), 1)  # the 4 m side vanishes under the kerbs; the block stays
        self.assertAlmostEqual(area(found[0]), 70.0 * 50.0, places=6)
        np.testing.assert_allclose(found[0].min(axis=0), (5.0, 5.0), atol=1e-9)
        np.testing.assert_allclose(found[0].max(axis=0), (75.0, 55.0), atol=1e-9)
        spur = city.RoadGraph.from_dict({  # a dead end 2 m long, under the kerb of the road it leaves
            "nodes": [[0.0, 0.0], [40.0, 0.0], [80.0, 0.0], [80.0, 60.0], [0.0, 60.0], [40.0, 2.0]],
            "edges": [{"a": k, "b": (k + 1) % 5, "width": 10.0, "klass": "STREET"} for k in range(5)]
            + [{"a": 1, "b": 5, "width": 10.0, "klass": "STREET"}]})
        found = city.blocks(spur)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(area(found[0]), 70.0 * 50.0, places=6)

    def test_long_ring_block(self) -> None:
        count = 6000  # a ring road of 1 m sides
        angles = 2.0 * math.pi * np.arange(count) / count
        radius = count / (2.0 * math.pi)
        graph = city.RoadGraph.from_dict({
            "nodes": (radius * np.column_stack([np.cos(angles), np.sin(angles)])).tolist(),
            "edges": [{"a": k, "b": (k + 1) % count, "width": 10.0, "klass": "STREET"} for k in range(count)]})
        tracemalloc.start()
        try:
            found = city.blocks(graph)
            _now, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(area(found[0]) / (math.pi * (radius - 5.0) ** 2), 1.0, places=3)
        self.assertLess(peak, 100e6, f"{peak / 1e6:.0f} MB to find one block")  # not count x count

    def test_far_apart_crossings(self) -> None:
        started = time.perf_counter()  # roads a millimetre long beside one 10,000 km long
        graph = city.RoadGraph.from_dict({
            "nodes": [[0.0, 0.0], [0.001, 0.0], [0.002, 0.0], [1e7, 3e6]],
            "edges": [{"a": k, "b": k + 1, "width": 10.0, "klass": "STREET"} for k in range(3)]})
        self.assertEqual(city.blocks(graph), [])
        self.assertLess(time.perf_counter() - started, 5.0)

    def test_too_many_roads(self) -> None:
        count = 40  # every crossing joined to every other: they must cross
        angles = 2.0 * math.pi * np.arange(count) / count
        nodes = (100.0 * np.column_stack([np.cos(angles), np.sin(angles)])).tolist()
        edges = [{"a": i, "b": j, "width": 4.0, "klass": "STREET"} for i in range(count) for j in range(i + 1, count)]
        with self.assertRaisesRegex(ValueError, "edges: .*at most 114"):
            city.RoadGraph.from_dict({"nodes": nodes, "edges": edges})
        rows = 5000  # long roads 1 cm apart, joined end to end: valid, but every pair is close
        nodes = [[x, 0.01 * k] for k in range(rows) for x in (0.0, 100.0)]
        edges = [{"a": 2 * k, "b": 2 * k + 1, "width": 0.005, "klass": "ALLEY"} for k in range(rows)]
        edges += [{"a": 2 * k + 1 - k % 2, "b": 2 * k + 3 - k % 2, "width": 0.005, "klass": "ALLEY"}
                  for k in range(rows - 1)]
        started = time.perf_counter()
        with self.assertRaisesRegex(ValueError, "edges: .*crowded"):
            city.RoadGraph.from_dict({"nodes": nodes, "edges": edges})
        self.assertLess(time.perf_counter() - started, 10.0)

    def test_tiny_sizes(self) -> None:
        for kind in ("GRID", "RADIAL"):
            with self.assertRaisesRegex(ValueError, "block"):
                city.road_network((0.0, 0.0, 400.0, 300.0), kind=kind, block=(1e-307, 1e-307))  # 400 m / 1e-307 m is inf
            with self.assertRaisesRegex(ValueError, r"block: .* over the 100000"):  # and says so readably
                city.road_network((0.0, 0.0, 400.0, 300.0), kind=kind, block=(1e-200, 1e-200))
        with self.assertRaisesRegex(ValueError, "frontage"):
            city.lots([(0, 0), (40, 0), (40, 30), (0, 30)], frontage=1e-200, depth=1e-200)


class OrganicTest(unittest.TestCase):
    """ORGANIC networks grow: streets extend from seed roads in 20 to 40 m steps, branch and join."""

    BOUNDS: tuple[float, float, float, float] = (0.0, 0.0, 1200.0, 900.0)

    def test_organic_connected(self) -> None:
        """One connected graph, the same for a seed, grown in steps (a road 10 m long at least, and at
        most a step and a snap), over most of the bounds and inside them, MAIN from the seeds and
        STREET on its branches."""
        made: list[dict[str, Any]] = []
        for seed in range(3):
            with self.subTest(seed=seed):
                graph = city.road_network(self.BOUNDS, kind="ORGANIC", seed=seed)
                self.assertTrue(connected(graph))
                self.assertEqual(graph.to_dict(), city.road_network(self.BOUNDS, kind="ORGANIC", seed=seed).to_dict())
                made.append(graph.to_dict())
                nodes = np.asarray(graph.nodes)
                ends = np.array([(road.a, road.b) for road in graph.edges])
                lengths = np.linalg.norm(nodes[ends[:, 1]] - nodes[ends[:, 0]], axis=1)
                self.assertGreaterEqual(float(lengths.min()), 10.0 - 1e-6)
                self.assertLessEqual(float(lengths.max()), 40.0 + 15.0 + 1e-6)
                self.assertTrue((nodes >= (0.0, 0.0)).all() and (nodes <= (1200.0, 900.0)).all())
                spread = nodes.max(axis=0) - nodes.min(axis=0)
                self.assertGreater(spread[0], 0.9 * 1200.0)
                self.assertGreater(spread[1], 0.9 * 900.0)
                self.assertEqual({road.klass for road in graph.edges}, {"MAIN", "STREET"})
                self.assertEqual({road.width for road in graph.edges if road.klass == "MAIN"}, {16.0})
        self.assertNotEqual(made[0], made[1])

    def test_organic_angles(self) -> None:
        """No two roads meet at a crossing at under 30 degrees; a crossing joins at most four (an X)."""
        for seed in range(3):
            with self.subTest(seed=seed):
                graph = city.road_network(self.BOUNDS, kind="ORGANIC", seed=seed)
                self.assertGreaterEqual(float(least_angles(graph).min()), math.radians(30.0) - 1e-9)
                self.assertLessEqual(int(degrees(graph).max()), 4)
                self.assertGreater(int((degrees(graph) >= 3).sum()), 10)  # it branches and joins

    def test_organic_no_overlap(self) -> None:
        """Roads meet only at crossings (``RoadGraph.from_dict`` checks), every block the growth closes
        is 1,500 m2 or more, and ``blocks`` and ``lots`` work on the network unchanged."""
        for seed in range(3):
            with self.subTest(seed=seed):
                graph = city.road_network(self.BOUNDS, kind="ORGANIC", seed=seed)
                again = city.RoadGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
                faces = layout.faced_blocks(np.asarray(again.nodes), again.edges)
                self.assertGreater(len(faces), 5)
                least = min(area(np.asarray(again.nodes)[corners]) for corners, _sides, _block in faces)
                self.assertGreaterEqual(least, 1500.0)
                found = city.blocks(graph, sidewalk=3.0)
                self.assertTrue(found)
                self.assertTrue(any(city.lots(block, frontage=12.0, seed=k) for k, block in enumerate(found)))

    def test_organic_terrain(self) -> None:
        """Given a heightfield, roads prefer slopes under 8 %: on a 15 % plane more of their length
        runs gently, across the slope, than without it."""
        rise, cell = 0.15, 4.0
        xs = np.arange(301, dtype=np.float64) * cell - 600.0
        hf = terrain.Heightfield(np.tile(rise * xs, (226, 1)).astype(np.float32), cell_size=cell)  # z = 0.15 x
        bounds = (-600.0, -450.0, 600.0, 450.0)
        for seed in range(2):
            with self.subTest(seed=seed):
                plain = city.road_network(bounds, kind="ORGANIC", seed=seed)
                steered = city.road_network(bounds, kind="ORGANIC", seed=seed, heightfield=hf)
                self.assertTrue(connected(steered))
                self.assertGreater(gentle_share(steered, rise), 0.6)
                self.assertGreater(gentle_share(steered, rise), gentle_share(plain, rise) + 0.15)
                self.assertGreaterEqual(float(least_angles(steered).min()), math.radians(30.0) - 1e-9)
                _ = city.RoadGraph.from_dict(steered.to_dict())

    def test_organic_scale(self) -> None:
        """A 2 km x 2 km ORGANIC network grows in under 10 s."""
        started = time.perf_counter()
        graph = city.road_network((0.0, 0.0, 2000.0, 2000.0), kind="ORGANIC", seed=7)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 10.0, f"{len(graph.nodes)} crossings in {elapsed:.1f} s")
        self.assertTrue(connected(graph))
        self.assertGreater(len(city.blocks(graph)), 40)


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

    def test_blocks_behind_sidewalks(self) -> None:
        graph = city.road_network((0.0, 0.0, 400.0, 300.0))
        kerbs = city.blocks(graph)
        land = city.blocks(graph, sidewalk=3.0)
        self.assertEqual(len(land), len(kerbs))
        a = graph.nodes[[road.a for road in graph.edges]]
        b = graph.nodes[[road.b for road in graph.edges]]
        half = np.array([road.width for road in graph.edges]) / 2.0
        for kerb, inner in zip(kerbs, land, strict=True):  # each kerb rectangle 3 m smaller all round
            width, depth = np.ptp(kerb, axis=0)
            self.assertAlmostEqual(area(inner), (width - 6.0) * (depth - 6.0), places=6)
            for lot in city.lots(inner, seed=1):  # lots keep 3 m off every kerb
                room = (to_segments(lot, a, b) - half[None]).min()
                self.assertGreaterEqual(float(room), 3.0 - 1e-6)
        self.assertEqual(city.blocks(graph, sidewalk=0.0)[0].tolist(), kerbs[0].tolist())
        with self.assertRaisesRegex(ValueError, "sidewalk"):
            city.blocks(graph, sidewalk=-1.0)

    def test_city_scale(self) -> None:
        started = time.perf_counter()
        graph = city.road_network((0.0, 0.0, 2000.0, 2000.0), kind="GRID")
        found = city.blocks(graph)
        count = sum(len(city.lots(block, seed=k)) for k, block in enumerate(found))
        elapsed = time.perf_counter() - started
        self.assertGreater(len(found), 500)
        self.assertGreater(count, 5 * len(found))
        self.assertLess(elapsed, 10.0, f"{len(found)} blocks, {count} lots in {elapsed:.1f} s")


def co_of(obj: bpy.types.Object) -> Floats:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def per_face(obj: bpy.types.Object, key: str, width: int = 1) -> Floats:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    values = np.zeros(len(mesh.polygons) * width)
    mesh.polygons.foreach_get(key, values)
    return values.reshape(-1, width) if width > 1 else values


def slot_points(obj: bpy.types.Object, slot: int) -> Floats:
    """The vertices of the faces in material slot ``slot``."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    slots = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    starts, totals = np.zeros(len(mesh.polygons), dtype=np.int32), np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    loops = [k for start, total, mine in zip(starts, totals, slots == slot, strict=True) if mine
             for k in range(start, start + total)]
    return co_of(obj)[np.unique(corners[loops])]


def shoelace(outline: npt.NDArray[np.float64]) -> float:
    """A counter-clockwise outline's area."""
    after = np.roll(outline, -1, axis=0)
    return 0.5 * float((outline[:, 0] * after[:, 1] - outline[:, 1] * after[:, 0]).sum())


def hit(obj: bpy.types.Object, xy: Floats) -> float | None:
    """The height of ``obj``'s surface straight under a point (its transform is the identity)."""
    found, where, _normal, _index = obj.ray_cast(Vector((float(xy[0]), float(xy[1]), 1e4)), Vector((0.0, 0.0, -1.0)))
    return float(where.z) if found else None


def sample(hf: terrain.Heightfield, xy: Floats) -> Floats:
    """Bilinear heights of a heightfield centred on the origin."""
    east, north = hf.extent
    column, row = (xy[:, 0] + east / 2.0) / hf.cell_size, (xy[:, 1] + north / 2.0) / hf.cell_size
    c0, r0 = np.floor(column).astype(int), np.floor(row).astype(int)
    fc, fr = column - c0, row - r0
    data = hf.data.astype(np.float64)
    low = data[r0, c0] * (1 - fc) + data[r0, c0 + 1] * fc
    high = data[r0 + 1, c0] * (1 - fc) + data[r0 + 1, c0 + 1] * fc
    return low * (1 - fr) + high * fr


def to_roads(point: Floats, a: Floats, b: Floats) -> float:
    return float(to_segments(point[None], a, b).min())


def along_path(points: Floats, path: Floats) -> Floats:
    """Each point's distance along a polyline (to its nearest point on it)."""
    a, b = path[:-1], path[1:]
    ab = b - a
    t = np.clip(np.einsum("pmk,mk->pm", points[:, None, :] - a[None], ab) / np.sum(ab * ab, axis=1), 0.0, 1.0)
    gap = np.linalg.norm(points[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2)
    nearest = gap.argmin(axis=1)
    start = np.concatenate([[0.0], np.cumsum(np.linalg.norm(ab, axis=1))])
    return start[nearest] + t[np.arange(len(points)), nearest] * np.linalg.norm(ab, axis=1)[nearest]


class MeshTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_roads_flat(self) -> None:
        graph = city.road_network((0.0, 0.0, 240.0, 180.0))
        made = city.road_mesh(graph, curb=0.15)
        self.assertEqual([obj.name for obj in made], ["Roads", "Roads_sidewalks", "Roads_markings"])
        roads, walks, marks = made
        np.testing.assert_allclose(co_of(roads)[:, 2], 0.0, atol=1e-6)
        normals = per_face(walks, "normal", 3)
        tops = normals[:, 2] > 0.99
        np.testing.assert_allclose(per_face(walks, "center", 3)[tops, 2], 0.15, atol=1e-6)
        self.assertTrue((np.abs(normals[:, 2]) < 1e-6).any())  # the curb's faces
        self.assertTrue(((co_of(marks)[:, 2] > 0.0) & (co_of(marks)[:, 2] < 0.05)).all())
        for road in graph.edges:  # every road's middle is paved
            middle = (graph.nodes[road.a] + graph.nodes[road.b]) / 2.0
            self.assertIsNotNone(hit(roads, middle), middle)
        for node in graph.nodes:  # and every crossing
            self.assertIsNotNone(hit(roads, node), node)
        self.assertIsNone(hit(roads, np.array([40.0, 30.0])))  # not a block
        # UVs along the first road: u across from its right kerb, v along it in widths.
        road = graph.edges[0]
        a, b = graph.nodes[road.a], graph.nodes[road.b]
        length = float(np.linalg.norm(b - a))
        unit = (b - a) / length
        left = np.array([-unit[1], unit[0]])
        mesh = roads.data
        assert isinstance(mesh, bpy.types.Mesh)
        layer = mesh.uv_layers["UVMap"].data
        checked = 0
        for face in mesh.polygons:
            centre = np.array(face.center[:2])
            s = float((centre - a) @ unit)
            if abs(float((centre - a) @ left)) < road.width / 2.0 - 1e-3 and road.width < s < length - road.width:
                for loop in range(face.loop_start, face.loop_start + face.loop_total):
                    point = np.array(mesh.vertices[mesh.loops[loop].vertex_index].co[:2])
                    expected = (float((point - a) @ left) / road.width + 0.5, float((point - a) @ unit) / road.width)
                    np.testing.assert_allclose(layer[loop].uv[:], expected, atol=1e-5)
                    checked += 1
        self.assertGreater(checked, 0)
        again = city.road_mesh(graph)
        self.assertEqual(again[0].name, "Roads.001")

    def test_roads_on_slope(self) -> None:
        side = 201
        xs = (np.arange(side) - side // 2) * 2.0
        data = np.tile(0.2 * xs, (side, 1)) + 3.0 * np.sin(xs[:, None] / 15.0)  # 20 % up to the east, waves north
        hf = terrain.Heightfield(data.astype(np.float32), cell_size=2.0)
        graph = city.road_network((-160.0, -120.0, 160.0, 120.0))
        flat = city.conform_terrain(hf, graph, max_grade=0.08)
        self.assertEqual(flat.data.shape, hf.data.shape)
        middle = np.array([[-120.0, -90.0]])  # a block's middle, out of every road's reach
        np.testing.assert_allclose(sample(flat, middle), sample(hf, middle), atol=1e-4)
        roads = city.road_mesh(graph, heightfield=flat)[0]
        for road in graph.edges:
            a, b = graph.nodes[road.a], graph.nodes[road.b]
            length = float(np.linalg.norm(b - a))
            s = np.linspace(road.width, length - road.width, 25)  # clear of the crossings
            points = a + (s[:, None] / length) * (b - a)
            z = np.array([hit(roads, p) for p in points], dtype=np.float64)
            np.testing.assert_allclose(z, sample(flat, points), atol=0.01)
            self.assertLessEqual(float(np.abs(np.diff(z) / np.diff(s)).max()), 0.08 + 1e-3)

    def test_lamp_spacing(self) -> None:
        lamp = bpy.data.objects.new("Lamp", bpy.data.meshes.new("Lamp"))
        graph = city.road_network((0.0, 0.0, 400.0, 300.0))
        made = city.furniture(graph, {"lamp": lamp})
        placed = [obj for obj in made.objects if obj.data == lamp.data]
        self.assertGreater(len(placed), 50)
        where = np.array([obj.location[:2] for obj in placed])
        self.assertTrue(((where > 0.0) & (where < (400.0, 300.0))).all())  # only where a block lines the road
        clear = max(road.width for road in graph.edges)
        nearest = np.linalg.norm(where[:, None] - graph.nodes[None], axis=2).min(axis=1)
        self.assertTrue((nearest >= clear - 1e-4).all())  # locations are float32
        a = graph.nodes[[road.a for road in graph.edges]]
        b = graph.nodes[[road.b for road in graph.edges]]
        rows = 0
        for k, road in enumerate(graph.edges):  # lamps along one side of a road are 25 m apart
            length = float(np.linalg.norm(b[k] - a[k]))
            unit = (b[k] - a[k]) / length
            lateral = (where - a[k]) @ np.array([-unit[1], unit[0]])
            s = (where - a[k]) @ unit
            for sign in (-1.0, 1.0):
                mine = (np.abs(lateral - sign * (road.width / 2.0 + 0.6)) < 1e-4) & (s > 0.0) & (s < length)
                if mine.sum() > 1:
                    np.testing.assert_allclose(np.diff(np.sort(s[mine])), 25.0, atol=0.5)
                    rows += 1
        self.assertGreater(rows, 10)
        bpy.context.view_layer.update()  # matrix_world
        for obj in placed:  # facing the road: local -Y toward the nearest centreline
            forward = obj.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
            here = np.array(obj.location[:2])
            self.assertLess(to_roads(here + 0.5 * np.array(forward[:2]), a, b), to_roads(here, a, b))
            self.assertAlmostEqual(obj.location.z, 0.15)

    def test_rail_gauge(self) -> None:
        bend = [(40.0 + 100.0 * math.sin(t), 100.0 - 100.0 * math.cos(t), 1.0) for t in np.radians(np.arange(2, 61, 2))]
        path = np.array([(0.0, 0.0, 0.0), (20.0, 0.0, 0.5), (40.0, 0.0, 1.0), *bend])
        obj = city.rail(path.tolist(), gauge=1.435, sleeper_spacing=0.6)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual([m.name for m in mesh.materials if m], [f"AgentRail_{s}" for s in city.RAIL_SLOTS])
        rails = slot_points(obj, city.RAIL_SLOTS.index("rail"))
        station = np.linalg.norm(rails[:, None, :2] - path[None, :, :2], axis=2).argmin(axis=1)
        heads = rails[:, 2] - path[station, 2] > 0.16  # the heads' top corners
        for k in range(len(path)):  # at every station, the two heads' inner top corners are the gauge apart
            here = rails[heads & (station == k)]
            tangent = path[min(k + 1, len(path) - 1)] - path[max(k - 1, 0)]
            lateral = (here[:, 0] - path[k, 0]) * -tangent[1] + (here[:, 1] - path[k, 1]) * tangent[0]
            gap = np.linalg.norm(here[:, :2] - path[k, :2], axis=1)
            left = here[lateral > 0][gap[lateral > 0].argmin()]
            right = here[lateral < 0][gap[lateral < 0].argmin()]
            np.testing.assert_allclose(np.linalg.norm(left[:2] - right[:2]), 1.435, atol=1e-3)
        sleeper = city.RAIL_SLOTS.index("sleeper")
        slots = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", slots)
        tops = (slots == sleeper) & (per_face(obj, "normal", 3)[:, 2] > 0.9)
        places = np.sort(along_path(per_face(obj, "center", 3)[tops, :2], path[:, :2]))
        np.testing.assert_allclose(np.diff(places), 0.6, atol=0.01)
        self.assertGreater(len(places), 150)

    def test_ballast_meets_ground(self) -> None:
        side = 61
        ys = (np.arange(side) - side // 2) * 1.0
        hf = terrain.Heightfield(np.tile((0.4 * ys)[:, None], (1, side)).astype(np.float32), cell_size=1.0)  # z = 0.4 y
        obj = city.rail([(-20.0, 0.0, 1.0), (0.0, 0.0, 1.0), (20.0, 0.0, 1.0)], ground=hf)
        bed = slot_points(obj, city.RAIL_SLOTS.index("ballast"))
        feet = bed[np.abs(bed[:, 1]) > 1.6 + 1e-3]  # the side slopes' feet, outside the bed's top
        self.assertGreater(float(feet[:, 1].max()), 1.7)  # the high side's foot
        self.assertLess(float(feet[:, 1].min()), -7.0)  # the low side's, far out down the slope
        np.testing.assert_allclose(feet[:, 2], sample(hf, feet[:, :2]), atol=0.02)  # both stand on the ground

    def test_bridge_piers(self) -> None:
        side = 101
        xs = (np.arange(side) - side // 2) * 2.0
        hf = terrain.Heightfield(np.tile(0.002 * xs * xs, (side, 1)).astype(np.float32), cell_size=2.0)  # a valley
        obj = city.bridge([(-60.0, 0.0, 20.0), (0.0, 0.0, 20.0), (60.0, 0.0, 20.0)], ground=hf, supports_every=20.0)
        concrete = slot_points(obj, 0)
        low = concrete[concrete[:, 2] < 20.0 - 0.6 - 0.01]  # the piers' feet
        feet = np.unique(np.round(low[:, 0] / 20.0)) * 20.0
        np.testing.assert_allclose(feet, (-40.0, -20.0, 0.0, 20.0, 40.0))
        for x in feet:  # each pier reaches the lowest ground under its corners
            mine = low[np.abs(low[:, 0] - x) < 1.0]
            np.testing.assert_allclose(mine[:, 2], sample(hf, mine[:, :2]).min(), atol=0.01)
        self.assertGreater(len(slot_points(obj, 1)), 0)  # railings
        self.assertEqual(len(bpy.data.objects), 1)  # the railings' own objects are gone

    def test_populate_one_per_lot(self) -> None:
        block = city.blocks(city.road_network((0.0, 0.0, 160.0, 120.0)))[0]
        found = city.lots(block, seed=1)
        made = city.populate(found, floors=(2, 4), seed=3)
        record = json.loads(made[city.CITY_RECORD])
        self.assertEqual((record["built"], record["skipped"]), (list(range(len(found))), []))
        self.assertEqual(len(made.children), len(found))
        for child, lot in zip(made.children, found, strict=True):
            built = json.loads(child[building.BUILDING_RECORD])
            self.assertTrue(2 <= built["floors"] <= 4)
            corners = np.array(built["footprint"])[:, :2]
            self.assertTrue(all(float(np.linalg.norm(lot - c, axis=1).min()) < 1e-6 for c in corners))

    def test_populate_on_the_ground(self) -> None:
        side = 61
        ys = (np.arange(side) - side // 2) * 1.0
        hf = terrain.Heightfield(np.tile((0.1 * ys)[:, None], (1, side)).astype(np.float32), cell_size=1.0)  # z = 0.1 y
        lots = [[(-10.0, -20.0), (0.0, -20.0), (0.0, -10.0), (-10.0, -10.0)],
                [(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)]]
        made = city.populate(lots, floors=(2, 2), seed=1, heightfield=hf)
        for child, low in zip(made.children, (-2.0, 0.5), strict=True):  # the lowest ground under its corners
            self.assertAlmostEqual(json.loads(child[building.BUILDING_RECORD])["level"], low, places=4)
            bottom = min(float(co_of(obj)[:, 2].min() + obj.matrix_world.translation.z) for obj in child.all_objects)
            self.assertAlmostEqual(bottom, low, places=3)
        raised = city.populate([[(0.0, 0.0, 4.0), (10.0, 0.0, 4.0), (10.0, 10.0, 4.0), (0.0, 10.0, 4.0)]], floors=(2, 2))
        self.assertAlmostEqual(json.loads(raised.children[0][building.BUILDING_RECORD])["level"], 4.0)  # its own height

    def test_failed_roads_leave_nothing(self) -> None:
        graph = city.road_network((0.0, 0.0, 240.0, 180.0))
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.collections))
        with self.assertRaisesRegex(ValueError, "sidewalk"):
            city.road_mesh(graph, sidewalk=-1.0)
        with self.assertRaisesRegex(TypeError, "sidewalk"):
            city.road_mesh(graph, sidewalk="wide")  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)
        with self.assertRaisesRegex(ValueError, "gauge"):
            city.rail([(0, 0, 0), (10, 0, 0)], gauge=0.0)
        with self.assertRaisesRegex(ValueError, "floors"):
            city.populate([[(0, 0), (10, 0), (10, 10), (0, 10)]], floors=(4, 2))
        with self.assertRaisesRegex(ValueError, "rules"):
            city.furniture(graph, {}, rules={"bench": {"spacing": 10.0}})
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials),
                          len(bpy.data.collections)), counts)


    def test_sidewalk_ring_past_a_short_side(self) -> None:
        cut = 80.0 - 5.0 / math.sqrt(2.0)  # a 5 m road across the north-east corner, at 135 degrees to its neighbours
        graph = city.RoadGraph.from_dict({"nodes": [[0, 0], [80, 0], [80, cut], [cut, 80], [0, 80]],
                                          "edges": [{"a": k, "b": (k + 1) % 5, "width": 10, "klass": "STREET"}
                                                    for k in range(5)]})
        self.assertEqual(len(city.blocks(graph)[0]), 5)  # the kerb keeps the short side (0.9 m of it)
        land = city.blocks(graph, sidewalk=3.0)[0]
        self.assertEqual(len(land), 4)  # the land behind the sidewalk does not
        walks = city.road_mesh(graph, markings=False)[1]
        self.assertIsNone(hit(walks, np.array([40.0, 40.0])))  # a ring, not the block paved whole
        for xy in ((6.5, 40.0), (40.0, 73.5), (73.5, 40.0), (73.65, 73.65)):  # on the ring, by each side (by the short one: x + y = 147.3)
            self.assertAlmostEqual(hit(walks, np.array(xy)) or 0.0, 0.15, delta=2e-3, msg=str(xy))  # rays from 10 km: float32
        tops = per_face(walks, "normal", 3)[:, 2] > 0.99
        area = float(per_face(walks, "area")[tops].sum())
        kerb, behind = city.blocks(graph)[0], land
        ring = shoelace(kerb) - shoelace(behind)
        self.assertAlmostEqual(area, ring, delta=1e-3 * ring)  # exactly the band between the kerb and the land

    def test_sidewalks_over_a_fill(self) -> None:
        size, cell = 160.0, 2.0  # roads round an 80 m square on level ground, falling away inside it
        xs = np.arange(int(size / cell) + 1) * cell - size / 2.0
        x, y = np.meshgrid(xs, xs)
        inward = 40.0 - np.maximum(np.abs(x), np.abs(y))  # metres in from the roads' centrelines
        hf = terrain.Heightfield((-np.clip(inward - 5.0, 0.0, 6.0)).astype(np.float32), cell_size=cell)  # 1 in 1 from the kerb
        graph = city.RoadGraph.from_dict({"nodes": [[-40, -40], [40, -40], [40, 40], [-40, 40]],
                                          "edges": [{"a": k, "b": (k + 1) % 4, "width": 10, "klass": "STREET"}
                                                    for k in range(4)]})
        levelled = city.conform_terrain(hf, graph)
        walks = city.road_mesh(graph, heightfield=levelled, markings=False)[1]
        for d in np.linspace(5.2, 7.8, 14):  # across the south side's 3 m ring
            xy = np.array([0.0, -40.0 + float(d)])
            top = hit(walks, xy)
            assert top is not None
            self.assertGreater(top - float(sample(levelled, xy[None])[0]), 0.1, float(d))  # the pavement over the ground
        with self.assertRaisesRegex(ValueError, "sidewalk"):
            _ = city.conform_terrain(hf, graph, sidewalk=-1.0)
        with self.assertRaisesRegex(TypeError, "sidewalk"):
            _ = city.conform_terrain(hf, graph, sidewalk="wide")  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)

    def test_crossing_stays_by_its_roads(self) -> None:
        graph = city.RoadGraph.from_dict({  # a wide road going on, almost straight, as a narrow one
            "nodes": [[0.0, 0.0], [60.0, 0.0], [-60.0, 1.0472]],
            "edges": [{"a": 0, "b": 1, "width": 16.0, "klass": "MAIN"}, {"a": 0, "b": 2, "width": 10.0, "klass": "STREET"}]})
        roads = city.road_mesh(graph, markings=False)[0]
        a = graph.nodes[[road.a for road in graph.edges]]
        b = graph.nodes[[road.b for road in graph.edges]]
        half = np.array([road.width for road in graph.edges]) / 2.0
        out = (to_segments(co_of(roads)[:, :2], a, b) - half[None]).min(axis=1)  # past every road's kerb
        self.assertLess(float(out.max()), 1e-4, co_of(roads)[out.argmax()])

    def test_lamps_clear_of_acute_crossings(self) -> None:
        lamp = bpy.data.objects.new("Lamp", bpy.data.meshes.new("Lamp"))
        graph = city.road_network((-200.0, -200.0, 200.0, 200.0), kind="RADIAL")  # spokes 45 degrees apart
        made = city.furniture(graph, {"lamp": lamp})
        where = np.array([obj.location[:2] for obj in made.objects])
        self.assertGreater(len(where), 20)
        a = graph.nodes[[road.a for road in graph.edges]]
        b = graph.nodes[[road.b for road in graph.edges]]
        half = np.array([road.width for road in graph.edges]) / 2.0
        kerb = (to_segments(where, a, b) - half[None]).min(axis=1)  # each lamp's distance in from the nearest kerb
        self.assertGreaterEqual(float(kerb.min()), 0.6 - 1e-3, where[kerb.argmin()])

    def test_road_mesh_scale(self) -> None:
        seconds: list[float] = []
        for side in (1500.0, 3000.0):  # 1,521 crossings, then 5,776
            graph = city.road_network((0.0, 0.0, side, side), block=(40.0, 40.0))
            _ = bpy.ops.wm.read_factory_settings(use_empty=True)
            started = time.perf_counter()
            made = city.road_mesh(graph, markings=False)
            seconds.append(time.perf_counter() - started)
            self.assertEqual(len(made), 2)
        # 3.8 times the crossings: about 3.8 times as long, not 3.8 squared
        self.assertLess(seconds[1] / seconds[0], 6.0, f"{seconds[0]:.2f} s, then {seconds[1]:.2f} s")

    def refused(self, pattern: str, call: Callable[[], object]) -> None:
        """``call`` raises a ValueError matching ``pattern`` and leaves the file as it was."""
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.collections))
        started = time.perf_counter()
        with self.assertRaisesRegex(ValueError, pattern):
            _ = call()
        self.assertLess(time.perf_counter() - started, 5.0)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials),
                          len(bpy.data.collections)), counts)

    def test_road_mesh_station_limit(self) -> None:
        fine = terrain.Heightfield(np.zeros((3, 3), dtype=np.float32), cell_size=1e-4)  # 0.1 mm cells
        self.refused("heightfield", lambda: city.road_mesh(city.road_network((0.0, 0.0, 240.0, 180.0)), heightfield=fine))

    def test_conform_station_limit(self) -> None:
        fine = terrain.Heightfield(np.zeros((3, 3), dtype=np.float32), cell_size=1e-4)
        self.refused("hf", lambda: city.conform_terrain(fine, city.road_network((0.0, 0.0, 240.0, 180.0))))

    def test_rail_station_limit(self) -> None:
        fine = terrain.Heightfield(np.zeros((3, 3), dtype=np.float32), cell_size=1e-4)
        self.refused("ground", lambda: city.rail([(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)], ground=fine))

    def test_bridge_post_limit(self) -> None:  # 250,000 railing posts a side
        self.refused("path", lambda: city.bridge([(0.0, 0.0, 10.0), (300_000.0, 0.0, 10.0)], supports_every=1000.0))

    def test_furniture_spacing_limit(self) -> None:
        lamp = bpy.data.objects.new("Lamp", bpy.data.meshes.new("Lamp"))
        graph = city.road_network((0.0, 0.0, 240.0, 180.0))
        self.refused("spacing", lambda: city.furniture(graph, {"lamp": lamp}, rules={"lamp": {"spacing": 1e-9}}))

    def test_populate_lot_limit(self) -> None:
        square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        self.refused("lots", lambda: city.populate([square] * 50_001))

    def test_populate_wall_limit(self) -> None:
        square = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
        module = importlib.import_module("agent.city.meshes")
        with mock.patch.object(module, "_MOST_WALL", 1000.0, create=True):  # three buildings' facades, over 1,000 m^2
            self.refused("lots", lambda: city.populate([square] * 3, floors=(2, 2)))
        self.refused("lots", lambda: city.populate([square] * 50_000))  # about 50 million m^2 of facade

    def test_conform_reach_refused(self) -> None:
        graph = city.road_network((-500.0, -500.0, 500.0, 500.0), block=(40.0, 40.0))  # 1,300 roads
        hf = terrain.Heightfield(np.zeros((1001, 1001), dtype=np.float32), cell_size=1.0)
        started = time.perf_counter()
        with self.assertRaisesRegex(ValueError, "margin"):  # each road's reach covers the whole field
            city.conform_terrain(hf, graph, margin=5000.0)
        self.assertLess(time.perf_counter() - started, 5.0)


class CityMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for the city tools (G35, and G34's seeds)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_negative_seeds_differ(self) -> None:
        """Lots cut with a seed and with its negative differ."""
        rectangle = np.array([(8.0, 8.0), (75.0, 8.0), (75.0, 55.0), (8.0, 55.0)])
        self.assertNotEqual([lot.tolist() for lot in city.lots(rectangle, seed=5)],
                            [lot.tolist() for lot in city.lots(rectangle, seed=-5)])

    def test_populate_needs_a_floor_height(self) -> None:
        """A style without a floor height is one error, not a skip on every lot."""
        style = {"start": "floor", "floor_rules": ["floor"],
                 "rules": {"floor": {"split": "X", "parts": [{"size": "1r", "rule": "WALL"}]}}}
        counts = (len(bpy.data.objects), len(bpy.data.collections))
        with self.assertRaisesRegex(ValueError, "floor_height"):
            _ = city.populate([[(0, 0), (10, 0), (10, 10), (0, 10)]] * 3, style=style, floors=(1, 1))
        self.assertEqual((len(bpy.data.objects), len(bpy.data.collections)), counts)

    def test_steep_path_segments_are_refused(self) -> None:
        """A bridge's or a rail's path rising over 60 degrees in a segment (a vertical one would
        twist the sweep) is refused, naming the path."""
        steep = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 0.0, 10.0), (20.0, 0.0, 10.0)]
        counts = (len(bpy.data.objects), len(bpy.data.meshes))
        with self.assertRaisesRegex(ValueError, "path.*segment 1"):
            _ = city.bridge(steep)
        with self.assertRaisesRegex(ValueError, "path.*segment 1"):
            _ = city.rail(steep)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes)), counts)
        _ = city.rail([(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 3.6)])  # about 20 degrees


def _footprint(obj: bpy.types.Object) -> Floats:
    """The corners of a house's walls on the ground, in world space."""
    co = np.empty(3 * len(obj.data.vertices))
    obj.data.vertices.foreach_get("co", co)
    walls = co.reshape(-1, 3)[co[2::3] < 1.0]
    (x0, y0), (x1, y1) = walls[:, :2].min(axis=0), walls[:, :2].max(axis=0)
    return np.array([(obj.matrix_world @ Vector(corner))[:2] for corner in ((x0, y0, 0), (x1, y0, 0), (x1, y1, 0),
                                                                              (x0, y1, 0))])


def _overlap(a: Floats, b: Floats) -> float:
    """How far two rectangles reach into each other; 0 or less when a line parts them."""
    depth = math.inf
    for poly in (a, b):
        for side in (poly[1] - poly[0], poly[2] - poly[1]):
            axis = side / np.linalg.norm(side)
            pa, pb = a @ axis, b @ axis
            depth = min(depth, float(min(pa.max(), pb.max()) - max(pa.min(), pb.min())))
    return depth


class TownTest(unittest.TestCase):
    """``town``: houses of a few shared meshes on every layout's lots, trees and lamps."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    def test_every_layout(self) -> None:
        for layout_kind in city.TOWN_LAYOUTS:
            with self.subTest(layout=layout_kind):
                _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
                home = city.town((240, 200), layout=layout_kind, variety=6, seed=2)
                bpy.context.view_layer.update()
                told = json.loads(home[city.TOWN_RECORD])
                houses = [obj for obj in home.objects if " House" in obj.name]
                self.assertEqual(len(houses), told["houses"])
                self.assertGreater(len(houses), 25)
                self.assertLess(told["empty"], 0.45 * told["lots"])
                self.assertEqual(len({obj.data for obj in houses}), told["models"])
                self.assertLessEqual(told["models"], 6)
                feet = [_footprint(obj) for obj in houses]
                worst = max(_overlap(a, b) for a, b in itertools.combinations(feet, 2)
                            if np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) < 30.0)
                self.assertLess(worst, 0.2)  # side by side, their walls touch
                self.assertTrue([obj for obj in home.all_objects if obj.data.name.startswith("Oak")])
                others = set(bpy.data.objects) - set(home.all_objects)  # the trees' models, kept to copy
                self.assertEqual({obj.data for obj in others}, {obj.data for obj in others if "Oak" in obj.data.name})

    def test_houses_face_their_street_and_keep_off_it(self) -> None:
        home = city.town((160, 140), gap=3.0, setback=4.0, tree=None, lamps=False, variety=4)
        bpy.context.view_layer.update()
        roads = next(obj for obj in home.objects if obj.name.endswith("Roads"))
        co = np.empty(3 * len(roads.data.vertices))
        roads.data.vertices.foreach_get("co", co)
        streets = co.reshape(-1, 3)[:, :2]
        houses = [obj for obj in home.objects if " House" in obj.name]
        self.assertGreater(len(houses), 10)
        for obj in houses:
            feet = _footprint(obj)
            forward = np.array((obj.matrix_world.to_3x3() @ Vector((0, -1, 0)))[:2])
            middle = feet.mean(axis=0)
            near = streets[np.linalg.norm(streets - middle, axis=1).argmin()]
            self.assertGreater(float((near - middle) @ forward), 0.0, obj.name)
        for a, b in itertools.combinations([_footprint(obj) for obj in houses], 2):
            self.assertLess(_overlap(a, b), -1.0)  # a gap was asked for
        self.assertFalse([obj for obj in home.all_objects if obj.data.name.startswith("Oak") or "Lamp" in obj.name])

    def test_the_seed_and_the_settings_count(self) -> None:
        def spots(**given: Any) -> set[tuple[float, float]]:
            home = city.town((160, 140), variety=3, lamps=False, **given)
            found = {(round(obj.location.x, 2), round(obj.location.y, 2)) for obj in home.all_objects}
            for obj in list(home.all_objects):
                bpy.data.objects.remove(obj)
            bpy.data.collections.remove(home)
            return found

        self.assertEqual(spots(seed=1), spots(seed=1))
        self.assertNotEqual(spots(seed=1), spots(seed=2))
        self.assertGreater(len(spots(greenery=1.0)), len(spots(greenery=0.1)))

    def test_refuses(self) -> None:
        refused: list[tuple[dict[str, Any], str]] = [
            ({"layout": "GRDI"}, "GRID"), ({"style": "GOTIC"}, "GOTHIC"), ({"tree": "OKA"}, "OAK"),
            ({"floors": (4, 2)}, "floors"), ({"size": (10, 10)}, "size"), ({"variety": 0}, "variety"),
            ({"greenery": 2.0}, "greenery")]
        for given, message in refused:
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, message):
                _ = city.town(**given)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.collections), len(bpy.data.meshes)), (0, 0, 0))

    def test_winding_streets_close_every_block(self) -> None:
        for seed in range(6):
            with self.subTest(seed=seed):
                home = city.town((330, 260), layout="ORGANIC", seed=seed, variety=2, tree=None, lamps=False)
                roads = next(obj for obj in home.objects if obj.name.endswith("Roads")).data
                normals = np.empty(3 * len(roads.polygons))
                roads.polygons.foreach_get("normal", normals)
                self.assertGreater(float(normals[2::3].min()), 0.99)
                co = np.empty(3 * len(roads.vertices))
                roads.vertices.foreach_get("co", co)
                reach = np.abs(co.reshape(-1, 3)[:, :2]).max(axis=0)
                self.assertTrue(np.all(reach < (165.0 + 14.0, 130.0 + 14.0)), reach)
                self.assertGreater(json.loads(home[city.TOWN_RECORD])["houses"], 60)


if __name__ == "__main__":
    _ = unittest.main()
