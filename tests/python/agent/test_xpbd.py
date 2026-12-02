# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The XPBD particle solver: ``_agent.xpbd_solve``."""

import itertools
import math
import time
import unittest
from dataclasses import dataclass
from typing import Any

import _agent
import bmesh
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Matrix

F32 = npt.NDArray[np.float32]
I32 = npt.NDArray[np.int32]


@dataclass
class Cloth:
    positions: F32
    edges: I32
    bends: I32
    tris: I32


def cloth(nx: int, ny: int, spacing: float, *, origin: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Cloth:
    """A flat ``nx`` x ``ny`` grid in the XY plane, triangulated, with stretch and bend pairs."""
    xs, ys = np.meshgrid(np.arange(nx) * spacing, np.arange(ny) * spacing)
    positions = np.stack([xs.ravel() + origin[0], ys.ravel() + origin[1],
                          np.full(nx * ny, origin[2])], axis=1).astype(np.float32)
    tris: list[tuple[int, int, int]] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            tris += [(a, b, c), (a, c, d)]
    opposite: dict[tuple[int, int], list[int]] = {}
    for tri in tris:
        for k in range(3):
            u, v, w = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            opposite.setdefault((min(u, v), max(u, v)), []).append(w)
    edges = np.array(sorted(opposite), dtype=np.int32)
    bends = np.array([wings for wings in opposite.values() if len(wings) == 2], dtype=np.int32)
    return Cloth(positions, edges, bends, np.array(tris, dtype=np.int32))


def sphere(radius: float, matrix: Matrix, subdivisions: int = 3) -> tuple[F32, I32]:
    """An icosphere's world positions and outward-wound triangles."""
    bm = bmesh.new()
    try:
        bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
        bm.transform(matrix)
        positions = np.array([v.co for v in bm.verts], dtype=np.float32)
        tris = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int32)
    finally:
        bm.free()
    return positions, tris


def ground(size: float, z: float = 0.0) -> tuple[F32, I32]:
    positions = np.array([[-size, -size, z], [size, -size, z], [size, size, z], [-size, size, z]],
                         dtype=np.float32)
    return positions, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)


def solve(c: Cloth, **kwargs: Any) -> tuple[F32, dict[str, Any]]:
    positions = c.positions.copy()
    inv_mass = np.ones(len(positions), dtype=np.float32)
    report = _agent.xpbd_solve(positions, inv_mass, edges=c.edges, bends=c.bends, **kwargs)
    return positions, report


class XpbdTest(unittest.TestCase):
    def test_hanging_cloth_stretch_is_bounded(self) -> None:
        c = cloth(30, 30, 0.02)
        top = np.arange(29 * 30, 30 * 30, dtype=np.int32)
        positions, report = solve(c, pins=top, steps=300, substeps=20, bend_compliance=1e-3, damping=2.0)
        self.assertLess(report["max_edge_strain"], 0.05)
        self.assertLess(report["mean_edge_strain"], 0.01)
        # Pins stay; the free bottom row has settled hanging under the top row.
        np.testing.assert_array_equal(positions[top], c.positions[top])
        self.assertLess(positions[:30, 2].max(), -0.5)

    def test_attach_pulls_pairs_together(self) -> None:
        a = cloth(5, 10, 0.02)
        b = cloth(5, 10, 0.02, origin=(0.28, 0.0, 0.0))
        offset = len(a.positions)
        c = Cloth(np.concatenate([a.positions, b.positions]),
                  np.concatenate([a.edges, b.edges + offset]),
                  np.concatenate([a.bends, b.bends + offset]),
                  np.concatenate([a.tris, b.tris + offset]))
        right = np.arange(4, 50, 5, dtype=np.int32)
        left = np.arange(0, 50, 5, dtype=np.int32) + offset
        attach = np.stack([right, left], axis=1).astype(np.int32)
        start_gap = float(np.linalg.norm(c.positions[right] - c.positions[left], axis=1).max())
        self.assertAlmostEqual(start_gap, 0.2, places=5)
        positions, report = solve(c, attach=attach, attach_ramp=30, steps=90, gravity=(0, 0, 0))
        self.assertLess(report["max_attach_gap"], 0.002)
        gaps = np.linalg.norm(positions[right] - positions[left], axis=1)
        self.assertLess(gaps.max(), 0.002)

    def test_collider_keeps_points_outside(self) -> None:
        matrix = Matrix.LocRotScale((0.1, -0.05, 0.0), Euler((0.4, 0.2, 0.9)), (1.5, 1.5, 1.5))
        body = sphere(0.3, matrix)
        c = cloth(25, 25, 0.04, origin=(-0.38, -0.53, 0.6))
        thickness = 0.01
        positions, report = solve(c, colliders=[body], thickness=thickness, bend_compliance=1e-4, steps=90)
        self.assertEqual(report["penetrations"], 0)
        self.assertGreater(report["min_collider_distance"], 0.5 * thickness)
        # Against the true sphere (radius 0.45), allowing for the facets' inset.
        centre = np.array([0.1, -0.05, 0.0], dtype=np.float32)
        inset = 0.45 * (1.0 - math.cos(math.radians(9.0)))
        distance = np.linalg.norm(positions - centre, axis=1)
        self.assertGreater(distance.min(), 0.45 - inset)
        # The cloth fell onto the sphere: its centre rests on the top, and a 1 m cloth over a
        # 0.45 m sphere drapes its corners down to near the equator.
        self.assertAlmostEqual(float(positions[12 * 25 + 12, 2]), 0.45 + thickness, delta=0.01)
        self.assertLess(positions[:, 2].min(), 0.15)

    def test_moving_collider_carries_cloth(self) -> None:
        c = cloth(10, 10, 0.05, origin=(-0.225, -0.225, 0.006))
        start = ground(1.0)
        end = (start[0] + np.array([0.3, 0.0, 0.2], dtype=np.float32), start[1])
        positions, _ = solve(c, colliders=[(start[0], start[1], end[0])], thickness=0.005,
                             friction=1.0, steps=60)
        moved = positions.mean(axis=0) - c.positions.mean(axis=0)
        self.assertAlmostEqual(float(moved[2]), 0.2, delta=0.02)
        self.assertGreater(float(moved[0]), 0.2)

    def test_self_collision_separates_layers(self) -> None:
        lower = cloth(12, 12, 0.02, origin=(-0.11, -0.11, 0.01))
        upper = cloth(12, 12, 0.02, origin=(-0.10, -0.10, 0.02))
        offset = len(lower.positions)
        c = Cloth(np.concatenate([lower.positions, upper.positions]),
                  np.concatenate([lower.edges, upper.edges + offset]),
                  np.concatenate([lower.bends, upper.bends + offset]),
                  np.concatenate([lower.tris, upper.tris + offset]))
        radius = 0.008
        positions, _ = solve(c, colliders=[ground(1.0)], thickness=0.005, self_radius=radius, steps=60)
        a, b = positions[:offset], positions[offset:]
        gaps = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        self.assertGreater(gaps.min(), 1.6 * radius)
        self.assertGreater(b[:, 2].mean(), a[:, 2].mean())

    def test_deterministic(self) -> None:
        body = sphere(0.3, Matrix.Identity(4))
        c = cloth(20, 20, 0.04, origin=(-0.38, -0.38, 0.4))
        first, _ = solve(c, colliders=[body], self_radius=0.01, steps=40)
        second, _ = solve(c, colliders=[body], self_radius=0.01, steps=40)
        self.assertEqual(first.tobytes(), second.tobytes())

    def test_velocities_continue_a_run(self) -> None:
        c = cloth(10, 10, 0.05)
        top = np.arange(90, 100, dtype=np.int32)
        # Rest lengths default to the lengths at the call, so a continued run passes them.
        rest: dict[str, Any] = {
            key: np.linalg.norm(c.positions[pairs[:, 0]] - c.positions[pairs[:, 1]], axis=1).astype(np.float32)
            for key, pairs in (("edge_rest", c.edges), ("bend_rest", c.bends))
        }
        whole, _ = solve(c, pins=top, steps=40, **rest)
        positions = c.positions.copy()
        inv_mass = np.ones(len(positions), dtype=np.float32)
        velocities = np.zeros_like(positions)
        for _ in range(2):
            _agent.xpbd_solve(positions, inv_mass, edges=c.edges, bends=c.bends, pins=top, steps=20,
                              velocities=velocities, **rest)
        np.testing.assert_array_equal(positions, whole)

    def test_frames_out_sees_every_step(self) -> None:
        c = cloth(6, 6, 0.05)
        seen: list[tuple[int, float]] = []

        def frame(done: int, positions: F32) -> None:
            seen.append((done, float(np.asarray(positions).reshape(-1, 3)[:, 2].mean())))

        positions, report = solve(c, steps=5, frames_out=frame)
        self.assertEqual([done for done, _ in seen], [1, 2, 3, 4, 5])
        self.assertTrue(all(b < a for (_, a), (_, b) in itertools.pairwise(seen)))  # falling
        self.assertAlmostEqual(seen[-1][1], float(positions[:, 2].mean()), places=6)
        self.assertEqual(report["steps"], 5)

        def stop(done: int, _positions: F32) -> None:
            if done == 3:
                raise KeyError("stop here")

        three, _ = solve(c, steps=3)
        stopped = c.positions.copy()
        with self.assertRaisesRegex(KeyError, "stop here"):
            _agent.xpbd_solve(stopped, np.ones(len(stopped), dtype=np.float32), edges=c.edges, bends=c.bends,
                              steps=10, frames_out=stop)
        np.testing.assert_array_equal(stopped, three)  # it stopped after the third step

    def test_volume_holds_a_closed_mesh(self) -> None:
        positions, tris = sphere(0.2, Matrix.Translation((0.0, 0.0, 0.3)), subdivisions=2)
        edges = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)

        def enclosed(co: F32) -> float:
            a, b, c = (co[tris[:, k]].astype(np.float64) for k in range(3))
            return float(np.sum(np.einsum("ij,ij->i", np.cross(a, b), c)) / 6.0)

        rest = enclosed(positions)
        floor = ground(2.0)
        common: dict[str, Any] = {"edges": edges, "edge_compliance": np.array([1e-2], dtype=np.float32),
                                  "colliders": [floor], "steps": 60, "substeps": 20}
        soft = positions.copy()
        report = _agent.xpbd_solve(soft, np.ones(len(soft), dtype=np.float32), **common)
        self.assertLess(enclosed(soft) / rest, 0.5)  # without a volume, it flattens
        held = positions.copy()
        report = _agent.xpbd_solve(held, np.ones(len(held), dtype=np.float32), volumes=[(tris, rest, 0.0)], **common)
        self.assertAlmostEqual(enclosed(held) / rest, 1.0, delta=0.02)
        self.assertAlmostEqual(report["volumes"][0] / rest, 1.0, delta=0.02)
        puffed = positions.copy()
        report = _agent.xpbd_solve(puffed, np.ones(len(puffed), dtype=np.float32), volumes=[(tris, 1.5 * rest, 0.0)],
                                   **common)
        self.assertGreater(enclosed(puffed) / rest, 1.3)

    def test_radius_per_particle(self) -> None:
        rng = np.random.default_rng(1)
        radius = rng.uniform(0.01, 0.03, 150).astype(np.float32)
        positions = np.stack([rng.uniform(-0.1, 0.1, 150), rng.uniform(-0.1, 0.1, 150),
                              rng.uniform(0.1, 0.6, 150)], axis=1).astype(np.float32)
        _agent.xpbd_solve(positions, np.ones(150, dtype=np.float32), radius=radius, contact_friction=0.5,
                          contact_iterations=2, thickness=radius, colliders=[ground(2.0)], steps=60)
        gaps = np.linalg.norm(positions[:, None] - positions[None], axis=2) / (radius[:, None] + radius[None])
        np.fill_diagonal(gaps, np.inf)
        self.assertGreater(gaps.min(), 0.9)  # spheres of different sizes barely overlap
        self.assertTrue(np.all(positions[:, 2] >= 0.95 * radius))  # each keeps its own radius off the ground
        # Particles of radius 0 take no part.
        pair = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]], dtype=np.float32)
        _agent.xpbd_solve(pair, np.ones(2, dtype=np.float32), radius=np.array([0.0, 0.1], dtype=np.float32),
                          gravity=(0.0, 0.0, 0.0), steps=5)
        self.assertAlmostEqual(float(pair[1, 0] - pair[0, 0]), 0.001, places=6)
        # Coincident grains have no direction between them, yet still separate, the same way each run.
        runs = []
        for _ in range(2):
            stack = np.zeros((3, 3), dtype=np.float32)
            _agent.xpbd_solve(stack, np.ones(3, dtype=np.float32), radius=np.full(3, 0.05, dtype=np.float32),
                              gravity=(0.0, 0.0, 0.0), contact_iterations=4, steps=10)
            runs.append(stack)
        gaps = np.linalg.norm(runs[0][:, None] - runs[0][None], axis=2)
        np.fill_diagonal(gaps, np.inf)
        self.assertGreater(gaps.min(), 0.09)
        np.testing.assert_array_equal(runs[0], runs[1])

    def test_bad_arguments(self) -> None:
        c = cloth(3, 3, 0.1)
        inv_mass = np.ones(9, dtype=np.float32)
        cases: list[tuple[dict[str, Any], str]] = [
            ({"edges": np.array([0, 1, 2], dtype=np.int32)}, "edges"),
            ({"edges": np.array([[0, 9]], dtype=np.int32)}, "edges"),
            ({"edges": np.array([[3, 3]], dtype=np.int32)}, "itself"),
            ({"edge_compliance": np.array([-1.0], dtype=np.float32), "edges": c.edges}, "edge_compliance"),
            ({"substeps": 0}, "substeps"),
            ({"dt": 0.0}, "dt"),
            ({"dt": 1e-50}, "dt"),  # positive, but 0 as the solver's float
            ({"friction": 1e300}, "friction"),  # finite, but infinite as a float
            ({"pins": np.array([12], dtype=np.int32)}, "pins"),
            ({"colliders": [(np.zeros(9, dtype=np.float32), np.array([0, 1, 5], dtype=np.int32))]},
             "colliders"),
            ({"attach": np.array([[0, 1]], dtype=np.int32),
              "attach_rest": np.array([0.0, 0.0], dtype=np.float32)}, "attach_rest"),
            ({"radius": np.ones(3, dtype=np.float32)}, "radius"),
            ({"radius": np.ones(9, dtype=np.float32), "self_radius": 0.1}, "not both"),
            ({"radius": np.full(9, -1.0, dtype=np.float32)}, "radius"),
            ({"thickness": np.ones(4, dtype=np.float32)}, "thickness"),
            ({"thickness": -1.0}, "thickness"),
            ({"contact_friction": -0.5}, "contact_friction"),
            ({"contact_iterations": 0}, "contact_iterations"),
            ({"volumes": [(np.array([0, 1], dtype=np.int32), 1.0, 0.0)]}, "triples"),
            ({"volumes": [(np.array([0, 1, 9], dtype=np.int32), 1.0, 0.0)]}, "volume tris"),
            ({"volumes": [(np.array([0, 1, 2], dtype=np.int32), math.inf, 0.0)]}, "rest volume"),
            ({"volumes": [(np.array([0, 1, 2], dtype=np.int32), 1.0, -1.0)]}, "compliance"),
        ]
        nan3 = np.array([math.nan, 0.0, 0.0], dtype=np.float32)
        bad_tri = (np.array([0, 0, 0, 1, 0, 0, 0, 1, math.inf], dtype=np.float32), np.array([0, 1, 2], dtype=np.int32))
        cases += [
            ({"gravity": (0.0, 0.0, math.nan)}, "gravity"),
            ({"pins": np.array([4], dtype=np.int32), "pin_targets": nan3}, "pin_targets"),
            ({"velocities": np.full(27, math.inf, dtype=np.float32)}, "velocities"),
            ({"colliders": [bad_tri]}, "collider positions"),
            # Pins are valid, but a later argument is not: the positions must stay untouched.
            ({"pins": np.array([4], dtype=np.int32), "pin_targets": np.ones(3, dtype=np.float32),
              "velocities": np.zeros(5, dtype=np.float32)}, "velocities"),
        ]
        for kwargs, needle in cases:
            with self.subTest(needle=needle, kwargs=list(kwargs)), self.assertRaisesRegex(ValueError, needle):
                positions = c.positions.copy()
                try:
                    _agent.xpbd_solve(positions, inv_mass, **kwargs)
                finally:
                    np.testing.assert_array_equal(positions, c.positions, "a failed call leaves positions alone")
        with self.assertRaisesRegex(ValueError, "inv_mass"):
            _agent.xpbd_solve(c.positions.copy(), np.ones(8, dtype=np.float32))
        with self.assertRaisesRegex(TypeError, "frames_out"):
            _agent.xpbd_solve(c.positions.copy(), inv_mass, frames_out=3)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _agent.xpbd_solve(c.positions.copy(), inv_mass, volumes=[np.zeros(3, dtype=np.int32)])  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            # A collider that is not a tuple: wrong on purpose.
            _agent.xpbd_solve(c.positions.copy(), inv_mass,
                              colliders=[np.zeros(9, dtype=np.float32)])  # pyright: ignore[reportArgumentType]

    def test_speed(self) -> None:
        c = cloth(141, 141, 0.01, origin=(-0.7, -0.7, 0.5))
        body = sphere(0.3, Matrix.Identity(4))
        start = time.perf_counter()
        _, report = solve(c, colliders=[body], steps=400, substeps=10)
        seconds = time.perf_counter() - start
        print(f"20k particles x 400 steps x 10 substeps: {seconds:.1f} s, {report['colors']} colours")
        self.assertLess(seconds, 60.0)


if __name__ == "__main__":
    unittest.main()
