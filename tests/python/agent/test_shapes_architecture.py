# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""shapes: arches, roofs, stairs and railings."""

import itertools
import math
import unittest
from typing import Any, override

import bpy
import numpy as np
from agent import health, shapes
from agent.shapes import _skeleton
from mathutils import Vector

RECT = [(-4.0, -2.5), (4.0, -2.5), (4.0, 2.5), (-4.0, 2.5)]
#: An L and a T, their wings 2 m wide.
ELL = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)]
TEE = [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (4.0, 2.0), (4.0, 6.0), (2.0, 6.0), (2.0, 2.0), (0.0, 2.0)]


def hexagon(radius: float) -> list[tuple[float, float]]:
    return [(radius * math.cos(math.pi * k / 3.0), radius * math.sin(math.pi * k / 3.0)) for k in range(6)]


def coordinates(obj: bpy.types.Object) -> np.ndarray:
    """World positions of the object's vertices."""
    mesh: Any = obj.data
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def faces(obj: bpy.types.Object) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Each face's centre, normal and area."""
    mesh: Any = obj.data
    return [(np.array(p.center), np.array(p.normal), p.area) for p in mesh.polygons]


def shells(obj: bpy.types.Object) -> list[np.ndarray]:
    """The vertex positions of each connected part."""
    mesh: Any = obj.data
    parent = list(range(len(mesh.vertices)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for edge in mesh.edges:
        a, b = root(edge.vertices[0]), root(edge.vertices[1])
        parent[a] = b
    co = coordinates(obj)
    groups: dict[int, list[int]] = {}
    for i in range(len(parent)):
        groups.setdefault(root(i), []).append(i)
    return [co[index] for index in groups.values()]


def distance_to_path(point: np.ndarray, path: list[tuple[float, float]]) -> float:
    """How far a 2D point is from a polyline."""
    best = math.inf
    for a, b in itertools.pairwise(path):
        start, end = np.array(a), np.array(b)
        t = float(np.clip((point - start) @ (end - start) / float((end - start) @ (end - start)), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(point - (start + t * (end - start)))))
    return best


def levels(obj: bpy.types.Object) -> list[float]:
    """The heights of the upward-facing faces (tread tops), lowest first."""
    found = {round(float(centre[2]), 6) for centre, normal, _ in faces(obj) if normal[2] > 0.999}
    return sorted(found)


def misplaced_seams(obj: bpy.types.Object) -> int:
    """Edges that are seams where the UVs run on, or are not seams where they part."""
    mesh: Any = obj.data
    uv = mesh.uv_layers.active.data
    sides: dict[tuple[int, int], list[tuple[float, ...]]] = {}
    for poly in mesh.polygons:
        loops = list(poly.loop_indices)
        for k, here in enumerate(loops):
            there = loops[(k + 1) % len(loops)]
            a, b = mesh.loops[here].vertex_index, mesh.loops[there].vertex_index
            ua, ub = tuple(uv[here].uv), tuple(uv[there].uv)
            sides.setdefault((min(a, b), max(a, b)), []).append((*ua, *ub) if a < b else (*ub, *ua))
    wrong = 0
    for edge in mesh.edges:
        found = sides[(min(edge.vertices), max(edge.vertices))]
        parted = len(found) == 2 and max(abs(p - q) for p, q in zip(found[0], found[1], strict=True)) > 1e-6
        wrong += parted != edge.use_seam
    return wrong


def shell_volumes(obj: bpy.types.Object) -> list[float]:
    """The signed volume each connected part encloses (positive when its faces point out)."""
    mesh: Any = obj.data
    parent = list(range(len(mesh.vertices)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for edge in mesh.edges:
        parent[root(edge.vertices[0])] = root(edge.vertices[1])
    volumes: dict[int, float] = {}
    for poly in mesh.polygons:
        key = root(poly.vertices[0])
        volumes[key] = volumes.get(key, 0.0) + float(np.dot(np.array(poly.center), np.array(poly.normal))) * poly.area / 3.0
    return list(volumes.values())


def report(obj: bpy.types.Object) -> dict[str, Any]:
    return health.report(obj, self_intersections=False)


class ShapesArchitectureTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_arch_kinds_symmetric(self) -> None:
        for kind in shapes.ARCHES:
            with self.subTest(kind=kind):
                obj = shapes.arch(1.2, 2.2, 0.4, kind=kind)
                co = coordinates(obj)
                mirrored = co * np.array([-1.0, 1.0, 1.0])
                gaps = np.linalg.norm(mirrored[:, None, :] - co[None, :, :], axis=2).min(axis=1)
                self.assertLess(float(gaps.max()), 1e-6)
                middle = co[np.abs(co[:, 0]) < 1e-6]
                self.assertAlmostEqual(float(middle[:, 2].min()), 2.2, places=6)  # the opening's apex
                self.assertAlmostEqual(float(co[:, 2].min()), 0.0, places=6)  # float32  # the jambs reach the ground
                self.assertAlmostEqual(float(np.ptp(co[:, 1])), 0.4, places=6)  # float32
                mesh: Any = obj.data
                apex = [e for e in mesh.edges
                        if all(abs(co[v][0]) < 1e-6 and abs(co[v][2] - 2.2) < 1e-6 for v in e.vertices)]
                self.assertEqual(len(apex), 1)
                if kind in {"POINTED", "OGEE"}:
                    self.assertTrue(apex[0].use_edge_sharp)
                elif kind == "ROUND":
                    self.assertFalse(apex[0].use_edge_sharp)
        segmental = coordinates(shapes.arch(1.2, 2.2, 0.4, kind="SEGMENTAL", rise=0.2))
        jamb = segmental[np.abs(segmental[:, 0] + 0.6) < 1e-6]
        self.assertAlmostEqual(float(jamb[:, 2].max()), 2.0, places=6)  # springs at height - rise

    def test_arch_wall_opening(self) -> None:
        w, h = 1.0, 2.0
        wall = shapes.arch(w, h, 0.3, kind="ROUND", wall=(3.0, 2.8))  # its corners between the curve's rays
        co = coordinates(wall)
        self.assertAlmostEqual(float(np.ptp(co[:, 0])), 3.0, places=6)  # float32
        self.assertAlmostEqual(float(co[:, 2].max()), 2.8, places=6)  # float32
        corners = co[(np.abs(np.abs(co[:, 0]) - 1.5) < 1e-6) & (np.abs(co[:, 2] - 2.8) < 1e-6)]
        self.assertEqual(len(corners), 4)  # the wall's top corners, front and back
        front = sum(area for _, normal, area in faces(wall) if normal[1] < -0.999)
        opening = 3.0 * 2.8 - front
        expected = w * (h - w / 2.0) + math.pi * w * w / 8.0
        self.assertLess(abs(opening - expected) / expected, 0.01)
        flat = shapes.arch(w, h, 0.3, kind="FLAT", wall=(2.0, 2.5))
        front = sum(area for _, normal, area in faces(flat) if normal[1] < -0.999)
        self.assertAlmostEqual(2.0 * 2.5 - front, w * h, places=6)

    def test_roof_hip_ridge(self) -> None:
        pitch = math.radians(35.0)
        roof = shapes.roof(RECT, kind="HIP", pitch=35.0)
        co = coordinates(roof)
        top = float(co[:, 2].max())
        self.assertAlmostEqual(top, 2.5 * math.tan(pitch) + 0.12 / math.cos(pitch), places=6)
        ridge = co[co[:, 2] > top - 1e-6]
        self.assertAlmostEqual(float(np.ptp(ridge[:, 0])), 3.0, places=6)
        self.assertAlmostEqual(float(np.ptp(ridge[:, 1])), 0.0, places=6)
        eave = -0.3 * math.tan(pitch)
        self.assertAlmostEqual(float(co[:, 2].min()), eave, places=6)  # the overhang runs down the slope
        self.assertAlmostEqual(float(co[:, 0].max()), 4.3, places=6)

        def corner(obj: bpy.types.Object) -> float:
            points = coordinates(obj)
            near = points[(np.abs(np.abs(points[:, 0]) - 4.3) < 1e-6) & (np.abs(np.abs(points[:, 1]) - 2.8) < 1e-6)]
            return float(near[:, 2].min())

        def middle(obj: bpy.types.Object) -> float:
            points = coordinates(obj)
            near = points[(np.abs(points[:, 0]) < 1e-6) & (np.abs(points[:, 1] + 2.8) < 1e-6)]
            return float(near[:, 2].min())

        curved = shapes.roof(RECT, kind="HIP", pitch=35.0, eave_curve=0.5)
        self.assertAlmostEqual(corner(roof), eave, places=6)
        self.assertAlmostEqual(corner(curved), eave + 0.5 * 0.3 * 1.5, places=6)
        self.assertAlmostEqual(middle(curved), eave, places=6)

        gable = coordinates(shapes.roof(RECT, kind="GABLE", pitch=35.0, overhang=0.0))
        self.assertAlmostEqual(float(np.ptp(gable[gable[:, 2] > gable[:, 2].max() - 1e-6][:, 0])), 8.0, places=6)
        square = coordinates(shapes.roof([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)], kind="HIP", overhang=0.0))
        peak = square[square[:, 2] > square[:, 2].max() - 1e-6]
        self.assertEqual(len(peak), 1)  # a square's hips meet at a point
        self.assertTrue(np.allclose(peak[0][:2], (2.0, 2.0)))
        raised = coordinates(shapes.roof([(x, y, 3.0) for x, y in RECT], kind="HIP"))
        self.assertAlmostEqual(float(raised[:, 2].max()) - top, 3.0, places=6)

        rounded = [(round(x, 3), round(y, 3)) for x, y in hexagon(3.0)]  # typed to three decimals
        peak = coordinates(shapes.roof(rounded, kind="HIP", overhang=0.0))
        self.assertEqual(int((peak[:, 2] > peak[:, 2].max() - 1e-6).sum()), 1)
        self.assertEqual(len(shells(shapes.roof(rounded, kind="PAGODA", tiers=2))), 2)
        vectors = shapes.roof([Vector(p) for p in RECT], kind="HIP")  # mathutils vectors and numpy integers
        shapes.rebuild(vectors, pitch=40.0)
        whole_metres = shapes.roof([(np.int64(x), np.int64(y)) for x, y in ((0, 0), (4, 0), (4, 2), (0, 2))])
        shapes.rebuild(whole_metres, overhang=0.5)
        self.assertAlmostEqual(float(coordinates(whole_metres)[:, 0].max()), 4.5, places=6)

        objects = len(bpy.data.objects)
        lopsided = hexagon(3.0)
        lopsided[0] = (3.3, 0.0)
        with self.assertRaisesRegex(ValueError, "MANSARD.*rectangle or regular polygon.*sides"):
            shapes.roof(lopsided, kind="MANSARD")
        with self.assertRaisesRegex(ValueError, "eave_curve.*rectangle or regular polygon"):
            shapes.roof(ELL, eave_curve=0.5)
        with self.assertRaisesRegex(ValueError, "GABLE.*two parallel sides"):
            shapes.roof(lopsided, kind="GABLE")
        with self.assertRaisesRegex(ValueError, "cross"):
            shapes.roof([(0.0, 0.0), (4.0, 4.0), (4.0, 0.0), (0.0, 5.0)], kind="HIP")
        with self.assertRaisesRegex(ValueError, "overhang"):  # across a U's 1 m gap
            shapes.roof([(0.0, 0.0), (9.0, 0.0), (9.0, 6.0), (5.0, 6.0), (5.0, 3.0), (4.0, 3.0), (4.0, 6.0), (0.0, 6.0)],
                        kind="HIP", overhang=0.6)
        with self.assertRaisesRegex(ValueError, "GABLE.*rectangle"):
            shapes.roof(hexagon(2.0), kind="GABLE")
        self.assertEqual(len(bpy.data.objects), objects)

    def test_roof_any_outline(self) -> None:
        tan = math.tan(math.radians(35.0))
        rise = 0.12 / math.cos(math.radians(35.0))
        for kind in ("HIP", "GABLE"):
            for turn in (0.0, 0.4):
                spin = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
                for outline, ends in ((ELL, 2), (TEE, 3), (list(reversed(ELL)), 2)):
                    with self.subTest(kind=kind, turn=turn, sides=len(outline), ends=ends):
                        plan = np.round(np.array(outline) @ spin, 3)  # typed coordinates are rounded
                        made = shapes.roof([(x, y, 3.0) for x, y in plan.tolist()], kind=kind)
                        found = health.report(made)
                        self.assertEqual(found["non_manifold_edges"], 0)
                        self.assertEqual(found["inconsistent_winding_edges"], 0)
                        self.assertEqual(len(shells(made)), 1)
                        mesh = made.data
                        assert isinstance(mesh, bpy.types.Mesh)
                        self.assertLessEqual(max(len(face.vertices) for face in mesh.polygons), 4)
                        co = coordinates(made)
                        # Eaves 0.3 m out and down the slope; the ridge as high as the widest wing asks.
                        self.assertAlmostEqual(float(co[:, 2].min()), 3.0 - 0.3 * tan, delta=0.002)
                        self.assertAlmostEqual(float(co[:, 2].max()), 3.0 + tan + rise, delta=0.003)
                        # Every face is a slope at the pitch, or upright (fascias and gables' ends).
                        slopes = [abs(face.normal.z) for face in mesh.polygons]
                        self.assertTrue(all(z < 1e-4 or abs(z - math.cos(math.radians(35.0))) < 2e-3 for z in slopes))
                        upright = sum(z < 1e-4 for z in slopes)
                        self.assertEqual(upright, len(outline) + (ends if kind == "GABLE" else 0))
                        shapes.rebuild(made, pitch=35.0)
                        again = coordinates(made)
                        np.testing.assert_allclose(again, co, atol=1e-6)
        bent = shapes.roof([(0.0, 0.0), (7.0, 1.0), (6.0, 5.0), (3.5, 3.0), (1.0, 6.0)], kind="HIP")
        self.assertEqual(health.report(bent)["non_manifold_edges"], 0)

    def test_skeleton_random(self) -> None:
        rng = np.random.default_rng(5)
        for _trial in range(150):
            angles = np.sort(rng.random(int(rng.integers(3, 16)))) * 2.0 * math.pi
            outline = np.column_stack([np.cos(angles), np.sin(angles)]) * rng.uniform(0.3, 1.0, len(angles))[:, None]
            x, y = outline.T
            if np.ptp(angles) < 3.5 or float((np.roll(angles, -1) - angles)[:-1].max()) > 3.0 or \
                    float(np.min(x * np.roll(y, -1) - y * np.roll(x, -1))) < 1e-3:
                continue  # it does not go round the middle, or has a sliver
            found = _skeleton.skeleton(outline)  # (it checks that its faces cover the outline)
            along = np.roll(outline, -1, axis=0) - outline
            inward = np.column_stack([-along[:, 1], along[:, 0]]) / np.linalg.norm(along, axis=1)[:, None]
            for side, ring in enumerate(found.faces):  # each face is flat: its nodes as far in as their inset
                np.testing.assert_allclose((found.points[ring] - outline[side]) @ inward[side], found.inset[ring], atol=1e-6)

    def test_roof_mansard(self) -> None:
        # A steep lower slope (70 degrees) to a curb at 70 % of the height, then a low hip (20 degrees).
        steep, low = math.tan(math.radians(70.0)), math.tan(math.radians(20.0))
        height = 2.5 / (0.7 / steep + 0.3 / low)  # RECT's half width reached by both slopes
        curb = 0.7 * height / steep  # the curb's inset from the wall line
        co = coordinates(shapes.roof(RECT, kind="MANSARD", overhang=0.0, thickness=0.05))
        self.assertAlmostEqual(float(co[:, 2].min()), 0.0, places=6)
        self.assertAlmostEqual(float(co[:, 2].max()), height + 0.05 / math.cos(math.radians(20.0)), places=6)
        at_curb = co[np.abs(co[:, 2] - 0.7 * height) < 1e-6]
        self.assertTrue(np.isclose(np.abs(at_curb[:, 1]), 2.5 - curb, atol=1e-6).any())  # the long sides' curb
        self.assertTrue(np.isclose(np.abs(at_curb[:, 0]), 4.0 - curb, atol=1e-6).any())  # the hipped ends'
        self.assertEqual(health.report(shapes.roof(RECT, kind="MANSARD"), check_uv=False)["non_manifold_edges"], 0)
        peak = coordinates(shapes.roof(hexagon(3.0), kind="MANSARD", overhang=0.0))
        self.assertEqual(int((peak[:, 2] > peak[:, 2].max() - 1e-6).sum()), 1)  # a regular polygon's hips meet
        with self.assertRaisesRegex(ValueError, "pitch.*MANSARD"):
            shapes.roof(RECT, kind="MANSARD", pitch=50.0)

    def test_pagoda_tiers(self) -> None:
        pitch = math.radians(30.0)
        apothem = 3.0 * math.cos(math.pi / 6.0)
        roof = shapes.roof(hexagon(3.0), kind="PAGODA", pitch=30.0, tiers=3, tier_height=1.5)
        parts = shells(roof)
        self.assertEqual(len(parts), 3)
        parts.sort(key=lambda p: float(p[:, 2].min()))
        for tier, part in enumerate(parts):
            scale = 0.7**tier
            eave = (apothem + 0.3) * scale / math.cos(math.pi / 6.0)  # an eave corner's distance from the axis
            self.assertAlmostEqual(float(np.linalg.norm(part[:, :2], axis=1).max()), eave, places=6)
            self.assertAlmostEqual(float(part[:, 2].min()), 1.5 * tier - 0.3 * scale * math.tan(pitch), places=6)
        top = apothem * 0.49 * math.tan(pitch) + 0.12 / math.cos(pitch) + 3.0
        self.assertAlmostEqual(float(parts[2][:, 2].max()), top, places=6)
        self.assertLess(float(parts[0][:, 2].max()), float(parts[1][:, 2].min()))  # each tier clears the one below
        objects = len(bpy.data.objects)
        for call, words in (
            (lambda: shapes.roof(RECT, kind="PAGODA", tiers=2), "PAGODA.*regular polygon"),
            (lambda: shapes.roof(RECT, kind="HIP", tiers=2), "tiers"),
            (lambda: shapes.roof(hexagon(3.0), kind="PAGODA", tiers=2, tier_height=0.2), "tier_height"),
        ):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                call()
        self.assertEqual(len(bpy.data.objects), objects)

    def test_stairs_riser_limit_and_spiral(self) -> None:
        straight = shapes.stairs(1.0, 3.0, 4.5, stringers=False)
        found = levels(straight)
        self.assertEqual(len(found), 17)  # 16 risers would be 0.1875 m
        self.assertAlmostEqual(found[-1], 3.0, places=6)
        self.assertTrue(np.allclose(np.diff([0.0, *found]), 3.0 / 17.0))
        co = coordinates(straight)
        self.assertAlmostEqual(float(np.ptp(co[:, 1])), 4.5, places=6)  # float32
        self.assertAlmostEqual(float(np.ptp(co[:, 0])), 1.0, places=6)  # float32
        self.assertEqual(len(levels(shapes.stairs(1.0, 2.7, 3.0))), 15)  # exactly 0.18 m risers (2.7 / 0.18 > 15)
        self.assertEqual(len(levels(shapes.stairs(1.0, 1.8, 3.0, steps=6))), 6)
        boxed = shapes.stairs(1.0, 3.0, 4.5)
        self.assertEqual(len(shells(boxed)), 3)  # the steps and two stringers
        self.assertAlmostEqual(float(np.ptp(coordinates(boxed)[:, 0])), 1.0, places=6)  # float32

        spiral = shapes.stairs(0.9, 3.0, 0.0, kind="SPIRAL", turn=270.0, inner_radius=0.2, stringers=False)
        found = levels(spiral)
        self.assertEqual(len(found), 17)
        self.assertAlmostEqual(found[-1], 3.0, places=6)
        co = coordinates(spiral)
        radius = np.linalg.norm(co[:, :2], axis=1)
        self.assertAlmostEqual(float(radius.max()), 1.1, places=6)
        self.assertAlmostEqual(float(radius.min()), 0.2, places=6)
        angles = np.degrees(np.arctan2(co[:, 1], co[:, 0])) % 360.0
        self.assertAlmostEqual(float(angles.max()), 270.0, places=6)
        top = co[co[:, 2] > 3.0 - 1e-6]  # the last tread ends the turn
        self.assertGreaterEqual(float((np.degrees(np.arctan2(top[:, 1], top[:, 0])) % 360.0).min()),
                                270.0 - 270.0 / 17.0 - 1e-6)
        self.assertEqual(len(shells(shapes.stairs(0.9, 3.0, 0.0, kind="SPIRAL", inner_radius=0.2))), 19)
        single = shapes.stairs(1.0, 0.15, 0.0, kind="SPIRAL", turn=300.0, stringers=False)
        self.assertEqual(len(levels(single)), 1)
        objects = len(bpy.data.objects)
        with self.assertRaisesRegex(ValueError, "turn"):  # one step a whole turn round
            shapes.stairs(1.0, 0.15, 0.0, kind="SPIRAL")
        self.assertEqual(len(bpy.data.objects), objects)

    def test_stairs_step_count_is_bounded(self) -> None:
        """Over 300 steps is refused before anything is built: a straight flight's sides grow as the square."""
        counts = (len(bpy.data.objects), len(bpy.data.meshes))
        for call, words in (
            (lambda: shapes.stairs(1.0, 100.0, 100.0), r"height 100 m needs 556 steps.*300"),
            (lambda: shapes.stairs(1.0, 30.0, 40.0, steps=301), r"steps: 301 is over the 300"),
            (lambda: shapes.stairs(1.0, 60.0, 0.0, kind="SPIRAL", turn=3600.0), r"height 60 m needs 334 steps"),
        ):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                call()
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes)), counts)
        self.assertEqual(len(levels(shapes.stairs(1.0, 54.0, 60.0, steps=300, stringers=False))), 300)

    def test_railing_posts_on_path(self) -> None:
        path = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 3.0, 0.0)]
        rail = shapes.railing(path, post_spacing=1.2)
        parts = shells(rail)
        self.assertEqual(len(parts), 9)  # 8 posts and the rail
        parts.sort(key=lambda p: len(p))
        posts = parts[:-1]
        centres = np.array([[float(p[:, 0].mean()), float(p[:, 1].mean())] for p in posts])
        for centre in centres:  # on the path
            self.assertLess(distance_to_path(centre, [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0)]), 1e-6)
        for end in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0)):  # both ends and the corner
            self.assertLess(float(np.linalg.norm(centres - end, axis=1).min()), 1e-6)
        along = np.sort(np.where(np.abs(centres[:, 1]) < 1e-6, centres[:, 0], 4.0 + centres[:, 1]))
        self.assertLessEqual(float(np.diff(along).max()), 1.2 + 1e-9)
        co = coordinates(rail)
        self.assertAlmostEqual(float(co[:, 2].max()), 1.0, places=6)
        self.assertLess(max(float(p[:, 2].max()) for p in posts), 1.0)
        self.assertEqual(len(shells(shapes.railing(path, post_spacing=1.2, balusters=2))), 9 + 7 * 2)
        corner = min(posts, key=lambda p: float(np.linalg.norm(p[:, :2].mean(axis=0) - (4.0, 0.0))))
        self.assertAlmostEqual(float(np.ptp(corner[:, 0])), 0.06, places=6)  # square to both rails, not a diamond
        self.assertAlmostEqual(float(np.ptp(corner[:, 1])), 0.06, places=6)
        closing = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (5.0, 5.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 0.0)]
        looped = [p for p in shells(shapes.railing(closing)) if len(p) == 8]
        self.assertEqual(len(looped), 20)  # a point list that comes back to its start is a closed loop
        centres = np.array([p[:, :2].mean(axis=0) for p in looped])
        self.assertGreater(float(np.linalg.norm(centres[:, None] - centres[None], axis=2)[np.triu_indices(20, 1)].min()),
                           0.5)  # none stacked on another (they stand 1 m apart)
        bar = [(0.03, -0.02), (0.03, 0.02), (-0.03, 0.02), (-0.03, -0.02)]
        profiled = shapes.railing(path, rail_profile=[*bar, bar[0]])
        self.assertEqual(report(profiled)["degenerate_faces"], 0)
        single_precision = [(np.float32(x), np.float32(y)) for x, y in bar]
        self.assertEqual(len(shells(shapes.railing(path, rail_profile=single_precision))), 9)
        rising = coordinates(shapes.railing([(0.0, 0.0, 0.0), (0.0, 3.0, 2.0)], height=0.9))
        square = [(1.5, -0.2, 0.0), (3.0, 0.0, 0.0), (3.0, 3.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 0.0)]
        curve_data = bpy.data.curves.new("Loop", 'CURVE')
        spline = curve_data.splines.new('POLY')
        spline.points.add(len(square) - 1)
        for point, at in zip(spline.points, square, strict=True):  # starting at a 15 degree bend, not a corner
            point.co = (*at, 1.0)
        spline.use_cyclic_u = True
        loop = bpy.data.objects.new("Loop", curve_data)
        bpy.context.collection.objects.link(loop)
        posts = [p for p in shells(shapes.railing(loop, post_spacing=1.0)) if len(p) == 8]
        self.assertEqual(len(posts), 13)  # sides of 3, 3, 3 and 3.03 m from the first corner round
        outline = [(1.5, -0.2), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0), (0.0, 0.0), (1.5, -0.2)]
        for post in posts:
            self.assertLess(distance_to_path(post[:, :2].mean(axis=0), outline), 1e-6)
        self.assertAlmostEqual(float(co[:, 2].min()), 0.0, places=6)  # float32
        self.assertGreater(float(rising[:, 2].max()), 2.85)

    def test_builders_are_clean(self) -> None:
        curve_data = bpy.data.curves.new("RailPath", 'CURVE')
        curve_data.dimensions = '3D'
        spline = curve_data.splines.new('POLY')
        spline.points.add(3)
        for point, co in zip(spline.points, ((0, 0, 0), (3, 0, 0), (3, 3, 0), (0, 3, 0)), strict=True):
            point.co = (*co, 1.0)
        spline.use_cyclic_u = True
        curve = bpy.data.objects.new("RailPath", curve_data)
        bpy.context.collection.objects.link(curve)
        made = {
            **{f"arch {kind}": shapes.arch(1.2, 2.2, 0.4, kind=kind) for kind in shapes.ARCHES},
            **{f"wall {kind}": shapes.arch(1.2, 2.2, 0.4, kind=kind, wall=(2.4, 3.0)) for kind in shapes.ARCHES},
            "gable": shapes.roof(RECT, kind="GABLE"),
            "gable curved": shapes.roof(RECT, kind="GABLE", eave_curve=0.6),
            "hip": shapes.roof(RECT, kind="HIP"),
            "hip hexagon": shapes.roof(hexagon(3.0), kind="HIP", eave_curve=1.0),
            "pagoda": shapes.roof(hexagon(3.0), kind="PAGODA", tiers=3, eave_curve=0.5),
            "stairs": shapes.stairs(1.0, 3.0, 4.5),
            "stairs solid": shapes.stairs(1.0, 3.0, 4.5, stringers=False),
            "spiral": shapes.stairs(0.9, 3.0, 0.0, kind="SPIRAL"),
            "railing": shapes.railing([(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 3.0, 1.0)], balusters=3),
            "railing loop": shapes.railing(curve, post_spacing=1.0),
        }
        for label, obj in made.items():
            with self.subTest(label):
                found = report(obj)
                self.assertEqual(found["non_manifold_edges"], 0)
                self.assertEqual(found["boundary_edges"], 0)
                self.assertEqual(found["degenerate_faces"], 0)
                self.assertEqual(found["inconsistent_winding_edges"], 0)
                self.assertGreaterEqual(found["quads"] / (found["quads"] + found["tris"] + found["ngons"]), 0.9)
                self.assertEqual(found["uv"]["flipped_faces"], 0)
                self.assertEqual(found["uv"]["overlapping_faces"], 0)
                self.assertEqual(found["uv"]["zero_area_faces"], 0)
                self.assertEqual(misplaced_seams(obj), 0)
                self.assertGreater(min(shell_volumes(obj)), 0.0)  # every part's faces point out
                self.assertIn(obj.name, bpy.context.collection.objects)
        self.assertTrue(set(shapes.BUILDERS).issuperset({"arch", "roof", "stairs", "railing"}))

    def test_rebuild(self) -> None:
        obj = shapes.arch(1.2, 2.2, 0.4)
        before = len(coordinates(obj))
        self.assertIs(shapes.rebuild(obj, kind="POINTED", segments=20), obj)
        self.assertGreater(len(coordinates(obj)), before)
        roof = shapes.roof(RECT, kind="HIP")
        shapes.rebuild(roof, pitch=45.0)
        self.assertAlmostEqual(float(coordinates(roof)[:, 2].max()), 2.5 + 0.12 / math.cos(math.radians(45.0)), places=6)
        curve_data = bpy.data.curves.new("Path", 'CURVE')
        spline = curve_data.splines.new('POLY')
        spline.points.add(1)
        spline.points[1].co = (5.0, 0.0, 0.0, 1.0)
        curve = bpy.data.objects.new("Path", curve_data)
        bpy.context.collection.objects.link(curve)
        rail = shapes.railing(curve)
        curve.location.y = 2.0
        bpy.context.view_layer.update()
        shapes.rebuild(rail, height=0.8)
        co = coordinates(rail)
        self.assertAlmostEqual(float(co[:, 1].mean()), 2.0, places=6)
        self.assertAlmostEqual(float(co[:, 2].max()), 0.8, places=6)
        stairs = shapes.stairs(1.0, 3.0, 4.5)
        shapes.rebuild(stairs, kind="SPIRAL")
        self.assertEqual(len(levels(stairs)), 17)

    def test_inputs_rejected(self) -> None:
        objects = len(bpy.data.objects)
        cases: list[tuple[type[Exception], str, Any]] = [
            (ValueError, "kind", lambda: shapes.arch(1.0, 2.0, 0.3, kind="HORSESHOE")),
            (ValueError, "height", lambda: shapes.arch(1.0, 0.4, 0.3)),  # lower than a round arch rises
            (ValueError, "rise", lambda: shapes.arch(1.0, 2.0, 0.3, rise=0.2)),  # SEGMENTAL only
            (ValueError, "rise", lambda: shapes.arch(1.0, 2.0, 0.3, kind="SEGMENTAL", rise=0.6)),
            (ValueError, "wall", lambda: shapes.arch(1.0, 2.0, 0.3, wall=(0.9, 3.0))),
            (ValueError, "wall", lambda: shapes.arch(1.0, 2.0, 0.3, wall=(2.0, 2.0))),
            (TypeError, "wall", lambda: shapes.arch(1.0, 2.0, 0.3, wall=3.0)),
            (ValueError, "thickness", lambda: shapes.arch(1.0, 2.0, 0.3, kind="OGEE", thickness=0.5)),
            (ValueError, "width", lambda: shapes.arch(0.0, 2.0, 0.3)),
            (TypeError, "segments", lambda: shapes.arch(1.0, 2.0, 0.3, segments=6.5)),
            (ValueError, "pitch", lambda: shapes.roof(RECT, pitch=90.0)),
            (ValueError, "eave_curve", lambda: shapes.roof(RECT, eave_curve=1.5)),
            (ValueError, "footprint", lambda: shapes.roof([(0.0, 0.0), (1.0, 0.0)])),
            (ValueError, "footprint", lambda: shapes.roof([(0.0, 0.0, 0.0), (4.0, 0.0, 1.0), (4.0, 2.0, 0.0),
                                                            (0.0, 2.0, 0.0)])),
            (ValueError, "kind", lambda: shapes.stairs(1.0, 3.0, 4.0, kind="LADDER")),
            (ValueError, "run", lambda: shapes.stairs(1.0, 3.0, 0.0)),
            (ValueError, "inner_radius", lambda: shapes.stairs(1.0, 3.0, 0.0, kind="SPIRAL", inner_radius=0.0)),
            (TypeError, "steps", lambda: shapes.stairs(1.0, 3.0, 4.0, steps=2.5)),
            (ValueError, "post_spacing", lambda: shapes.railing([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], post_spacing=0.0)),
            (ValueError, "rail_profile", lambda: shapes.railing([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                                                                rail_profile=[(0.0, 0.0), (0.1, 0.0)])),
            (TypeError, "balusters", lambda: shapes.railing([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], balusters=True)),
        ]
        for error, words, call in cases:
            with self.subTest(words=words), self.assertRaisesRegex(error, words):
                call()
        self.assertEqual(len(bpy.data.objects), objects)
        self.assertEqual(len(bpy.data.meshes), 0)


if __name__ == "__main__":
    unittest.main()
