# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand`` where it makes land and rock: cliffs, crags, bluffs, boulders; and grass that something stands in."""

import math
import unittest
import unittest.mock
from typing import Any

import bmesh
import bpy
import numpy as np
from agent import hand
from agent._links import components
from agent.hand import _bluff, _crag, _lit, _rock
from agent.hand._relief import chipped
from agent.hand._work import CALM
from hand_cases import Case, empty, places, plane
from mathutils import Vector

#: The sides of eight corners, as ``corners_of`` puts them.
BOX = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def corners_of(across: tuple[float, float], deep: tuple[float, float], high: tuple[float, float]) -> Any:
    return np.array([[x, y, z] for x in across for y in deep for z in high])


class Rock(Case):
    """Land and rock."""

    def test_land_goes_up_and_down_where_it_is_told(self) -> None:
        obj = plane()
        view = self.canvas(across=20.0, view="top")
        square = [[100, 100], [300, 100], [300, 300], [100, 300]]
        told = self.do({"do": "land", "area": square, "by": -2, "soft": 20, "on": "Ground"}, view=view)["steps"][0]
        self.assertAlmostEqual(told["height"][0], -2.0, delta=0.02)
        here = places(obj)
        inside, outside = np.abs(here[:, :2]).max(axis=1) < 3.5, np.abs(here[:, :2]).max(axis=1) > 6.5
        np.testing.assert_allclose(here[inside, 2], -2.0, atol=0.05)
        np.testing.assert_allclose(here[outside, 2], 0.0, atol=1e-6)
        _ = self.do({"do": "land", "path": [[200, 0], [200, 400]], "width": 60, "to": [20, 20], "soft": 10, "on": "Ground"}, view=view)
        here = places(obj)
        np.testing.assert_allclose(here[np.abs(here[:, 0]) < 1.0, 2], 0.0, atol=0.05)  # as level as at that pixel, through the hollow too

    def test_land_wants_a_height(self) -> None:
        _ = plane()
        view = self.canvas(across=20.0, view="top")
        for step in ({"path": [[10, 10], [90, 90]]}, {"path": [[10, 10], [90, 90]], "by": 1, "to": [9, 9]}):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "by"):
                _ = self.do({"do": "land", "on": "Ground", **step}, view=view)

    def test_rock_is_whole_and_has_sharp_edges(self) -> None:
        obj = self.hewn()
        mesh = obj.data
        starts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", starts)
        uses = np.bincount(starts, minlength=len(mesh.edges))
        self.assertEqual(int((uses % 2).sum()), 0)  # closed
        self.assertGreater(float((uses == 2).mean()), 0.95)  # and simple, but where two blocks only touch
        volume = sum(tri.area * float(tri.center.dot(tri.normal)) / 3.0 for tri in self.triangles(mesh))
        self.assertGreater(volume, 0.0)
        # Which way each face looks, and how much two that meet turn.
        normals = np.empty(3 * len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("normal", normals)
        pairs = np.full((len(mesh.edges), 2), -1)
        owners = np.repeat(np.arange(len(mesh.polygons)), [len(poly.vertices) for poly in mesh.polygons])
        order = np.argsort(starts, kind="stable")
        first = np.concatenate([[0], np.cumsum(uses)])[:-1]
        good = uses == 2
        pairs[good, 0], pairs[good, 1] = owners[order][first[good]], owners[order][first[good] + 1]
        turned = np.einsum("ij,ij->i", normals.reshape(-1, 3)[pairs[good, 0]], normals.reshape(-1, 3)[pairs[good, 1]])
        # Edges are flat or sharp, and few are in between, of which a melted lump would be full.
        between = (turned < math.cos(math.radians(4))) & (turned > math.cos(math.radians(16)))
        sharp = turned < math.cos(math.radians(30))
        self.assertLess(float(between.mean()), 0.25)
        self.assertGreater(float(sharp.mean()), 0.25)

    def triangles(self, mesh: bpy.types.Mesh) -> Any:
        mesh.calc_loop_triangles()
        return mesh.loop_triangles

    def test_rock_keeps_its_outline_and_is_the_same_again(self) -> None:
        first = places(self.hewn(seed=3))
        for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):  # to about half a block, which is 6 metres
            self.assertAlmostEqual(first[:, axis].min(), wanted[0], delta=4.0)
            self.assertAlmostEqual(first[:, axis].max(), wanted[1], delta=4.0)
        empty()
        np.testing.assert_allclose(places(self.hewn(seed=3)), first, atol=1e-5)
        empty()
        other = places(self.hewn(seed=4))
        self.assertFalse(len(other) == len(first) and np.allclose(other, first, atol=0.1))

    def front(self, obj: bpy.types.Object, heights: Any) -> Any:
        """How far off the front of a thing is, a row for each height; NaN where a ray goes past it."""
        rows = []
        for z in heights:
            row = [obj.ray_cast(obj.matrix_world.inverted() @ Vector((x, -60.0, z)), Vector((0.0, 1.0, 0.0))) for x in np.linspace(-7.0, 8.0, 40)]
            rows.append([hit[1].y if hit[0] else math.nan for hit in row])
        return np.array(rows)

    def test_strata_run_on_through_all_blocks(self) -> None:
        """Where the rock steps out or back, it then does so all along the cliff in one plane, which may lean a little."""
        across, rows = np.linspace(-7.0, 8.0, 40), np.linspace(-6.0, 5.0, 90)
        alike = []
        for strata in (0.0, 1.0):
            told = []
            for seed in range(3):
                empty()
                steps = np.diff(self.front(self.hewn(seed=seed, size=40, strata=strata), rows), axis=0)
                steps[~(np.abs(steps) < 1.2)] = 0.0  # from one block to the next
                line = np.arange(len(steps))
                shares = []
                for lean in np.linspace(-0.2, 0.2, 21) / (rows[1] - rows[0]):
                    level = np.stack([np.interp(line + lean * x, line, steps[:, k]) for k, x in enumerate(across)], axis=1)[10:-10]
                    shares.append(float((level.mean(axis=1) ** 2).sum() / (level ** 2).mean(axis=1).sum()))
                told.append(max(shares))
            alike.append(told)
        self.assertGreater(min(alike[1]), max(alike[0]))
        self.assertGreater(float(np.mean(alike[1])), 1.6 * float(np.mean(alike[0])))

    def test_ledges_are_cut_clean(self) -> None:
        """No row of teeth along them: faces lie in one plane or meet sharply, before the mesh is given fewer of them."""
        for seed in range(2):
            with self.subTest(seed=seed):
                empty()
                mesh = self.hewn(seed=seed, size=40, strata=1.0, faces=200_000).data
                graph = bmesh.new()
                graph.from_mesh(mesh)
                turned = np.degrees([edge.calc_face_angle(0.0) for edge in graph.edges if len(edge.link_faces) == 2])
                graph.free()
                self.assertLess(float(((turned > 8.0) & (turned < 60.0)).mean()), 0.28)

    def test_a_cliff_has_buttresses_and_gullies(self) -> None:
        """What stands out and what lies back does so from its foot to its top, not block by block."""
        found = []
        for seed in range(4):
            empty()
            found.append(float(np.nanstd(np.nanmean(self.front(self.hewn(seed=seed, size=30), np.linspace(-7.0, 6.0, 60)), axis=0))))
        self.assertGreater(float(np.mean(found)), 0.54, found)

    def test_a_cliff_stands_on_a_broad_foot(self) -> None:
        for seed in range(6):
            with self.subTest(seed=seed):
                empty()
                foot = self.front(self.hewn(seed=seed, size=90), [-9.0, -8.0, -7.0])
                self.assertGreater(float(np.isfinite(foot).mean()), 0.85)

    def test_a_rock_is_laid_out_without_drawing_its_paint_out(self) -> None:
        obj = self.hewn()
        _ = self.do({"do": "finish", "on": "Cliff", "kind": "ROCK"}, view=self.canvas(across=40.0))
        mesh = obj.data
        uv = np.empty(2 * len(mesh.loops), dtype=np.float32)
        mesh.uv_layers.active.uv.foreach_get("vector", uv)
        triangles = self.triangles(mesh)
        loops = np.empty(3 * len(triangles), dtype=np.int32)
        triangles.foreach_get("loops", loops)
        verts = np.empty(3 * len(triangles), dtype=np.int32)
        triangles.foreach_get("vertices", verts)
        flat, real = uv.reshape(-1, 2)[loops].reshape(-1, 3, 2), places(obj)[verts].reshape(-1, 3, 3)
        long = np.linalg.norm(np.roll(real, -1, axis=1) - real, axis=2)
        drawn = np.linalg.norm(np.roll(flat, -1, axis=1) - flat, axis=2)
        big = long.min(axis=1) > 0.2
        rates = drawn[big] / long[big]
        self.assertLess(float(np.percentile(rates.max(axis=1) / np.maximum(rates.min(axis=1), 1e-9), 95)), 3.0)

    def test_the_tops_of_blocks_are_level(self) -> None:
        """Grass and trees stand on them: they are no tents, and none is a thin slab that lies there like a hat."""
        level, up = 0.0, 0.0
        for seed in range(4):
            empty()
            mesh: Any = self.hewn(seed=seed, size=80).data
            for poly in mesh.polygons:
                if poly.normal.z > 0.5:
                    up += poly.area
                    level += poly.area * (poly.normal.z > math.cos(math.radians(15.0)))
        self.assertGreater(level / up, 0.32)  # as tents, 0.24

    def test_a_great_face_has_smaller_forms_in_it(self) -> None:
        """Thin flakes are gone from it, their steps clean: of its front, no one plane is a blank wall."""
        found = []
        for seed in range(4):
            empty()
            depth = self.front(self.hewn(seed=seed, size=90, ledges=0.0), np.linspace(-6.0, 6.0, 60))
            bends = np.abs(np.diff(depth, 2, axis=1))
            found.append(float((bends[np.isfinite(bends)] > 0.02).mean()))
        self.assertGreater(float(np.mean(found)), 0.5, found)

    def test_a_boulder_is_one_mass(self) -> None:
        """With blocks asked for as large as itself, a stone has a few broad sides, however low it is, and is no heap of small ones."""
        low = [[50, 250], [62, 220], [130, 196], [250, 190], [340, 212], [360, 250]]
        for seed in range(1, 4):
            with self.subTest(seed=seed):
                empty()
                _ = self.do({"do": "form", "outline": low, "thick": 230, "smooth": False, "name": "Stone", "colour": "#c6b9a2"}, view=self.canvas(across=4.0))
                stone: Any = bpy.data.objects["Stone"]
                was = np.array(stone.dimensions[:])
                _ = self.do({"do": "rock", "on": "Stone", "size": 200, "seed": seed}, view=self.canvas(across=4.0))
                self.assertLess(float(np.abs(np.array(stone.dimensions[:]) / was - 1.0).max()), 0.3)
                mesh = stone.data
                met = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get("edge_index", met)
                self.assertEqual(int((np.bincount(met, minlength=len(mesh.edges)) < 2).sum()), 0)  # closed
                ways, sizes = np.empty(3 * len(mesh.polygons)), np.empty(len(mesh.polygons))
                mesh.polygons.foreach_get("normal", ways)
                mesh.polygons.foreach_get("area", sizes)
                ways, whole, broad = ways.reshape(-1, 3), float(sizes.sum()), 0.0
                for _side in range(16):  # the broadest sides, one after the other
                    alike = ways @ ways.T > math.cos(math.radians(8.0))
                    best = int((alike @ sizes).argmax())
                    broad += float(sizes[alike[best]].sum()) / whole
                    sizes[alike[best]] = 0.0
                self.assertGreater(broad, 0.85)

    def test_a_small_stone_has_room_for_its_paint(self) -> None:
        """Of few faces, it is laid out plane by plane like a cliff: unfolded, one piece of it could take up the whole picture."""
        outline = [[50, 250], [64, 180], [130, 80], [200, 70], [250, 140], [290, 200], [300, 250]]
        for seed in range(1, 6):
            with self.subTest(seed=seed):
                empty()
                _ = self.do({"do": "form", "outline": outline, "thick": 210, "smooth": False, "name": "Stone", "colour": "#c6b9a2"},
                            {"do": "rock", "on": "Stone", "size": 110, "ledges": 0.55, "rough": 0.5, "seed": seed},
                            {"do": "finish", "on": "Stone", "kind": "ROCK"},
                            {"do": "paint", "on": "Stone", "all": True, "where": "UP", "colour": "#8fb45c", "opacity": 0.55}, view=self.canvas(across=0.4))
                mesh = bpy.data.objects["Stone"].data
                triangles = self.triangles(mesh)
                loops = np.empty(3 * len(triangles), dtype=np.int32)
                triangles.foreach_get("loops", loops)
                flat = np.empty(2 * len(mesh.loops), dtype=np.float32)
                mesh.uv_layers.active.uv.foreach_get("vector", flat)
                a, b, c = np.moveaxis(flat.reshape(-1, 2)[loops].reshape(-1, 3, 2), 1, 0)
                room = 0.5 * np.abs(np.linalg.det(np.stack((b - a, c - a), axis=1))).sum()
                self.assertGreater(float(room), 0.15)

    def test_a_block_that_nothing_holds_is_taken_away(self) -> None:
        """On a thin block it falls, and what it held; on a wide one, or between others, it stays."""
        from agent.hand._rock import _held
        air, base, post, head, hat, beam = range(6)
        owner = np.full((12, 12, 14), air)
        owner[:, :, :5] = base
        owner[2:4, 2:4, 5:8] = post
        owner[0:6, 0:6, 8:11] = head
        owner[0:6, 0:6, 11:13] = hat
        owner[8:12, 2:10, 5:9] = beam
        kept, inside = np.array([False, True, True, True, True, True]), np.zeros(6, dtype=bool)
        np.testing.assert_array_equal(_held(owner, kept, 1, inside), [False, True, True, False, False, True])
        # Where the form itself has nothing under them, as under an arch, they were drawn so.
        np.testing.assert_array_equal(_held(owner, kept, 1, ~kept), kept)
        owner[0:6, 0:6, 5:8] = post
        np.testing.assert_array_equal(_held(owner, kept, 1, inside), kept)

    def test_no_block_hangs_in_the_air(self) -> None:
        """Whatever is under it was drawn so or not: what touches nothing that stands, or that by a corner alone, is taken away."""
        from agent.hand._rock import _held
        air, base, loose, corner = range(4)
        owner = np.full((12, 12, 14), air)
        owner[:, :, :5] = base
        owner[1:4, 1:4, 8:11] = loose
        owner[6:12, 6:12, 5:8] = corner
        owner[:6, 6:, :] = owner[6:, :6, :] = air
        owner[6:, 6:, :5] = air
        owner[6, 6, 4] = base
        kept = np.array([False, True, True, True])
        np.testing.assert_array_equal(_held(owner, kept, 1, ~kept), [False, True, False, False])

    def test_masses_are_few_and_broad(self) -> None:
        """The other kind of rock: closed, true to the outline, the same again, and much of it in broad planes."""
        broad = {}
        for kind in ("BEDS", "MASSES"):
            empty()
            obj = self.hewn(kind=kind, seed=3)
            here, mesh = places(obj), obj.data
            starts = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("edge_index", starts)
            self.assertEqual(int((np.bincount(starts, minlength=len(mesh.edges)) % 2).sum()), 0)
            for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):  # three quarters of a block
                self.assertAlmostEqual(here[:, axis].min(), wanted[0], delta=4.5)
                self.assertAlmostEqual(here[:, axis].max(), wanted[1], delta=4.5)
            depth = self.front(obj, np.linspace(-8.0, 6.0, 90))
            bend = np.abs(np.diff(depth, n=2, axis=0))
            broad[kind] = float(np.nanmean(bend < 0.02))
        self.assertGreater(broad["MASSES"], broad["BEDS"], broad)
        first = places(bpy.data.objects["Cliff"])
        empty()
        np.testing.assert_allclose(places(self.hewn(kind="masses", seed=3)), first, atol=1e-5)

    def test_beds_run_through_masses(self) -> None:
        """All along the cliff the rock steps out and back at the same heights, and stays closed and true to its outline."""
        rows = np.linspace(-7.0, 7.0, 160)
        stepped = []
        for strata in (0.0, 1.0):
            told = []
            for seed in range(2):
                empty()
                obj = self.hewn(kind="MASSES", seed=seed, strata=strata, faces=60_000)
                mesh = obj.data
                starts = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get("edge_index", starts)
                self.assertEqual(int((np.bincount(starts, minlength=len(mesh.edges)) % 2).sum()), 0)
                steps = np.abs(np.diff(self.front(obj, rows), axis=0))
                told.append(float(np.nanmean((steps > 0.12) & (steps < 1.2))))
            stepped.append(told)
        self.assertGreater(min(stepped[1]), 1.5 * max(stepped[0]), stepped)

    def test_small_stones_lie_on_masses(self) -> None:
        """Something bears each of them and something is behind it: none floats beside the cliff or stands out of its outline."""
        with unittest.mock.patch.object(_rock, "_wedged", return_value=[]):
            bare = self.hewn(kind="MASSES", seed=2, rough=1.0, faces=60_000)
            without, depth = places(bare), self.front(bare, np.linspace(-7.0, 7.0, 90))
        empty()
        obj = self.hewn(kind="MASSES", seed=2, rough=1.0, faces=60_000)
        here, nearer = places(obj), depth - self.front(obj, np.linspace(-7.0, 7.0, 90))
        for axis in (0, 2):
            self.assertAlmostEqual(here[:, axis].min(), without[:, axis].min(), delta=0.6)
            self.assertAlmostEqual(here[:, axis].max(), without[:, axis].max(), delta=0.6)
        stones = nearer > 0.3
        self.assertTrue(0.005 < float(np.nanmean(stones)) < 0.25, float(np.nanmean(stones)))
        graph = bmesh.new()
        graph.from_mesh(obj.data)
        ahead = [next(iter(graph.verts))]
        seen = set(ahead)
        while ahead:
            for edge in ahead.pop().link_edges:
                for vertex in edge.verts:
                    if vertex not in seen:
                        seen.add(vertex)
                        ahead.append(vertex)
        self.assertEqual(len(seen), len(graph.verts))  # all of it is one piece
        graph.free()

    def test_the_faces_of_hewn_stone_are_broken(self) -> None:
        """In a picture of stone its broad faces have chips in them, in the light and in the shade. A thing of another finish has none."""
        def rough(picture: Any) -> float:
            grey = picture.mean(axis=2)[150:260, 160:260]
            return float(np.abs(np.diff(grey, n=2, axis=0)).mean())

        def whole(_places: Any, normals: Any, *_rest: Any) -> Any:
            return normals

        _ = self.hewn(kind="MASSES", seed=3)
        view = self.canvas(across=40.0)
        _ = self.do({"do": "light", "side": 100, "height": 25}, {"do": "finish", "on": "Cliff", "kind": "ROCK", "edges": 0, "corners": 0}, view=view)
        broken = self.seen(view)
        with unittest.mock.patch.object(_lit, "chipped", side_effect=whole):
            plain = self.seen(view)
        self.assertGreater(rough(broken), 1.3 * rough(plain))
        self.assertAlmostEqual(float(broken[150:260, 160:260].mean()), float(plain[150:260, 160:260].mean()), delta=0.05)
        np.testing.assert_array_equal(broken[:40], plain[:40])  # the sky
        np.testing.assert_array_equal(self.seen(view), broken)
        _ = self.do({"do": "finish", "on": "Cliff", "kind": "CLOTH", "edges": 0, "corners": 0}, view=view)
        with unittest.mock.patch.object(_lit, "chipped", side_effect=AssertionError):
            _ = self.seen(view)

    def test_chips_are_no_smaller_than_can_be_seen(self) -> None:
        dice = np.random.default_rng(4)
        spots, ways = dice.uniform(-20.0, 20.0, (4000, 3)), dice.normal(size=(4000, 3))
        ways /= np.linalg.norm(ways, axis=1)[:, None]
        turned = []
        for pixel in (0.001, 0.1, 4.0):
            out = chipped(spots, ways, 6.0, np.full(4000, pixel))
            np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-9)
            turned.append(float(np.degrees(np.arccos(np.clip((out * ways).sum(axis=1), -1.0, 1.0))).mean()))
        self.assertGreater(turned[0], turned[1])
        self.assertTrue(5.0 < turned[1] < 30.0, turned)
        self.assertAlmostEqual(turned[2], 0.0, delta=1e-5)
        calm = chipped(spots, ways, 6.0, np.full(4000, 0.1), calm=True)
        self.assertLess(float(np.degrees(np.arccos(np.clip((calm * ways).sum(axis=1), -1.0, 1.0))).mean()), 0.7 * turned[1])

    def closed(self, mesh: bpy.types.Mesh) -> bool:
        edges = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", edges)
        return not (np.bincount(edges, minlength=len(mesh.edges)) % 2).any()

    def test_crags_keep_the_walls_that_were_drawn(self) -> None:
        """The third kind of rock: closed, never before the wall and mostly close behind it, with gaps that go deep, and the same again."""
        obj = self.hewn(kind="CRAGS", seed=3)
        here = places(obj)
        self.assertTrue(self.closed(obj.data))
        for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):  # a tenth of a block at a corner, not half of one
            self.assertAlmostEqual(here[:, axis].min(), wanted[0], delta=1.2)
            self.assertAlmostEqual(here[:, axis].max(), wanted[1], delta=1.2)
        self.assertGreater(here[:, 1].min(), -6.4)  # it was drawn 12 metres thick, and a corner is right to two cells
        self.assertGreater(here[:, 1].max(), 5.5)
        back = self.front(obj, np.linspace(-8.0, 5.0, 120)) + 6.0
        self.assertLess(float(np.nanmedian(back)), 1.5)  # a quarter of a block
        self.assertTrue(0.01 < float(np.nanmean(back > 1.6)) < 0.3, float(np.nanmean(back > 1.6)))
        empty()
        np.testing.assert_allclose(places(self.hewn(kind="crags", seed=3)), here, atol=1e-5)
        empty()
        rougher = self.front(self.hewn(kind="CRAGS", seed=3, rough=1.0), np.linspace(-8.0, 5.0, 120)) + 6.0
        self.assertGreater(float(np.nanmean(rougher)), float(np.nanmean(back)))

    def test_a_hairs_breadth_changes_no_crag(self) -> None:
        """Opposite walls are as large as each other, and the middle of a plate is as far from one as from the other: such ties are settled
        the same way on every machine, whatever its last digits are."""
        corners, sides = corners_of((-10.0, 11.0), (-6.0, 6.0), (-10.0, 11.0)), BOX
        dice = np.random.default_rng(6)
        rocks = [_crag.split(corners + off, sides, 6.0, 0.4, 0.5, 0.3, np.random.default_rng(3))[0] > 0.0
                 for off in (0.0, *dice.normal(scale=1e-5, size=(6, 8, 3)))]
        self.assertTrue(0.2 < float(rocks[0].mean()) < 0.9)
        for other in rocks[1:]:
            self.assertEqual(other.shape, rocks[0].shape)
            self.assertLess(float((other != rocks[0]).mean()), 0.0005)

    def test_a_bluff_stays_one_mass(self) -> None:
        """The calm kind of rock: closed, in one piece, never before the walls that were drawn, with no gaps in them, and the same again."""
        obj = self.hewn(kind="BLUFF", seed=3, rough=0.7)
        here = places(obj)
        self.assertTrue(self.closed(obj.data))
        self.assertEqual(len(np.unique(components(len(here), np.array([edge.vertices[:] for edge in obj.data.edges])))), 1)
        for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):
            self.assertAlmostEqual(here[:, axis].min(), wanted[0], delta=1.5)
            self.assertAlmostEqual(here[:, axis].max(), wanted[1], delta=1.5)
        self.assertGreater(here[:, 1].min(), -6.4)
        heights = np.linspace(-8.0, 5.0, 120)
        back = self.front(obj, heights) + 6.0
        self.assertGreater(float(np.nanstd(back)), 0.12)  # no flat wall either
        self.assertLess(float(np.nanpercentile(back, 98)), 3.2)  # half of a plane
        foot = here[here[:, 2] < -9.0]  # what it stands on is as wide as it was drawn
        self.assertGreater(float(np.ptp(foot[:, 0])), 0.85 * float(np.ptp(here[here[:, 2] < 0.0][:, 0])))
        self.assertIn(CALM, obj.data)
        empty()
        np.testing.assert_allclose(places(self.hewn(kind="bluff", seed=3, rough=0.7)), here, atol=1e-5)
        empty()
        gaps = self.front(self.hewn(kind="CRAGS", seed=3, rough=0.7), heights) + 6.0
        self.assertNotIn(CALM, bpy.data.objects["Cliff"].data)
        steep = [float(np.nanmean(np.abs(np.diff(rows, axis=0)) > 0.5)) for rows in (back, gaps)]
        self.assertLess(steep[0], 0.6 * steep[1])  # much calmer than blocks

    def bluff(self, corners: Any, seed: int, slab: float = 12.0) -> Any:
        """One drawn solid with eight corners, worn as a BLUFF is."""
        return _bluff.worn(corners, BOX, slab, 0.4, 0.7, 0.0, np.random.default_rng(seed))[2]

    def test_a_tall_bluff_keeps_its_head(self) -> None:
        """The broad planes that break a wall lean by little: on a tall one that adds up, and must not cut its head to a spike."""
        dice = np.random.default_rng(1)
        for wide, deep, tall, slab in ((9.0, 7.0, 90.0, 10.0), (12.0, 8.0, 120.0, 12.0)):
            left = []
            for seed in range(1, 7):
                rock = self.bluff(corners_of((-wide, wide), (-deep, deep), (0.0, tall)), seed, slab)
                level = np.column_stack([dice.uniform(-wide, wide, 4000), dice.uniform(-deep, deep, 4000)])
                head, middle = (float((rock.inside(np.column_stack([level, np.full(4000, z)]))[0] > 0.0).mean()) for z in (tall - 4.0, 0.5 * tall))
                left.append(head / middle)
            self.assertGreater(min(left), 0.45, left)

    def test_a_wall_drawn_a_little_askew_is_one_wall(self) -> None:
        """Four corners drawn by hand lie in no one plane: the two triangles between them are broken as one wall, not each for itself."""
        flat = corners_of((-9.0, 9.0), (-7.0, 7.0), (0.0, 50.0))
        askew = flat.copy()
        askew[1, 1] += 1.6
        for seed in range(1, 5):
            planes = [len(next(iter(rock.kept.values())).ways) for rock in (self.bluff(flat, seed), self.bluff(askew, seed))]
            self.assertLessEqual(planes[1], planes[0] + 1)  # the second triangle, and no planes of its own

    def test_the_breaks_in_a_bluff_are_crisp(self) -> None:
        """Where a stretch of a wall stands back it does so at once: a way there as wide as it is deep is a fold in a cloth."""
        spots = np.linspace(-20.0, 20.0, 1601)
        steep, soft = 0, 0
        for seed in range(1, 5):
            rock = self.bluff(corners_of((-25.0, 25.0), (-8.0, 8.0), (-20.0, 20.0)), seed, 9.0)
            for z in (-12.0, -4.0, 4.0, 12.0):
                before, behind = np.full(len(spots), -9.0), np.full(len(spots), -3.0)
                for _ in range(20):
                    middle = 0.5 * (before + behind)
                    within = rock.inside(np.column_stack([spots, middle, np.full(len(spots), z)]))[0] > 0.0
                    before, behind = np.where(within, before, middle), np.where(within, middle, behind)
                slope = np.abs(np.diff(behind)) / (spots[1] - spots[0])
                steep += int((slope > 1.3).sum())
                soft += int(((slope > 0.5) & (slope < 1.3)).sum())
        self.assertGreater(steep, 0.6 * soft, (steep, soft))

    def test_a_wall_the_sun_shines_along_is_told_of(self) -> None:
        """Light that only grazes hewn stone lies on it in streaks, which looks like wax: a drawn wall in that light is named, with its place."""
        def said(turned: float, **options: Any) -> list[str]:
            empty()
            view = self.canvas(across=40.0)
            _ = self.do({"do": "form", "profile": "FLAT", "outline": [[120, 300], [120, 100], [280, 100], [280, 300]], "thick": 120, "smooth": False, "name": "Cliff"}, view=view)
            if turned:
                _ = self.do({"do": "light", "side": turned, "height": 0}, view=view)
            return [note for note in self.do({"do": "rock", "on": "Cliff", "size": 100, "faces": 500, **options}, view=view)["notes"] if "streaks" in note]

        told = said(87.0, kind="BLUFF")
        self.assertEqual(len(told), 1)
        self.assertRegex(told[0], r"'Cliff', at \[2\d\d, 2\d\d\] 3 degrees")
        self.assertEqual(len(said(-93.0, kind="CRAGS")), 1)
        for turned, kind in ((70.0, "BLUFF"), (110.0, "CRAGS"), (0.0, "BLUFF"), (87.0, "BEDS")):  # to it, from it, no light, and walls that are not kept
            with self.subTest(turned=turned, kind=kind):
                self.assertEqual(said(turned, kind=kind), [])

    def test_what_is_drawn_on_leaves_a_bluff_as_it_was(self) -> None:
        """How a stone breaks does not depend on what is drawn onto the same thing after it, wherever that is."""
        corners, sides = corners_of((-10.0, 11.0), (-6.0, 6.0), (-10.0, 11.0)), BOX
        ways = np.random.default_rng(5).normal(size=(4000, 3))
        spots = np.array((0.5, 0.0, 0.5)) + ways / np.abs(ways / (10.5, 6.0, 10.5)).max(axis=1)[:, None] * 0.97
        one = _bluff.worn(corners, sides, 6.0, 0.4, 0.7, 0.3, np.random.default_rng(3), strata=0.6)[2]
        both = _bluff.worn(np.concatenate([corners, corners + (40.0, 3.0, -25.0)]), np.concatenate([sides, sides + 8]), 6.0, 0.4, 0.7, 0.3, np.random.default_rng(3), strata=0.6)[2]
        (off, way), (off_both, way_both) = one.inside(spots), both.inside(spots)
        self.assertGreater(float(np.std(off)), 0.1)
        np.testing.assert_allclose(off_both, off, atol=1e-5)
        np.testing.assert_allclose(way_both, way, atol=1e-5)
        # And the way in is the way it says: a step along it gains as much.
        near = np.abs(off) < 0.5
        gained = one.inside(spots[near] + 0.1 * way[near])[0] - off[near]
        self.assertAlmostEqual(float(np.median(gained)), 0.1, delta=0.03)

    def test_beds_run_on_through_all_masses_of_a_bluff(self) -> None:
        """Two that stand apart step out and back at the same heights, along beds that lean a little: they are one rock."""
        corners = np.array([[x, y, z] for x in (-9.0, -2.0) for y in (-4.0, 4.0) for z in (-10.0, 12.0)])
        sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        alike = []
        for strata in (0.0, 1.0):
            rock = _bluff.worn(np.concatenate([corners, corners + (11.0, 0.0, 0.0)]), np.concatenate([sides, sides + 8]), 5.0, 0.3, 0.2, 0.0, np.random.default_rng(4), strata=strata)[2]
            up = rock.grain.up
            self.assertTrue(0.98 < up[2] < 0.999, up)
            depth = []
            for middle in (-5.5, 5.5):
                across, level = np.meshgrid(middle + np.linspace(-1.5, 1.5, 9), np.linspace(-7.0, 9.0, 160), indexing="ij")
                spots = np.stack([across, np.full(across.shape, -3.8), (level - across * up[0] + 3.8 * up[1]) / up[2]], axis=-1).reshape(-1, 3)
                depth.append(np.median(rock.inside(spots)[0].reshape(across.shape), axis=0))
            alike.append(float(np.corrcoef(*(np.diff(one[::4]) for one in depth))[0, 1]))
        self.assertLess(alike[0], 0.35)
        self.assertGreater(alike[1], 0.6)

    def test_each_solid_of_a_crag_is_a_buttress(self) -> None:
        """Two that stand in one another are hewn as one thing, and each keeps its top as a shelf."""
        view = self.canvas(across=40.0)
        for on, points in ({}, [[100, 100, 60], [220, 100, 60], [220, 100, -60], [100, 100, -60]]), ({"on": "Crag"}, [[190, 200, 90], [320, 200, 90], [320, 200, -40], [190, 200, -40]]):
            _ = self.do({"do": "poly", "points": points, "faces": "HULL", "foot": -10.0, "spread": 1.0, "name": "Crag", **on}, view=view)
        _ = self.do({"do": "rock", "on": "Crag", "kind": "CRAGS", "size": 60, "seed": 1}, view=view)
        obj = bpy.data.objects["Crag"]
        self.assertTrue(self.closed(obj.data))
        for x, y, height in ((-5.0, -0.5, 10.0), (8.0, -8.0, 0.0)):
            tops = [obj.ray_cast(obj.matrix_world.inverted() @ Vector((x + dx, y + dy, 60.0)), Vector((0.0, 0.0, -1.0)))
                    for dx in np.linspace(-2.5, 2.5, 9) for dy in np.linspace(-2.5, 2.5, 9)]
            level = np.array([(obj.matrix_world @ top[1]).z for top in tops if top[0]])
            self.assertEqual(len(level), 81)
            self.assertAlmostEqual(float(np.median(level)), height, delta=0.6)

    def test_teeth_are_taken_down_and_edges_stay(self) -> None:
        """A sheet bent at a right angle, with one corner pulled out of each half: only those two move."""
        side = np.arange(12)
        row, column = (part.ravel() for part in np.meshgrid(side, side, indexing="ij"))
        sheet = np.column_stack([np.minimum(row, 6), column, np.maximum(row - 6, 0)]).astype(np.float64)
        first = (row * 12 + column)[(row < 11) & (column < 11)]
        quads = np.column_stack([first, first + 12, first + 13, first + 1])
        pulled = sheet.copy()
        pulled[3 * 12 + 5, 2] += 1.2
        pulled[9 * 12 + 5, 0] -= 1.2
        np.testing.assert_array_equal(_rock._without_teeth(sheet, quads), sheet)
        self.assertLess(float(np.abs(_rock._without_teeth(pulled, quads) - sheet).max()), 0.5)

    def test_stones_drawn_as_one_thing_stay_as_many(self) -> None:
        """What stands apart is hewn apart, small beside large, and nothing else hangs beside it in the air."""
        view = self.canvas(across=40.0)
        stones = (((-8.0, 0.0, 0.0), 5.0), ((3.0, 0.0, 1.0), 2.0), ((9.0, 1.0, -1.0), 1.0))
        dice = np.random.default_rng(4)
        for index, (middle, wide) in enumerate(stones):
            points = (np.array(middle) + wide * dice.uniform(-0.7, 0.7, (12, 3))).tolist()
            _ = self.do({"do": "poly", "points": points, "space": "WORLD", "faces": "HULL", "name": "Stones", **({"on": "Stones"} if index else {})}, view=view)
        _ = self.do({"do": "rock", "on": "Stones", "kind": "CRAGS", "size": 18, "rough": 1.0, "seed": 2}, view=view)
        obj = bpy.data.objects["Stones"]
        self.assertTrue(self.closed(obj.data))
        here, edges = places(obj), np.array([edge.vertices[:] for edge in obj.data.edges])
        label = np.asarray(components(len(here), edges))
        middles = sorted(tuple(here[label == one].mean(axis=0)) for one in np.unique(label))
        self.assertEqual(len(middles), len(stones))
        for found, (middle, wide) in zip(middles, stones, strict=True):
            np.testing.assert_allclose(found, middle, atol=0.5 * wide)

    def test_paint_reaches_the_smallest_faces_of_a_rock(self) -> None:
        """Many faces of what is hewn are smaller than a texel or thinner than one: they get their colour too, or they are white specks."""
        obj = self.hewn(kind="CRAGS", seed=3)
        _ = self.do({"do": "paint", "on": "Cliff", "all": True, "colour": "#336699"}, view=self.canvas(across=40.0))
        mesh = obj.data
        picture = next(node.image for node in mesh.materials[0].node_tree.nodes if node.type == "TEX_IMAGE")
        wide, tall = picture.size
        texels = np.array(picture.pixels[:]).reshape(tall, wide, -1)
        spots = np.empty(2 * len(mesh.loops), dtype=np.float32)
        mesh.uv_layers.active.uv.foreach_get("vector", spots)
        corners = np.array([tri.loops[:] for tri in self.triangles(mesh)])
        middles = spots.reshape(-1, 2)[corners].mean(axis=1) * (wide, tall)
        found = texels[middles[:, 1].astype(int), middles[:, 0].astype(int), :3]
        np.testing.assert_allclose(found, np.broadcast_to((0.2, 0.4, 0.6), found.shape), atol=0.01)

    def test_a_small_rock_far_off_has_room_for_all_its_pieces(self) -> None:
        view = str(hand.look(stand=(0.0, -90.0, 6.0), toward=(0.0, 0.0, 1.0), size=(640, 360), grid=False)["view"])
        dice = np.random.default_rng(3)
        _ = self.do({"do": "poly", "points": dice.uniform(-2.4, 2.4, (12, 3)).tolist(), "space": "WORLD", "faces": "HULL", "name": "Stone"},
                    {"do": "rock", "on": "Stone", "kind": "CRAGS", "size": 12, "faces": 2500, "seed": 2},
                    {"do": "paint", "on": "Stone", "all": True, "colour": "#777777"}, view=view)
        self.assertLessEqual(max(next(node.image for node in bpy.data.objects["Stone"].data.materials[0].node_tree.nodes if node.type == "TEX_IMAGE").size), 512)

    def test_what_kind_of_rock_is_checked(self) -> None:
        with self.assertRaisesRegex(ValueError, "BEDS, MASSES, CRAGS, BLUFF"):
            _ = self.hewn(kind="GRANITE")

    def test_rock_is_not_hewn_from_a_sheet(self) -> None:
        _ = plane()
        with self.assertRaisesRegex(ValueError, "sheet"):
            _ = self.do({"do": "rock", "on": "Ground"}, view=self.canvas(across=20.0, view="top"))


class Trodden(Case):
    """Grass, and what stands in it."""

    def meadow(self, *, slope: float = 0.0, shoe: tuple[float, float, float] = (0.0, 0.0, 0.1)) -> str:
        """Upright blades on a hillside, 0.3 high and 0.1 apart, and a flat box in the middle of them. In the picture a pixel is 0.01."""
        lean = math.tan(math.radians(slope))
        verts, faces = [], []
        for x in np.arange(-1.45, 1.5, 0.1).tolist():
            for y in np.arange(-1.45, 1.5, 0.1).tolist():
                n = len(verts)
                verts += [(x - 0.01, y, lean * (x - 0.01)), (x + 0.01, y, lean * (x + 0.01)), (x + 0.008, y, lean * x + 0.15), (x - 0.008, y, lean * x + 0.15), (x, y, lean * x + 0.3)]
                faces += [(n, n + 1, n + 2, n + 3), (n + 3, n + 2, n + 4)]
        mesh = bpy.data.meshes.new("Grass")
        mesh.from_pydata(verts, [], faces)
        mesh.normals_split_custom_set([(0.0, 0.0, 1.0)] * len(mesh.loops))
        bpy.context.collection.objects.link(bpy.data.objects.new("Grass", mesh))
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=shoe)
        bpy.context.object.name, bpy.context.object.scale = "Shoe", (0.3, 0.6, 0.1)
        bpy.context.object.rotation_euler.y = -math.radians(slope)
        bpy.context.view_layer.update()
        return self.canvas(view="top")

    def blades(self) -> tuple[Any, Any]:
        """The foot and the tip of each."""
        here = places(bpy.data.objects["Grass"]).reshape(-1, 5, 3)
        return 0.5 * (here[:, 0] + here[:, 1]), here[:, 4]

    def test_grass_leans_away_from_what_stands_in_it(self) -> None:
        """Flat under it, less and less beside it, not at all where nothing touches it, and always outwards."""
        view = self.meadow()
        feet, tips = self.blades()
        told = self.do({"do": "tread", "on": "Grass", "by": "Shoe", "reach": 40}, view=view)["steps"][0]
        roots, ends = self.blades()
        np.testing.assert_allclose(roots, feet, atol=0.012)  # they are rooted
        apart = np.linalg.norm(np.maximum(np.abs(feet[:, :2]) - (0.15, 0.3), 0.0), axis=1)
        under, close, far = apart == 0.0, (apart > 0.0) & (apart < 0.1), apart > 0.41
        self.assertLess(ends[under, 2].max(), 0.13)
        self.assertLess(ends[close, 2].mean(), 0.2)
        middle = (apart > 0.15) & (apart < 0.25)
        self.assertTrue(ends[close, 2].mean() + 0.05 < ends[middle, 2].mean() < 0.295, ends[middle, 2].mean())
        np.testing.assert_array_equal(ends[far], tips[far])
        self.assertGreater(ends[:, 2].min(), 0.0)  # none in the ground
        lean = (ends - roots)[close, :2]
        out = feet[close, :2] - np.clip(feet[close, :2], (-0.15, -0.3), (0.15, 0.3))
        self.assertGreater(float((np.einsum("ij,ij->i", lean, out) > 0.0).mean()), 0.9)
        np.testing.assert_allclose(np.linalg.norm(ends - roots, axis=1), 0.3, atol=0.012)  # as long as they were
        self.assertEqual(told["blades"], int((np.linalg.norm(ends - tips, axis=1) > 1e-6).sum()))
        normals = np.array([entry.vector for entry in bpy.data.objects["Grass"].data.corner_normals])
        self.assertGreater(float(normals[:, 2].min()), 0.99)  # shaded as the hill still

    def test_grass_is_pressed_along_the_hill(self) -> None:
        view = self.meadow(slope=25.0)
        _ = self.do({"do": "tread", "on": "Grass", "by": "Shoe", "reach": 40}, view=view)
        roots, ends = self.blades()
        up = np.array((-math.sin(math.radians(25.0)), 0.0, math.cos(math.radians(25.0))))
        under = np.abs(roots[:, 0]) < 0.12
        under &= np.abs(roots[:, 1]) < 0.28
        high = (ends - roots)[under] @ up
        self.assertGreater(float(high.min()), 0.0)
        self.assertLess(float(high.max()), 0.15)

    def test_what_is_over_the_grass_does_not_press_it(self) -> None:
        view = self.meadow(shoe=(0.0, 0.0, 0.6))
        told = self.do({"do": "tread", "on": "Grass", "by": "Shoe"}, view=view)
        self.assertEqual(told["steps"][0]["blades"], 0)
        self.assertIn("nothing of Grass grows within 40 pixels of Shoe", str(told["notes"]) + str(told["steps"]))
        for step, words in (({"on": "Grass", "by": "Grass"}, "by"), ({"on": "Grass", "by": "Shoe", "flat": 2}, "flat"), ({"on": "Grass", "by": "Sho"}, "Shoe")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, words):
                _ = self.do({"do": "tread", **step}, view=view)


class Hanging(Case):
    """What roots at the brink of a ledge, and in its cracks. In the pictures a pixel is 0.01."""

    def grown(self, *boxes: tuple[tuple[float, float, float], tuple[float, float, float]], **how: Any) -> Any:
        """Strands 0.3 long and 0.1 wide on boxes (their middles and sizes) that are one thing: the corners of each, two by two from its root down."""
        view = self.canvas()
        for at, size in boxes:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=at)
            bpy.context.object.scale = size
        names = [obj.name for obj in bpy.context.scene.objects]
        rows = [[[195, 50 - 10 * k], [205, 50 - 10 * k]] for k in range(4)]
        steps: list[dict[str, Any]] = [{"do": "merge", "op": "JOIN", "on": names[0], "with": names[1:]}] if len(names) > 1 else []
        _ = self.do(*steps, {"do": "poly", "points": [place for row in rows for place in row], "faces": [[2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(3)], "name": "Strand"}, view=view)
        _ = self.do({"do": "coat", "what": "Strand", "on": names[0], "size": [1, 1], "tilt": 0, "turn": 0, "vary": 0, "colours": "OWN", "count": 80, "name": "Grown", **how}, view=view)
        return places(bpy.data.objects["Grown"]).reshape(-1, 4, 2, 3)

    def test_it_hangs_from_the_brink(self) -> None:
        """Rooted at the edge of the top, on every side, and down the wall from there."""
        strands = self.grown(((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)), where="LIP")
        self.assertGreater(len(strands), 60)
        middles = strands.mean(axis=2)
        out = np.abs(middles[..., :2]).max(axis=2)
        np.testing.assert_allclose(out[:, 0], 1.0, atol=0.02)
        np.testing.assert_allclose(middles[:, 0, 2], 1.0, atol=0.02)
        np.testing.assert_allclose(middles[:, 3, 2], 0.7, atol=0.03)
        self.assertGreater(float(out.min()), 0.99)  # not in the wall
        sides = {(int(np.argmax(np.abs(place[:2]))), bool(place[np.argmax(np.abs(place[:2]))] > 0.0)) for place in middles[:, 3]}
        self.assertEqual(len(sides), 4)

    def test_it_hangs_over_what_stands_out(self) -> None:
        """A bulge under the brink holds it off the wall, and below that it hangs plumb; no leaf is torn long on the way."""
        strands = self.grown(((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)), ((0.0, -1.0, 0.75), (1.9, 0.16, 0.2)), where="LIP", count=200)
        middles = strands.mean(axis=2)
        over = (middles[:, 0, 2] > 0.98) & (np.abs(middles[:, 0, 0]) < 0.8) & (middles[:, 0, 1] < 0.0)
        self.assertGreater(int(over.sum()), 8)
        self.assertLess(float(middles[over, 2:, 1].max()), -1.079)
        np.testing.assert_allclose(middles[over, 0, 1], -1.0, atol=0.02)  # and is rooted where it was
        wide = np.linalg.norm(strands[:, :, 0] - strands[:, :, 1], axis=2)
        np.testing.assert_allclose(wide, 0.1, atol=0.005)

    def test_it_roots_in_a_joint(self) -> None:
        """Where a block stands on another, and nowhere on their faces."""
        strands = self.grown(((0.0, 0.0, -0.5), (3.0, 3.0, 1.0)), ((0.0, 0.0, 0.5), (1.0, 1.0, 1.0)), where="CAVITY", toward="UP", count=60)
        roots = strands[:, 0].mean(axis=1)
        beside = np.abs(roots[:, :2]).max(axis=1) - 0.5
        self.assertGreater(len(roots), 30)
        self.assertLess(float(np.abs(beside).max()), 0.16)
        self.assertLess(float(np.abs(roots[:, 2]).max()), 0.16)

    def test_it_spares_what_has_to_stay_in_sight(self) -> None:
        """Nothing hangs before a window under the brink, seen from the front, and on both sides of it as much as ever."""
        bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0.3, -1.0, 0.7))
        bpy.context.object.name = "Window"
        window = bpy.data.objects["Window"]
        view = self.canvas()
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        bpy.context.object.name = "Wall"
        steps = {"do": "poly", "points": [[195, 50], [205, 50], [195, 20], [205, 20]], "faces": [[0, 1, 3, 2]], "name": "Strand"}
        _ = self.do(steps, view=view)
        for where in ({"where": "LIP", "size": [1, 1], "count": 150}, {"where": "SIDE", "size": [0.3, 0.3], "count": 500}):
            for spare in (None, "Window"):
                with self.subTest(where=where["where"], spare=spare):
                    _ = self.do({"do": "coat", "what": "Strand", "on": "Wall", "tilt": 0, "turn": 0, "vary": 0, "colours": "OWN", "name": "Grown", "toward": "DOWN", **where,
                                 **({} if spare is None else {"spare": spare})}, view=view)
                    grown = places(bpy.data.objects["Grown"]).reshape(-1, 4, 3)
                    before = (grown[..., 1] < -0.98).all(axis=1)
                    beside = np.abs(grown[..., 0] - 0.3).min(axis=1)
                    hides = before & (beside < 0.2) & (grown[..., 2].min(axis=1) < 0.9) & (grown[..., 2].max(axis=1) > 0.5)
                    self.assertEqual(bool(hides.any()), spare is None)
                    self.assertGreater(int((before & (beside > 0.35)).sum()), 8)
                    _ = hand.undo()
        window.hide_set(True)
        told = self.do({"do": "coat", "what": "Strand", "on": "Wall", "where": "LIP", "size": [1, 1], "count": 20, "spare": "Window", "colours": "OWN"}, view=view)
        self.assertIn("nothing of 'Window' shows in this view", " ".join(told["notes"]))

    def test_it_says_when_there_is_no_such_place(self) -> None:
        for where, words in (("LIP", "with a drop of 0.3 m beside it"), ("CAVITY", "with a crack about 0.3 m wide")):
            empty()
            bpy.ops.mesh.primitive_uv_sphere_add(radius=3.0, segments=256, ring_count=180)
            with self.subTest(where=where), self.assertRaisesRegex(ValueError, words):
                _ = self.grown(where=where)


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
