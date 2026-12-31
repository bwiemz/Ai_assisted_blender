# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand`` where one step makes a whole thing of a landscape: a cliff from its foot and its skyline, and firs."""

import math
import unittest
from typing import Any

import bmesh
import bpy
import numpy as np
from agent import hand
from agent._nearest import Surface
from agent.hand import _cliff, _eyes, _fir
from agent.hand._growing import Grown as Growing
from agent.hand._meadow import _flowers, _petals
from agent.hand._sun import light_of
from agent.hand._work import FACET, GROWN, SHEER
from hand_cases import Case, places, plane

#: A cliff's foot and skyline in a picture of 480 by 320 pixels.
FOOT, TOP = [[120, 250], [240, 256], [380, 250]], [[120, 120], [200, 70], [290, 110], [380, 50]]


def values_of(mesh: Any, name: str, kind: Any = np.float32) -> Any:
    kept = mesh.attributes[name].data
    out = np.empty(len(kept), dtype=kind)
    kept.foreach_get("value", out)
    return out


def sides_of(mesh: Any) -> Any:
    out = np.empty(3 * len(mesh.polygons), dtype=np.float32)
    mesh.polygons.foreach_get("normal", out)
    return out.reshape(-1, 3)


class Flowers(Case):
    """The flowers of ``meadow``."""

    def grown(self, pixel: float, count: int = 40) -> tuple[Any, Any, Any]:
        """Flowers in grass 0.2 m high whose pixels are this wide: how wide each is, how many vertices each has without its stalk, and their colours."""
        made = Growing()
        ones = np.ones(count)
        up = np.tile([0.0, 0.0, 1.0], (count, 1))
        _flowers(made, np.random.default_rng(3), np.column_stack([np.arange(count) * 10.0, np.zeros((count, 2))]), 0.2 * ones, pixel * ones,
                 np.tile([0.9, 0.9, 0.9], (count, 1)), 0.3 * np.ones((count, 3)), up, widest=0.03)
        heads = made.places[1].reshape(count, -1, 3)
        return np.linalg.norm(heads - heads.mean(axis=1, keepdims=True), axis=2).max(axis=1) * 2.0, heads.shape[1], made.own[1].reshape(count, -1, 3)

    def test_near_by_they_have_petals_and_a_heart(self) -> None:
        wide, vertices, colours = self.grown(0.001)
        self.assertLess(float(wide.max()), 2.6 * 0.03)  # no larger than a flower in grass so high
        self.assertGreater(vertices, 40)
        red, blue = colours[..., 0], colours[..., 2]
        yellow = blue < 0.3 * red
        self.assertTrue((yellow.sum(axis=1) == 7).all())  # the heart, and nothing else of a white flower
        petals = colours[:, :45].reshape(len(colours), 5, 9, 3)
        self.assertGreater(float(np.ptp(petals[:, :, 5, 0], axis=1).mean()), 0.03)  # no petal quite like the next

    def test_far_off_they_are_a_plate_no_smaller_than_one_sees(self) -> None:
        wide, vertices, _colours = self.grown(0.05)
        self.assertEqual(vertices, 7)
        self.assertGreater(float(wide.min()), 1.4 * 0.05)

    def test_every_face_of_a_flower_looks_up(self) -> None:
        places, table, _shade, _heart = _petals(np.random.default_rng(1), 5, np.zeros(5))
        a, b, c = (places[:, table[:, k]] for k in range(3))
        self.assertGreater(float(np.cross(b - a, c - a)[..., 2].min()), 0.0)


class Grown(Case):
    """Cliffs and firs."""

    def outside(self) -> str:
        _ = plane(size=200.0)
        return str(hand.look(stand=(0, -40, 4), toward=(0, 0, 8), lens=32, size=(480, 320))["view"])

    def cliff(self, view: str, **options: Any) -> tuple[dict[str, Any], Any]:
        told = self.do({"do": "cliff", "foot": FOOT, "top": TOP, "on": "Ground", **options}, view=view)["steps"][0]
        return told, bpy.data.objects[told["made"]]

    def test_a_cliff_stands_on_its_foot_and_reaches_its_skyline(self) -> None:
        view = self.outside()
        before = [len(group) for group in (bpy.data.scenes, bpy.data.collections, bpy.data.objects, bpy.data.meshes)]
        told, obj = self.cliff(view, seed=2)
        self.assertEqual([len(group) for group in (bpy.data.scenes, bpy.data.collections, bpy.data.objects, bpy.data.meshes)],
                         [before[0], before[1], before[2] + 1, before[3] + 1])  # nothing of the cutting is left
        self.assertGreater(told["cuts"], 50)
        here = places(obj)
        self.assertLess(float(here[:, 2].min()), -0.5)  # in the ground
        covered = self.seen(view, mode="FLAT")
        alone = np.abs(covered - np.array((0x8D, 0x8A, 0x90)) / 255.0).max(axis=2) < 0.03
        rows, columns = np.nonzero(alone)
        self.assertGreater(len(rows), 9000)
        self.assertTrue(15 < rows.min() < 100, rows.min())  # its tops are about where the skyline is
        self.assertTrue(60 < columns.min() < 150 and 350 < columns.max() < 440, (columns.min(), columns.max()))
        _ = hand.undo()
        self.assertNotIn("Cliff", bpy.data.objects)

    def test_a_firs_lowest_boughs_are_its_longest(self) -> None:
        for seed in range(3):
            tree = _fir._grown(np.random.default_rng(seed), 3.0, 19, 0.1, 0.45, 1)
            there = np.concatenate(tree.places)
            high, out = there[:, 2] / 12.0, np.hypot(there[:, 0], there[:, 1])
            low, above = (float(np.quantile(out[(high > a) & (high < b)], 0.98)) for a, b in ((0.0, 0.2), (0.35, 0.55)))
            self.assertGreater(low, 1.15 * above, seed)

    def test_a_cliff_is_the_same_again(self) -> None:
        view = self.outside()
        made = []
        for seed in (5, 5, 6):
            made.append(places(self.cliff(view, seed=seed)[1]))
            _ = hand.undo()
        np.testing.assert_array_equal(made[0], made[1])
        self.assertNotEqual(len(made[0]), len(made[2]))

    def test_a_cliff_is_whole_above_the_ground_and_knows_its_planes(self) -> None:
        view = self.outside()
        told, obj = self.cliff(view, seed=4, rubble=0)
        mesh = obj.data
        edges = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", edges)
        ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        single = np.bincount(edges, minlength=len(mesh.edges)) % 2 == 1  # four, where two blocks only touch, leave no gap
        self.assertLess(float(places(obj)[ends.reshape(-1, 2)[single].ravel(), 2].max(initial=-1.0)), 0.0)  # open only where it stands in the ground
        planes, sides = values_of(mesh, FACET, np.int32), sides_of(mesh)
        self.assertEqual(int(planes.max()) + 1, told["planes"])
        # Every face looks the way its plane does, but for some wear.
        whole = np.stack([np.bincount(planes, sides[:, k]) for k in range(3)], axis=1)
        whole /= np.maximum(np.linalg.norm(whole, axis=1, keepdims=True), 1e-9)
        room = np.empty(len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("area", room)
        self.assertLess(float(room[np.einsum("nk,nk->n", whole[planes], sides) < 0.9].sum() / room.sum()), 0.05)

    def test_the_ledges_told_of_are_level(self) -> None:
        view = self.outside()
        told, obj = self.cliff(view, seed=2)
        self.assertGreaterEqual(len(told["ledges"]), 3)
        look, rock = _eyes.held(view).view, Surface.of(obj.data)
        near, far = (_eyes.place_at(look, np.array(told["ledges"], dtype=np.float64), depth) for depth in (1.0, 2.0))
        ways = (far - near) / np.linalg.norm(far - near, axis=1, keepdims=True)
        self.assertGreater(float(rock.normals(rock.cast(near - np.array(obj.location[:]), ways)[0])[:, 2].min()), 0.75)

    def test_parted_into_small_triangles_it_is_the_same_surface(self) -> None:
        points = np.array([[0, 0, 0], [4, 0, 0], [4, 1, 0], [0, 1, 0], [0, 0, 1], [4, 0.2, 1.5]], dtype=np.float64)
        faces = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 4], [1, 4, 5]])
        now, corners, own = _cliff._finer(points, faces, np.array([0, 0, 1, 2]), 0.3)
        sides = now[np.roll(corners, -1, axis=1)] - now[corners]
        self.assertLessEqual(float(np.linalg.norm(sides, axis=2).max()), 0.3)

        def room(where: Any, which: Any) -> Any:
            return 0.5 * np.cross(where[which[:, 1]] - where[which[:, 0]], where[which[:, 2]] - where[which[:, 0]])

        # Each part takes the room it took before, looking the same way, and an inner edge has a face on both sides.
        for k, was in enumerate(([0, 1], [2], [3])):
            np.testing.assert_allclose(room(now, corners[own == k]).sum(axis=0), room(points, faces[was]).sum(axis=0), atol=1e-9)
            self.assertAlmostEqual(float(np.linalg.norm(room(now, corners[own == k]), axis=1).sum()), float(np.linalg.norm(room(points, faces[was]), axis=1).sum()))
        ends = np.sort(np.stack([corners, np.roll(corners, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
        pairs, many = np.unique(ends, axis=0, return_counts=True)
        self.assertEqual(set(many.tolist()), {1, 2})
        inner = np.abs(now[pairs]).max(axis=1)
        self.assertTrue((many[(inner[:, 1] < 1e-9) & (inner[:, 2] < 1e-9)] == 2).all())  # from the floor to the wall

    def test_no_great_wall_lies_along_the_light(self) -> None:
        _ = self.outside()
        for side in (-70, -20, 35, 120):
            _ = self.do({"do": "light", "side": side, "height": 30})
            sun = np.array(light_of(bpy.context.scene).comes[:2])
            sun /= np.linalg.norm(sun)
            for facing in np.linspace(-math.pi, math.pi, 41):
                now = _cliff._off_the_sun(float(facing))
                self.assertLess(abs(now - facing), math.radians(11.5))
                for wall in (now, now + 0.5 * math.pi):
                    self.assertGreater(abs(math.cos(wall) * sun[0] + math.sin(wall) * sun[1]), math.sin(math.radians(10.0)))

    def test_a_cliff_stands_in_terraces_of_upright_walls(self) -> None:
        view = self.outside()
        _told, obj = self.cliff(view, seed=3, rubble=0)
        mesh, sides = obj.data, sides_of(obj.data)
        room, middles = np.empty(len(mesh.polygons), dtype=np.float32), np.empty(3 * len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("area", room)
        mesh.polygons.foreach_get("center", middles)
        high = middles.reshape(-1, 3)[:, 2]
        up = high > 0.5
        steep, level = up & (np.abs(sides[:, 2]) < 0.2), up & (sides[:, 2] > 0.9)
        self.assertGreater(float(room[steep].sum()), 0.6 * float(room[up & (sides[:, 2] < 0.9)].sum()))  # its walls are plumb
        shelf = np.bincount((high[level] / (0.1 * high.max())).astype(int), room[level], minlength=10)
        self.assertGreaterEqual(int((shelf > 0.05 * shelf.sum()).sum()), 3)  # level places at several heights
        self.assertGreater(float(room[up & (sides[:, 2] < -0.35)].sum()), 0.0)
        self.assertLess(float(room[up & (sides[:, 2] < -0.35)].sum()), 0.03 * float(room[up].sum()))  # and hardly an overhang

    def test_rock_breaks_towards_the_open_air(self) -> None:
        corners = np.array([(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (0.0, 3.0)])
        sides = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
        wall = Surface(corners, sides)
        rim = np.array((-1.5, 0.0, 1.0))  # of a low block that ends half a metre before the wall
        self.assertFalse(_cliff._free(wall, (rim, np.array((0.7, 0.0, 0.7)), 0.5, "LEDGE")))
        self.assertTrue(_cliff._free(wall, (rim, np.array((-0.7, 0.0, 0.7)), 0.5, "LEDGE")))
        self.assertTrue(_cliff._free(wall, (np.array((-1.0, 0.0, 3.0)), np.array((-0.7, 0.0, 0.7)), 0.5, "CREVICE")))

    def test_what_comes_off_the_middle_of_a_wall_is_thin(self) -> None:
        out = np.array((0.0, -1.0, 0.0))
        for seed in range(12):
            deep = {}
            for kind in ("FLAKE", "SCAR"):
                graph = _cliff._block((np.zeros(3), out, 1.0, kind), np.array((0.0, 0.5 * math.pi)), np.random.default_rng(seed))
                deep[kind] = max(vert.co.y for vert in graph.verts)
                graph.free()
            self.assertLess(deep["FLAKE"], 0.25)
            self.assertGreater(deep["SCAR"], 1.5 * deep["FLAKE"])

    def test_a_cut_that_would_harm_the_rock_is_left_out(self) -> None:
        def box(size: float, at: tuple[float, float, float], turned: bool = False) -> Any:
            graph = bmesh.new()
            _ = bmesh.ops.create_cube(graph, size=size)
            bmesh.ops.translate(graph, vec=at, verts=list(graph.verts))
            if turned:
                bmesh.ops.reverse_faces(graph, faces=list(graph.faces))
            return graph

        mesh = bpy.data.meshes.new("Rock")
        rock = box(2.0, (0.0, 0.0, 0.0))
        rock.to_mesh(mesh)
        rock.free()
        cuts: list[Any] = [lambda: box(0.4, (1.0, 1.0, 0.3)), lambda: box(1.9, (0.2, 0.2, 0.2)), lambda: box(0.4, (-1.0, -1.0, 0.0))]
        mesh, left = _cliff._cut_safely(mesh, cuts, 1.0)
        self.assertEqual(left, 1)
        self.assertAlmostEqual(_cliff._checked(mesh, 1e-4), 8.0 - 2 * 0.2 * 0.2 * 0.4, delta=0.01)
        bpy.data.meshes.remove(mesh)
        torn = bpy.data.meshes.new("Torn")
        torn.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        self.assertTrue(math.isnan(_cliff._checked(torn, 1e-4)))

    def test_finished_a_cliff_has_one_tone_for_each_plane_and_moss_on_what_is_level(self) -> None:
        view = self.outside()
        _told, obj = self.cliff(view, seed=2)
        _ = self.do({"do": "finish", "on": "Cliff", "kind": "ROCK", "corners": 0, "edges": 0, "moss": "#00ff00"}, view=view)
        image = next(entry for entry in bpy.data.images if entry.name == "Cliff_paint")
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(image.size[1], image.size[0], 4)[..., :3]
        mesh = obj.data
        spots = np.empty(2 * len(mesh.loops), dtype=np.float32)
        mesh.uv_layers[0].uv.foreach_get("vector", spots)
        middle = spots.reshape(-1, 3, 2).mean(axis=1)
        own = pixels[(middle[:, 1] * image.size[1]).astype(int), (middle[:, 0] * image.size[0]).astype(int)]
        planes, sides = values_of(mesh, FACET, np.int32), sides_of(mesh)
        green = own[:, 1] > own[:, 0] + 0.2
        self.assertGreater(float(green[sides[:, 2] > 0.95].mean()), 0.6)
        self.assertLess(float(green[np.abs(sides[:, 2]) < 0.3].mean()), 0.001)
        # Between the walls the tone changes more than on any one of them.
        walls = np.flatnonzero(np.abs(sides[:, 2]) < 0.3)
        light = own[walls].mean(axis=1)
        many = np.bincount(planes[walls])
        large = np.flatnonzero(many > 60)
        means = np.array([light[planes[walls] == k].mean() for k in large])
        within = np.array([light[planes[walls] == k].std() for k in large])
        self.assertGreater(len(large), 20)
        self.assertGreater(float(means.std()), 1.5 * float(np.median(within)))
        with self.assertRaisesRegex(ValueError, "moss"):
            _ = self.do({"do": "finish", "on": "Ground", "kind": "CLOTH", "moss": "#00ff00"}, view=view)

    def test_what_a_cliff_cannot_be(self) -> None:
        view = self.outside()
        for wrong, said in (({"foot": [[120, 20], [300, 20]]}, "ground"), ({"top": [[120, 254], [380, 254]]}, "skyline"), ({"masses": 0}, "masses"),
                            ({"on": "Nothing"}, "Nothing"), ({"lean": 3}, "lean")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, said):
                _ = self.cliff(view, **wrong)
        self.assertEqual([obj.name for obj in bpy.data.objects], ["Ground"])
        self.assertFalse([mesh.name for mesh in bpy.data.meshes if mesh.name.startswith(".hand")])

    def test_firs_stand_where_told_and_are_as_high(self) -> None:
        view = self.outside()
        told = self.do({"do": "fir", "at": [[120, 260], [330, 230]], "tall": [180, 90], "on": "Ground"}, view=view)["steps"][0]
        self.assertEqual(told["made"], ["Fir", "Fir.001"])
        near, far = (bpy.data.objects[name] for name in told["made"])
        for obj, metres in ((near, told["metres"][0]), (far, told["metres"][1])):
            here = places(obj)
            self.assertAlmostEqual(float(obj.location.z), 0.0, delta=0.15)
            self.assertAlmostEqual(float(here[:, 2].max()), metres, delta=0.08 * metres)
            self.assertLess(float(here[:, 2].min()), 0.0)  # its foot is in the ground
        self.assertGreater(len(near.data.polygons), 2 * len(far.data.polygons))  # what is far is made of less
        seen = np.nonzero(np.abs(self.seen(view, mode="FLAT") - self.seen(view, mode="FLAT", without="Fir*")).max(axis=2) > 0.05)
        self.assertTrue(70 < seen[0].min() < 95, seen[0].min())
        _ = hand.undo()
        self.assertNotIn("Fir", bpy.data.objects)

    def test_a_fir_is_dark_within_and_light_at_its_tips(self) -> None:
        view = self.outside()
        _ = self.do({"do": "fir", "at": [[240, 260]], "tall": 200, "on": "Ground", "colours": ["#002000", "#208020", "#80c040", "#ffff80"], "bark": "#ff0000"}, view=view)
        obj = bpy.data.objects["Fir"]
        colours = np.empty(4 * len(obj.data.vertices), dtype=np.float32)
        obj.data.color_attributes["Paint"].data.foreach_get("color_srgb", colours)
        colours = colours.reshape(-1, 4)[:, :3]
        wood = values_of(obj.data, SHEER) == 0.0
        self.assertTrue((colours[wood, 0] > 2.0 * colours[wood, 1]).all())
        here = places(obj)
        off = np.hypot(*(here[:, :2] - np.array(obj.location[:2])).T)
        low = ~wood & (here[:, 2] < 0.5 * here[:, 2].max())
        light = colours[:, 1]
        self.assertGreater(float(light[low & (off > np.quantile(off[low], 0.9))].mean()), 1.2 * float(light[low & (off < np.quantile(off[low], 0.3))].mean()))
        self.assertIn(GROWN, obj.data)

    def test_no_sky_comes_through_a_fir_that_is_far_away(self) -> None:
        for seed in (0, 1, 2):
            tree = _fir._grown(np.random.default_rng(seed), 2.4, 16, 0.05, 0.4, 0)
            points = np.concatenate(tree.places)
            corners, sizes = np.concatenate(tree.corners), np.concatenate(tree.sizes)
            starts = np.cumsum(sizes) - sizes
            fans = np.array([(corners[start], corners[start + k], corners[start + k + 1]) for start, size in zip(starts, sizes, strict=True) for k in range(1, size - 1)])
            tree_ = Surface(points, fans)
            level = np.linspace(0.12 * 12.0, 0.85 * 12.0, 40)
            rays = np.array([(x, -10.0, z) for z in level for x in np.linspace(-0.35, 0.35, 9) * 2.4 * (1.0 - z / 12.0)])
            hit = tree_.cast(rays, np.broadcast_to((0.0, 1.0, 0.0), rays.shape))[0] >= 0
            self.assertGreater(float(hit.mean()), 0.97)
            self.assertLess(float(np.concatenate(tree.through).max()), 1.0)

    def test_the_boughs_of_a_fir_are_unlike_and_hang(self) -> None:
        tree = _fir._grown(np.random.default_rng(3), 2.0, 19, 0.1, 0.45, 1)
        points, shine = np.concatenate(tree.places), np.concatenate(tree.through)
        leaves = points[shine > 0.0]
        turn, up = np.arctan2(leaves[:, 1], leaves[:, 0]), leaves[:, 2]
        reach = np.array([np.hypot(*leaves[(np.abs(up - at) < 0.4) & (np.abs(turn - way) < 0.35), :2].T).max(initial=0.0) for at in (2.5, 4.0, 5.5) for way in np.linspace(-2.7, 2.7, 9)])
        self.assertGreater(float(reach.std()), 0.12)
        self.assertGreater(float(np.hypot(*leaves[up < 5.0, :2].T).max()), 1.5 * float(np.hypot(*leaves[up > 9.0, :2].T).max()))
        self.assertTrue(np.isfinite(np.concatenate(tree.normals)).all())
        corners = np.concatenate(tree.corners)
        self.assertEqual(len(corners), int(np.concatenate(tree.sizes).sum()))
        self.assertLess(int(corners.max()), len(points))

    def test_what_a_fir_cannot_be(self) -> None:
        view = self.outside()
        for wrong, said in (({"at": [[100, 5]]}, "nothing at"), ({"colours": ["#112233"]}, "four"), ({"detail": "HIGH"}, "detail"), ({"detail": 3}, "detail"),
                            ({"tall": [100, 200, 300]}, "tall")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, said):
                _ = self.do({"do": "fir", "at": [[240, 260], [300, 250]], **wrong}, view=view)
        self.assertEqual([obj.name for obj in bpy.data.objects], ["Ground"])


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
