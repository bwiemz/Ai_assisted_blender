# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand`` where a scene moves: the wind, what it takes hold of, somebody who waits, and the film of it all."""

import itertools
import json
import math
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path as File
from typing import Any, ClassVar, override

import bpy
import numpy as np
from agent import _eye, hand, hero, image
from agent.hand import (
    _eyes,
    _figure,
    _film,
    _lit,
    _live,
    _moving,
    _path,
    _picture,
    _sky,
)
from agent.hand._work import history
from hand_cases import Case, ball, empty, plane, shown

STILL = [{"at": 0, "stand": [0, -9, 2.5], "toward": [0, 0, 0.6], "lens": 35}, {"at": 1, "stand": [0, -9, 2.5], "toward": [0, 0, 0.6]}]


def blades(name: str = "Grass", count: int = 30, tall: float = 0.5) -> bpy.types.Object:
    """A row of upright blades, each of three triangles' height."""
    spots, faces = [], []
    for k in range(count):
        x, first = -2.0 + 4.0 * k / count, len(spots)
        spots += [(x, 0.0, 0.0), (x + 0.06, 0.0, 0.0), (x, 0.0, 0.5 * tall), (x + 0.06, 0.0, 0.5 * tall), (x + 0.03, 0.0, tall)]
        faces += [(first, first + 1, first + 3, first + 2), (first + 2, first + 3, first + 4)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(spots, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def part_of(obj: bpy.types.Object) -> _eye.Part:
    with _eye.keeping(lambda _part: None) as kept:
        return next(part for part in kept.parts if part.owner.session_uid == obj.session_uid)


def swayed(part: _eye.Part, wind: _moving.Wind, moment: float) -> tuple[Any, Any]:
    """Its matrix and its vertices."""
    found = _moving.sway(part, wind, moment)
    assert found is not None
    return found.matrix, found.points()


def waits(rig: bpy.types.Object, lasts: float) -> dict[str, Any]:
    found = _live.idles(rig, lasts)
    assert found is not None
    return found


class Moves(Case):
    """Where things are at a moment."""

    def test_grass_bends_from_its_roots(self) -> None:
        obj = blades()
        _ = self.do({"do": "sway", "kind": "GRASS", "on": "Grass"}, view=self.canvas())
        part, wind = part_of(obj), _moving.Wind(toward=(1.0, 0.0), much=1.0)
        at = [swayed(part, wind, moment)[1] for moment in (0.0, 1.0, 2.0)]
        rest = np.array([vertex.co[:] for vertex in obj.data.vertices])
        root = rest[:, 2] < 1e-6
        for places in at:
            np.testing.assert_allclose(places[root], rest[root], atol=1e-6)
        away = np.array([np.linalg.norm(places - rest, axis=1) for places in at])
        tips, middles = rest[:, 2] > 0.45, (rest[:, 2] > 0.2) & (rest[:, 2] < 0.3)
        self.assertGreater(float(away[:, tips].max()), 0.03)
        self.assertGreater(float(away[:, tips].mean()), 2.0 * float(away[:, middles].mean()))
        self.assertGreater(float(np.abs(at[1] - at[0]).max()), 0.01)
        # What bends comes lower, and gets no longer.
        self.assertLessEqual(float(max(places[tips, 2].max() for places in at)), 0.5 + 1e-5)

    def test_what_nothing_was_said_of_stands_still(self) -> None:
        obj = blades()
        view = self.canvas()
        self.assertIsNone(_moving.sway(part_of(obj), _moving.Wind(), 1.0))
        _ = self.do({"do": "sway", "kind": "TREE", "on": "Grass"}, view=view)
        self.assertIsNotNone(_moving.sway(part_of(obj), _moving.Wind(), 1.0))
        self.assertIsNone(_moving.sway(part_of(obj), _moving.Wind(much=0.0), 1.0))
        _ = self.do({"do": "sway", "kind": "STILL", "on": "Grass"}, view=view)
        self.assertNotIn(_moving.SWAYS, obj)

    def test_a_petal_goes_down_the_wind_and_comes_again(self) -> None:
        obj = blades("Petal", 1, 0.1)
        _ = self.do({"do": "sway", "kind": "BLOWN", "on": "Petal"}, view=self.canvas())
        part, wind = part_of(obj), _moving.Wind(toward=(1.0, 0.0), much=0.5)
        ways = np.array([swayed(part, wind, 0.05 * k)[0] for k in range(600)])
        x, size = ways[:, 0, 3], np.linalg.norm(ways[:, :3, 0], axis=1)
        steps = np.diff(x)
        self.assertGreater(float(np.median(steps)), 0.0)  # with the wind
        back = np.flatnonzero(steps < -1.0)
        self.assertGreater(len(back), 1)
        self.assertLess(float(size[back].max()), 0.1)  # and where it jumps back it is too small to be seen
        self.assertGreater(float(size.max()), 0.99)

    def test_a_bird_goes_round(self) -> None:
        obj = blades("Bird", 2, 0.3)
        _ = self.do({"do": "sway", "kind": "FLIES", "on": "Bird"}, view=self.canvas())
        part = part_of(obj)
        spots = np.array([swayed(part, _moving.Wind(), 0.25 * k)[0] for k in range(200)])[:, :3, 3]
        speeds = np.linalg.norm(np.diff(spots, axis=0), axis=1) / 0.25
        self.assertGreater(float(speeds.min()), 5.0)
        self.assertLess(float(speeds.max()), 20.0)
        self.assertLess(float(np.linalg.norm(spots - spots[0], axis=1).max()), 120.0)

    def test_the_wind_is_kept_and_taken_back(self) -> None:
        _ = plane()
        view = hand.look(stand=(0, -8, 4), toward=(0, 0, 0), size=400)["view"]
        told = self.do({"do": "wind", "toward": [[100, 150], [300, 150]], "much": 0.8}, view=view)
        self.assertTrue(any("sway" in note for note in told["notes"]), told["notes"])
        found = _moving.wind_of(bpy.context.scene)
        self.assertAlmostEqual(found.toward[0], 1.0, delta=0.02)
        self.assertEqual(found.much, 0.8)
        _ = self.do({"do": "wind", "gusts": 40}, view=view)
        found = _moving.wind_of(bpy.context.scene)
        self.assertEqual((found.much, found.gusts), (0.8, 40.0))
        _ = hand.undo(2)
        self.assertNotIn(_moving.WIND, bpy.context.scene)

    def test_clouds_drift_over_a_sky_that_stays(self) -> None:
        view = hand.look(stand=(0, 0, 2), toward=(0, 100, 30), size=400)["view"]
        _ = self.do({"do": "sky", "colours": ["#e8c0a0", "#5a7ab0"], "texture": 1024, "drifts": True}, view=view)
        x, y = np.meshgrid(np.linspace(-0.4, 0.4, 60), np.linspace(0.1, 0.6, 40))
        ways = np.column_stack([x.ravel(), np.ones(x.size), y.ravel()])
        ways /= np.linalg.norm(ways, axis=1)[:, None]

        def seen_at(moment: float) -> Any:
            with _moving.at(moment):
                found = _sky.sky_at(ways)
            assert found is not None
            return found

        np.testing.assert_allclose(seen_at(0.0), seen_at(20.0), atol=1e-6)  # nothing on it yet
        _ = self.do({"do": "cloud", "kind": "CUMULUS", "path": [[120, 110], [280, 90]], "width": 70, "colour": "#ffffff"}, view=view)
        still, later, soon = _sky.sky_at(ways), seen_at(20.0), seen_at(0.05)
        assert still is not None
        self.assertGreater(float(np.abs(later - still).max()), 0.1)
        self.assertLess(float(np.abs(soon - seen_at(0.0)).max()), 0.1)  # slowly
        plain = np.abs(still - still.reshape(40, 60, 3)[:, [0]].repeat(60, 1).reshape(-1, 3)).max(axis=1) < 0.02
        self.assertGreater(int(plain.sum()), 200)

    def test_steps_say_what_is_wrong(self) -> None:
        _ = blades(), plane()
        view = hand.look(stand=(0, -8, 4), toward=(0, 0, 3), size=400)["view"]
        for step, words in (({"do": "sway", "kind": "GRAS", "on": "Grass"}, "GRASS"), ({"do": "sway", "kind": "GRASS"}, "on:"),
                            ({"do": "sway", "kind": "HAIR", "on": "Grass"}, "worn"), ({"do": "wind", "toward": [[5, 5], [300, 200]]}, "sky"),
                            ({"do": "wind", "toward": [[200, 200]]}, "toward"), ({"do": "idle"}, "skeleton|figure")):
            with self.subTest(step=step), self.assertRaisesRegex((ValueError, TypeError), words):
                _ = self.do(step, view=view)


class Seen(Case):
    """Pictures of what moved."""

    view: _eye.View = _eyes.free(np.array((0.0, -9.0, 2.5)), np.array((0.0, 0.0, 0.6)), 35.0, 320, 180)

    def sight(self, move: Any, lively: Any = ()) -> _eye.Sight:
        with _eye.keeping(move, lively):
            sight = _eye.see(self.view, extra=_picture.whole_skin)
            for k in np.unique(sight.part[sight.part >= 0]).tolist():
                _ = sight.table(k)
            return sight

    def test_a_thing_is_drawn_where_it_moved_to(self) -> None:
        """As if it had been put there, and the scene is as it was."""
        obj, _ground = ball(at=(-1.0, 0.0, 1.0)), plane()
        turned = np.eye(4)
        turned[:3, 3] = 1.5, 0.4, 0.3
        def shifted(part: _eye.Part) -> _eye.Moved | None:
            return _eye.Moved(matrix=turned @ part.matrix) if part.owner.name == "Ball" else None

        moved = self.sight(shifted, {obj.session_uid})
        self.assertEqual(tuple(obj.location), (-1.0, 0.0, 1.0))
        obj.location = 0.5, 0.4, 1.3
        bpy.context.view_layer.update()
        put = _eye.see(self.view, extra=_picture.whole_skin)
        self.assertEqual([part.owner.name for part in moved.parts], [part.owner.name for part in put.parts])
        np.testing.assert_array_equal(moved.part, put.part)
        np.testing.assert_allclose(moved.depth, put.depth, rtol=1e-6)

    def test_other_vertices_are_drawn_as_a_changed_mesh_is(self) -> None:
        obj, _ground = ball(at=(0.0, 0.0, 1.0)), plane()
        points = np.array([vertex.co[:] for vertex in obj.data.vertices], dtype=np.float32) * np.float32((1.4, 1.0, 0.6))
        def flattened(part: _eye.Part) -> _eye.Moved | None:
            return _eye.Moved(positions=points) if part.owner.name == "Ball" else None

        moved = self.sight(flattened, {obj.session_uid})
        obj.data.vertices.foreach_set("co", points.ravel())
        obj.data.update()
        bpy.context.view_layer.update()
        put = _eye.see(self.view, extra=_picture.whole_skin)
        np.testing.assert_array_equal(moved.part, put.part)
        np.testing.assert_allclose(moved.depth, put.depth, rtol=1e-6)

    def test_positions_have_to_fit(self) -> None:
        import _agent
        obj = ball()
        with self.assertRaises(ValueError):
            _ = _agent.raster_view(obj.data, np.eye(4).ravel().tolist(), 16, 16, "DEPTH", positions=np.zeros((5, 3), dtype=np.float32))

    def test_gravel_close_by(self) -> None:
        """A ground has it where one stands, a hill far off has not."""
        _ = plane("Ground", size=400.0)
        steps = [{"do": "light", "side": -30, "height": 40}, {"do": "land", "on": "Ground", "gravel": 1}]
        near, far = (_eyes.free(np.array((0.0, 0.0, z)), np.array((0.0, 3.0 * z, 0.0)), 35.0, 240, 135) for z in (1.6, 60.0))

        def spread(view: _eye.View) -> float:
            sight = _eye.see(view, extra=_picture.whole_skin)
            middle = _lit.lit(sight, None)[50:120, 60:180, :3]
            return float(np.abs(np.diff(middle, axis=1)).mean())

        _ = self.do(steps[0], view=self.canvas())
        plain, wide = spread(near), spread(far)
        told = self.do(steps[1], view=self.canvas())
        self.assertEqual(told["steps"][0], {"do": "land", "on": "Ground", "gravel": 1})
        self.assertGreater(spread(near), plain + 0.004)
        self.assertAlmostEqual(spread(far), wide, delta=0.002)
        _ = hand.undo()
        self.assertAlmostEqual(spread(near), plain, delta=1e-4)
        with self.assertRaisesRegex(ValueError, "on:"):
            _ = self.do({"do": "land", "gravel": 1}, view=self.canvas())

    def test_a_film_that_nothing_moves_in_is_the_picture(self) -> None:
        _ = ball(at=(0.0, 0.0, 1.0)), plane()
        _ = self.do({"do": "light", "side": -30, "height": 40}, view=self.canvas())
        alone = _lit.lit(_eye.see(self.view, extra=_picture.whole_skin), None)
        filmed = alone
        with _eye.keeping(lambda _part: None):
            for _again in range(2):  # the second from what the first left
                filmed = _lit.lit(_eye.see(self.view, extra=_picture.whole_skin), None)
        # Its shadows lie on a grid of their own, so their soft borders may differ by a little.
        self.assertLess(float(np.abs(filmed - alone).mean()), 0.004)
        self.assertLess(float(np.quantile(np.abs(filmed - alone), 0.98)), 0.03)


class Ways(unittest.TestCase):
    """The way of a camera."""

    KEYS: ClassVar[list[dict[str, Any]]] = [
        {"at": 0, "stand": [0, 0, 1], "toward": [0, 1, 1], "lens": 50}, {"at": 2, "stand": [1, 3, 2], "toward": [4, 40, 1]},
        {"at": 5, "stand": [0, 9, 4], "toward": [-3, 80, 9], "lens": 25}, {"at": 7, "stand": [-4, 12, 4], "toward": [-9, 90, 20]}]

    def test_it_passes_every_key(self) -> None:
        way = _path.Path(self.KEYS)
        self.assertEqual(way.lasts, 7.0)
        lens = 50.0
        for key in self.KEYS:
            found, lens = way.at(key["at"]), key.get("lens", lens)
            np.testing.assert_allclose(found["stand"], key["stand"], atol=1e-9)
            np.testing.assert_allclose(found["toward"], key["toward"], atol=1e-6)
            self.assertAlmostEqual(found["lens"], lens, places=6)

    def test_it_goes_without_a_jolt(self) -> None:
        way = _path.Path(self.KEYS)
        spots = np.array([way.at(0.01 * k)["stand"] for k in range(701)])
        speeds = np.diff(spots, axis=0) / 0.01
        self.assertLess(float(np.linalg.norm(speeds[0])), 0.05)
        self.assertLess(float(np.linalg.norm(speeds[-1])), 0.05)
        self.assertLess(float(np.linalg.norm(np.diff(speeds, axis=0), axis=1).max()), 0.12)

    def test_what_is_no_way(self) -> None:
        for keys, words in ((self.KEYS[:1], "two"), ([self.KEYS[1], self.KEYS[0]], "one after the other"),
                            ([{"at": 0, "stand": [0, 0, 0], "toward": [0, 0, 0]}, self.KEYS[1]], "stands on")):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                _ = _path.Path(keys)


class Lens(Case):
    """What a lens blurs, and making a picture smaller."""

    def test_what_lies_behind_is_blurred_and_nothing_else(self) -> None:
        near, _far = ball("Near", at=(0.0, -7.0, 2.2), radius=0.25), [ball(f"Far{k}", at=(-6.0 + 1.0 * k, 12.0, 2.0), radius=0.12) for k in range(13)]
        view = _eyes.free(np.array((0.0, -9.0, 2.5)), np.array((0.0, -7.0, 2.2)), 50.0, 480, 270)
        sight = _eye.see(view)
        top = np.zeros((270, 480, 4), dtype=np.float32)
        top[...] = 0.1, 0.1, 0.8, 1.0
        owners = np.array([part.owner.name for part in sight.parts] + [""])
        top[owners[sight.part] == near.name] = 1.0, 0.0, 0.0, 1.0
        far = np.char.startswith(owners[sight.part], "Far")
        top[far] = 1.0, 1.0, 1.0, 1.0
        after = top.copy()
        _film.focused(sight, after, 2.0, 50.0, 1.4)
        own = owners[sight.part] == near.name
        np.testing.assert_allclose(after[own], top[own], atol=1e-5)
        self.assertLess(float(after[~own][:, 0].max()), 0.98)  # the white ones have gone into the sky
        self.assertGreater(float(np.abs(after[far] - top[far]).mean()), 0.1)
        # None of the red one gets into what is behind it.
        green, red = after[~own][:, 1], after[~own][:, 0]
        self.assertLess(float((red - green).max()), 0.02)
        same = top.copy()
        _film.focused(sight, same, 400.0, 28.0, 8.0)
        np.testing.assert_array_equal(same, top)

    def test_a_blur_goes_away_little_by_little(self) -> None:
        # As in a film whose camera goes away from her: what is behind gets clear from one picture to the next, and nowhere at once.
        _far = ball("Far", at=(0.0, 12.0, 2.0), radius=0.12)
        view = _eyes.free(np.array((0.0, -9.0, 2.5)), np.array((0.0, -7.0, 2.2)), 50.0, 480, 270)
        sight = _eye.see(view)
        rng = np.random.default_rng(1)
        top = np.ones((270, 480, 4), dtype=np.float32)
        top[..., :3] = np.repeat(np.repeat(rng.random((90, 160, 1), dtype=np.float32), 3, axis=0), 3, axis=1)
        clear, told = np.abs(np.diff(top[..., 0], axis=1)).mean(), list[float]()
        for stop in 1.5 * 1.06 ** np.arange(70):
            after = top.copy()
            _film.focused(sight, after, 2.0, 50.0, float(stop))
            told.append(float(np.abs(np.diff(after[..., 0], axis=1)).mean() / clear))
        self.assertLess(told[0], 0.2)
        self.assertGreater(told[-1], 0.98)
        steps = np.diff(told)
        self.assertGreater(float(steps.min()), -0.01)
        self.assertLess(float(steps.max()), 0.06, told)

    def test_smaller(self) -> None:
        rng = np.random.default_rng(3)
        full = np.repeat(np.repeat(rng.random((9, 16, 4), dtype=np.float32), 30, axis=0), 30, axis=1)
        for wide, tall in ((320, 180), (240, 136), (480, 270)):
            small = _film.reduced(full, wide, tall)
            self.assertEqual(small.shape, (tall, wide, 4))
            self.assertAlmostEqual(float(small.mean()), float(full.mean()), delta=0.004)
        np.testing.assert_array_equal(_film.reduced(full, 480, 270), full)
        even = _film.reduced(np.full((90, 160, 4), 0.37, dtype=np.float32), 100, 56)
        np.testing.assert_allclose(even, 0.37, atol=1e-5)


class Films(Case):
    """Drawing one."""

    folder: str = ""

    @override
    def setUp(self) -> None:
        super().setUp()
        _ = blades(), plane()
        view = self.canvas()
        _ = self.do({"do": "light", "side": -30, "height": 40}, {"do": "sway", "kind": "GRASS", "on": "Grass"}, {"do": "wind", "much": 1.0}, view=view)
        self.folder = tempfile.mkdtemp(prefix="agent_film_")
        self.addCleanup(shutil.rmtree, self.folder, True)

    def film(self, **options: Any) -> dict[str, Any]:
        return dict(hand.film(STILL, self.folder, **{"size": [128, 72], "fps": 4, "finer": 1.5, **options}))

    def test_it_goes_on_where_it_was_left_off(self) -> None:
        told = self.film(seconds=0)
        self.assertEqual((told["pictures"], told["drawn"], told["left"], told["film"]), (4, 1, 3, None))
        first = File(self.folder, "00000.png")
        was = first.stat().st_mtime_ns
        told = self.film()
        self.assertEqual((told["drawn"], told["left"]), (3, 0))
        self.assertEqual(first.stat().st_mtime_ns, was)
        self.assertEqual(self.film()["drawn"], 0)
        drawn = [image.read(File(self.folder, f"{k:05d}.png"), origin="TOP") for k in range(4)]
        self.assertEqual(drawn[0].shape, (72, 128, 4))
        self.assertGreater(float(np.abs(drawn[2] - drawn[0]).max()), 0.03)  # the blades moved
        np.testing.assert_allclose(drawn[2][:15], drawn[0][:15], atol=0.01)  # and nothing over them
        self.assertEqual(shown(told).shape[1], 4 * 128)
        if shutil.which("ffmpeg") and told["film"] is not None:
            self.assertGreater(File(told["film"]).stat().st_size, 500)
        else:
            self.assertTrue(any("ffmpeg" in note for note in told["notes"]), told["notes"])
        self.assertFalse([entry.name for entry in File(self.folder).iterdir() if entry.name.startswith(".")])

    def test_several_blenders_share_it(self) -> None:
        """Each begins with its own part, leaves alone what another is at, and helps with the rest."""
        self.assertEqual([_film._order(7, which, 3) for which in range(3)], [[0, 1, 3, 2, 6, 5, 4], [2, 3, 6, 5, 4, 1, 0], [4, 5, 6, 1, 0, 3, 2]])
        self.assertEqual(self.film(share=[1, 2], seconds=0)["drawn"], 1)
        self.assertTrue(File(self.folder, "00002.png").exists())
        other = File(self.folder, ".00000.begun")  # another Blender is at the first one
        other.touch()
        told = self.film(share=[1, 2])
        self.assertEqual((told["drawn"], told["left"]), (2, 1))
        self.assertTrue(File(self.folder, "00001.png").exists())
        self.assertFalse(File(self.folder, "00000.png").exists())
        ago = time.time() - 3600.0  # it ended without it
        os.utime(other, (ago, ago))
        told = self.film(share=[1, 2])
        self.assertEqual((told["drawn"], told["left"]), (1, 0))
        self.assertFalse([entry.name for entry in File(self.folder).iterdir() if entry.name.startswith(".")])

    def test_grass_that_was_changed_moves_as_it_is_now(self) -> None:
        """Another film of it does not take up how it was."""
        grass = plane("Grass", size=2.0, cuts=2)
        grass[_moving.SWAYS] = json.dumps(["GRASS", 1.0])
        way = [{"at": 0, "stand": [0, -5, 3], "toward": [0, 0, 0]}, {"at": 1, "stand": [1, -5, 3], "toward": [0, 0, 0]}]
        with tempfile.TemporaryDirectory(prefix="agent_film_") as folder:
            for name, cuts in (("one", 2), ("two", 5)):
                old, grass.data = grass.data, plane(f"New{cuts}", size=2.0, cuts=cuts).data
                bpy.data.meshes.remove(old)
                self.assertEqual(hand.film(way, str(File(folder, name)), size=[64, 36], fps=2, finer=1)["left"], 0)
                self.assertFalse(_moving._rooted)

    def test_until(self) -> None:
        told = self.film(until=0.5)
        self.assertEqual((told["drawn"], told["left"]), (2, 2))

    def test_a_folder_holds_one_film(self) -> None:
        _ = self.film(seconds=0)
        for options in ({"fps": 5}, {"size": [64, 64]}, {"focus": [0, 0, 1]}):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, "another folder"):
                _ = self.film(**options)
        _ = self.do({"do": "wind", "much": 0.3}, view=self.canvas())
        with self.assertRaisesRegex(ValueError, "wind"):
            _ = self.film()

    def test_the_scene_stays_as_it_is(self) -> None:
        obj = bpy.data.objects["Grass"]
        before = [vertex.co[:] for vertex in obj.data.vertices]
        many = len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.images)
        _ = self.film(until=0.5)
        self.assertEqual([vertex.co[:] for vertex in obj.data.vertices], before)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.images)), many)
        self.assertIsNone(_eye.kept())
        self.assertIsNone(_moving.now())

    def test_what_is_wrong_is_said(self) -> None:
        for way, options, words in ((STILL[:1], {}, "two"), ([{"at": 0, "stand": [0, 0, 0]}], {}, "toward"), ([{**STILL[0], "at": 1}, {**STILL[1], "at": 2}], {}, "second 0"),
                                    ([{**STILL[0], "zoom": 3}, STILL[1]], {}, "zoom"), (STILL, {"size": [65, 64]}, "even"), (STILL, {"share": [2, 2]}, "share"),
                                    (STILL, {"focus": "Nobody"}, "Nobody"), (STILL, {"size": [3840, 2160], "finer": 4}, "finer")):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                _ = hand.film(way, self.folder, **options)


class Waits(Case):
    """Somebody who stands there."""

    rig: ClassVar[bpy.types.Object]
    body: ClassVar[bpy.types.Object]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        super().setUpClass()
        empty()
        _ = hero.base_character()
        cls.rig = next(obj for obj in bpy.data.objects if obj.type == 'ARMATURE')
        cls.body = max((obj for obj in bpy.data.objects if obj.type == 'MESH' and obj.find_armature() == cls.rig), key=lambda obj: len(obj.data.vertices))

    @override
    def setUp(self) -> None:  # the figure stays
        history.clear()
        _eyes.forget()
        for key in [key for key in dict(bpy.context.scene.items()) if key.startswith("agent_hand")]:
            del bpy.context.scene[key]
        for key in [key for key in dict(self.rig.items()) if key.startswith("agent_hand")]:
            del self.rig[key]

    def strip(self, name: str, kind: str) -> bpy.types.Object:
        """A strip that hangs down the figure's back from its head."""
        bone = self.rig.pose.bones["head"]
        top = np.array(self.rig.matrix_world @ bone.head)
        behind = np.array((0.0, 0.16, 0.06))
        spots = [tuple(top + behind + (x, 0.0, -0.02 * k)) for k in range(36) for x in (-0.03, 0.0, 0.03)]
        faces = [(3 * k + c, 3 * k + c + 1, 3 * k + c + 4, 3 * k + c + 3) for k in range(35) for c in range(2)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(spots, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        group = obj.vertex_groups.new(name="head")
        group.add(range(len(spots)), 1.0, 'REPLACE')
        obj.modifiers.new("Armature", 'ARMATURE').object = self.rig
        obj[_moving.SWAYS] = json.dumps([kind, 1.0])
        bpy.context.view_layer.update()

        def gone() -> None:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh)

        self.addCleanup(gone)
        return obj

    def worn(self, figure: _figure.Figure, part: _eye.Part) -> Any:
        found = figure.moved(part)
        assert found is not None
        return found.points()

    def test_it_is_told_and_taken_back(self) -> None:
        view = self.canvas()
        told = self.do({"do": "idle", "on": self.rig.name, "looks": [[0, 0, 0], [2, 25, -3]], "much": 0.8}, view=view)
        self.assertEqual(told["steps"][0]["figure"], self.rig.name)
        self.assertTrue(any("stiff" in note for note in told["notes"]), told["notes"])
        self.assertEqual(json.loads(self.rig[_live.IDLE])["looks"], [[0.0, 0.0, 0.0], [2.0, 25.0, -3.0]])
        _ = self.do({"do": "idle", "on": self.rig.name, "blinks": [1, 3.5]}, view=view)
        kept = waits(self.rig, 10.0)
        self.assertEqual((kept["blinks"], kept["much"]), ([1.0, 3.5], 0.8))
        _ = self.do({"do": "idle", "on": self.rig.name, "blinks": "AUTO"}, view=view)
        own = waits(self.rig, 30.0)["blinks"]
        self.assertGreater(len(own), 4)
        self.assertTrue(all(0.0 < b - a < 7.0 for a, b in itertools.pairwise(own)))
        _ = self.do({"do": "idle", "on": self.rig.name, "off": True}, view=view)
        self.assertIsNone(_live.idles(self.rig, 10.0))
        _ = hand.undo(4)
        self.assertNotIn(_live.IDLE, self.rig)
        for step, words in (({"looks": [[2, 0, 0], [1, 0, 0]]}, "one after"), ({"looks": [[0, 200, 0]]}, "75"), ({"holds": {self.body.name: "head"}}, "hand_l"),
                            ({"blinks": "OFTEN"}, "AUTO")):
            with self.subTest(step=step), self.assertRaisesRegex((ValueError, TypeError), words):
                _ = self.do({"do": "idle", "on": self.rig.name, **step}, view=view)

    def test_it_breathes_over_feet_that_stay(self) -> None:
        figure = _figure.Figure(self.rig, [self.body], _moving.Wind(), looks=[(0, 0, 0), (2, 30, 0)])
        at = np.array([figure.bones(0.25 * k) for k in range(60)])

        def went(bone: str) -> Any:
            place = np.append(figure.heads[figure.index[bone]], 1.0)
            return at[:, figure.index[bone]] @ place

        for foot in ("foot_l", "foot_r"):
            self.assertLess(float(np.ptp(went(foot)[:, :3], axis=0).max()), 2e-3)
        for bone, least in (("pelvis", 0.002), ("head", 0.004)):
            far = float(np.linalg.norm(np.ptp(went(bone)[:, :3], axis=0)))
            self.assertGreater(far, least)
            self.assertLess(far, 0.12)
        # Its head has turned to its left, and that by about as much as it was told.
        turn = at[-1, figure.index["head"], :3, :3] @ at[0, figure.index["head"], :3, :3].T
        angle = math.degrees(math.acos(float(np.clip((np.trace(turn) - 1.0) / 2.0, -1.0, 1.0))))
        self.assertAlmostEqual(angle, 30.0, delta=6.0)
        self.assertGreater(float(turn[1, 0]), 0.3)

    def test_hair_hangs_on_it_and_blows(self) -> None:
        obj = self.strip("Tail", "HAIR")
        wind = _moving.Wind(toward=(1.0, 0.0), much=1.0)
        figure = _figure.Figure(self.rig, [self.body, obj], wind)
        told = figure.play(48, 24.0)
        self.assertEqual(len(told), 1)
        self.assertGreater(told[0]["knots"], 10)
        part = part_of(obj)
        at = []
        for moment in (0.0, 0.7, 1.4, 1.9):
            with _moving.at(moment):
                at.append(self.worn(figure, part))
        rest = np.array([vertex.co[:] for vertex in obj.data.vertices])
        away = np.array([np.linalg.norm(places - rest, axis=1) for places in at])
        self.assertLess(float(away[:, :6].max()), 0.03)  # its top goes with the head
        self.assertGreater(float(away[:, -6:].max()), 0.02)
        self.assertLess(float(away.max()), 0.5)
        along = np.array([np.linalg.norm(places[3:] - places[:-3], axis=1) for places in at])
        self.assertLess(float(np.abs(along / 0.02 - 1.0).max()), 0.6)  # it is not drawn out like rubber
        self.assertTrue(np.isfinite(np.array(at)).all())

    def test_a_pin_goes_with_the_hair_it_is_on(self) -> None:
        obj = self.strip("Tail", "HAIR")
        spot = np.array(obj.data.vertices[-2].co)
        pin = ball("Pin", at=tuple(spot), radius=0.02)
        self.addCleanup(lambda: bpy.data.objects.remove(pin))
        pin.parent = obj
        bpy.context.view_layer.update()
        figure = _figure.Figure(self.rig, _figure.worn_by(self.rig), _moving.Wind(toward=(1.0, 0.0), much=1.0))
        _ = figure.play(48, 24.0)
        parts = part_of(obj), part_of(pin)
        far = 0.0
        for moment in (0.6, 1.2, 1.9):
            with _moving.at(moment):
                hair, places = (self.worn(figure, part) for part in parts)
            middle = parts[1].matrix[:3, :3] @ places.mean(axis=0) + parts[1].matrix[:3, 3]
            far = max(far, float(np.linalg.norm(hair[-2] - spot)))
            self.assertLess(float(np.linalg.norm(middle - hair[-2])), 0.02)
        self.assertGreater(far, 0.02)

    def test_a_cloth_smaller_than_the_net_is_fine(self) -> None:
        obj = self.strip("Patch", "CLOTH")
        for vertex in obj.data.vertices:
            vertex.co = obj.data.vertices[0].co + 0.02 * (vertex.co - obj.data.vertices[0].co)
        bpy.context.view_layer.update()
        figure = _figure.Figure(self.rig, [self.body, obj], _moving.Wind())
        self.assertEqual(figure.play(6, 24.0)[0]["knots"], 1)
        with _moving.at(0.2):
            self.assertTrue(np.isfinite(self.worn(figure, part_of(obj))).all())

    def test_a_hand_keeps_what_it_holds(self) -> None:
        hold = np.array(self.rig.matrix_world @ self.rig.pose.bones["hand_l"].head)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.02, depth=2.0 * hold[2], location=(*hold[:2], hold[2]))
        staff = bpy.context.object
        staff.name = "Staff"
        self.addCleanup(lambda: bpy.data.objects.remove(staff))
        _ = self.do({"do": "idle", "on": self.rig.name, "holds": {"Staff": "hand_l"}}, view=self.canvas())
        self.assertIn(staff.name, [obj.name for obj in _figure.worn_by(self.rig)])
        figure = _figure.Figure(self.rig, _figure.worn_by(self.rig), _moving.Wind(), much=2.0)
        part = part_of(staff)
        rest = np.array([vertex.co[:] for vertex in staff.data.vertices])
        foot = rest[:, 2] < 0.0
        for moment in (0.0, 1.5, 3.0):
            with _moving.at(moment):
                places = self.worn(figure, part)
            self.assertLess(float(np.linalg.norm(places[foot] - rest[foot], axis=1).max()), 0.01)
            bones = figure.bones(moment)
            hand_now = (bones[figure.index["hand_l"]] @ np.append(figure.heads[figure.index["hand_l"]], 1.0))[:3] + figure.middle
            middle = places.mean(axis=0) + np.array(staff.matrix_world.translation)
            self.assertLess(float(np.linalg.norm((hand_now - middle)[:2])), 0.03)

    def test_a_film_of_it(self) -> None:
        _ = self.strip("Tail", "HAIR")
        _ = self.do({"do": "idle", "on": self.rig.name}, view=self.canvas())
        with tempfile.TemporaryDirectory(prefix="agent_film_") as folder:
            way = [{"at": 0, "stand": [2.5, 2.5, 1.5], "toward": self.body.name, "lens": 40}, {"at": 1, "stand": [2.0, 2.8, 1.5], "toward": self.body.name}]
            told = hand.film(way, folder, size=[96, 54], fps=3, finer=1, focus=self.body.name, stop=2)
            self.assertEqual((told["drawn"], told["left"]), (3, 0))
            self.assertTrue(File(folder, "hangs0_0.npy").exists())
            self.assertEqual(np.load(File(folder, "hangs0_0.npy")).shape[0], 3)


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
