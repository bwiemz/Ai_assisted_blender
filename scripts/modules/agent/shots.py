# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Camera angles to choose from, for whatever the scene is: an object, a character, a room, a landscape.

``suggest`` tries a few thousand viewpoints and keeps the best of each sort, such as a room from its corner,
from its door, close on a laid table, and from above with its walls gone. A good one has the subject whole
and unhidden, nothing in front of the lens, several things to look at, near and far, and never the edge of
the world. ``take`` puts the scene's camera there.

Typical use::

    found = agent.shots.suggest(sheet="/tmp/shots.png")   # six, drawn side by side and numbered
    agent.shots.take(3)                                     # the third; or by its name
    agent.shots.suggest("Teapot", count=3)
"""

from __future__ import annotations

__all__ = ("RECORD", "pictures", "suggest", "suggested", "take")

import json
import math
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Quaternion, Vector

from . import image as _image
from ._nearest import Surface
from ._numbers import shown, whole
from ._result import returns
from ._stage import Stage, Subject, sphere, stage, subject_of
from .schema import suggest as _suggest

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

#: The scene's custom property that holds what was suggested last, as JSON.
RECORD = "agent_shots"
#: On the camera that ``take`` made: the shot it stands at. It is moved by the next.
MARK = "agent_shot"
_ACROSS = 30  # rays along the longer side of a picture that is weighed
_MOST = 7000  # viewpoints weighed at once


@dataclass(eq=False)
class _Views:
    """Viewpoints of one sort, ``eye`` and ``way`` n x 3 and the rest n."""

    eye: Floats
    way: Floats
    lens: Floats
    rise: Floats
    #: How good each is before it is looked through.
    prior: Floats

    def __len__(self) -> int:
        return len(self.eye)

    def only(self, chosen: npt.NDArray[Any]) -> _Views:
        return _Views(self.eye[chosen], self.way[chosen], self.lens[chosen], self.rise[chosen], self.prior[chosen])


def _views(eye: Any, way: Any, lens: Any, rise: Any = 0.0, prior: Any = 0.0) -> _Views:
    eye, way = np.atleast_2d(np.asarray(eye, dtype=np.float64)), np.atleast_2d(np.asarray(way, dtype=np.float64))
    n = max(len(eye), len(way))

    def spread(value: Any) -> Floats:
        return np.broadcast_to(np.asarray(value, dtype=np.float64), (n,)).copy()
    way = way / np.linalg.norm(way, axis=1, keepdims=True)
    return _Views(np.broadcast_to(eye, (n, 3)).copy(), np.broadcast_to(way, (n, 3)).copy(), spread(lens), spread(rise),
                  spread(prior))


@dataclass(eq=False)
class _Shot:
    """A viewpoint that was chosen."""

    name: str
    note: str
    eye: Floats
    way: Floats
    lens: float
    rise: float
    score: float
    #: How far the thing in focus is; 0 for all of it sharp.
    focus: float = 0.0
    fstop: float = 2.8
    #: The width of a view without perspective; 0 for one with.
    flat: float = 0.0
    near: float = 0.05
    far: float = 1000.0


def _axes(way: Floats) -> tuple[Floats, Floats]:
    """Right and up of cameras looking along ``way``, upright; one looking straight down has +Y up."""
    up = np.tile(np.array((0.0, 0.0, 1.0)), (len(way), 1))
    up[np.abs(way[:, 2]) > 0.999] = (0.0, 1.0, 0.0)
    right = np.cross(way, up)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return right, np.cross(right, way)


def _reach(lens: Any, aspect: float) -> tuple[Any, Any]:
    """How far to the side and up a picture reaches, a metre away."""
    longer = 18.0 / lens
    return (longer, longer / aspect) if aspect >= 1.0 else (longer * aspect, longer)


@dataclass(eq=False)
class _Seen:
    """What each of n viewpoints shows, n x rows x columns, the top row first."""

    owner: npt.NDArray[np.int32]
    triangle: npt.NDArray[np.int64]
    distance: Floats
    ways: Floats

    def share(self, of: Bools) -> Floats:
        return of.reshape(len(of), -1).mean(axis=1)


class _Finder:
    """Weighs viewpoints in one scene for one subject."""

    def __init__(self, scene: bpy.types.Scene, where: Stage, subject: Subject, seed: int) -> None:
        render = scene.render
        self.where: Stage = where
        self.subject: Subject = subject
        across, up = render.resolution_x * render.pixel_aspect_x, render.resolution_y * render.pixel_aspect_y
        self.aspect: float = across / up
        self.columns: int = _ACROSS if self.aspect >= 1.0 else max(8, round(_ACROSS * self.aspect))
        self.rows: int = max(8, round(self.columns / self.aspect))
        self.chance: np.random.Generator = np.random.default_rng(seed)
        self.mine: Bools = where.index(subject.objects)

    def _ways(self, views: _Views) -> Floats:
        right, up = _axes(views.way)
        tx, ty = _reach(views.lens, self.aspect)
        u = (np.arange(self.columns) + 0.5) / self.columns * 2.0 - 1.0
        v = 1.0 - (np.arange(self.rows) + 0.5) / self.rows * 2.0
        lift = views.rise * 36.0 / views.lens
        return (views.way[:, None, None] + (tx[:, None, None] * u[None, None, :])[..., None] * right[:, None, None]
                + (ty[:, None, None] * v[None, :, None] + lift[:, None, None])[..., None] * up[:, None, None])

    def look(self, views: _Views, surface: Surface | None = None) -> _Seen:
        """What the viewpoints show, of all there is or of ``surface``."""
        ways = self._ways(views)
        ways = ways / np.linalg.norm(ways, axis=-1, keepdims=True)
        eyes = np.broadcast_to(views.eye[:, None, None], ways.shape)
        shape = ways.shape[:3]
        triangle, distance = (surface or self.where.surface).cast(eyes.reshape(-1, 3), ways.reshape(-1, 3))
        owner = np.where(triangle >= 0, self.where.owner[triangle] if surface is None else 0, -1).astype(np.int32)
        return _Seen(owner.reshape(shape), triangle.reshape(shape), distance.reshape(shape), ways)

    def surface_of(self, wanted: Bools) -> Surface:
        """The surface of some of the owners only."""
        surface = self.where.surface
        kept = np.append(wanted, False)[self.where.owner]
        return Surface(surface.positions, surface.triangles[kept] if kept.any() else np.zeros((1, 3), dtype=np.int64))

    def points_of(self, wanted: Bools, most: int = 3000) -> Floats:
        surface = self.where.surface
        used = np.unique(surface.triangles[np.append(wanted, False)[self.where.owner]])
        if len(used) > most:
            used = self.chance.choice(used, most, replace=False)
        return surface.positions[used]

    def clear(self, eye: Floats, room: float) -> Bools:
        """Whether there is ``room`` metres of air about points, and they are not inside a thing."""
        ways = sphere(26)
        n, m = len(eye), len(ways)
        _, _, far = self.where.cast(np.repeat(eye, m, axis=0), np.tile(ways, (n, 1)))
        return np.asarray(far.reshape(n, m).min(axis=1) >= room)

    def variety(self, seen: _Seen) -> Floats:
        """How many things are to be seen, each counted by the root of its share; what is tiny does not count."""
        n = len(seen.owner)
        flat = seen.owner.reshape(n, -1)
        count = len(self.where.owners)
        index = np.arange(n)[:, None] * (count + 1) + flat + 1
        shares = np.bincount(index.ravel(), minlength=n * (count + 1)).reshape(n, count + 1)[:, 1:] / flat.shape[1]
        return np.asarray(np.sqrt(np.where(shares > 0.004, shares, 0.0)).sum(axis=1))

    def sides(self, seen: _Seen, of: Bools) -> Floats:
        """How evenly the sides of a thing show: 0 for one of them flat on, 1 for three alike."""
        normals = self.where.surface.normals(np.maximum(seen.triangle, 0).ravel()).reshape(*seen.triangle.shape, 3)
        parts = np.where(of[..., None], normals ** 2, 0.0).reshape(len(of), -1, 3).sum(axis=1)
        parts = parts / np.maximum(parts.sum(axis=1, keepdims=True), 1e-9)
        return np.asarray(-(parts * np.log(np.maximum(parts, 1e-9))).sum(axis=1) / math.log(3.0))

    # -- Round a thing ----------------------------------------------------------------------------

    def round(self, points: Floats, front: Floats, turns: Sequence[float], heights: Sequence[float], lens: float, *,
              fill: float = 0.82, liked: tuple[float, float] | None = None, floor: float | None = None) -> _Views:
        """
        Viewpoints about some points, just far enough away for all of them to fill ``fill`` of the picture. In a room
        they stay in it, with a wider lens where that is too near.

        :param liked: The turn and height, in degrees, that would be best.
        """
        low, high = points.min(axis=0), points.max(axis=0)
        middle = (low + high) / 2.0
        eyes, ways, lenses, prior = [], [], [], []
        base = math.atan2(front[1], front[0])
        inside = self.subject.inside
        for turn in turns:
            for height in heights:
                a, h = base + math.radians(turn), math.radians(height)
                back = np.array((math.cos(h) * math.cos(a), math.cos(h) * math.sin(a), math.sin(h)))
                right, up = _axes(-back[None])
                aim = middle
                used = lens
                # What is nearer looks larger, so that the middle of a thing is not the middle of its picture.
                for _ in range(2):
                    tx, ty = _reach(used, self.aspect)
                    off = points - aim
                    x, y, toward = off @ right[0], off @ up[0], off @ back
                    far = max(float((np.abs(x) / (fill * tx) + toward).max()),
                              float((np.abs(y) / (fill * ty) + toward).max()))
                    u, v = x / (far - toward), y / (far - toward)
                    aim = aim + 0.5 * far * (float(u.min() + u.max()) * right[0] + float(v.min() + v.max()) * up[0])
                off = points - aim
                x, y, toward = off @ right[0], off @ up[0], off @ back
                far = 0.0
                for _ in range(8):
                    tx, ty = _reach(used, self.aspect)
                    far = max(float((np.abs(x) / (fill * tx) + toward).max()),
                              float((np.abs(y) / (fill * ty) + toward).max()))
                    if inside is None:
                        break
                    most = self._to_wall(aim, back, inside) - 0.12
                    if far <= most or used <= 16.0:
                        far = min(far, max(most, 0.1))
                        break
                    used = max(used * 0.82, 16.0)
                eye = aim + back * far
                if floor is not None and eye[2] < floor:
                    eye[2] = floor
                eyes.append(eye)
                ways.append(aim - eye)
                lenses.append(used)
                off_liked = 0.0 if liked is None else abs((turn - liked[0] + 180.0) % 360.0
                                                          - 180.0) / 90.0 + abs(height - liked[1]) / 45.0
                prior.append(-0.4 * off_liked - 0.02 * max(min(lens, 60.0) - used, 0.0))
        return _views(eyes, ways, lenses, 0.0, prior)

    @staticmethod
    def _to_wall(point: Floats, way: Floats, inside: tuple[Floats, Floats]) -> float:
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.where(way > 0.0, (inside[1] - point) / way, np.where(way < 0.0, (inside[0] - point) / way, np.inf))
        return float(np.nanmin(np.maximum(far, 0.0)))

    def weigh_round(self, views: _Views, wanted: Bools, surface: Surface, size: float) -> Floats:
        """How good viewpoints about a thing are: it shows whole, more than one side of it, and nothing is in front."""
        seen, own = self.look(views), self.look(views, surface)
        mine = np.append(wanted, False)[seen.owner]
        would = own.owner >= 0
        there = seen.share(would)
        hidden = 1.0 - seen.share(mine & would) / np.maximum(there, 1e-6)
        near = seen.share((seen.distance < 0.35 * size) & ~mine)
        return np.asarray(views.prior + 0.7 * self.sides(seen, mine) + 0.8 * np.minimum(there, 0.4) - 3.0 * hidden
                          - 4.0 * near - 10.0 * (there < 0.01))

    def best(self, views: _Views, scores: Floats, among: Sequence[_Shot] = (),
             apart: float = 0.0) -> tuple[int, float] | None:
        """The best viewpoint that is none of ``among`` over again."""
        for i in np.argsort(-scores, kind="stable")[:400]:
            if scores[i] < -0.6:
                return None
            same = any(float(np.linalg.norm(views.eye[i] - one.eye)) < apart and float(views.way[i] @ one.way) > 0.6
                       for one in among if not one.flat)
            if not same:
                return int(i), float(scores[i])
        return None


def _shot(name: str, note: str, views: _Views, found: tuple[int, float] | None, **more: float) -> list[_Shot]:
    if found is None:
        return []
    i, score = found
    return [_Shot(name, note, views.eye[i], views.way[i], float(views.lens[i]), float(views.rise[i]), score, **more)]


# -- What there is of each sort -------------------------------------------------------------------


def _of_object(find: _Finder, only: Sequence[bpy.types.Object] | None = None, label: str = "") -> list[_Shot]:
    subject = find.subject
    wanted = find.mine if only is None else find.where.index(only)
    points = find.points_of(wanted)
    if not len(points):
        return []
    surface = find.surface_of(wanted)
    low, high = points.min(axis=0), points.max(axis=0)
    size = float(np.linalg.norm(high - low))
    tall = float(high[2] - low[2]) > 1.6 * float((high - low)[:2].max())
    floor = float(low[2]) + 0.04 * size
    front = subject.front
    scale = {"near": max(0.01 * size, 0.001), "far": max(200.0 * size, 100.0)}
    made: list[_Shot] = []

    def sort(name: str, note: str, turns: Sequence[float], heights: Sequence[float], lens: float,
             liked: tuple[float, float], fill: float = 0.8, **more: float) -> None:
        views = find.round(points, front, turns, heights, lens, fill=fill, liked=liked, floor=floor)
        found = find.best(views, find.weigh_round(views, wanted, surface, size), made, 0.25 * size)
        got = _shot(f"{label}{name}", note, views, found, **{**scale, **more})
        for one in got:
            if more.get("fstop"):
                one.focus = max(float(np.linalg.norm(one.eye - (low + high) / 2.0)) - 0.2 * size, 0.1 * size)
        made.extend(got)

    sides = (-60.0, -50.0, -40.0, -30.0, 30.0, 40.0, 50.0, 60.0)
    sort("Three-Quarter", "From the front, a little to the side and above", sides, (8.0, 14.0, 20.0, 28.0), 70.0,
         (38.0, 16.0))
    sort("Low Hero", "Near the ground with a wide lens, so that it stands large", sides, (1.0, 4.0) if not tall
         else (-6.0, 0.0), 28.0, (30.0, 1.0), 0.86)
    sort("Front", "Straight on", (0.0, -6.0, 6.0), (3.0, 8.0, 14.0), 85.0, (0.0, 5.0))
    sort("From Above", "Looking down on it", (*sides, -20.0, 20.0), (42.0, 50.0, 58.0), 60.0, (35.0, 48.0))
    sort("Side", "In profile", (-90.0, 90.0, -80.0, 80.0, -100.0, 100.0), (3.0, 8.0, 14.0), 85.0, (90.0, 6.0))
    sort("Three-Quarter Back", "From behind, a little to the side", (-150.0, -140.0, -130.0, 130.0, 140.0, 150.0),
         (10.0, 18.0, 26.0), 70.0, (140.0, 16.0))
    detail = _detail(find, wanted, points, size)
    if detail is not None:
        near = find.points_of(wanted, 20000)
        near = near[np.linalg.norm(near - detail, axis=1) < 0.24 * size]
        if len(near) > 8:
            views = find.round(near, front, (*sides, 0.0), (6.0, 16.0, 28.0), 100.0, fill=0.95, liked=(35.0, 16.0),
                               floor=floor)
            found = find.best(views, find.weigh_round(views, wanted, surface, 0.4 * size), made, 0.05 * size)
            got = _shot(f"{label}Detail", "Close on the part with the most to see, the rest out of focus", views,
                        found, **scale)
            for one in got:
                one.focus, one.fstop = float(np.linalg.norm(one.eye - near.mean(axis=0))), 2.8
            made += got
    return made


def _detail(find: _Finder, wanted: Bools, points: Floats, size: float) -> Floats | None:
    """Where a thing has the most small faces, away from its foot."""
    surface = find.where.surface
    kept = surface.triangles[np.append(wanted, False)[find.where.owner]]
    if len(kept) < 200:
        return None
    middles = surface.positions[kept].mean(axis=1)
    low = points.min(axis=0)
    above = middles[:, 2] > low[2] + 0.3 * float(np.ptp(points[:, 2]))
    middles = middles[above]
    if len(middles) < 100:
        return None
    cells = np.floor((middles - low) / (0.2 * size)).astype(np.int64)
    _, back, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return np.asarray(np.median(middles[back.ravel() == int(np.argmax(count))], axis=0))


def _of_character(find: _Finder) -> list[_Shot]:
    subject = find.subject
    assert subject.head is not None
    head, size = subject.head
    points = find.points_of(find.mine)
    surface = find.surface_of(find.mine)
    tall = float(subject.high[2] - subject.low[2])
    size = min(max(size, tall / 9.0), tall / 3.0)
    front = subject.front
    side = np.array((-front[1], front[0], 0.0))
    scale = {"near": 0.02 * tall, "far": 300.0 * tall}
    made: list[_Shot] = []

    def frame(above: float, below: float, wide: float) -> Floats:
        """The corners of what is to be in the picture, in head heights over and under the head's middle."""
        return np.array([head + side * (s * wide * size) + np.array((0.0, 0.0, h * size)) for s in (-1.0, 1.0)
                         for h in (above, -below)])

    def sort(name: str, note: str, box: Floats, turns: Sequence[float], heights: Sequence[float], lens: float,
             liked: tuple[float, float], fill: float, fstop: float = 0.0) -> None:
        views = find.round(box, front, turns, heights, lens, fill=fill, liked=liked, floor=float(subject.low[2])
                           + 0.05 * tall)
        found = find.best(views, find.weigh_round(views, find.mine, surface, tall), made, 0.1 * tall)
        got = _shot(name, note, views, found, **scale)
        for one in got:
            if fstop:
                one.focus, one.fstop = float(np.linalg.norm(one.eye - head)) - 0.35 * size, fstop
        made.extend(got)

    near = (-40.0, -30.0, -20.0, 20.0, 30.0, 40.0)
    sort("Full Figure", "All of them, from a little to the side", points, near, (0.0, 4.0, 8.0), 60.0, (28.0, 4.0),
         0.84)
    sort("Close-Up", "The face, the background out of focus", frame(0.95, 1.15, 0.5), near, (-2.0, 1.0, 5.0), 90.0,
         (26.0, 1.0), 0.95, 2.8)
    sort("Waist Up", "From the waist, a little to the side", frame(0.95, 3.3, 0.8), near, (-2.0, 2.0, 6.0), 70.0,
         (25.0, 2.0), 0.95, 4.0)
    sort("Low Hero", "From near the ground with a wide lens, so that they tower", points, near, (-10.0, -5.0, 0.0),
         26.0, (25.0, -6.0), 0.88)
    sort("Profile", "From the side", frame(0.95, 2.4, 0.8), (-90.0, 90.0), (-2.0, 2.0), 85.0, (90.0, 1.0), 0.95, 4.0)
    sort("From Behind", "Over their shoulder at what they face", frame(0.9, 2.6, 0.9), (-155.0, -145.0, 145.0, 155.0),
         (4.0, 10.0), 40.0, (150.0, 7.0), 0.95)
    sort("From Above", "Looking down on them", points, near, (32.0, 42.0), 50.0, (30.0, 36.0), 0.84)
    return made


def _grid(low: Floats, high: Floats, step: float, most: int) -> Floats:
    span = np.maximum(high - low, 0.0)
    count = [max(1, min(most, round(float(v) / step) + 1)) for v in span]
    axes = [np.linspace(a, b, n) if n > 1 else np.array(((a + b) / 2.0,)) for a, b,
            n in zip(low, high, count, strict=True)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(count))


def _of_room(find: _Finder, room: dict[str, Any] | None, inside: tuple[Floats, Floats], shell: Bools, label: str,
             most: int) -> list[_Shot]:
    """Wide views of a room from where its walls let one stand."""
    low, high = inside
    wide = high - low
    corner = None if room is None else np.array(room["corners"], dtype=np.float64)
    if corner is None:
        corner = np.array([(low[0], low[1], low[2]), (high[0], low[1], low[2]), (high[0], high[1], low[2]),
                           (low[0], high[1], low[2])])
    origin, u, v = corner[0], corner[1] - corner[0], corner[3] - corner[0]
    long_u, long_v = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    u, v = u / long_u, v / long_v
    edge = min(0.28, 0.18 * min(long_u, long_v))
    flat = _grid(np.array((edge, edge)), np.array((long_u - edge, long_v - edge)), max(min(long_u, long_v) / 6.0, 0.3),
                 14)
    tall = float(wide[2])
    spots = np.concatenate([origin + flat[:, :1] * u + flat[:, 1:] * v + np.array((0.0, 0.0, level))
                            for level in (min(1.25, 0.5 * tall), min(1.6, 0.62 * tall))])
    spots = spots[find.clear(spots, min(0.22, 0.8 * edge))]
    if not len(spots):
        return []
    base = math.atan2(u[1], u[0])
    turns = base + np.radians(np.arange(0.0, 360.0, 15.0))
    ways = np.column_stack((np.cos(turns), np.sin(turns), np.zeros(len(turns))))
    eye, way = np.repeat(spots, len(ways), axis=0), np.tile(ways, (len(spots), 1))
    # Only from where there is something of a room ahead.
    middle = corner.mean(axis=0)
    ahead = ((middle - eye)[:, :2] * way[:, :2]).sum(axis=1)
    reach = 0.5 * math.hypot(long_u, long_v)
    keep = ahead > 0.25 * reach
    eye, way, ahead = eye[keep], way[keep], ahead[keep]
    if len(eye) > _MOST:
        chosen = find.chance.choice(len(eye), _MOST, replace=False)
        eye, way, ahead = eye[chosen], way[chosen], ahead[chosen]
    lens = 20.0 if max(long_u, long_v) < 5.0 else 22.0 if max(long_u, long_v) < 9.0 else 26.0
    # Level, so that the walls stand straight, the picture moved down instead of the camera tipped.
    rise = np.where(eye[:, 2] > origin[2] + 1.45, -0.085, -0.045)
    views = _views(eye, way, lens, rise, 0.35 * ahead / reach)
    scores = _weigh_room(find, views, shell)
    made: list[_Shot] = []
    square = np.abs(np.cos(2.0 * (np.arctan2(way[:, 1], way[:, 0]) - base))) > 0.99
    apart = 0.45 * math.hypot(long_u, long_v)
    for name, note, among in (("Across the Room", "From the corner that shows the most of it", ~square),
                              ("Straight On", "Square to a wall, as a room is photographed", square),
                              ("From the Other Side", "The other way about", ~square),
                              ("Another Corner", "From one more side", ~square)):
        found = find.best(views, np.where(among, scores, -9.0), made, apart)
        made += _shot(f"{label}{name}", note, views, found, near=0.02, far=300.0)
        if len(made) >= most:
            break
    return made


def _weigh_room(find: _Finder, views: _Views, shell: Bools) -> Floats:
    parts = []
    for start in range(0, len(views), 1500):
        piece = views.only(np.arange(start, min(start + 1500, len(views))))
        seen = find.look(piece)
        bare = seen.share(np.append(shell, False)[seen.owner] | (seen.owner < 0))
        near = seen.share(seen.distance < 0.6)
        big = seen.share((seen.distance < 1.0) & ~np.append(shell, False)[seen.owner])
        with np.errstate(divide="ignore"):
            far = np.log(np.minimum(seen.distance, 60.0)).reshape(len(piece), -1)
        parts.append(piece.prior + 0.32 * find.variety(seen) + 0.5 * far.std(axis=1) - 1.6 * np.maximum(bare - 0.6, 0.0)
                     - 5.0 * near - 2.5 * np.maximum(big - 0.06, 0.0))
    return np.concatenate(parts) if parts else np.zeros(0)


def _of_rooms(find: _Finder, count: int) -> list[_Shot]:
    subject = find.subject
    assert subject.inside is not None
    rooms = subject.rooms
    shells = {room["object"] for room in rooms}
    shell = find.where.index([bpy.data.objects[name] for name in shells])
    made: list[_Shot] = []
    alone = len(rooms) < 2
    if rooms:
        from .interior import ROOMS

        order = [rooms[0], *sorted(rooms[1:], key=lambda room: (room["kind"] in ("HALL", "BATHROOM"), -_area(room)))]
        for i, room in enumerate(order if not alone else order[:1]):
            corners = np.array(room["corners"], dtype=np.float64)
            top = corners.max(axis=0) + np.array((0.0, 0.0, room["height"]))
            title = "" if alone else f"{ROOMS[room['kind']].label}: "
            made += _of_room(find, room, (corners.min(axis=0), top), shell, title, (4 if alone else 2 if i == 0 else 1))
            if len(made) >= count + 2:
                break
    else:
        made += _of_room(find, None, subject.inside, shell, "", 4)
    # Close on what has the most standing on it.
    held: list[tuple[int, bpy.types.Object]] = []
    for obj in subject.objects:
        on = sum(child.type == 'MESH' for child in obj.children)
        if obj.name not in shells and on > 1:
            held.append((on, obj))
    for _, obj in sorted(held, key=lambda each: -each[0])[:2]:
        close = _close(find, obj)
        if close:
            made += close
            break
    if rooms and rooms[0]["see_in"]:
        made += _dollhouse(find, shell, shells)
    return made


def _area(room: dict[str, Any]) -> float:
    corners = np.array(room["corners"], dtype=np.float64)
    return float(np.linalg.norm(corners[1] - corners[0]) * np.linalg.norm(corners[3] - corners[0]))


def _close(find: _Finder, holder: bpy.types.Object) -> list[_Shot]:
    """Near what stands on a table, over its edge."""
    things = [child for child in cast("Sequence[bpy.types.Object]", holder.children_recursive) if child.type == 'MESH']
    wanted = find.where.index(things)
    points = find.points_of(wanted)
    if len(points) < 8:
        return []
    ahead = holder.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
    views = find.round(points, np.array(ahead[:]), tuple(np.arange(-180.0, 180.0, 20.0).tolist()), (8.0, 16.0, 24.0),
                       45.0, fill=0.9, liked=(30.0, 14.0))
    size = float(np.linalg.norm(np.ptp(points, axis=0)))
    found = find.best(views, find.weigh_round(views, wanted, find.surface_of(wanted), size))
    note = f"Close on what is on the {holder.name.split('.')[0].lower()}, the room behind it out of focus"
    got = _shot("Detail", note, views, found, near=0.01, far=300.0)
    for one in got:
        one.focus, one.fstop = max(float(np.linalg.norm(one.eye - points.mean(axis=0))) - 0.15 * size, 0.1), 3.2
    return got


def _dollhouse(find: _Finder, shell: Bools, shells: set[str]) -> list[_Shot]:
    """From outside and above, through the walls that cannot be seen from behind."""
    rooms = [room for room in find.subject.rooms if room["object"] in shells]
    corners = np.concatenate([np.array(room["corners"], dtype=np.float64) for room in rooms])
    height = max(room["height"] for room in rooms)
    points = np.concatenate([corners, corners + np.array((0.0, 0.0, height))])
    inside, find.subject.inside = find.subject.inside, None
    try:
        views = find.round(points, find.subject.front, (-40.0, -28.0, 28.0, 40.0, 140.0, -140.0), (42.0, 50.0), 50.0,
                           fill=0.92, liked=(28.0, 46.0))
    finally:
        find.subject.inside = inside
    seen = find.look(views, find.surface_of(~shell))
    # Told apart by what is seen when the shell is not there.
    kept = np.flatnonzero(np.append(~shell, False)[find.where.owner])
    seen.owner = np.where(seen.triangle >= 0, find.where.owner[kept[np.maximum(seen.triangle, 0)]], -1).astype(np.int32)
    scores = views.prior + 0.3 * find.variety(seen)
    size = float(np.linalg.norm(np.ptp(points, axis=0)))
    made = _shot("Dollhouse", "From outside and above, its near walls and ceiling gone", views,
                 find.best(views, scores), near=0.1, far=100.0 * size)
    middle = (points.min(axis=0) + points.max(axis=0)) / 2.0
    span = np.ptp(points, axis=0)
    wide, deep = float(span[0]), float(span[1])
    across = max(wide, deep * find.aspect) if find.aspect >= 1.0 else max(deep, wide / find.aspect)
    made.append(_Shot("Plan", "Straight down, without perspective",
                      np.array((middle[0], middle[1], points[:, 2].max() + size)), np.array((0.0, 0.0, -1.0)), 50.0,
                      0.0, 0.2,
                      flat=1.06 * across, near=0.1, far=10.0 * size))
    return made


def _of_land(find: _Finder) -> list[_Shot]:
    """Views over a landscape, none of which shows where it ends."""
    low, high = find.subject.low, find.subject.high
    span = high - low
    long = float(max(span[0], span[1]))
    made: list[_Shot] = []
    water = np.array([any(word in obj.name.lower() for word in ("water", "sea", "river", "lake", "fall", "pond"))
                      for obj in find.where.owners], dtype=np.bool_)

    def sort(name: str, note: str, over: tuple[float, ...], tips: tuple[float, ...], lens: float, sky: float,
             wet: float, fore: float = 14.0,
             count: int = 420) -> None:
        spots = low[:2] + span[:2] * (0.06 + 0.88 * find.chance.random((count, 2)))
        down = np.column_stack((spots, np.full(count, high[2] + 10.0)))
        owner, _, far = find.where.cast(down, np.tile((0.0, 0.0, -1.0), (count, 1)))
        good = owner >= 0
        ground = down[good, 2] - far[good]
        spots = spots[good]
        on_water = np.append(water, False)[owner[good]]
        lift = np.array(over)[find.chance.integers(0, len(over), len(spots))]
        eye = np.column_stack((spots, ground + lift))
        eye, on_water = eye[~on_water | (lift > 1.0)], on_water[~on_water | (lift > 1.0)]
        if len(find.where.copies):
            free = np.array([not _in_tree(find.where.copies, one) for one in eye], dtype=np.bool_)
            eye = eye[free]
        eye = eye[find.clear(eye, min(1.0, 0.6 * over[0]))] if len(eye) else eye
        if not len(eye):
            return
        turns = np.radians(np.arange(0.0, 360.0, 30.0) + 7.0)
        tip = np.radians(np.array(tips))[find.chance.integers(0, len(tips), len(eye) * len(turns))]
        turn = np.tile(turns, len(eye))
        way = np.column_stack((np.cos(turn) * np.cos(tip), np.sin(turn) * np.cos(tip), np.sin(tip)))
        views = _views(np.repeat(eye, len(turns), axis=0), way, lens)
        scores = []
        for start in range(0, len(views), 1500):
            piece = views.only(np.arange(start, min(start + 1500, len(views))))
            seen = find.look(piece)
            empty = seen.owner < 0
            over_it = seen.share(empty & (seen.ways[..., 2] >= -0.02))
            void = seen.share(empty & (seen.ways[..., 2] < -0.02))
            near = seen.share(seen.distance < max(2.0, 0.6 * over[0]))
            bank = seen.share((seen.distance < fore) & ~np.append(water, False)[seen.owner])  # a slope across the view
            shows = np.append(water, False)[seen.owner] & ~empty
            depth = np.log(np.where(empty, 1.0, np.maximum(seen.distance, 1.0))).reshape(len(piece), -1)
            layers = np.where(empty.reshape(len(piece), -1), np.nan, depth)
            filled = np.where(np.isnan(layers), 0.0, layers)
            held = np.maximum((~np.isnan(layers)).sum(axis=1), 1)
            mean = filled.sum(axis=1) / held
            spread = np.sqrt((np.where(np.isnan(layers), 0.0, layers - mean[:, None]) ** 2).sum(axis=1) / held)
            line = empty.sum(axis=1) / empty.shape[1]  # how far down the sky reaches in each column
            scores.append(1.2 * np.minimum(spread, 1.3) + 1.6 * line.std(axis=1) * 2.0 + wet
                          * np.minimum(seen.share(shows), 0.25) * 2.0 - 2.2 * np.abs(over_it - sky)
                          - 40.0 * void - 4.0 * np.maximum(near - 0.02, 0.0) - 3.0 * np.maximum(bank - 0.2, 0.0))
        weighed = np.concatenate(scores)
        if len(find.where.copies):
            best = np.argsort(-weighed)[:60]
            weighed[best] -= np.array([2.5 * _behind_trees(find.where.copies, views.eye[i], views.way[i])
                                       for i in best])
            weighed[np.argsort(-weighed)[60:]] -= 1.0
        found = find.best(views, weighed, made, 0.18 * long)
        made.extend(_shot(name, note, views, found, near=0.1, far=max(20.0 * long, 1000.0)))

    sort("Vista", "From a height, over near ground to what is far", (2.0, 4.0, 8.0), (-3.0, -7.0), 28.0, 0.36, 0.6)
    sort("Eye Level", "As someone standing there sees it", (1.7,), (0.0, 3.0), 30.0, 0.42, 0.3)
    sort("From the Air", "From high up, as a bird or a drone has it", (0.07 * long, 0.11 * long), (-16.0, -24.0, -32.0),
         32.0, 0.14, 0.8)
    if water.any():
        sort("Over the Water", "Low, with water before the land", (1.2, 2.2), (-2.0, 1.0), 26.0, 0.38, 2.2)
    sort("Far Away", "A long lens on one part, the distance drawn together", (3.0, 9.0), (0.0, -3.0), 85.0, 0.32,
         0.4, fore=60.0)
    sort("Another Vista", "The other way", (2.0, 6.0), (-3.0, -7.0), 28.0, 0.36, 0.6)
    return made


def _in_tree(copies: Floats, eye: Floats) -> bool:
    off = np.hypot(copies[:, 0] - eye[0], copies[:, 1] - eye[1])
    return bool(((off < 1.05 * copies[:, 3]) & (eye[2] < copies[:, 2] + 1.1 * copies[:, 4])
                 & (copies[:, 4] > 1.0)).any())


def _behind_trees(copies: Floats, eye: Floats, way: Floats) -> float:
    """How much of the middle of a view trees close by stand in, 0 to 1."""
    level = way[:2] / max(float(np.hypot(*way[:2])), 1e-9)
    off = copies[:, :2] - eye[:2]
    ahead, aside = off @ level, np.abs(off[:, 0] * -level[1] + off[:, 1] * level[0])
    close = (ahead > 0.0) & (ahead < 18.0) & (copies[:, 4] > 1.2)
    close &= (aside < 0.45 * ahead + copies[:, 3]) & (copies[:, 2] + copies[:, 4] > eye[2])
    return float(min(1.0, (copies[close, 3] / np.maximum(ahead[close], 1.0)).sum()))


# -- What is asked --------------------------------------------------------------------------------


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene")
    return scene


def _told(shot: _Shot, number_: int) -> dict[str, Any]:
    right, up = _axes(shot.way[None])
    turn = Matrix(np.column_stack((right[0], up[0], -shot.way)).tolist()).to_quaternion()
    return {"number": number_, "name": shot.name, "note": shot.note, "location": [round(float(v), 5) for v in shot.eye],
            "rotation": [round(v, 6) for v in turn[:]],
            "lens": round(shot.lens, 2), "rise": round(shot.rise, 4), "flat": round(shot.flat, 4),
            "focus": round(shot.focus, 4), "fstop": shot.fstop if shot.focus else 0.0,
            "clip": [round(shot.near, 5), round(shot.far, 2)], "score": round(shot.score, 3)}


@returns("subject", "kind", "shots", "sheet")
def suggest(subject: bpy.types.Object | str | Sequence[bpy.types.Object | str] | None = None, *, count: int = 6,
            sheet: str | Path | None = None,
            size: int = 384, seed: int = 0) -> dict[str, Any]:
    """
    Find good camera angles, best first within the usual order: an overall view, then others. The scene is left
    as it is; ``take`` puts a camera there.

    :param subject: An object, its name, or several. None is what the scene is about: its landscape, the room the
        camera is in (else the largest), its one character, or everything in it.
    :param count: How many, 1 to 12; fewer come back when there are no more that differ.
    :param sheet: Also render each small and save them side by side, numbered, as this PNG.
    :param size: The longer side of each picture on the sheet, in pixels.
    :param seed: Another number tries other places in a landscape.
    :return: ``subject`` (its name), ``kind`` (OBJECT, CHARACTER, ROOM or LAND), ``shots`` and ``sheet`` (its path or
        None). A shot has ``number``, ``name``, ``note``, ``location``, ``rotation`` (a quaternion), ``lens``, ``rise``
        (the camera's shift), ``flat`` (an orthographic scale, or 0), ``focus`` (metres, or 0), ``fstop``, ``clip`` and
        ``score``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown object, or a scene with nothing in it.
    """
    scene = _scene()
    wanted = whole(count, "count", low=1, high=12)
    luck = whole(seed, "seed", low=0)
    across = whole(size, "size", low=64, high=2048)
    where = stage(scene)
    about = subject_of(scene, subject, where)
    find = _Finder(scene, where, about, luck)
    sorts: dict[str, Callable[[], list[_Shot]]] = {"OBJECT": lambda: _of_object(find),
                                                   "CHARACTER": lambda: _of_character(find),
                                                   "ROOM": lambda: _of_rooms(find, wanted),
                                                   "LAND": lambda: _of_land(find)}
    found = sorts[about.kind]()
    if not found:
        raise ValueError("no viewpoint shows it: something is in front of it from every side, or it is shut in")
    shots = [_told(shot, i + 1) for i, shot in enumerate(_picked(found, wanted))]
    name = about.rooms[0]["object"] if about.kind == "ROOM" and about.rooms else about.objects[0].name
    scene[RECORD] = json.dumps({"subject": name, "kind": about.kind, "shots": shots})
    path = None
    if sheet is not None:
        path = _sheet(Path(bpy.path.abspath(str(sheet))), shots, across)
    return {"subject": name, "kind": about.kind, "shots": shots, "sheet": None if path is None else str(path)}


def _picked(found: Sequence[_Shot], count: int) -> list[_Shot]:
    """The first ``count``, with the first of each sort before the seconds."""
    if len(found) <= count:
        return list(found)
    # What only one shot shows (from above, close to) is worth more than one more of the same.
    rare = [shot for shot in found if shot.name.rsplit(": ", 1)[-1] in ("Dollhouse", "Detail")]
    rest = [shot for shot in found if shot not in rare]
    kept = [*rest[:max(1, count - len(rare))], *rare][:count]
    return [shot for shot in found if shot in kept]


def suggested(scene: bpy.types.Scene | None = None) -> list[dict[str, Any]]:
    """The shots ``suggest`` found last in a scene."""
    try:
        record = json.loads(str((scene or _scene()).get(RECORD, "{}")))
    except json.JSONDecodeError:
        return []
    return cast("list[dict[str, Any]]", record.get("shots", [])) if isinstance(record, dict) else []


def _place(camera: bpy.types.Object, shot: dict[str, Any]) -> None:
    data = cast(bpy.types.Camera, camera.data)
    camera.rotation_mode = 'QUATERNION'
    camera.location, camera.rotation_quaternion = Vector(shot["location"]), Quaternion(shot["rotation"])
    data.type = 'ORTHO' if shot["flat"] else 'PERSP'
    if shot["flat"]:
        data.ortho_scale = shot["flat"]
    data.sensor_fit, data.sensor_width = 'AUTO', 36.0
    data.lens, data.shift_x, data.shift_y = shot["lens"], 0.0, shot["rise"]
    data.clip_start, data.clip_end = shot["clip"]
    data.dof.use_dof = shot["focus"] > 0.0
    if shot["focus"] > 0.0:
        data.dof.focus_object = None
        data.dof.focus_distance, data.dof.aperture_fstop = shot["focus"], shot["fstop"]


def _which(shot: object, shots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not shots:
        raise ValueError("no shots were suggested in this scene yet: call suggest first")
    if isinstance(shot, str):
        for one in shots:
            if one["name"].lower() == shot.lower():
                return one
        names = [one["name"] for one in shots]
        raise ValueError(f"shot: unknown {shown(shot)}{_suggest(shot, names)}; suggested were {', '.join(names)}")
    return shots[whole(shot, "shot", low=1, high=len(shots)) - 1]


@returns("camera", "shot", "name", "lens")
def take(shot: int | str = 1, *, new: bool = False, name: str | None = None) -> dict[str, Any]:
    """
    Look through a suggested shot: the scene's camera is put there.

    A camera that ``take`` made is moved there; one of your own is left as it is and a new one made.

    :param shot: Its number, from 1, or its name.
    :param new: Make another camera, keeping the last.
    :param name: The new camera's name; None is the shot's.
    :return: ``camera`` (its name), ``shot`` (the number), ``name`` (the shot's) and ``lens`` in mm.
    :raises ValueError: For a shot that was not suggested, or when none were.
    """
    scene = _scene()
    chosen = _which(shot, suggested(scene))
    camera = scene.camera
    if new or camera is None or MARK not in camera or camera.library is not None:
        camera = bpy.data.objects.new(name or chosen["name"], bpy.data.cameras.new(name or chosen["name"]))
        scene.collection.objects.link(camera)
    elif name or camera.name.split(".")[0] == camera[MARK]:
        camera.name = name or chosen["name"]
    camera[MARK] = chosen["name"]
    _place(camera, chosen)
    scene.camera = camera
    bpy.context.view_layer.update()
    return {"camera": camera.name, "shot": chosen["number"], "name": chosen["name"], "lens": chosen["lens"]}


def pictures(folder: str | Path, *, only: Sequence[int] | None = None, size: int = 256, samples: int = 8) -> list[Path]:
    """
    Render the suggested shots small, as ``1.png``, ``2.png`` ... in a folder.

    :param only: The numbers of some of them.
    """
    from . import render

    scene = _scene()
    shots = [one for one in suggested(scene) if only is None or one["number"] in only]
    where = Path(folder)
    where.mkdir(parents=True, exist_ok=True)
    data = bpy.data.cameras.new(RECORD)
    camera = bpy.data.objects.new(RECORD, data)
    scene.collection.objects.link(camera)
    try:
        made = []
        for shot in shots:
            _place(camera, shot)
            bpy.context.view_layer.update()
            path = where / f"{shot['number']}.png"
            _ = render.still(path, scene=scene, camera=camera, quality="DRAFT", size=size, samples=samples)
            made.append(path)
        return made
    finally:
        bpy.data.objects.remove(camera)
        bpy.data.cameras.remove(data)


def _sheet(path: Path, shots: Sequence[dict[str, Any]], size: int) -> Path:
    with tempfile.TemporaryDirectory(prefix="agent-shots-") as folder:
        cells = [_image.read(one, origin="TOP") for one in pictures(folder, size=size)]
    columns = 3 if len(cells) > 4 else 2 if len(cells) > 1 else 1
    labels = [f"{shot['number']}  {shot['name']}" for shot in shots]
    grid = _image.grid(cells, columns=columns, origin="TOP", labels=labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    return _image.write(path, grid, origin="TOP")
