# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What someone walking along a path gets to see (``agent.composition.walk``), as numbers: how far one sees all round,
how much of it was hidden a little way back, and whether what stands out shows.
"""

from __future__ import annotations

__all__ = ("Along", "Target", "Trees", "grounds", "look", "resampled", "runs", "stretches", "target")

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ._stage import Stage

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]

#: How far back what one sees now is compared with, metres.
BACK = 30.0
#: The shortest stretch that is told about, metres: shut in, and out of sight of a landmark.
SHUT, LOST = 40.0, 100.0
_ROUND = 48
_SLOPES = np.radians((-10.0, -4.0, 0.0, 4.0, 10.0, 20.0, 35.0))
_NEAR = 150.0  # a thing nearer than this is something to look at,
_LARGE = 4.0  # if it is this many degrees large
_TREES = 100.0  # how far trees hide what is behind them
_FAR = 40.0  # a view is what is farther than this
#: How much each part of ``Along.around`` has to change for the surroundings to be others.
_OTHER = np.array((1.0, 0.25, 0.1))
SMALLEST = 0.8  # degrees: a landmark lower than this is not noticed


@dataclass(frozen=True, eq=False)
class Trees:
    """What stands there many times over: a trunk under a crown."""

    rows: Floats

    @classmethod
    def of(cls, where: Stage) -> Trees:
        """Those that a person cannot look over."""
        rows = where.copies
        return cls(rows[rows[:, 4] > 1.5] if len(rows) else np.zeros((0, 5)))

    def before(self, eye: Floats, ways: Floats, far: Floats) -> Floats:
        """How far away the first tree is that each ray (unit ways) from ``eye`` meets before ``far``, infinite for
        none."""
        met = np.full(len(ways), np.inf)
        if not len(self.rows):
            return met
        off = self.rows[:, :2] - eye[:2]
        away = np.linalg.norm(off, axis=1)
        near = (away < min(_TREES, float(far.max()) + 20.0)) & (away > self.rows[:, 3])
        if not near.any():
            return met
        off, rows = off[near], self.rows[near]
        level = np.linalg.norm(ways[:, :2], axis=1)
        flat = ways[:, :2] / np.maximum(level, 1e-6)[:, None]
        rise = ways[:, 2] / np.maximum(level, 1e-6)
        along = flat @ off.T
        beside = np.abs(flat[:, :1] * off[None, :, 1] - flat[:, 1:] * off[None, :, 0])
        for wide, low, high in ((0.8, 0.3, 1.0), (0.06, 0.0, 0.3)):
            radius = np.maximum(wide * rows[:, 3], 0.08)
            hit = (along > 0.0) & (beside < radius)
            entry = np.where(hit, along - np.sqrt(np.maximum(radius ** 2 - beside ** 2, 0.0)), np.inf)
            at = eye[2] + rise[:, None] * np.where(hit, entry, 0.0)
            hit &= (at > rows[:, 2] + low * rows[:, 4]) & (at < rows[:, 2] + high * rows[:, 4])
            met = np.minimum(met, np.where(hit, entry, np.inf).min(axis=1))
        met = met / np.maximum(level, 1e-6)
        return np.where(met < far, met, np.inf)


@dataclass(frozen=True, eq=False)
class Target:
    """A landmark: points spread over it."""

    name: str
    points: Floats


def _spread(where: Stage, group: Ints, count: int) -> Floats:
    """``count`` points spread evenly over the surface of each group (``group``: one number for each owner, -1 for
    none): groups x count x 3."""
    of = np.where(where.owner >= 0, group[np.maximum(where.owner, 0)], -1)
    order = np.argsort(of, kind="stable")
    order = order[int((of < 0).sum()):]
    corners = where.surface.positions[where.surface.triangles[order]]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) + 1e-12
    total = np.concatenate(([0.0], np.cumsum(area)))
    ends = np.searchsorted(of[order], np.arange(int(group.max()) + 2))
    rng = np.random.default_rng(7)
    low, high = total[ends[:-1]][:, None], total[ends[1:]][:, None]
    pick = np.searchsorted(total, low + rng.random((len(ends) - 1, count)) * (high - low), side="right") - 1
    pick = np.clip(pick, ends[:-1][:, None], np.maximum(ends[1:][:, None] - 1, 0))
    parts = rng.dirichlet((1.0, 1.0, 1.0), size=pick.shape)
    return (parts[..., None] * corners[pick]).sum(axis=2)


def target(where: Stage, name: str, mine: Bools, count: int = 40) -> Target | None:
    """Points spread over the owners ``mine`` (one flag each); None for something without a surface."""
    faces = np.flatnonzero((where.owner >= 0) & mine[np.maximum(where.owner, 0)])
    if not len(faces):
        return None
    points = _spread(where, np.where(mine, 0, -1), count)[0]
    # Its top is what shows first.
    own = where.surface.positions[where.surface.triangles[faces]].reshape(-1, 3)
    return Target(name, np.concatenate((points, own[int(np.argmax(own[:, 2]))][None])))


def grounds(where: Stage, path: Floats) -> tuple[Bools, Bools]:
    """Which owners are the ground: what the path lies on, and what mostly faces up, such as roads and water; and
    which of them the path lies on."""
    corners = where.surface.positions[where.surface.triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    real = where.owner >= 0
    count = len(where.owners)
    area = np.bincount(where.owner[real], np.linalg.norm(normal[real], axis=1), minlength=count)
    up = np.bincount(where.owner[real], np.abs(normal[real, 2]), minlength=count)
    flat = up > 0.75 * np.maximum(area, 1e-12)
    under, _triangle, far = where.cast(path + np.array((0.0, 0.0, 1.0)),
                                       np.broadcast_to(np.array((0.0, 0.0, -1.0)), path.shape))
    own = np.zeros(count, dtype=np.bool_)
    own[under[(under >= 0) & (far < 4.0)]] = True
    return np.asarray(flat | own), own


def resampled(points: Floats, spacing: float, most: int) -> tuple[Floats, Floats]:
    """A path's points at even distances, about ``spacing`` apart but no more than ``most`` of them, and how far along
    each is."""
    gone = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    length = float(gone[-1])
    count = min(max(round(length / spacing) + 1, 2), most)
    at = np.linspace(0.0, length, count)
    return np.column_stack([np.interp(at, gone, points[:, k]) for k in range(3)]), at


@dataclass(frozen=True, eq=False)
class Along:
    """What there is to see at each point of a path."""

    #: How far along it is, and where the eye is.
    at: Floats
    eyes: Floats
    #: How far one sees to most sides, and to the most open ones, metres.
    sight: Floats
    open: Floats
    #: The share of what one sees that is far off and could not be seen ``BACK`` metres before.
    new: Floats
    #: Whether something other than the ground and the trees shows, not far away.
    things: Bools
    #: How tall each landmark shows, in degrees, 0 where it does not: points x landmarks.
    marks: Floats
    #: What it is like: how far one sees (doublings), the share of trees, and that of water, roads and other ground than
    #: the path's own.
    around: Floats


def _seen(where: Stage, trees: Trees, eye: Floats, points: Floats, mine: Bools | None = None,
          own: Ints | None = None) -> Bools:
    """Which points can be seen from ``eye``: nothing is before them but owners that are ``mine``, or each point's
    ``own``."""
    off = points - eye
    away = np.linalg.norm(off, axis=1)
    ways = off / np.maximum(away, 1e-6)[:, None]
    owner, _triangle, far = where.cast(np.broadcast_to(eye, points.shape), ways)
    clear = far >= 0.98 * away - 0.3
    if mine is not None:
        clear |= (owner >= 0) & mine[np.maximum(owner, 0)]
    if own is not None:
        clear |= owner == own
    return clear & ~np.isfinite(trees.before(eye, ways, 0.95 * away))


class _Things:
    """What is neither ground nor trees, each with a few points on it."""

    def __init__(self, where: Stage, ground: Bools) -> None:
        self.where: Stage = where
        self.owner: Ints = np.flatnonzero(~ground)
        group = np.full(len(ground), -1, dtype=np.int64)
        group[self.owner] = np.arange(len(self.owner))
        self.points: Floats = _spread(where, group, 8) if len(self.owner) else np.zeros((0, 8, 3))
        self.middle: Floats = self.points.mean(axis=1)
        self.radius: Floats = np.linalg.norm(self.points - self.middle[:, None], axis=2).max(axis=1, initial=0.0)

    def show(self, trees: Trees, eye: Floats) -> bool:
        """Whether one of them can be seen well."""
        away = np.linalg.norm(self.middle - eye, axis=1)
        large = np.degrees(2.0 * np.arctan2(self.radius, np.maximum(away, 1e-3)))
        near = np.flatnonzero((away - self.radius < _NEAR) & (large >= _LARGE))
        near = near[np.argsort(-large[near])[:32]]
        if not len(near):
            return False
        points = self.points[near].reshape(-1, 3)
        clear = _seen(self.where, trees, eye, points, None, np.repeat(self.owner[near], self.points.shape[1]))
        return bool((clear.reshape(len(near), -1).mean(axis=1) >= 0.25).any())


def look(where: Stage, eyes: Floats, at: Floats, ground: Bools, under: Bools, marks: list[tuple[Target, Bools]]) -> Along:
    """Look all round at each point. ``ground``, the part of it ``under`` the path, and each landmark's flags are one
    for each owner."""
    turn = np.arange(_ROUND) * 2.0 * math.pi / _ROUND
    ways = np.stack(np.broadcast_arrays(np.cos(turn)[:, None] * np.cos(_SLOPES), np.sin(turn)[:, None] * np.cos(_SLOPES),
                                        np.sin(_SLOPES)[None]), axis=-1).reshape(-1, 3)
    trees = Trees.of(where)
    count = len(eyes)
    sight, wide, new = np.zeros(count), np.zeros(count), np.zeros(count)
    things = np.zeros(count, dtype=np.bool_)
    all_things = _Things(where, ground)
    shows, around = np.zeros((count, len(marks))), np.zeros((count, 3))
    before = np.searchsorted(at, at - BACK, side="right") - 1
    for index, eye in enumerate(eyes):
        owner, _triangle, far = where.cast(np.broadcast_to(eye, ways.shape), ways)
        tree = trees.before(eye, ways, np.minimum(far, 1e6))
        far, owner = np.minimum(far, tree), np.where(tree < far, -1, owner)
        # The sky is as far as one can see, if nothing taller stands in that direction.
        level = np.where(np.isfinite(far), far, 1000.0).reshape(_ROUND, -1)[:, 1:5].max(axis=1)
        sight[index], wide[index] = np.percentile(level, (50.0, 90.0))
        things[index] = all_things.show(trees, eye)
        level_ground = (owner >= 0) & (ground & ~under)[np.maximum(owner, 0)]
        around[index] = math.log2(max(float(sight[index]), 1.0)), np.isfinite(tree).mean(), level_ground.mean()
        there = np.isfinite(far) & (far > _FAR)
        if before[index] >= 0 and there.any():
            hit = eye + ways[there] * far[there, None]
            hidden = ~_seen(where, trees, eyes[before[index]], hit)
            new[index] = hidden.sum() / max(int(np.isfinite(far).sum()), 1)
        for column, (mark, mine) in enumerate(marks):
            clear = _seen(where, trees, eye, mark.points, mine)
            if clear.sum() >= 2:
                own = mark.points[clear] - eye
                away: Floats = np.hypot(own[:, 0], own[:, 1])
                height: Floats = np.degrees(np.arctan2(own[:, 2], away))
                shows[index, column] = float(height.max() - height.min())
    return Along(at, eyes, sight, wide, new, things, shows, around)


def runs(flags: Bools, at: Floats, shortest: float) -> list[tuple[int, int]]:
    """The first and last point of every stretch where ``flags`` hold that is at least ``shortest`` metres long."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], flags, [False])).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True) if at[b - 1] - at[a] >= shortest]


def _smooth(values: Floats, at: Floats) -> Floats:
    """The mean over about a fifth of ``BACK`` to both sides."""
    near = np.abs(at[:, None] - at[None]) <= BACK / 5.0
    return np.asarray((near * values[None]).sum(axis=1) / near.sum(axis=1))


def _changes(along: Along) -> Bools:
    """Where the surroundings before a point and after it are others: into a wood, out to a lake."""
    before = (along.at[None] <= along.at[:, None]) & (along.at[None] >= along.at[:, None] - BACK)
    after = (along.at[None] >= along.at[:, None]) & (along.at[None] <= along.at[:, None] + BACK)
    means = [(near / near.sum(axis=1, keepdims=True)) @ along.around for near in (before, after)]
    return np.asarray((np.abs(means[1] - means[0]) >= _OTHER).any(axis=1))


def stretches(along: Along, watched: bool, dull: float) -> list[tuple[str, int, int]]:
    """Where something is wrong: its kind (``DULL``, ``SHUT_IN`` or ``LOST``), the first and the last point.
    ``watched``: the landmarks were asked for, and should not be long out of sight. ``dull``: how long nothing new may
    come, metres."""
    marked = (along.marks >= SMALLEST).any(axis=1) if along.marks.shape[1] else np.zeros(len(along.at), dtype=np.bool_)
    shut = _smooth(along.open, along.at) < 15.0
    same = (_smooth(along.new, along.at) < 0.1) & ~along.things & ~marked & ~_changes(along)
    found = [("SHUT_IN", a, b) for a, b in runs(shut, along.at, SHUT)]
    found += [("DULL", a, b) for a, b in runs(same, along.at, dull)]
    if watched:
        found += [("LOST", a, b) for a, b in runs(~marked, along.at, LOST)]
    return sorted(found, key=lambda one: (one[1], one[0]))
