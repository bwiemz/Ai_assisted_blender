# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The way to somewhere on foot: round what stands about, up and down stairs, not through what is too low or narrow.

The scene's faces are asked directly: where a ray from above ends one can stand, if there is a person's height
over it, and nothing nearer than their shoulders.
"""

from __future__ import annotations

__all__ = ("Ground", "NoWay", "Way", "blockers", "family", "is_water")

import heapq
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import _space
from .._nearest import Surface

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

_LEVEL = 0.64  # cos 50 degrees: steeper is not stood on
_ISLAND = 4000  # places to stand that are looked through from the goal's side first
_STEP = 0.24  # how high a step a person of 1.7 m takes
_WIDE = (0.24, 0.17)  # half of how wide they are: at ease, and squeezing through
_EASE = 0.5  # they keep this far from things when there is room
_COLUMNS = 40_000
_COLUMNS_MOST = 500_000  # for a large part of a landscape the places get farther apart than that
_FINEST, _COARSEST = 0.07, 0.3
_LAYERS = 14
_SMALL = 0.35  # copies lower than this are stepped over: grass, pebbles
_AROUND = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))


class NoWay(ValueError):
    """There is no way there on foot."""

    def __init__(self, reason: str, *, final: bool = False) -> None:
        super().__init__(reason)
        #: Whether looking at more of the scene cannot help.
        self.final: bool = final


@dataclass
class Way:
    """A way: points a few centimetres apart on the ground."""

    points: Floats

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum()) if len(self.points) > 1 else 0.0


def family(obj: bpy.types.Object) -> set[bpy.types.Object]:
    """All that is a part of a person: what hangs on their skeleton or is moved by it."""
    out = {obj, *cast("Sequence[bpy.types.Object]", obj.children_recursive)}
    for other in bpy.context.scene.objects:
        if other not in out and any(getattr(modifier, "object", None) == obj for modifier in other.modifiers
                                    if modifier.type == 'ARMATURE'):
            out |= {other, *cast("Sequence[bpy.types.Object]", other.children_recursive)}
    return out


def blockers(without: Collection[bpy.types.Object]) -> list[_space.Copy]:
    """What is in the way in the scene, but for ``without``: not what grows and is walked through."""
    foliage = {obj for obj in bpy.context.scene.objects if "agent_foliage" in obj}
    out: list[_space.Copy] = []
    for copy in _space.gather({*without, *foliage}):
        if copy.shape.uses > 20 and float(np.ptp(copy.corners[:, 2])) < _SMALL:
            continue
        out.append(copy)
    return out


def is_water(obj: bpy.types.Object) -> bool:
    words = [obj.name, *(slot.material.name for slot in obj.material_slots[:1] if slot.material is not None)]
    return any(_space._WATER.search(word.replace("_", " ")) is not None for word in words)  # pyright: ignore[reportPrivateUsage]


class Ground:
    """What there is to stand on and to walk round, in a part of the scene."""

    def __init__(self, copies: Sequence[_space.Copy], low: Floats, high: Floats, size: float, level: float | None = None) -> None:
        """
        :param low: A corner of the part, and ``high`` the other.
        :param size: The person's height over 1.7 m.
        :param level: The height of a ground nothing in the scene makes.
        """
        self.low: Floats = low
        self.high: Floats = high
        self.size: float = size
        self.level: float | None = level
        positions: list[Floats] = []
        triangles: list[Ints] = []
        water: list[Bools] = []
        count = 0
        wet: dict[int, bool] = {}
        for copy in copies:
            box = copy.corners
            if np.any(box.max(axis=0) < low) or np.any(box.min(axis=0) > high):
                continue
            co = copy.shape.co.astype(np.float64) @ copy.matrix[:3, :3].T + copy.matrix[:3, 3]
            tris = copy.shape.tris.astype(np.int64)
            corners = co[tris]
            near = np.all((corners.max(axis=1) >= low) & (corners.min(axis=1) <= high), axis=1)
            if not near.any():
                continue
            tris = tris[near]
            key = copy.owner.session_uid
            if key not in wet:
                wet[key] = is_water(copy.owner)
            positions.append(co)
            triangles.append(tris + count)
            water.append(np.full(len(tris), wet[key]))
            count += len(co)
        if not triangles:
            positions, triangles, water = [np.array(((0.0, 0.0, -1e6), (1.0, 0.0, -1e6), (0.0, 1.0, -1e6)))], [
                np.array(((0, 1, 2),))], [np.array((False,))]
        self.origin: Floats = np.round((low + high) / 2.0)
        self.surface: Surface = Surface(np.concatenate(positions) - self.origin, np.concatenate(triangles))
        self.water: Bools = np.concatenate(water)
        self._nets: dict[float, _Net] = {}
        self._ways: dict[object, Way | NoWay] = {}

    # Asking the faces ---------------------------------------------------------------------------

    def down(self, points: Floats, reach: float) -> tuple[Floats, Ints]:
        """Where rays down from ``points`` end (minus infinity for nowhere), and on which triangle (-1)."""
        hit, far = self.surface.cast(points - self.origin, np.broadcast_to((0.0, 0.0, -1.0), points.shape), reach=reach)
        z = np.where(hit >= 0, points[:, 2] - np.where(np.isfinite(far), far, 0.0), -np.inf)
        if self.level is not None:
            flat = (z < self.level) & (points[:, 2] >= self.level) & (points[:, 2] - reach <= self.level)
            z, hit = np.where(flat, self.level, z), np.where(flat, -2, hit)
        return z, hit

    def heights(self, points: Floats, up: float = 0.45, down: float = 0.75) -> Floats:
        """The height of the ground at points that are near it (NaN where there is none)."""
        z, _hit = self.down(points + np.array((0.0, 0.0, up * self.size)), (up + down) * self.size)
        return np.where(np.isfinite(z), z, np.nan)

    def steps(self, points: Floats) -> Floats:
        """The height of the ground where a foot is put down: what is higher than a step is not stepped on."""
        return self.heights(points, up=1.25 * _STEP, down=2.5 * _STEP)

    def clear(self, points: Floats, tall: float, reach: float = _EASE) -> Floats:
        """How near the nearest thing is at a standing person's height at points on the ground, up to ``reach``."""
        reach = reach * self.size
        lowest = (_STEP + _WIDE[1]) * self.size
        most = max(tall - _WIDE[1] * self.size, lowest)
        levels = np.linspace(lowest, most, max(2, math.ceil((most - lowest) / (0.3 * self.size)) + 1))
        every = (points[:, None, :] + np.column_stack((np.zeros_like(levels), np.zeros_like(levels), levels))[None]).reshape(-1, 3)
        found = self.surface.nearest(every - self.origin, reach=reach).distance
        return np.minimum(found, reach).reshape(len(points), len(levels)).min(axis=1)

    # Places to stand ----------------------------------------------------------------------------

    def _net(self, tall: float) -> _Net:
        """The places to stand, with the ways between them."""
        net = self._nets.get(tall)
        if net is None:
            net = self._nodes(tall)
            if len(net.points):
                net.room = self.clear(net.points, tall)
                net.around = _neighbours(net, _STEP * self.size)
            self._nets[tall] = net
        return net

    def _nodes(self, tall: float) -> _Net:
        size = self.high - self.low
        cell = float(np.clip(math.sqrt(size[0] * size[1] / _COLUMNS), _FINEST * self.size, _COARSEST * self.size))
        cell = max(cell, math.sqrt(size[0] * size[1] / _COLUMNS_MOST))
        nx, ny = max(1, math.ceil(size[0] / cell)), max(1, math.ceil(size[1] / cell))
        x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        columns = (x * ny + y).ravel()
        at = np.column_stack((self.low[0] + (x.ravel() + 0.5) * cell, self.low[1] + (y.ravel() + 0.5) * cell,
                              np.full(nx * ny, self.high[2])))
        # The lowest thing seen so far over each column, going down through all there is.
        ceiling = np.full(nx * ny, np.inf)
        places: list[Floats] = []
        whose: list[Ints] = []
        for _layer in range(_LAYERS):
            z, hit = self.down(at, float(at[:, 2].max() - self.low[2]) + 1.0)
            there = np.isfinite(z) & (z >= self.low[2] - 1e-6)
            at, z, hit, columns, ceiling = at[there], z[there], hit[there], columns[there], ceiling[there]
            if not len(at):
                break
            normal = np.where((hit >= 0)[:, None], self.surface.normals(np.maximum(hit, 0)), (0.0, 0.0, 1.0))
            dry = ~(self.water[np.maximum(hit, 0)] & (hit >= 0))
            good = (np.abs(normal[:, 2]) >= _LEVEL) & (ceiling - z >= tall) & dry
            places.append(np.column_stack((at[good, :2], z[good])))
            whose.append(columns[good])
            # Under water nobody walks.
            ceiling = np.where(dry, z, z)
            at = np.column_stack((at[:, :2], z - 0.004))
            at, columns, ceiling = at[dry], columns[dry], ceiling[dry]
        points = np.concatenate(places) if places else np.zeros((0, 3))
        column = np.concatenate(whose) if whose else np.zeros(0, dtype=np.int64)
        order = np.lexsort((points[:, 2], column))
        return _Net(points[order], column[order], (nx, ny), cell, np.zeros(0), np.zeros((0, 8), dtype=np.int64))

    def way(self, start: Floats, tall: float, *, to: Floats | None = None, near: Floats | None = None, reach: float = 0.0,
            what: str = "there") -> Way:
        """
        The shortest easy way from ``start``.

        :param to: The point to go to.
        :param near: In place of that, a point to come within ``reach`` metres of.
        :param what: What it is, for the message when there is no way.
        :raises NoWay: When there is none.
        """
        key = (start.round(4).tobytes(), tall, None if to is None else to.round(4).tobytes(),
               None if near is None else near.round(4).tobytes(), reach)
        known = self._ways.get(key)
        if known is None:
            try:
                known = self._found(start, tall, to, near, reach, what)
            except NoWay as wrong:
                known = wrong
            self._ways[key] = known
        if isinstance(known, NoWay):
            raise NoWay(str(known), final=known.final)
        return known

    def _found(self, start: Floats, tall: float, to: Floats | None, near: Floats | None, reach: float, what: str) -> Way:
        net = self._net(tall)
        if not len(net.points):
            raise NoWay("there is nothing to stand on")
        reason, final, high = f"there is no way to {what}", True, False
        for wide in _WIDE:
            half = wide * self.size
            free = net.room >= half - 1e-6
            begin = _closest(net, free, start, 0.7 * self.size)
            if begin is None:
                reason = "there is no room to walk where the person stands"
                continue
            if to is not None:
                flat = np.linalg.norm(net.points[:, :2] - to[:2], axis=1)
                level = np.abs(net.points[:, 2] - to[2])
                goals = free & (flat <= 0.75 * net.cell) & (level < 0.6 * self.size)
                rest = np.zeros(len(net.points))
                if not goals.any():
                    goals = free & (flat <= 0.7 * self.size) & (level < 0.6 * self.size)
                    rest = 6.0 * flat
            else:
                assert near is not None
                apart = np.linalg.norm(net.points[:, :2] - near[:2], axis=1)
                level = near[2] - net.points[:, 2]
                beside = free & (apart <= max(reach, half + net.cell) + 0.7 * self.size)
                # The search takes the nearest that can be got to: on top of a table nobody stands.
                goals = beside & (level > -0.5 * self.size) & (level < 1.6 * self.size)
                high = high or bool((beside & (level >= 1.6 * self.size)).any())
                rest = 4.0 * np.maximum(apart - reach, 0.0) + 1.5 * np.maximum(0.85 * reach - apart, 0.0)
            if not goals.any():
                reason = f"there is no room to stand {'there' if what == 'there' else 'at ' + what}"
                continue
            found_path, edge = _search(net, free, begin, goals, rest, None if to is None else to)
            if found_path is None:
                reason, final = f"there is no way to {what}", final and not edge
                continue
            path = net.points[found_path]
            path[0] = start
            if to is not None and np.linalg.norm(path[-1][:2] - to[:2]) <= 0.75 * net.cell:
                path[-1][:2] = to[:2]
            return Way(self._along(self._pulled(path, tall, half)))
        raise NoWay(f"{what} is too high up" if high else reason, final=final)

    def _open(self, a: Floats, b: Floats, tall: float, half: float) -> bool:
        """Whether one can walk straight from ``a`` to ``b``."""
        length = float(np.linalg.norm((b - a)[:2]))
        count = max(2, math.ceil(length / (0.07 * self.size)) + 1)
        line = a + (b - a) * np.linspace(0.0, 1.0, count)[:, None]
        z = self.heights(line)
        if not np.isfinite(z).all():
            return False
        rise = np.abs(np.diff(z))
        if len(rise) and rise.max() > _STEP * self.size:
            return False
        line[:, 2] = z
        inner = line[1:-1]
        return len(inner) == 0 or bool((self.clear(inner, tall, half / self.size + 0.02) >= half).all())

    def _pulled(self, path: Floats, tall: float, half: float) -> Floats:
        """The corners that are left of a path when it is pulled tight."""
        kept = [0]
        while kept[-1] < len(path) - 1:
            here = kept[-1]
            reach, last = 1, len(path) - 1 - here
            best = 1
            while reach <= last and self._open(path[here], path[here + reach], tall, half + 0.03 * self.size):
                best = reach
                if reach == last:
                    break
                reach = min(2 * reach, last)
            low, high = best, min(2 * best, last)
            while high - low > 1:
                middle = (low + high) // 2
                if self._open(path[here], path[here + middle], tall, half + 0.03 * self.size):
                    low = middle
                else:
                    high = middle
            kept.append(here + low)
        return path[kept]

    def _along(self, corners: Floats) -> Floats:
        """The way round the corners in soft bends, on the ground."""
        points = corners
        for _round in range(4):
            if len(points) < 3:
                break
            ahead = np.diff(points, axis=0)
            length = np.linalg.norm(ahead[:, :2], axis=1)
            cut = np.minimum(0.25, 0.35 * self.size / np.maximum(length, 1e-9))[:, None]
            near, far = points[:-1] + cut * ahead, points[1:] - cut * ahead
            points = np.concatenate((points[:1], np.stack((near, far), axis=1).reshape(-1, 3)[1:-1], points[-1:]))
        length = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))))
        keep = np.concatenate(([True], np.diff(length) > 1e-9))
        points, length = points[keep], length[keep]
        if length[-1] < 1e-6:
            return points[:1]
        count = max(2, math.ceil(length[-1] / (0.05 * self.size)) + 1)
        at = np.linspace(0.0, length[-1], count)
        out = np.column_stack([np.interp(at, length, points[:, axis]) for axis in range(3)])
        z = self.heights(out)
        out[:, 2] = np.where(np.isfinite(z), z, out[:, 2])
        return out


@dataclass
class _Net:
    """Places to stand, sorted by their column of the plan."""

    points: Floats
    column: Ints
    dims: tuple[int, int]
    cell: float
    room: Floats
    around: Ints


def _closest(net: _Net, free: Bools, point: Floats, within: float) -> int | None:
    apart = np.linalg.norm((net.points - point) * (1.0, 1.0, 1.6), axis=1)
    apart = np.where(free, apart, np.inf)
    best = int(apart.argmin())
    return best if apart[best] <= within else None


def _neighbours(net: _Net, step: float) -> Ints:
    """For each place and each of the eight ways round it the place there that a step leads to (-1: none)."""
    nx, ny = net.dims
    count = len(net.points)
    x, y = net.column // ny, net.column % ny
    z = net.points[:, 2]
    low = float(z.min()) if count else 0.0
    tall = float(z.max()) - low + 10.0
    key = net.column * tall + (z - low)
    out = np.full((count, len(_AROUND)), -1, dtype=np.int64)
    for way, (dx, dy) in enumerate(_AROUND):
        inside = (x + dx >= 0) & (x + dx < nx) & (y + dy >= 0) & (y + dy < ny)
        there = (x + dx) * ny + (y + dy)
        most = max(step, 0.8 * net.cell * math.hypot(dx, dy))
        at = np.searchsorted(key, there * tall + (z - low))
        best = np.full(count, np.inf)
        for shift in (-1, 0):
            index = np.clip(at + shift, 0, count - 1)
            apart = np.where((net.column[index] == there) & inside, np.abs(z[index] - z), np.inf)
            better = (apart < best) & (apart <= most)
            out[better, way] = index[better]
            best = np.where(better, apart, best)
    return out


def _island(net: _Net, around: Ints, goals: Bools, begin: int) -> bool:
    """Whether the goals are on a small island that ``begin`` is not on: the top of a tree, a table."""
    found = goals.copy()
    edge = np.flatnonzero(goals)
    while len(edge) and np.count_nonzero(found) < _ISLAND:
        x, y = net.column[edge] // net.dims[1], net.column[edge] % net.dims[1]
        if found[begin] or np.any((x == 0) | (y == 0) | (x == net.dims[0] - 1) | (y == net.dims[1] - 1)):
            return False
        there = around[edge].ravel()
        there = np.unique(there[there >= 0])
        edge = there[~found[there]]
        found[edge] = True
    return not len(edge) and not found[begin]


def _search(net: _Net, free: Bools, begin: int, goals: Bools, rest: Floats, to: Floats | None) -> tuple[list[int] | None, bool]:
    """The cheapest path over the net to one of ``goals`` (which cost ``rest`` more), or None; and whether the search came
    to the border of the part that is looked at."""
    around = np.where((net.around >= 0) & free[np.maximum(net.around, 0)], net.around, -1)
    if _island(net, around, goals, begin):
        return None, False
    ease = 1.0 + 1.6 * np.clip(1.0 - net.room / max(float(net.room.max()), 1e-9), 0.0, 1.0)
    straight = [net.cell * math.hypot(dx, dy) for dx, dy in _AROUND]
    ahead = np.zeros(len(net.points)) if to is None else np.linalg.norm(net.points[:, :2] - to[:2], axis=1)
    links, cost_of, z = cast("list[list[int]]", around.tolist()), cast("list[float]", ease.tolist()), cast(
        "list[float]", net.points[:, 2].tolist())
    guess, final, wanted = cast("list[float]", ahead.tolist()), cast("list[float]", rest.tolist()), cast("list[bool]", goals.tolist())
    cost = [math.inf] * len(links)
    came = [-1] * len(links)
    done = bytearray(len(links))
    cost[begin] = 0.0
    queue: list[tuple[float, int]] = [(guess[begin], begin)]
    best, end = math.inf, -1
    while queue:
        so_far, here = heapq.heappop(queue)
        if so_far >= best:
            break
        if done[here]:
            continue
        done[here] = 1
        mine = cost[here]
        if wanted[here] and mine + final[here] < best:
            best, end = mine + final[here], here
        for way, there in enumerate(links[here]):
            if there < 0 or done[there]:
                continue
            new = mine + straight[way] * cost_of[there] + 1.5 * abs(z[there] - z[here])
            if new < cost[there]:
                cost[there] = new
                came[there] = here
                heapq.heappush(queue, (new + guess[there], there))
    if end < 0:
        seen = net.column[np.frombuffer(done, dtype=np.uint8) > 0]
        x, y = seen // net.dims[1], seen % net.dims[1]
        return None, bool(np.any((x == 0) | (y == 0) | (x == net.dims[0] - 1) | (y == net.dims[1] - 1)))
    path = [end]
    while came[path[-1]] >= 0:
        path.append(came[path[-1]])
    return path[::-1], False
