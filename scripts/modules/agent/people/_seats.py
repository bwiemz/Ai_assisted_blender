# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where on something one can sit: found from its shape alone, whatever it is called. A seat is a level place as
high as a chair's, near an edge with room for the legs before it; a back or arms say which way it looks.
"""

from __future__ import annotations

__all__ = ("ROOM", "Seat", "find")

import math
from collections.abc import Sequence
from dataclasses import dataclass

import bpy
import numpy as np
import numpy.typing as npt

from .. import _space
from .._nearest import Surface
from ._figure import Figure
from ._turns import FORWARD, rotate, unit, yawed
from ._ways import Ground

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

_LOWEST, _HIGHEST = 0.2, 0.84  # a seat's height for a person of 1.7 m
ROOM = 0.34  # metres before a seat that somebody of 1.7 m needs to get to it
_WAYS = 24  # directions tried round about
_MOST = 160  # places tried


@dataclass
class Seat:
    """A place to sit."""

    #: The middle of where one sits, on the seat, and which way one looks (degrees).
    at: Floats
    heading: float
    #: The ground before it.
    floor: float
    #: How far the seat's edge is before ``at``, and how far what one leans on is behind it (None: nothing).
    edge: float
    back: float | None
    #: How much room there is before the edge for the legs of someone who stands there (up to 0.6 m);
    #: less than nothing under a table.
    room: float
    #: How high the table before it is, or None.
    table: float | None
    #: How wide the whole thing is, across and along.
    size: tuple[float, float]


def _surface(copies: Sequence[_space.Copy]) -> tuple[Surface, Floats]:
    points: list[Floats] = []
    tris: list[npt.NDArray[np.int64]] = []
    count = 0
    for copy in copies:
        points.append(copy.shape.co.astype(np.float64) @ copy.matrix[:3, :3].T + copy.matrix[:3, 3])
        tris.append(copy.shape.tris.astype(np.int64) + count)
        count += len(copy.shape.co)
    co = np.concatenate(points)
    middle = co.mean(axis=0)
    return Surface(co - middle, np.concatenate(tris)), middle


def _down(surface: Surface, middle: Floats, points: Floats) -> tuple[Floats, Floats]:
    """The height of the first face under each of ``points`` (minus infinity: none), and how level it is."""
    hit, far = surface.cast(points - middle, np.broadcast_to((0.0, 0.0, -1.0), points.shape))
    level = np.abs(surface.normals(np.maximum(hit, 0))[:, 2])
    return np.where(hit >= 0, points[:, 2] - np.where(np.isfinite(far), far, 0.0), -np.inf), np.where(hit >= 0, level, 0.0)


def find(obj: bpy.types.Object, copies: Sequence[_space.Copy], figure: Figure, ground: Ground, at: Floats | None = None,
         toward: Floats | None = None, *, fixed: bool = False) -> Seat:
    """
    The best place to sit on what ``copies`` show of ``obj``.

    :param ground: All else there is, to stand on and to keep clear of.
    :param at: Near here, in the world; by itself the middle or best place.
    :param toward: Where the person comes from: which way they sit when it does not matter otherwise.
    :param fixed: It cannot be pulled out from a table or a wall.
    :raises ValueError: When there is none.
    """
    if not copies:
        raise ValueError(f"{obj.name!r} has no surface that is seen")
    size = figure.leg_length / 0.8
    surface, middle = _surface(copies)
    box = np.concatenate([copy.corners for copy in copies])
    low, high = box.min(axis=0), box.max(axis=0)
    if at is not None:  # of something large only what is near
        low[:2], high[:2] = np.maximum(low[:2], at[:2] - 1.3 * size), np.minimum(high[:2], at[:2] + 1.3 * size)
    span = high - low
    cell = max(0.035 * size, float(np.max(span[:2])) / 110.0)
    margin = 2
    nx, ny = (math.ceil(span[k] / cell) + 2 * margin for k in (0, 1))
    x = low[0] + (np.arange(nx) - margin + 0.5) * cell
    y = low[1] + (np.arange(ny) - margin + 0.5) * cell
    plan = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    top = np.column_stack((plan, np.full(len(plan), float(box[:, 2].max()) + 0.5)))
    z, level = _down(surface, middle, top)
    floor = _floor(ground, box, at)
    good = (level > 0.88) & (z - floor > _LOWEST * size) & (z - floor < _HIGHEST * size)
    if at is not None:
        near = np.linalg.norm(plan - at[:2], axis=1) + 2.0 * np.abs(z - at[2])
        near = np.where(good, near, np.inf)
        if not np.isfinite(near).any() or near.min() > 0.5 * size:
            raise ValueError(f"nobody can sit there on {obj.name!r}: it is not level, or as high as a seat")
        height = float(z[near.argmin()])
    else:
        if not good.any():
            raise ValueError(f"nobody can sit on {obj.name!r}: it has no level place as high as a seat "
                             f"({_LOWEST * size:.2f} to {_HIGHEST * size:.2f} m over the ground)")
        edges = np.arange(floor + _LOWEST * size - 1e-6, floor + _HIGHEST * size + 0.05 * size, 0.05 * size)
        counts = np.histogram(z[good], edges)[0].astype(np.float64)
        # Seats are about knee high; a table is not the first choice.
        usual = np.exp(-(((edges[:-1] + 0.025 * size - floor) / size - 0.45) / 0.16) ** 2)
        best = int((counts * usual).argmax())
        inside = good & (z >= edges[best]) & (z < edges[best + 1])
        height = float(np.median(z[inside]))
    seat = (good & (np.abs(z - height) < 0.075 * size)).reshape(nx, ny)
    raised = (z > height + 0.1 * size).reshape(nx, ny)
    spots = _spots(seat, plan, cell, size, at)
    if not len(spots):
        raise ValueError(f"nobody can sit on {obj.name!r}: its level place is too small")

    turned = obj.matrix_world.to_euler('XYZ').z
    ways = math.degrees(turned) + np.arange(_WAYS) * 360.0 / _WAYS
    ahead = np.column_stack((np.sin(np.radians(ways)), -np.cos(np.radians(ways))))
    side = np.column_stack((-ahead[:, 1], ahead[:, 0]))
    reach = np.arange(0.0, 1.05 * size, 0.5 * cell)

    def look(mask: Bools, points: Floats) -> Bools:
        i = np.floor((points[..., 0] - low[0]) / cell).astype(np.int64) + margin
        j = np.floor((points[..., 1] - low[1]) / cell).astype(np.int64) + margin
        inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        return mask[np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)] & inside

    def first(mask: Bools, missing: float) -> Floats:
        """How far along ``reach`` (the last axis) something is first true."""
        return np.where(mask.any(axis=-1), reach[mask.argmax(axis=-1)], missing)

    p = plan[spots][:, None, None, :]
    onward = p + ahead[None, :, None, :] * reach[None, None, :, None]
    behind = p - ahead[None, :, None, :] * reach[None, None, :, None]
    left, right = (p + sign * side[None, :, None, :] * reach[None, None, :, None] for sign in (1.0, -1.0))
    wide = 0.09 * size
    edge = np.median(np.stack([first(~look(seat, onward + shift * side[None, :, None, :]), 9.0) for shift in (-wide, 0.0, wide)]),
                     axis=0)
    back = first(look(raised, behind), 9.0)
    rear = first(~look(seat, behind), 1.0)
    lefts, rights = first(~look(seat, left), 1.0), first(~look(seat, right), 1.0)
    blocked = np.zeros(edge.shape, dtype=np.bool_)
    for shift in (-wide, 0.0, wide):
        blocked |= (look(raised, onward + shift * side[None, :, None, :]) & (reach < edge[..., None] + 0.3 * size)).any(axis=-1)
    thigh = figure.legs["l"].upper
    want = min(thigh - 0.065 * size, 0.42 * size)  # the calf has to go down before it
    score = np.zeros(edge.shape)
    score -= 4.0 * np.maximum(edge - want, 0.0) / size + 1.2 * np.maximum(want - edge, 0.0) / size
    # Something to lean on, right behind or after a hand's breadth.
    score += np.where(back < 0.55 * size, 1.6 - 1.5 * np.abs(back - 0.17 * size) / size, 0.0)
    # In the middle of a chair, and not half off the side of a bench.
    score -= np.where(lefts + rights < 0.95 * size, 2.0 * np.abs(lefts - rights) / size, 0.0)
    score -= 3.0 * np.maximum(0.17 * size - np.minimum(lefts, rights), 0.0) / size
    middle_of = box.min(axis=0)[:2] + np.ptp(box, axis=0)[:2] / 2.0
    aim = at[:2] if at is not None else middle_of
    score -= (2.2 if at is not None else 0.15) * np.linalg.norm(plan[spots] - aim, axis=1)[:, None] / size
    score -= 0.05 * (np.arange(_WAYS) % (_WAYS // 4) != 0)  # as the thing stands, when it does not matter
    possible = ~blocked & (edge < thigh + 0.14 * size)
    if not possible.any():
        raise ValueError(f"nobody can sit on {obj.name!r}: there is no edge for the legs to hang over")
    score = np.where(possible, score, -np.inf)
    # Where the best of each way leaves room to stand before it.
    best_spot = score.argmax(axis=0)
    options = [(float(score[spot, way]), int(spot), way) for way, spot in enumerate(best_spot) if np.isfinite(score[spot, way])]
    options.sort(reverse=True)
    tall = figure.height
    ranked: list[tuple[float, Seat, float]] = []
    for value, spot, way in options[:_WAYS]:
        if ranked and value < options[0][0] - 1.2:
            break
        here = plan[spots[spot]]
        front = here + ahead[way] * float(edge[spot, way])
        stand = np.array((*(front + ahead[way] * 0.2 * size), floor))
        heights = ground.heights(stand[None])
        under = float(heights[0]) if np.isfinite(heights[0]) else floor
        room = _room(ground, np.array((*front, under)), ahead[way], side[way], size, tall)
        gives = float(back[spot, way])
        place = np.array((*here, height))
        lean = gives if gives < 0.55 * size else None
        extent = _extent(box, ahead[way], side[way])
        # One turns to a table that is there, and else to where there is room, or where one comes from.
        value += 0.6 * float(np.clip(room, 0.0, 0.45 * size)) / size
        top = _table(ground, front, ahead[way], height, under, size)
        if lean is None and top is not None:
            value += 0.8
        if room < ROOM * size:  # it has to be pulled out from there, if it can be
            value -= 2.0 if fixed else 0.4 if lean is None else 0.0
        if lean is None:  # nobody sits across the corner of a bench, or along it
            along, across = float(edge[spot, way] + rear[spot, way]), float(lefts[spot, way] + rights[spot, way])
            value -= 0.35 * (way % (_WAYS // 4) != 0) + 0.6 * (along > 1.5 * across)
        if toward is not None:
            value += 0.08 * float(ahead[way] @ unit(toward[:2] - here))
        seat_ = Seat(place, float(ways[way]), under, float(edge[spot, way]), lean, room, top, extent)
        ranked.append((value, seat_, float(rear[spot, way])))
    _value, chosen, rearward = max(ranked, key=lambda entry: entry[0])
    # A little before the back, or as far forward as the legs want.
    turn = np.array((math.sin(math.radians(chosen.heading)), -math.cos(math.radians(chosen.heading)), 0.0))
    chosen.edge = max(chosen.edge, _lip(surface, middle, chosen, turn, size))
    forward = chosen.edge - want
    if chosen.back is not None:
        forward = max(forward, 0.13 * size - chosen.back)
    forward = float(np.clip(forward, -0.3 * size, 0.3 * size))
    if chosen.back is None:  # all of one is on it
        forward = max(forward, 0.11 * size - rearward)
    elif forward < 0.0:
        forward = max(forward, 0.13 * size - chosen.back)
    chosen.at = chosen.at + turn * forward
    chosen.edge -= forward
    chosen.back = None if chosen.back is None else chosen.back + forward
    return chosen


def _lip(surface: Surface, middle: Floats, seat: Seat, ahead: Floats, size: float) -> float:
    """How far before ``seat.at`` what is under a seat sticks out, where the calves go down."""
    side = np.array((-ahead[1], ahead[0], 0.0))
    far = seat.edge + 0.3 * size
    levels = np.linspace(seat.floor + 0.16 * size, float(seat.at[2]) - 0.02 * size, 6)
    start = np.array([[*(seat.at + ahead * far + side * shift * size)[:2], level]
                      for shift in (-0.12, -0.07, 0.07, 0.12) for level in levels])
    _hit, gone = surface.cast(start - middle, np.broadcast_to(-ahead, start.shape), reach=0.3 * size)
    return far - float(gone.min()) if np.isfinite(gone).any() else 0.0


def _floor(ground: Ground, box: Floats, at: Floats | None) -> float:
    """The height of the ground round something."""
    low, high = box.min(axis=0), box.max(axis=0)
    if at is None:
        around = [(low[0] - 0.15, (low[1] + high[1]) / 2), (high[0] + 0.15, (low[1] + high[1]) / 2),
                  ((low[0] + high[0]) / 2, low[1] - 0.15), ((low[0] + high[0]) / 2, high[1] + 0.15)]
        level = low[2]
    else:
        around = [(at[0] + 0.7 * math.cos(a), at[1] + 0.7 * math.sin(a)) for a in np.linspace(0.0, 2.0 * math.pi, 9)[:-1]]
        level = max(low[2], at[2] - 0.45)
    points = np.array([(*point, level) for point in around])
    z = ground.heights(points, up=0.4, down=0.9)
    found = z[np.isfinite(z)]
    return float(found[np.abs(found - level).argmin()]) if len(found) else float(low[2])


def _spots(seat: Bools, plan: Floats, cell: float, size: float, at: Floats | None) -> npt.NDArray[np.int64]:
    """Places on the seat a person's width is mostly on it at, spread out or the nearest to ``at``."""
    reach = max(1, round(0.13 * size / cell))
    padded = np.pad(seat.astype(np.float64), reach)
    total = np.cumsum(np.cumsum(np.pad(padded, ((1, 0), (1, 0))), axis=0), axis=1)
    wide = 2 * reach + 1
    share = (total[wide:, wide:] - total[:-wide, wide:] - total[wide:, :-wide] + total[:-wide, :-wide]) / wide ** 2
    fits = np.flatnonzero((seat & (share > 0.62)).ravel())
    if not len(fits):
        fits = np.flatnonzero((seat & (share > 0.4)).ravel())
    if at is not None:
        order = np.linalg.norm(plan[fits] - at[:2], axis=1).argsort()
        near = fits[order]
        return near[:: max(1, min(len(near), 600) // _MOST)][:_MOST]
    return fits[:: max(1, math.ceil(len(fits) / _MOST))]


def _room(ground: Ground, front: Floats, ahead: Floats, side: Floats, size: float, tall: float) -> float:
    """How far before a seat's edge nothing is in the way of a body, from as high as the knees to over the head;
    less than nothing when the seat is under a table already."""
    shifts = np.array((-0.12, 0.0, 0.12)) * size
    steps = np.arange(-0.35, 0.62, 0.05) * size
    low = 0.36 * size
    start = np.array([[*(front[:2] + side * shift + ahead * step), front[2] + low] for step in steps for shift in shifts])
    _hit, far = ground.surface.cast(start - ground.origin, np.broadcast_to((0.0, 0.0, 1.0), start.shape), reach=tall - low)
    over = np.isfinite(far).reshape(len(steps), len(shifts)).any(axis=1)
    # A table reaches over the thighs too; what is only behind them hangs on the wall.
    lap = int(np.searchsorted(steps, -0.2 * size))
    over[:lap] &= over[lap]
    # And what stands upright before it.
    levels = np.linspace(low, 0.85 * tall, 5)
    begin = np.array([[*(front[:2] + side * shift), front[2] + up] for shift in shifts for up in levels])
    _hit, far = ground.surface.cast(begin - ground.origin, np.broadcast_to((*ahead, 0.0), begin.shape), reach=0.6 * size)
    wall = float(min(np.min(np.where(np.isfinite(far), far, np.inf)), 0.6 * size))
    return float(min(wall, steps[over.argmax()] if over.any() else np.inf))


def _table(ground: Ground, front: Floats, ahead: Floats, height: float, floor: float, size: float) -> float | None:
    """How high the table before a seat is, if there is one: with room for the legs under it, which a bed has not."""
    points = np.array([(*(front + ahead * far * size), height + 0.75 * size) for far in (0.0, 0.12, 0.25, 0.4)])
    z, _hit = ground.down(points, 0.75 * size)
    tops = z[(z > height + 0.12 * size) & (z < height + 0.5 * size)]
    if not len(tops):
        return None
    begin = np.array([(*(front - ahead * 0.05 * size), floor + up * size) for up in (0.25, 0.4)])
    _hit, far = ground.surface.cast(begin - ground.origin, np.broadcast_to((*ahead, 0.0), begin.shape), reach=0.3 * size)
    return None if np.isfinite(far).any() else float(np.median(tops))


def _extent(box: Floats, ahead: Floats, side: Floats) -> tuple[float, float]:
    return float(np.ptp(box[:, :2] @ side)), float(np.ptp(box[:, :2] @ ahead))


def thickness(figure: Figure) -> float:
    """How far under the hip joints a sitting person touches the seat: as deep as the back of the thighs."""
    skin = figure.skin
    out: list[float] = []
    for leg in figure.legs.values():
        along = (leg.hip[2] - skin[:, 2]) / max(leg.upper, 1e-6)
        near = (along > 0.12) & (along < 0.55) & (np.abs(skin[:, 0] - leg.hip[0]) < 0.35 * leg.upper)
        if near.any():
            line = leg.hip[1] + (leg.knee[1] - leg.hip[1]) * along[near]
            out.append(float(np.percentile(skin[near, 1] - line, 97)))
    usual = 0.095 * figure.leg_length / 0.8
    return float(np.clip(max(out, default=usual), 0.5 * usual, 2.2 * usual))


def turned_to(heading: float) -> Floats:
    """The way one looks."""
    return rotate(yawed(heading), FORWARD)
