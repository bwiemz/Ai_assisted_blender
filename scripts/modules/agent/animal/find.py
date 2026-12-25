# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where the joints of a four-legged animal's mesh are: from its feet, the slices of its legs, the line of its
back and the way from its shoulders to its nose, with a kind's proportions for what a skin does not show.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import NamedTuple, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._links import shortest
from .._numbers import shown
from .._result import returns
from ..rig.markers import _surface_samples
from .body import UNDER, back_line, kind_of, standing, under
from .kinds import KINDS, Kind

__all__ = ("JOINTS", "find", "guess", "locate")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: The joints' names; ears are found apart, and a tail may be missing.
JOINTS = ("ground", "pelvis", "spine_1", "spine_2", "spine_3", "neck_base", "neck_mid", "head_base", "nose",
          "belly_0", "belly_1", "belly_2", "belly_3",
          *(f"{joint}_{side}" for side in "lr" for joint in (
              "scapula", "shoulder", "elbow", "carpus", "fore_ball", "fore_toe", "hip", "stifle", "hock", "hind_ball",
              "hind_toe", "ear", "ear_tip")), *(f"tail_{i}" for i in range(5)))
_SAMPLES = 60_000
_SIDES = (("l", 1.0), ("r", -1.0))


@dataclass
class _Leg:
    """A leg followed up from its foot: the middle of its slice at each height, and its foot's reach."""

    heights: Floats
    middles: Floats  # ahead, side
    halves: Floats  # half of its slices' size, ahead and side
    toe: float  # its foremost place on the ground
    low: Floats = field(default_factory=lambda: np.zeros(2))  # the foot's middle

    def at(self, height: float) -> tuple[float, float]:
        return (float(np.interp(height, self.heights, self.middles[:, 0])),
                float(np.interp(height, self.heights, self.middles[:, 1])))

    def holds(self, co: Floats, more: float) -> npt.NDArray[np.bool_]:
        """Which points are of this leg, or nearer to it than ``more``, by its slices."""
        off = [(co[:, k] - np.interp(co[:, 2], self.heights, self.middles[:, k]))
               / (1.2 * np.interp(co[:, 2], self.heights, self.halves[:, k]) + more) for k in (0, 1)]
        return np.hypot(off[0], off[1]) < 1.0


def _split(values: Floats, least: float) -> float | None:
    """The middle of the widest gap in some numbers, if it is wider than ``least``."""
    ordered = np.sort(values)
    gaps = np.diff(ordered)
    if not len(gaps):
        return None
    widest = int(np.argmax(gaps))
    return float(0.5 * (ordered[widest] + ordered[widest + 1])) if gaps[widest] > least else None


def _axes(points: Floats, tall: float, forward: Sequence[float] | None) -> tuple[Floats, Floats, dict[str, Ints]]:
    """The way it faces, the middle between its front feet, and each foot's points."""
    flat = points[:, :2]
    sole = np.flatnonzero(points[:, 2] < points[:, 2].min() + 0.045 * tall)
    if forward is None:
        spread = flat - flat.mean(axis=0)
        _, _, turned = np.linalg.svd(spread[:: max(1, len(spread) // 20000)], full_matrices=False)
        along = turned[0]
    else:
        given = np.asarray(forward, dtype=np.float64).ravel()
        if len(given) < 2 or not np.isfinite(given).all() or np.linalg.norm(given[:2]) < 1e-9:
            raise ValueError(f"forward must be a direction over the ground, not {shown(forward)}")
        along = given[:2] / np.linalg.norm(given[:2])
    # The feet stand apart, front from back, then left from right.
    feet: dict[tuple[int, int], Ints] = {}
    for attempt in range(2):
        across = np.array((-along[1], along[0]))
        ahead = flat[sole] @ along
        middle = _split(ahead, 0.12 * tall)
        if middle is None:
            raise ValueError("cannot find four feet: the animal must stand on the ground on four legs, alone in its mesh")
        feet = {}
        for end in (0, 1):
            half = sole[(ahead > middle) == bool(end)]
            sides = flat[half] @ across
            line = _split(sides, 0.01 * tall)
            line = float(0.5 * (sides.min() + sides.max())) if line is None else line
            for left in (0, 1):
                feet[end, left] = half[(sides > line) == bool(left)]
        ends = [np.mean([flat[feet[end, left]].mean(axis=0) for left in (0, 1)], axis=0) for end in (0, 1)]
        if forward is None or attempt:
            along = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    ends = [np.mean([flat[feet[end, left]].mean(axis=0) for left in (0, 1)], axis=0) for end in (0, 1)]
    if forward is None:
        # Its toes stand ahead of the legs over them. Failing that, its head is more of it than its tail.
        lean = 0.0
        high = points[:, 2] - points[:, 2].min()
        for own in feet.values():
            low = flat[own]
            over = (high > 0.07 * tall) & (high < 0.16 * tall) & (
                np.linalg.norm(flat - low.mean(axis=0), axis=1) < np.ptp(low @ along) + 0.04 * tall)
            if over.any():
                lean += float(np.ptp(low @ along) * 0.5 + (low @ along).min() - np.median(flat[over] @ along))
        if abs(lean) < 0.04 * tall:
            ahead = flat[:_SAMPLES] @ along
            lean = float((ahead > ends[1] @ along).sum()) - float((ahead < ends[0] @ along).sum())
        if lean < 0.0:
            along, ends = -along, ends[::-1]
            feet = {(1 - end, 1 - left): own for (end, left), own in feet.items()}
    named = {f"{'fore' if end else 'hind'}_{'l' if left else 'r'}": own for (end, left), own in feet.items()}
    return along, ends[1], named


def _leg(co: Floats, foot: Ints, tall: float, up_to: float) -> _Leg:
    """Follow a leg up from its foot."""
    step = 0.0125 * tall
    low = co[foot]
    middle = np.array((0.5 * (low[:, 0].min() + low[:, 0].max()), 0.5 * (low[:, 1].min() + low[:, 1].max())))
    side = np.sign(middle[1]) or 1.0
    reach = max(0.5 * float(np.ptp(low[:, 0])), 0.05 * tall) + 0.03 * tall
    heights: list[float] = []
    middles: list[Floats] = []
    halves: list[Floats] = []
    for h in np.arange(0.5 * step, up_to, step):
        near = (np.abs(co[:, 2] - h) < 0.75 * step) & (np.hypot(co[:, 0] - middle[0], co[:, 1] - middle[1]) < reach) & (
            co[:, 1] * side > 0.0)
        if int(near.sum()) < 6:
            if len(heights) > 3:
                break
            continue
        own = co[near]
        gap = _split(own[:, 0], 0.02 * tall)
        if gap is not None:  # what is behind it is a tail that hangs beside it
            own = own[(own[:, 0] > gap) == (middle[0] > gap)]
        new = np.array((0.5 * (own[:, 0].min() + own[:, 0].max()), 0.5 * (own[:, 1].min() + own[:, 1].max())))
        middle = 0.35 * middle + 0.65 * new
        reach = max(0.5 * float(np.ptp(own[:, 0])), 0.03 * tall) + 0.045 * tall
        heights.append(float(h))
        middles.append(new)
        halves.append(0.5 * np.ptp(own[:, :2], axis=0))
    if len(heights) < 4:
        raise ValueError("cannot follow its legs up from the ground: they must be apart from each other")
    line = np.array(middles)
    line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
    ground = low[low[:, 2] < low[:, 2].min() + 0.02 * tall]
    return _Leg(np.array(heights), line, np.array(halves), float(np.percentile(ground[:, 0], 99.0)), low[:, :2].mean(axis=0))


class _Trunk:
    """The line of the back and of the belly, from the midline's points."""

    def __init__(self, co: Floats, tall: float) -> None:
        self.co: Floats = co
        self.tall: float = tall
        self.middle: Floats = co[np.abs(co[:, 1]) < 0.035 * tall]

    def span(self, ahead: float, reach: float = 0.03) -> tuple[float, float]:
        """(belly, back) heights at a place along it."""
        for wide in (reach, 2.0 * reach, 4.0 * reach):
            own = self.middle[np.abs(self.middle[:, 0] - ahead) < wide * self.tall]
            if len(own) > 8:
                return float(np.percentile(own[:, 2], 1.0)), float(np.percentile(own[:, 2], 99.0))
        raise ValueError("cannot find its back: the mesh has a hole there, or legs only")

    def half_width(self, ahead: float) -> float:
        low, high = self.span(ahead)
        own = self.co[(np.abs(self.co[:, 0] - ahead) < 0.03 * self.tall) & (self.co[:, 2] > 0.5 * (low + high))]
        return float(np.percentile(np.abs(own[:, 1]), 98.0)) if len(own) else 0.1 * self.tall


class _Way(NamedTuple):
    line: Floats  # ahead, up: the middles of its slices, the last its tip
    width: Floats  # half of each slice's width


class _Skin(NamedTuple):
    """How far places on the skin are from a cut through the body, by way of the cells they are in."""

    own: Floats
    cell: Ints  # each place's
    away: Floats  # each cell's
    before: Ints  # each cell's neighbour on the way to the cut, itself at the cut


def _over_skin(co: Floats, start: npt.NDArray[np.bool_], allowed: npt.NDArray[np.bool_], cell: float) -> _Skin | None:
    own = co[allowed]
    if len(own) < 50:
        return None
    grid = np.floor((own - own.min(axis=0)) / cell).astype(np.int64)
    size = grid.max(axis=0) + 3
    code = (grid[:, 0] * size[1] + grid[:, 1]) * size[2] + grid[:, 2]
    cells, inverse = np.unique(code, return_inverse=True)
    pairs: list[Ints] = []
    lengths: list[Floats] = []
    for dx, dy, dz in product((-1, 0, 1), repeat=3):
        offset = (dx * size[1] + dy) * size[2] + dz
        if offset <= 0:
            continue
        at = np.searchsorted(cells, cells + offset)
        at = np.minimum(at, len(cells) - 1)
        near = np.flatnonzero(cells[at] == cells + offset)
        pairs.append(np.column_stack((near, at[near])))
        lengths.append(np.full(len(near), cell * float(np.sqrt(dx * dx + dy * dy + dz * dz))))
    sources = np.unique(inverse[start[allowed]])
    if not len(sources) or not sum(len(p) for p in pairs):
        return None
    linked = np.concatenate(pairs)
    away, by = shortest(len(cells), linked, np.concatenate(lengths), sources)
    before = np.arange(len(cells))
    reached = by >= 0
    before[reached] = linked[by[reached]].sum(axis=1) - before[reached]
    return _Skin(own, inverse, away, before)


def _way(co: Floats, start: npt.NDArray[np.bool_], allowed: npt.NDArray[np.bool_], tall: float
         ) -> _Way | None:
    """
    From a cut through the body over its skin out to the farthest place of the midline.
    """
    cell = 0.045 * tall
    skin = _over_skin(co, start, allowed, cell)
    if skin is None:
        return None
    own, away = skin.own, skin.away[skin.cell]
    middle = (np.abs(own[:, 1]) < 0.045 * tall) & np.isfinite(away)
    if not middle.any():
        return None
    far = float(away[middle].max())
    if far <= 0.0:
        return None
    count = max(4, round(far / (1.2 * cell)))
    slices: list[Floats] = []
    widths: list[float] = []
    for k in range(count):
        inside = np.isfinite(away) & (away >= far * k / count) & (away <= far * (k + 1) / count)
        if int(inside.sum()) >= 4:
            part = own[inside]
            slices.append(np.array((part[:, 0].mean(), part[:, 2].mean())))
            widths.append(float(np.percentile(np.abs(part[:, 1]), 90.0)))
    tip = own[middle & (away > far - 0.6 * cell)]
    slices.append(np.array((tip[:, 0].mean(), tip[:, 2].mean())))
    widths.append(0.0)
    return _Way(np.array(slices), np.array(widths))


def _along(line: Floats, share: float) -> Floats:
    """The place that share of the way along a line."""
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
    return np.array([np.interp(share * lengths[-1], lengths, line[:, k]) for k in range(line.shape[1])])


def _mapped(kind: Kind, trunk: _Trunk, at_kind: float, at: float) -> tuple[Floats, Floats]:
    """How heights in the kind go over to this animal's: at the ground, the belly and the back by one end."""
    stations = np.array(kind.trunk)
    top, low = (float(np.interp(at_kind, stations[:, 0], stations[:, k])) for k in (1, 2))
    belly, back = trunk.span(at)
    return np.array((0.0, low, top)), np.array((0.0, min(belly, 0.95 * back), back))


def guess(hock: float) -> str:
    """The kind whose legs are most like these, from the hock's height as a share of the hips'."""
    # Where a leg stands out behind is a little under the joint.
    return min(("DOG", "HORSE", "COW", "DEER", "BEAR"), key=lambda name: abs(
        0.89 * KINDS[name].hind[2][2] / float(np.interp(KINDS[name].hind[0][0], *np.array(KINDS[name].trunk)[:, :2].T)) - hock))


@returns(dynamic=True)
def find(mesh: bpy.types.Object, kind: str | None = None, *, forward: Sequence[float] | None = None) -> dict[str, Vector]:
    """
    Find the joints of a four-legged animal's mesh standing on its four feet, legs apart from each other,
    alone in its mesh, any size and facing any way.

    :param kind: DOG, CAT, HORSE, COW, DEER or BEAR, the most like it: how high its joints are where a skin
        does not show them. By default told from its hocks (a cat's are like a dog's).
    :param forward: The way it faces, if it is taken for the other.
    :return: World positions by joint, ``_l`` on its left: ``pelvis``, ``spine_1`` to ``spine_3``,
        ``neck_base``, ``neck_mid``, ``head_base``, ``nose``; ``belly_0`` to ``belly_3`` along its underside; ``scapula``, ``shoulder``, ``elbow``, ``carpus``,
        ``fore_ball``, ``fore_toe``; ``hip``, ``stifle``, ``hock``, ``hind_ball``, ``hind_toe``; ``tail_0`` on where it
        has a tail; and ``ground``.
    :raises TypeError: For an object that is not a mesh.
    :raises ValueError: When it does not stand on four feet, or for an unknown kind.
    """
    return locate(mesh, kind, forward)[0]


def locate(mesh: bpy.types.Object, kind: str | None, forward: Sequence[float] | None) -> tuple[dict[str, Vector], str]:
    """``find``, and the kind it went by."""
    if not isinstance(mesh, bpy.types.Object) or mesh.type != 'MESH':  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"this needs a mesh object, not {shown(mesh)}")
    if kind is None and mesh.data is not None:
        kind = cast("str | None", mesh.data.get("agent_kind"))  # one made by ``body``
    model = None if kind is None else kind_of(kind)
    points = _surface_samples(mesh, _SAMPLES, 7)
    floor = float(points[:, 2].min())
    rough = float(np.ptp(points[:, 2]))
    ahead, origin, feet = _axes(points, rough, forward)
    aside = np.array((-ahead[1], ahead[0]))
    flat = points[:, :2] - origin
    co = np.column_stack((flat @ ahead, flat @ aside, points[:, 2] - floor))
    hind_at = float(np.mean([co[feet[f"hind_{s}"], 0].mean() for s, _ in _SIDES]))
    # Its height at the back between the legs, and its middle there.
    between = co[np.abs(co[:, 0] - 0.5 * hind_at) < 0.05 * rough]
    tall = float(np.percentile(between[:, 2], 99.5))
    upper = between[between[:, 2] > 0.5 * (float(np.percentile(between[:, 2], 0.5)) + tall)]
    co[:, 1] -= 0.5 * float(np.percentile(upper[:, 1], 1.0) + np.percentile(upper[:, 1], 99.0))
    trunk = _Trunk(co, tall)

    belly_front = trunk.span(-0.22 * tall)[0]
    belly_hind = trunk.span(hind_at + 0.28 * tall)[0]
    legs = {name: _leg(co, own, tall, (belly_front if name.startswith("fore") else belly_hind) + 0.02 * tall)
            for name, own in feet.items()}
    hip_height = trunk.span(hind_at + 0.08 * tall)[1]

    # The hocks stand out behind the line from the feet to the thighs.
    hocks: list[float] = []
    for side, _ in _SIDES:
        leg = legs[f"hind_{side}"]
        inside = (leg.heights > 0.09 * hip_height) & (leg.heights < 0.52 * hip_height)
        line = np.interp(leg.heights, (leg.heights[2], leg.heights[-1]), (leg.middles[2, 0], leg.middles[-1, 0]))
        back = np.where(inside, line - leg.middles[:, 0], -np.inf)
        if model is not None:
            stations = np.array(model.trunk)
            usual = model.hind[2][2] / float(np.interp(model.hind[0][0], stations[:, 0], stations[:, 1])) * hip_height
            back = back - 0.5 * ((leg.heights - usual) / tall) ** 2
        hocks.append(float(leg.heights[int(np.argmax(back))]))
    hock_height = float(np.mean(hocks))
    known = guess(hock_height / hip_height) if kind is None else kind.upper()
    model = KINDS[known]

    local: dict[str, tuple[float, float, float]] = {}
    size = {}
    for end, joints, foot_at, near in (("fore", model.front, 0.0, model.front[0][0]), ("hind", model.hind, hind_at, model.hind[0][0])):
        ball_kind = joints[-2]
        scale = trunk.span(foot_at + (near - ball_kind[0]) * tall)[1] / float(
            np.interp(near, np.array(model.trunk)[:, 0], np.array(model.trunk)[:, 1]))
        size[end] = scale
        was, now = _mapped(model, trunk, near if end == "hind" else -0.22, foot_at + (near - ball_kind[0]) * scale
                           if end == "hind" else -0.22 * tall)
        if end == "hind":
            now[1], was[1] = belly_hind, float(np.interp(ball_kind[0] + 0.28, np.array(model.trunk)[:, 0], np.array(model.trunk)[:, 2]))
        for side, sign in _SIDES:
            leg = legs[f"{end}_{side}"]
            names = ("scapula", "shoulder", "elbow", "carpus") if end == "fore" else ("hip", "stifle", "hock")
            ball_z = ball_kind[2] * scale
            toe = (leg.toe - 0.3 * scale * joints[-1][2], leg.at(ball_z)[1], joints[-1][2] * scale)
            ball = (leg.at(ball_z)[0] if model.hoofed else leg.toe - (joints[-1][0] - ball_kind[0]) * scale, leg.at(ball_z)[1], ball_z)
            local[f"{end}_ball_{side}"], local[f"{end}_toe_{side}"] = ball, toe
            lowest = joints[len(names) - 1]
            for name, place in zip(names, joints, strict=False):
                z = float(np.interp(place[2], was, now))
                x = ball[0] + (place[0] - ball_kind[0]) * scale
                if place is lowest:  # below the body: the slice's own middle
                    z = hock_height if end == "hind" else z
                    x, y = leg.at(z)
                elif name in ("elbow", "stifle"):
                    y = leg.at(z)[1] * place[1] / lowest[1]
                    if z < leg.heights[-1]:
                        x = 0.5 * (x + leg.at(z)[0])
                else:
                    y = sign * place[1] * trunk.half_width(x) / float(
                        np.interp(place[0], np.array(model.trunk)[:, 0], np.array(model.trunk)[:, 3]))
                local[f"{name}_{side}"] = (x, y, z)

    hips, blades = (float(np.mean([local[f"{name}_{s}"][0] for s, _ in _SIDES])) for name in ("hip", "scapula"))
    for name, at, _ in back_line(model):
        x = hips + (at - model.hind[0][0]) * (blades - hips) / (model.front[0][0] - model.hind[0][0])
        low, high = trunk.span(x)
        local[name] = (x, 0.0, 0.8 * high + 0.2 * low)
    for name, at in under(model):
        x = hips + (at - model.hind[0][0]) * (blades - hips) / (model.front[0][0] - model.hind[0][0])
        low, high = trunk.span(x)
        local[name] = (x, 0.0, low + UNDER * (high - low))
    local.update(_head(co, model, size["fore"], blades, trunk))
    local.update(_tail(co, model, size["hind"], hips, trunk, (legs["hind_l"], legs["hind_r"]),
                       abs(local["hock_l"][1] - local["hock_r"][1])))
    local["ground"] = (0.5 * hind_at, 0.0, 0.0)

    shift = 0.5 * float(np.percentile(upper[:, 1], 1.0) + np.percentile(upper[:, 1], 99.0))
    out: dict[str, Vector] = {}
    for name, (x, y, z) in local.items():
        spot = origin + ahead * x + aside * (y + shift)
        out[name] = Vector((float(spot[0]), float(spot[1]), floor + z))
    return out, known


def _head(co: Floats, kind: Kind, scale: float, blades: float, trunk: _Trunk) -> dict[str, tuple[float, float, float]]:
    """The neck and the head: the nose by the way there from a cut before the shoulders, and between
    them the kind's own line, turned and stretched to reach it, in the middle of what is there."""
    stations = np.array(kind.trunk)
    first = kind.neck[0]
    top, low = (float(np.interp(first[0], stations[:, 0], stations[:, k])) for k in (1, 2))
    cut = blades + (first[0] - kind.front[0][0]) * scale
    belly, back = trunk.span(cut)[0], trunk.span(blades)[1]  # (at the cut, the neck is over the back)
    base = np.array((cut - 0.01 * scale, belly + (back - belly) * (first[1] + 0.35 * first[2] - low) / (top - low)))
    allowed = (co[:, 0] > cut - 0.03 * scale) & ((co[:, 2] > belly - 0.02 * scale) | (co[:, 0] > cut + 0.16 * scale))
    way = _way(co, np.abs(co[:, 0] - cut) < 0.031 * scale, allowed, scale)
    if way is None:
        raise ValueError("cannot find its head: there is nothing before its shoulders")
    nose = way.line[-1]
    joints = {name: np.array((-y, z)) for name, (_, y, z) in standing(kind, 1.0).items()}
    was, now = joints["nose"] - joints["neck_base"], nose - base
    turn = np.array(((was @ now, was[1] * now[0] - was[0] * now[1]), (was[0] * now[1] - was[1] * now[0], was @ now))) / (was @ was)
    middle = co[np.abs(co[:, 1]) < 0.03 * scale][:, (0, 2)]
    out = {"neck_base": (float(base[0]), 0.0, float(base[1])), "nose": (float(nose[0]), 0.0, float(nose[1]))}
    size = float(np.linalg.norm(now) / np.linalg.norm(was))
    for name in ("neck_mid", "head_base"):
        spot = base + turn @ (joints[name] - joints["neck_base"])
        # Half way to the middle of the slice there, square to the way through it.
        before = base if name == "neck_mid" else base + turn @ (joints["neck_mid"] - joints["neck_base"])
        after = base + turn @ (joints["head_base"] - joints["neck_base"]) if name == "neck_mid" else nose
        going = (after - before) / max(float(np.linalg.norm(after - before)), 1e-9)
        off = middle - spot
        across = off @ np.array((-going[1], going[0]))
        near = across[(np.abs(off @ going) < 0.025 * size) & (np.abs(across) < 0.2 * size)]
        if len(near) and near.min() < 0.0 < near.max():
            spot = spot + np.array((-going[1], going[0])) * 0.25 * float(near.min() + near.max())
        out[name] = (float(spot[0]), 0.0, float(spot[1]))
    return out


def _length(line: Floats) -> float:
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _tail(co: Floats, kind: Kind, scale: float, hips: float, trunk: _Trunk, legs: tuple[_Leg, _Leg], apart: float
          ) -> dict[str, tuple[float, float, float]]:
    """The tail, from the rump to its tip; nothing where there is none to speak of."""
    root = hips + (kind.tail[0][0] - kind.hind[0][0]) * scale
    cut = hips + 0.7 * (root - hips)
    high = co[:, 2] > 0.62 * scale
    behind = co[:, 0] < cut + 0.03 * scale
    start = (np.abs(co[:, 0] - cut) < 0.031 * scale) & high
    thin = max(0.5 * trunk.half_width(hips), 0.05 * scale)
    # Straight behind it, or to one side.
    line = np.zeros((0, 3))
    way = _way(co, start, behind & (high | (np.abs(co[:, 1]) < 0.2 * apart)), scale)
    if way is not None:
        # It is what is thinner than the hips, from the tip back.
        wide = np.flatnonzero(way.width > thin)
        straight = way.line[int(wide[-1]) + 1 if len(wide) else 0:]
        line = np.column_stack((straight[:, 0], np.zeros(len(straight)), straight[:, 1]))
    aside = _swung(co, start, behind & (high | ~(legs[0].holds(co, 0.02 * scale) | legs[1].holds(co, 0.02 * scale))),
                   scale, 1.4 * thin)  # (the legs are not in it, so what is left may be thicker)
    if _length(aside) > max(0.15 * scale, 1.1 * _length(line)):
        line = aside
    long = _length(line)
    if len(line) < 2 or long < 0.07 * scale:
        return {}
    over = float(np.interp(kind.hind[0][0], *np.array(kind.trunk)[:, :2].T)) - kind.tail[0][1]
    line = np.concatenate((np.array(((root, 0.0, trunk.span(hips)[1] - over * scale),)), line[1:]))
    joints = 5 if long > 0.3 * scale else 3
    places = (_along(line, k / (joints - 1)) for k in range(joints))
    return {f"tail_{i}": (float(p[0]), float(p[1]), float(p[2])) for i, p in enumerate(places)}


def _swung(co: Floats, start: npt.NDArray[np.bool_], allowed: npt.NDArray[np.bool_], scale: float, thin: float
           ) -> Floats:
    """A tail that hangs to one side: from the place farthest from the cut back, for as long as it is thin.
    Its line (ahead, side, up), from the rump on; empty where there is none."""
    none = np.zeros((0, 3))
    cell = 0.045 * scale
    skin = _over_skin(co, start, allowed, cell)
    if skin is None or not np.isfinite(skin.away).any():
        return none
    count = len(skin.away)
    own = np.column_stack([np.bincount(skin.cell, weights=skin.own[:, k], minlength=count) for k in range(3)])
    middles = own / np.bincount(skin.cell, minlength=count)[:, None]
    at = int(np.argmax(np.where(np.isfinite(skin.away), skin.away, -1.0)))
    path = [at]
    while skin.before[at] != at:
        at = int(skin.before[at])
        path.append(at)
    line = [middles[path[0]]]
    for i in range(1, len(path)):
        here = middles[path[i]]
        going = middles[path[max(0, i - 2)]] - middles[path[min(len(path) - 1, i + 2)]]
        going = going / max(float(np.linalg.norm(going)), 1e-9)
        off = skin.own - here
        along = off @ going
        across = off - along[:, None] * going
        slab = (np.abs(along) < 0.5 * cell) & (np.linalg.norm(across, axis=1) < 4.0 * thin)
        if int(slab.sum()) < 4:
            continue
        middle = across[slab].mean(axis=0)
        if float(np.percentile(np.linalg.norm(across[slab] - middle, axis=1), 90.0)) > thin:
            break
        line.append(here + middle)
    return np.array(line[::-1])


def error(found: Mapping[str, Vector], true: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """How far each joint is from where it should be."""
    return {name: (found[name] - Vector(place)).length for name, place in true.items() if name in found}
