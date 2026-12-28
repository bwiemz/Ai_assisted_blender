# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that gives an arm, a leg or the trunk its form.

A limb is told by how wide it is from place to place and by where it swells to one side: a calf, a kneecap, the forearm below the
elbow. Both are said along its bones, 0 at the shoulder or the hip, 1 at the elbow or the knee, 2 at the wrist or the ankle (a
trunk's go from the hips over the waist to the neck), so that no silhouette has to be drawn from several sides. All that lies close round the limb goes as far as its skin does: a stocking,
a sleeve or a boot keeps its distance. It is done in the pose the figure was built in, whatever pose it is in now.
"""

from __future__ import annotations

__all__ = ("limb",)

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast, final

import bpy
import numpy as np
import numpy.typing as npt

from .._nearest import Surface
from .._numbers import number, shown
from ..schema import suggest
from ._eyes import things, visible
from ._form import offset
from ._pose import (
    _below,  # pyright: ignore[reportPrivateUsage]
    _Figure,  # pyright: ignore[reportPrivateUsage]
    _figure,  # pyright: ignore[reportPrivateUsage]
    _weights_of,  # pyright: ignore[reportPrivateUsage]
    posed,
)
from ._work import Missed, Work, point_arg, symmetry

Floats = npt.NDArray[np.float64]

_BINS = np.linspace(0.0, 2.0, 41)  # places along a limb at which it is measured
_SPAN = 0.06  # how far to both sides of such a place
_LOOSE = 1.6  # times as wide as the closest thing round the limb: what is wider hangs, and has a form of its own
_FADE = 0.25  # past the first and the last width given, the limb is as it was again
_WORN = 0.035  # of the figure's height: what is no farther off its skin lies on it, tied or not
_STILL = 0.004  # of its height a figure may be off the pose it was built in: the controls of its limbs move it a little
_MOSTLY = 0.6  # of what is not tied so much has to lie on the skin, or it only passes by, as a staff does
_COARSE = 0.5  # of the limb's half width: with longer edges than that its outline has corners
_SOFT = 0.05  # how softly one width goes over into the next
_TOLD = (0.5, 0.9, 1.0, 1.2, 1.5, 1.9)  # where it tells how wide the limb is now
_KEYS = ("at", "side", "aside", "by", "long", "wide")
_SIDES = ("OUT", "IN", "FRONT", "BACK")
_TRUNK = "trunk"
_TRUNK_SIDES = ("OUT", "LEFT", "RIGHT", "FRONT", "BACK")  # OUT is both of its sides
_WAIST = 0.4  # how far up the waist is from the hips to the neck
_GOES = (0.5, 0.9)  # by how much of its weight on a limb's bones a place starts to go with it, and goes all the way
_TRUNK_GOES = (0.2, 0.7)  # the trunk's side is shared with the arm up to far below the armpit, and is its side still


@dataclass(frozen=True)
class _Swell:
    """A place where a limb swells to one side, or is hollow."""

    at: float
    side: str
    aside: float
    by: float
    long: float
    wide: float

    def ways(self, left: Floats, front: Floats, part: str) -> list[Floats]:
        """To which side of a limb it lies; on a trunk what is OUT or ``aside`` is on both."""
        both = (1.0, -1.0) if part == _TRUNK and (self.side == "OUT" or self.aside) else (-1.0 if part[-1] == "r" else 1.0,)
        lean, found = np.radians(self.aside), list[Floats]()
        for sign in both:
            to = {"OUT": sign * left, "IN": -sign * left, "LEFT": left, "RIGHT": -left, "FRONT": front, "BACK": -front}[self.side]
            found.append(np.cos(lean) * to + np.sin(lean) * sign * left)
        return found

    def over(self, along: Floats, turned: Floats) -> Floats:
        """How much of it each place gets, by where it is along the limb and how far it faces to that side (1 all, -1 the other way)."""
        least = float(np.cos(np.pi * self.wide))
        share = np.clip((turned - least) / (1.0 - least), 0.0, 1.0)
        return np.exp(-0.5 * ((along - self.at) / (0.4 * self.long)) ** 2) * share * share * (3.0 - 2.0 * share)


@dataclass(frozen=True, eq=False)
class _On:
    """What of a thing lies round a limb, as it was built."""

    obj: bpy.types.Object
    along: Floats
    #: The ways from the limb's middle line out to each vertex, and how far that is.
    ways: Floats
    far: Floats
    #: How far each vertex goes with the limb and not with the trunk, 0 to 1.
    share: Floats
    #: How wide it is at each of ``_BINS``: half of it, NaN where there is nothing.
    half: Floats
    #: How long its edges are there.
    edge: float


@final
class _Skin:
    """What the skeleton carries, to tell by it which limb a thing goes with that is not tied yet."""

    def __init__(self, work: Work, armature: bpy.types.Object) -> None:
        tied = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and obj.find_armature() == armature]
        if not tied:
            raise ValueError(f"on: {armature.name!r} carries nothing yet: tie its skin to it first")
        self.names = [bone.name for bone in cast(bpy.types.Armature, armature.data).bones if bone.use_deform]
        self.body = max(tied, key=lambda obj: len(cast(bpy.types.Mesh, obj.data).vertices))
        mesh = cast(bpy.types.Mesh, self.body.data)
        built = work.world(self.body, mesh)
        tall = float(np.ptp(built, axis=0).max())
        #: Whether the figure stands as it was built, but for a hair's breadth; if not, what is not tied is not where it was made to be.
        self.still = float(np.linalg.norm(posed(work, self.body, mesh)[0] - built, axis=1).max()) < _STILL * tall
        self.reach = _WORN * tall
        self.surface = Surface.of(mesh, built)
        self.table = _weights_of(self.body, self.names)

    def weights(self, places: Floats) -> Floats | None:
        """A row for each of some places on the figure, a column for each bone; None for a thing that does not lie on it."""
        hits = self.surface.nearest(places, reach=self.reach)
        on = hits.triangle >= 0
        if float(on.mean()) < _MOSTLY:
            return None
        out = np.zeros((len(places), len(self.names)))
        out[on] = self.table[self.surface.triangles[hits.triangle[on]]].mean(axis=1)
        return out


def limb(work: Work, *, at: object, width: object = None, swells: object = None, on: object = None, mirror: object = None) -> dict[str, Any]:
    """Make the arm or leg ``at`` a pixel, or the trunk or what is of that name, so and so wide along its bones, and swell to a side here and there."""
    named = None if on is None and work.on is None else things(on if on is not None else work.on, "on")
    widths, bumps = _widths_arg(width), _swells_arg(swells)
    spot = None if isinstance(at, str) else point_arg(at, "at")
    tied = None if named is None else next((obj.name for obj in named if obj.type == 'MESH' and obj.find_armature() is not None), None)
    figure = _Figure(_figure(work, tied, spot))
    known = _limbs(figure)
    first = _meant(work, figure, known, at, spot)
    parts = [first, f"{first[:-1]}{'r' if first[-1] == 'l' else 'l'}"] if symmetry(mirror) and first != _TRUNK else [first]
    for bump in bumps:
        sides = _TRUNK_SIDES if first == _TRUNK else _SIDES
        if bump.side not in sides:
            raise ValueError(f"swells: side must be one of {', '.join(sides)} for {first}, not {bump.side!r}")
    skin = _Skin(work, figure.obj)
    for obj in named or ():
        if obj.type != 'MESH' or obj.find_armature() not in {figure.obj, None}:
            raise ValueError(f"on: {obj.name!r} is not a mesh that {figure.obj.name!r} wears")
        if obj.find_armature() is None and not skin.still:
            raise ValueError(f"on: {obj.name!r} is not tied to {figure.obj.name!r}, which is posed by now: tie it with 'pose' and 'wear', or put the figure back with 'rest'")
    found = named if named is not None else [obj for obj in visible() if obj.type == 'MESH' and (obj.find_armature() == figure.obj or (skin.still and obj.find_armature() is None))]
    told, most = dict[str, Any](), 0.0
    names: list[str] = []
    for part in parts:
        ends = np.array([(figure.obj.matrix_world @ figure.rig.rest[bone].to_translation())[:] for bone in known[part]], dtype=np.float64)
        own, goes = _carriers(figure, part, known[part][0], skin.names), _TRUNK_GOES if part == _TRUNK else _GOES
        around = [entry for obj in found if (entry := _around(work, skin, obj, own, ends, goes)) is not None]
        if not around:
            raise Missed(f"nothing {'of ' + ', '.join(obj.name for obj in found) if named else 'that shows'} goes round the {part}")
        close = _closest(around)
        if named is None:
            around = [entry for entry in around if float(np.nanmedian(entry.half / close)) <= _LOOSE]
        now = np.array((figure.obj.matrix_world @ figure.at(known[part][1]))[:], dtype=np.float64)
        size = work.view.pixel_size(max(float(work.view.project(now[None])[1][0]), 1e-3))
        if widths is not None or bumps:
            for entry in around:
                if entry.edge > _COARSE * float(np.median(close)):
                    work.note(f"{entry.obj.name!r} has long edges on the {part}: its new outline has corners there until it is finer ('detail')")
                _ = work.editable(entry.obj)
                steps = _steps(entry, close, ends, figure, widths, bumps, size, part)
                most = max(most, float(np.linalg.norm(steps, axis=1).max(initial=0.0)) / size)
                _ = offset(work, entry.obj, steps)
            around = [entry for before in around if (entry := _around(work, skin, before.obj, own, ends, goes)) is not None]
            close = _closest(around)
        names += [entry.obj.name for entry in around if entry.obj.name not in names]
        whole = float(np.interp(_TOLD[0], _BINS, close))
        told[part] = [[t, round(float(np.interp(t, _BINS, close)) / whole, 2)] for t in _TOLD]
        work.marks.append(work.view.project(np.array([(figure.obj.matrix_world @ figure.at(bone))[:] for bone in known[part]]))[0])
    return {"limbs": told, "on": names, "moved_px": round(most, 1)}


def _widths_arg(value: object) -> Floats | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not value or any(not isinstance(row, (list, tuple)) or len(row) != 2 for row in value):
        raise TypeError(f"width must be pairs [where along the limb, 0 to 2, how wide in shares of what it is], such as [[0.9, 0.85], [1.2, 1.1]], not {shown(value)}")
    rows = np.array([(number(row[0], "width", low=0.0, high=2.0), number(row[1], "width", low=0.3, high=3.0)) for row in cast("Sequence[Sequence[object]]", value)])
    if (np.diff(rows[:, 0]) <= 0.0).any():
        raise ValueError("width: the places along the limb must go up from pair to pair")
    return rows


def _swells_arg(value: object) -> list[_Swell]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"swells must be a list such as [{{'at': 1.3, 'side': 'OUT', 'by': 4}}], not {shown(value)}")
    out: list[_Swell] = []
    for entry in cast("Sequence[object]", value):
        if not isinstance(entry, Mapping):
            raise TypeError(f"swells must be a list such as [{{'at': 1.3, 'side': 'OUT', 'by': 4}}], not {shown(entry)} in it")
        entry = cast("Mapping[str, object]", entry)
        for key in entry:
            if key not in _KEYS:
                raise ValueError(f"swells: there is no {key!r}{suggest(key, _KEYS)}; an entry takes {', '.join(_KEYS)}")
        if "at" not in entry or "side" not in entry or "by" not in entry:
            raise ValueError("swells: each needs 'at', where along the limb, 'side' and 'by', how many pixels")
        side = str(entry["side"]).upper()
        every = (*_SIDES, "LEFT", "RIGHT")
        if side not in every:
            raise ValueError(f"swells: side must be one of {', '.join(every)}, not {shown(entry['side'])}{suggest(side, every)}")
        aside = number(entry.get("aside", 0.0), "swells aside", low=0.0, high=90.0)
        if aside and side not in {"FRONT", "BACK"}:
            raise ValueError("swells: aside is how many degrees off FRONT or BACK it lies, towards the outer side")
        out.append(_Swell(number(entry["at"], "swells at", low=0.0, high=2.0), side, aside, number(entry["by"], "swells by"),
                          number(entry.get("long", 0.3), "swells long", low=0.02, high=2.0), number(entry.get("wide", 0.5), "swells wide", low=0.05, high=1.0)))
    return out


def _limbs(figure: _Figure) -> dict[str, tuple[str, str, str]]:
    known = {**{f"arm_{side}": (arm.upper, arm.fore, arm.hand) for side, arm in figure.rig.arms.items()},
             **{f"leg_{side}": (leg.thigh, leg.calf, leg.foot) for side, leg in figure.rig.legs.items()}}
    if not known:
        raise ValueError(f"on: {figure.obj.name!r} has no arms and legs")
    rig = figure.rig
    top = (rig.neck or [rig.head])[0]
    if rig.spine:
        up = {bone: rig.rest[bone].to_translation().dot(rig.up) for bone in (rig.hips, *rig.spine, top)}
        waist = min(rig.spine, key=lambda bone: abs(up[bone] - up[rig.hips] - _WAIST * (up[top] - up[rig.hips])))
        known[_TRUNK] = (rig.hips, waist, top)
    return known


def _carriers(figure: _Figure, part: str, top: str, names: Sequence[str]) -> npt.NDArray[np.int64]:
    """Which of some bones carry a limb: its first bone and all that hangs from it, but of the trunk neither arms, legs nor the head."""
    own = _below(figure.obj, top, names)
    if part != _TRUNK:
        return own
    rig = figure.rig
    ends = [rig.head, *(arm.upper for arm in rig.arms.values()), *(leg.thigh for leg in rig.legs.values())]
    return np.setdiff1d(own, np.concatenate([_below(figure.obj, bone, names) for bone in ends]))


def _meant(work: Work, figure: _Figure, known: Mapping[str, tuple[str, str, str]], at: object, spot: Floats | None) -> str:
    """Which limb is meant: by its name, or as the one whose bones are nearest to a pixel."""
    if spot is None:
        name = str(at).lower()
        if name not in known:
            raise ValueError(f"at must be a pixel on an arm or a leg, or one of {', '.join(known)}, not {shown(at)}{suggest(name, known)}")
        return name
    here = figure.obj.matrix_world
    best, least = "", np.inf
    for name, bones in known.items():
        if name == _TRUNK:
            continue
        line = work.view.project(np.array([(here @ figure.at(bone))[:] for bone in bones]))[0]
        for start, end in itertools.pairwise(line):
            way = end - start
            t = float(np.clip((spot - start) @ way / max(float(way @ way), 1e-9), 0.0, 1.0))
            off = float(np.linalg.norm(start + t * way - spot)) / max(float(np.linalg.norm(way)), 1.0)
            if off < least:
                best, least = name, off
    if least > 0.6:
        raise ValueError(f"at: no arm or leg is near [{spot[0]:g}, {spot[1]:g}]; give a pixel on one or a name: {', '.join(known)}")
    return best


def _around(work: Work, skin: _Skin, obj: bpy.types.Object, own: npt.NDArray[np.int64], ends: Floats, goes: tuple[float, float]) -> _On | None:
    mesh = cast(bpy.types.Mesh, obj.data)
    if not len(mesh.polygons):
        return None
    built = work.world(obj, mesh)
    weights = _weights_of(obj, skin.names) if obj.find_armature() is not None else skin.weights(built)
    if weights is None:
        return None
    share = np.clip((weights[:, own].sum(axis=1) - goes[0]) / (goes[1] - goes[0]), 0.0, 1.0)
    if int((share > 0.0).sum()) < 12:
        return None
    along, ways, far = np.zeros(len(built)), np.zeros_like(built), np.full(len(built), np.inf)
    for half in range(2):
        way = ends[half + 1] - ends[half]
        t = (built - ends[half]) @ way / float(way @ way)
        inside = np.clip(t, 0.0 if half else -np.inf, np.inf if half else 1.0)  # both ends run on
        out = built - ends[half] - inside[:, None] * way
        off = np.linalg.norm(out, axis=1)
        nearer = off < far
        along[nearer], ways[nearer], far[nearer] = half + inside[nearer], out[nearer], off[nearer]
    ways /= np.maximum(far, 1e-9)[:, None]
    half_ = np.full(len(_BINS), np.nan)
    for k, middle in enumerate(_BINS.tolist()):
        near = (np.abs(along - middle) < _SPAN) & (share > 0.5)
        if int(near.sum()) >= 6:
            half_[k] = float(np.median(far[near]))
    if np.isnan(half_).all():
        return None
    pairs = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, pairs))
    links = pairs.reshape(-1, 2)
    links = links[((share > 0.5) & (along < 2.0))[links].all(axis=1)]
    edge = float(np.quantile(np.linalg.norm(built[links[:, 0]] - built[links[:, 1]], axis=1), 0.8)) if len(links) else 0.0
    return _On(obj, along, ways, far, share, half_, edge)


def _closest(around: Sequence[_On]) -> Floats:
    """Half as wide as the closest thing round a limb is, all along it."""
    table = np.array([entry.half for entry in around])
    known = ~np.isnan(table).all(axis=0)
    return np.interp(_BINS, _BINS[known], np.nanmin(table[:, known], axis=0))


def _shares(widths: Floats, along: Floats) -> Floats:
    """How wide a limb is to be at each place, in shares of what it is."""
    grid = np.arange(-0.6, 2.6, 0.01)
    at = np.concatenate(([widths[0, 0] - _FADE], widths[:, 0], [widths[-1, 0] + _FADE]))
    values = np.interp(grid, at, np.concatenate(([1.0], widths[:, 1], [1.0])))
    wave = np.exp(-0.5 * (np.arange(-15, 16) * 0.01 / _SOFT) ** 2)
    values = np.convolve(np.pad(values, 15, mode="edge"), wave / wave.sum(), mode="valid")
    return np.asarray(np.interp(along, grid, values), dtype=np.float64)


def _steps(entry: _On, close: Floats, ends: Floats, figure: _Figure, widths: Floats | None, bumps: Sequence[_Swell], size: float, part: str) -> Floats:
    """How far each vertex goes, in the world and as it was built. What lies over the skin goes as far as that does."""
    far = np.zeros(len(entry.far))
    if widths is not None:
        far += (_shares(widths, entry.along) - 1.0) * np.minimum(entry.far, 1.25 * np.interp(entry.along, _BINS, close))
    turn = np.array(figure.obj.matrix_world.to_3x3().normalized(), dtype=np.float64)
    left, front = turn @ np.array(figure.rig.left[:]), turn @ np.array(figure.rig.forward[:])
    halves = (ends[1:] - ends[:-1]) / np.linalg.norm(ends[1:] - ends[:-1], axis=1, keepdims=True)
    of = halves[(entry.along > 1.0).astype(np.int64)]
    for bump in bumps:
        most = np.zeros(len(far))
        for side in bump.ways(left, front, part):
            square = side - (of @ side)[:, None] * of
            square /= np.maximum(np.linalg.norm(square, axis=1, keepdims=True), 1e-9)
            most = np.maximum(most, bump.over(entry.along, (entry.ways * square).sum(axis=1)))
        far += bump.by * size * most
    return (far * entry.share)[:, None] * entry.ways
