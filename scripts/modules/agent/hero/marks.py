# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A character's proportions from points marked on drawings of it.

:func:`fit` takes where the character's landmarks (its chin, eye corners, shoulders, knees ...) are in one or more
drawings and finds the sliders that put them there: in all the drawings together, whatever the size of each and however far
it is turned. It draws nothing, so it takes a moment, and hair, a wide skirt or a hat, which mislead a fit to the outline
(``agent.hero.fit.to_concept``), are nothing to it. Give the marks to ``to_concept`` as well (``marks=``) and it starts
from here and keeps to them.

It finds how the character is built (``agent.hero.proportions``: three heads tall or eight) and its finer shape (the
sliders) at once.

Typical use, with a front view, a side view, and the face drawn larger beside them::

    marks = {"front": {"crown": [512, 40], "chin": [512, 210], "shoulder_L": [590, 262], "shoulder_R": [434, 262],
                       "hip_L": [560, 520], "hip_R": [464, 520], "knee_L": [566, 760], "ankle_L": [570, 985]},
             "right": {"crown": [1210, 40], "chin": [1262, 208], "nose_tip": [1290, 160], "neck_back": [1190, 236]},
             "front/face": {"eye_inner_L": [1640, 300], "eye_outer_L": [1722, 292], "eye_inner_R": [1560, 300],
                            "eye_outer_R": [1478, 292], "chin": [1600, 470], "lip_top": [1600, 402]}}
    found = agent.hero.marks.fit(obj, marks)
    found["doubtful"]                       # marks that contradict the others: look at these again
    agent.hero.proportions.set(obj, found["proportions"])
    agent.hero.sliders.set(obj, found["values"])
"""

from __future__ import annotations

__all__ = ("fit", "names")

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from .._result import returns
from ..reference import ALIASES
from ..schema import suggest
from ..snapshot import view_vectors
from .base import (
    _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the one landmark reader)
    _mesh_object,  # pyright: ignore[reportPrivateUsage]
)
from .proportions import Frame, rig_of, square, suited
from .sliders import get as _slider_values
from .sliders import ranges as _slider_ranges

Floats = npt.NDArray[np.float64]

#: What each landmark of a limb hangs from. A limb is drawn in whatever pose, so its lengths are compared, not its places.
_LIMBS = {"elbow": "shoulder", "wrist": "elbow", "knee": "hip", "ankle": "knee", "heel": "ankle"}
_ARMS = ("elbow", "wrist")
#: Landmarks of the head: errors that hardly show on a leg spoil a face.
_HEAD = ("crown", "chin", "brow", "ear", "eye", "forehead", "jaw", "lip", "mouth", "nose")
_HEAD_WEIGHT = 3.0
#: What moving a slider all its way costs, as the error it has to save at one landmark, in metres; and turning a drawing
#: by a radian. What the marks do not tell stays as it is.
_SLIDER_COST, _TURN_COST = 0.005, 0.05
#: The proportions that landmarks tell, and what making one 2.7 times as big costs. The rest is what suits them. All of
#: them bigger alike is a bigger drawing, not another figure, so their mean stays. (The shoulders count from the chest.)
_PARTS = ("head", "neck", "torso", "chest", "hips", "shoulders", "arms", "legs")
_PART_COST, _PART_RANGE = 0.002, (math.log(0.2), math.log(4.0))
_ALIKE = np.array([part != "shoulders" for part in _PARTS]) / (len(_PARTS) - 1)
_STRIDE = 0.5  # the most a proportion changes in one round, in powers of e
#: Beyond this error, in metres, a mark pulls no harder: one wrong mark does not spoil the others.
_WRONG = 0.012
#: The least a slider has to move a marked point to be worth fitting, in metres.
_FELT = 0.002
_ROUNDS = 40


@dataclass
class _Picture:
    """One drawing's marks."""

    name: str
    towards: Floats  # from the character to who looks at it
    up: Floats
    placed: list[str]  # marks taken by where they are
    limbs: list[tuple[str, str]]  # (mark, the one it hangs from), taken by how far apart they are
    at: dict[str, Floats]  # where each is, in pixels, y up
    unused: list[str]
    metre: float = 1.0  # metres per pixel, at first
    mirrored: bool = False
    rows: slice = field(default_factory=lambda: slice(0))

    def axes(self, turn: float) -> Floats:
        """The drawing's right and up in the character's space, it being turned ``turn`` radians about its own up."""
        c, s = math.cos(-turn), math.sin(-turn)
        around = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        towards, up = around @ self.towards, around @ self.up
        right = np.cross(up, towards)
        right /= np.linalg.norm(right)
        return np.stack((right, np.cross(towards, right)))


def _side(name: str) -> tuple[str, str]:
    stem, _, side = name.rpartition("_")
    return (stem, "_" + side) if side in ("L", "R") else (name, "")


def _split(names: Sequence[str], towards: Floats) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """Which marks of a drawing are taken by their place, which by their distance along a limb, and which not at all."""
    placed: list[str] = []
    limbs: list[tuple[str, str]] = []
    unused: list[str] = []
    level = abs(float(towards[2])) < 0.5
    facing = abs(float(towards[1])) > 0.8
    for name in names:
        stem, side = _side(name)
        if stem not in _LIMBS:
            placed.append(name)
            continue
        over = _LIMBS[stem]
        while over + side not in names and over in _LIMBS:
            over = _LIMBS[over]
        # Arms point at who looks from the side, and all limbs at who looks from above: their lengths do not show.
        if level and over + side in names and (facing or stem not in _ARMS):
            limbs.append((name, over + side))
        else:
            unused.append(name)
    return placed, limbs, unused


def _pictures(marks: object, known: Mapping[str, int]) -> list[_Picture]:
    if not isinstance(marks, Mapping):
        raise TypeError(f"marks must map drawings to {{landmark: [x, y]}}, not {shown(marks)}")
    found: list[_Picture] = []
    for key, given in cast(Mapping[object, object], marks).items():
        if not isinstance(key, str):
            raise TypeError(f"marks: a drawing's name is its view, such as 'front' or 'front/face', not {shown(key)}")
        where = f"marks[{key!r}]"
        view = key.split("/")[0]
        try:
            direction, up = view_vectors(ALIASES.get(view, view))
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from None
        if not isinstance(given, Mapping):
            raise TypeError(f"{where} must map landmarks to [x, y], not {shown(given)}")
        at: dict[str, Floats] = {}
        for name, point in cast(Mapping[object, object], given).items():
            if not isinstance(name, str) or name not in known:
                near = suggest(str(name), list(known))
                raise ValueError(f"{where}: {shown(name)} is no landmark{near}; agent.hero.marks.names(obj) lists them")
            if isinstance(point, (str, bytes)) or not isinstance(point, Sequence) or len(point) != 2:
                raise TypeError(f"{where}[{name!r}] must be [x, y] in pixels, not {shown(point)}")
            x, y = (number(value, f"{where}[{name!r}]") for value in point)
            at[name] = np.array([x, -y])
        towards = np.array(direction.normalized()[:], dtype=np.float64)
        placed, limbs, unused = _split(list(at), towards)
        if len(placed) < 3 or np.ptp([at[name] for name in placed], axis=0).max() <= 0.0:
            raise ValueError(f"{where}: give at least 3 landmarks of the head and torso at different places; it has "
                             f"{', '.join(placed) or 'none'}")
        found.append(_Picture(key, towards, np.array(up[:], dtype=np.float64), placed, limbs, at, unused))
    if not found:
        raise ValueError("marks must have at least one drawing")
    return found


def _similar(seen: Floats, true: Floats) -> tuple[float, float]:
    """The scale (metres per pixel) that lays the marks ``seen`` best on ``true``, moved, and what error is left."""
    a, b = seen - seen.mean(axis=0), true - true.mean(axis=0)
    scale = float((a * b).sum() / (a * a).sum())
    return scale, float(np.sqrt(((scale * a - b) ** 2).sum(axis=1).mean()))


def _orient(picture: _Picture, points: Mapping[str, Floats]) -> None:
    """Find a drawing's first scale, and for one from the side whether it looks the other way than its name says."""
    true = np.array([points[name] for name in picture.placed]) @ picture.axes(0.0).T
    seen = np.array([picture.at[name] for name in picture.placed])
    straight, left = _similar(seen, true)
    other, right = _similar(seen * (-1.0, 1.0), true)
    if max(straight, other) <= 0.0:
        raise ValueError(f"marks[{picture.name!r}]: the landmarks are upside down: y counts from the top of the picture "
                         "downward")
    better = other > 0.0 and (straight <= 0.0 or right < 0.5 * left)
    if better and abs(float(picture.towards[1])) > 0.5:
        raise ValueError(f"marks[{picture.name!r}]: left and right look swapped. _L is the character's own left: on the "
                         "right in a drawing from the front")
    picture.mirrored = better
    picture.metre = other if better else straight
    if better:
        picture.at = {name: point * (-1.0, 1.0) for name, point in picture.at.items()}


def _bounded(matrix: Floats, right: Floats, low: Floats, high: Floats) -> Floats:
    """The least of a convex quadratic, ``x·matrix·x / 2 - right·x``, between ``low`` and ``high``."""
    held = np.zeros(len(right), dtype=np.int8)  # -1 at the low end, 1 at the high one
    x = np.zeros(len(right))
    for _ in range(6 * len(right) + 10):
        free = held == 0
        x = np.where(held < 0, low, np.where(held > 0, high, 0.0))
        if free.any():
            x[free] = np.linalg.solve(matrix[np.ix_(free, free)], right[free] - matrix[np.ix_(free, ~free)] @ x[~free])
        below, over = free & (x < low - 1e-12), free & (x > high + 1e-12)
        if below.any() or over.any():
            held[below], held[over] = -1, 1
            continue
        pull = right - matrix @ x  # which way it wants to go
        wrong = np.where(held < 0, pull, np.where(held > 0, -pull, 0.0))
        k = int(np.argmax(wrong))
        if wrong[k] <= 1e-10:
            break
        held[k] = 0
    return np.clip(x, low, high)


class Marked:
    """A character's landmarks, how its proportions and each slider move them, and where they are in the drawings."""

    def __init__(self, obj: bpy.types.Object, marks: object) -> None:
        self.start: dict[str, float] = dict(_slider_values(obj))
        self.limits: dict[str, tuple[float, float]] = dict(_slider_ranges())
        known = {name: index for name, index in _landmarks_of(obj, ()).items() if index >= 0}
        self.pictures: list[_Picture] = _pictures(marks, known)
        used = sorted({name for picture in self.pictures for name in picture.at})
        self.index: dict[str, int] = {name: k for k, name in enumerate(used)}
        rows = np.array([known[name] for name in used])
        keys = cast(bpy.types.Mesh, obj.data).shape_keys
        assert keys is not None
        rig = rig_of(obj)
        self.frame: Frame = Frame(rig)
        #: The proportions it has, in powers of e.
        self.built: Floats = np.log([self.frame.factors[part] for part in _PARTS])
        weights = self.frame.weights(obj)[rows]
        self.weights_of: Floats = weights
        # In the rig's space, in metres, as the character was made: taken back from the proportions it has.
        own = np.array(rig.matrix_world.inverted() @ obj.matrix_world, dtype=np.float64)
        back = np.linalg.inv(np.einsum("nb,bij->nij", weights, square(
            self.frame.affines(self.frame.factors, self.frame.size)))) @ own
        self.metres: float = float(rig.matrix_world.median_scale) * self.frame.size

        def points(block: bpy.types.ShapeKey) -> Floats:
            co = np.array([cast(Any, block.points[row]).co[:] for row in rows.tolist()], dtype=np.float64)
            return np.einsum("nij,nj->ni", back[:, :3, :3], co) + back[:, :3, 3]

        self.base: Floats = points(keys.reference_key)
        self.moves: dict[str, Floats] = {name: points(keys.key_blocks[name]) - self.base for name in self.limits}
        here = self.points(self.start, self.built)
        for picture in self.pictures:
            _orient(picture, {name: here[k] for name, k in self.index.items()})
        self.weights: Floats = np.concatenate([
            [_HEAD_WEIGHT if _side(name)[0].split("_")[0] in _HEAD else 1.0
             for name in (*picture.placed, *(limb for limb, _ in picture.limbs))] for picture in self.pictures])

    def ways(self, built: Floats) -> Floats:
        """Each landmark's affine at the proportions ``built``, (marks, 3, 4), in metres."""
        factors = suited({part: math.exp(value) for part, value in zip(_PARTS, built.tolist(), strict=True)})
        return self.metres * np.einsum("nb,bij->nij", self.weights_of, self.frame.affines(factors, 1.0))

    def points(self, values: Mapping[str, float], built: Floats) -> Floats:
        shaped = self.base + sum((value * self.moves[name] for name, value in values.items() if value != 0.0),
                                 np.zeros_like(self.base))
        ways = self.ways(built)
        return np.einsum("nij,nj->ni", ways[:, :, :3], shaped) + ways[:, :, 3]

    def felt(self) -> list[str]:
        """The sliders that move a mark as the drawings show it; not the ``build_`` ones, which each move everything."""
        found: list[str] = []
        for name, move in self.moves.items():
            if name.startswith("build_"):
                continue
            most = 0.0
            for picture in self.pictures:
                rows = [self.index[mark] for mark in (*picture.placed, *(limb for limb, _ in picture.limbs))]
                most = max(most, float(np.linalg.norm(move[rows] @ picture.axes(0.0).T, axis=1).max()))
            if most * self.metres * max(abs(limit) for limit in self.limits[name]) >= _FELT:
                found.append(name)
        return found

    def _errors(self, co: Floats, moves: Floats, picture: _Picture, view: Floats) -> tuple[Floats, Floats]:
        """
        A drawing's errors in metres, (marks, 2), with the landmarks at ``co`` and its ``view`` (metres per pixel over the
        first guess, right, up, turn), and how they change with what ``moves`` the landmarks, (any, marks, 3), and with the
        view, (marks, 2, all).
        """
        axes = picture.axes(float(view[3]))
        rows = [self.index[name] for name in picture.placed]
        count = moves.shape[0]
        errors = np.zeros((len(picture.placed) + len(picture.limbs), 2))
        slopes = np.zeros((*errors.shape, count + 4))
        seen = picture.metre * np.array([picture.at[name] for name in picture.placed])
        n = len(rows)
        errors[:n] = view[0] * seen + view[1:3] - co[rows] @ axes.T
        slopes[:n, :, :count] = -np.einsum("kid,ad->iak", moves[:, rows], axes)
        slopes[:n, :, count] = seen
        slopes[:n, 0, count + 1] = slopes[:n, 1, count + 2] = 1.0
        slopes[:n, :, count + 3] = -co[rows] @ (picture.axes(float(view[3]) + 1e-5) - axes).T / 1e-5
        for k, (limb, over) in enumerate(picture.limbs, start=n):
            drawn = picture.metre * float(np.linalg.norm(picture.at[limb] - picture.at[over]))
            a, b = self.index[limb], self.index[over]
            along = co[a] - co[b]
            if _side(limb)[0] not in _ARMS:  # legs stand much as they are; arms may be bent forward, or drawn hanging
                along = along @ axes.T @ axes
            length = float(np.linalg.norm(along))
            errors[k, 0] = view[0] * drawn - length
            slopes[k, 0, :count] = -(moves[:, a] - moves[:, b]) @ (along / length)
            slopes[k, 0, count] = drawn
        return errors, slopes

    def solve(self, free: Sequence[str], turn: float, build: bool) -> _Solved:
        """The best values of the ``free`` sliders, and with ``build`` of the proportions, with the best view of each
        drawing, turned at most ``turn`` radians."""
        fixed = self.base + sum((value * self.moves[name] for name, value in self.start.items() if name not in free),
                                np.zeros_like(self.base))
        moves = np.array([self.moves[name] for name in free]).reshape(len(free), len(self.base), 3)
        sliders, parts, drawings = len(free), len(_PARTS), len(self.pictures)
        count = sliders + parts
        x = np.concatenate([[self.start[name] for name in free], self.built,
                            *(np.array([1.0, 0.0, 0.0, 0.0]) for _ in self.pictures)])
        began = self.points(self.start, self.built)
        for k, picture in enumerate(self.pictures):  # each drawing laid on the character's middle
            rows = [self.index[name] for name in picture.placed]
            x[count + 4 * k + 1:count + 4 * k + 3] = (began[rows] @ picture.axes(0.0).T).mean(axis=0) \
                - picture.metre * np.mean([picture.at[name] for name in picture.placed], axis=0)
        rest = x.copy()
        rest[count::4], rest[count + 1::4], rest[count + 2::4], rest[count + 3::4] = 1.0, 0.0, 0.0, 0.0
        part_low, part_high = (np.full(parts, _PART_RANGE[0]), np.full(parts, _PART_RANGE[1])) if build else \
            (self.built, self.built)
        low = np.concatenate([[self.limits[name][0] for name in free], part_low,
                              np.tile([0.02, -np.inf, -np.inf, -turn], drawings)])
        high = np.concatenate([[self.limits[name][1] for name in free], part_high,
                               np.tile([50.0, np.inf, np.inf, turn], drawings)])
        whole = np.zeros(len(x))
        whole[sliders:count] = _ALIKE
        cost = np.concatenate([np.full(sliders, _SLIDER_COST), np.full(parts, _PART_COST),
                               np.tile([1e-6, 1e-6, 1e-6, _TURN_COST], drawings)])
        stride = np.concatenate([np.full(sliders, np.inf), np.full(parts, _STRIDE),
                                 np.tile([np.inf, np.inf, np.inf, 0.2], drawings)])
        last = False
        errors: list[Floats] = []
        listened = np.ones(0)
        for step in range(_ROUNDS + 1):
            built = x[sliders:count]
            ways = self.ways(built)
            shaped = fixed + np.einsum("k,kid->id", x[:sliders], moves)

            def through(way: Floats, points: Floats = shaped) -> Floats:
                return np.einsum("nij,nj->ni", way[:, :, :3], points) + way[:, :, 3]

            co = through(ways)
            shifts = [np.einsum("nij,knj->kni", ways[:, :, :3], moves)]
            if build:
                shifts.append(np.array([(through(self.ways(built + 1e-4 * unit)) - co) / 1e-4 for unit in np.eye(parts)]))
            else:
                shifts.append(np.zeros((parts, *co.shape)))
            every = np.concatenate(shifts)
            errors = []
            slopes: list[Floats] = []
            for k, picture in enumerate(self.pictures):
                at = count + 4 * k
                error, slope = self._errors(co, every, picture, x[at:at + 4])
                wide = np.zeros((*error.shape, len(x)))
                wide[..., :count] = slope[..., :count]
                wide[..., at:at + 4] = slope[..., count:]
                errors.append(error)
                slopes.append(wide)
            size = np.linalg.norm(np.concatenate(errors), axis=1)
            # Far off at first all are; a wrong one is one that is much further off than most.
            listened = np.minimum(1.0, max(_WRONG, 2.5 * float(np.median(size))) / np.maximum(size, 1e-9))
            if last or step == _ROUNDS:
                break
            weight = np.repeat(self.weights ** 2 * listened, 2)
            r, j = np.concatenate(errors).ravel(), np.concatenate(slopes).reshape(-1, len(x))
            pinned = np.diag(cost ** 2) + np.outer(whole, whole)
            matrix = (j * weight[:, None]).T @ j + pinned
            right = matrix @ x - (j * weight[:, None]).T @ r - pinned @ (x - rest)
            fresh = _bounded(matrix, right, np.maximum(low, x - stride), np.minimum(high, x + stride))
            last = float(np.abs(fresh - x).max()) < 1e-6
            x = fresh
        limits = np.array([value in (low[k], high[k]) and low[k] < high[k] for k, value in enumerate(x[:count].tolist())])
        return _Solved(values={name: float(value) for name, value in zip(free, x, strict=False)}, built=x[sliders:count],
                       at_limit=[name for name, held in zip((*free, *_PARTS), limits, strict=True) if held],
                       views=[x[count + 4 * k:count + 4 * k + 4] for k in range(drawings)], errors=errors,
                       listened=listened, error=_mean(errors, self.weights))

    def closeness(self, values: Mapping[str, float], turn: float) -> float:
        """How well the marks fit with the sliders at ``values``: 1 all in place, 0.5 a centimetre and a half out."""
        kept, self.start = self.start, {**self.start, **values}
        try:
            return 1.0 / (1.0 + (self.solve((), turn, build=False).error / 0.015) ** 2)
        finally:
            self.start = kept


@dataclass
class _Solved:
    values: dict[str, float]
    built: Floats
    at_limit: list[str]
    views: list[Floats]  # each drawing's
    errors: list[Floats]  # each drawing's marks', in metres
    listened: Floats  # how much each mark counted, 1 fully
    error: float


def _mean(errors: Sequence[Floats], weights: Floats) -> float:
    """The errors' weighted root mean square."""
    size = np.concatenate(errors)
    return math.sqrt(float((weights ** 2 * (size ** 2).sum(axis=1)).sum() / (weights ** 2).sum()))


def names(obj: bpy.types.Object) -> list[str]:
    """
    The landmarks a character has, which :func:`fit` takes: ``_L`` is the character's own left.

    :raises TypeError: For an ``obj`` that is not a mesh object.
    """
    return sorted(_landmarks_of(_mesh_object(obj, "obj"), ()))


@returns("proportions", "values", "at_limit", "error", "doubtful", "unused", "before", "after", "drawings", nested={
    "drawings.*": ("pixels_per_metre", "yaw", "mirrored")})
def fit(obj: bpy.types.Object, marks: Mapping[str, Mapping[str, Sequence[float]]], *, keys: Sequence[str] | None = None,
        build: bool = True, yaw_range: float = 15.0) -> dict[str, Any]:
    """
    Find the proportions and the sliders that put a character's landmarks where they are marked in drawings of it, in all of
    them together.
    Each drawing may have its own size and place and be turned a little. The arms and legs may be drawn in any pose in the
    drawing's plane: their lengths are compared, from joint to joint. How tall a character is a drawing does not tell: it
    keeps the height it has. The character is left as it was.

    :param obj: The character's mesh with its sliders (:func:`agent.hero.sliders.build`).
    :param marks: ``{drawing: {landmark: [x, y]}}`` in pixels from the picture's top left. A drawing's name is the view it
        shows (``front``, ``right``, ``back``, ``three_quarter``, ``az30el0`` ...); a second one of the same view, such as
        a larger drawing of the face, is named with a slash: ``front/face``. The landmarks are :func:`names`; mark at least
        three of the head and torso in each, and as many as can be seen. ``_L`` is the character's own left.
    :param keys: The sliders to fit; None: all that move a marked point, but for the ``build_`` ones.
    :param build: Whether the proportions may change; with False only the sliders do, which reach a few centimetres.
    :param yaw_range: How far a drawing may be turned from its view, in degrees (0 to 45).
    :return: ``proportions`` ({part: factor}, to give to ``agent.hero.proportions.set``; what landmarks do not tell, the
        thickness of the limbs and the size of hands and feet, is what suits their length), ``values`` ({slider: value}, to
        give to ``agent.hero.sliders.set``), ``at_limit`` (the sliders and parts that would go further than they can),
        ``error`` ({drawing: {landmark: pixels}}, how far each mark is off after the fit; of a limb, how much its length
        is), ``doubtful`` ({drawing: [landmark, ...]}, marks that contradict the others: likely
        misplaced), ``unused`` ({drawing: [...]}, marks that tell nothing there: arms from the side, and joints of a limb
        whose upper joint is not marked), ``before`` and ``after`` (the error over all marks, in metres on the character)
        and ``drawings`` ({drawing: ``pixels_per_metre``, ``yaw`` in degrees, ``mirrored``: a side view that looks the
        other way than its name}).
    :raises TypeError: For an ``obj`` that is not a mesh object, or marks or keys of the wrong form.
    :raises ValueError: For an unknown view, landmark or slider, a drawing with too few marks or with left and right
        swapped, a number out of range, or an ``obj`` without landmarks or sliders.
    """
    from .fit import (
        _keys,  # pyright: ignore[reportPrivateUsage]  (one check of slider names; fit imports this module)
    )

    obj = _mesh_object(obj, "obj")
    if not isinstance(cast(object, build), bool):
        raise TypeError(f"build must be true or false, not {shown(build)}")
    turn = math.radians(number(yaw_range, "yaw_range", low=0.0, high=45.0))
    marked = Marked(obj, marks)
    free = _keys(keys, marked.limits) or marked.felt()
    before = marked.solve((), turn, build=False).error
    found = marked.solve(free, turn, build)
    told: dict[str, dict[str, float]] = {}
    doubtful: dict[str, list[str]] = {}
    drawings: dict[str, dict[str, Any]] = {}
    start = 0
    for picture, view, error in zip(marked.pictures, found.views, found.errors, strict=True):
        own = [*picture.placed, *(limb for limb, _ in picture.limbs)]
        metre = picture.metre * float(view[0])
        told[picture.name] = {name: round(float(size) / metre, 2)
                              for name, size in zip(own, np.linalg.norm(error, axis=1), strict=True)}
        wrong = [name for name, heard in zip(own, found.listened[start:start + len(own)], strict=True) if heard < 0.6]
        if wrong:
            doubtful[picture.name] = wrong
        start += len(own)
        drawings[picture.name] = {"pixels_per_metre": 1.0 / metre, "yaw": math.degrees(float(view[3])),
                                  "mirrored": picture.mirrored}
    factors = marked.frame.factors
    if build:
        factors = suited({part: math.exp(value) for part, value in zip(_PARTS, found.built.tolist(), strict=True)})
    return {"proportions": factors, "values": found.values, "at_limit": found.at_limit, "error": told,
            "doubtful": doubtful,
            "unused": {picture.name: picture.unused for picture in marked.pictures if picture.unused},
            "before": before, "after": found.error, "drawings": drawings}
