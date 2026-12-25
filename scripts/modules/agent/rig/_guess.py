# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""
Body markers on a dressed figure, where ``markers_from_mesh`` finds no body: a long coat hides the crotch and the
armpits, a scarf the neck, a pauldron a shoulder.

What the clothes leave free is followed instead. An arm held away from the body is a tube: it is looked for in every
direction from about where the shoulder is, and followed to its end. A leg is followed up from its foot for as long as
it can be told from the cloth around it. The joints between are placed by a person's proportions.
"""

from __future__ import annotations

__all__ = ("guess_markers",)

import math
from collections.abc import Sequence
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._numbers import finite
from .._result import returns
from .markers import (
    _ANKLE_HEIGHT,
    _ELBOW,
    _WRIST,
    _Body,
    _body,
    _finished,
    _foot,
    _found,
    _line_fit,
)

Array = npt.NDArray[np.float64]

# Lengths are shares of the height the figure would have with a grown person's head: its neck's height by ``_NECK``.
_NECK = 0.83                   # the neck's height, of a grown person's
_BELOW_NECK = 0.05             # the shoulder joints, below the neck
_SHOULDER = 0.1                # and to each side
_HIP = (0.05, 0.52)            # the hip joints: to each side, and their height
_CHEST = 0.12                  # below the neck
_ARM = (0.2, 0.46)             # shoulder to finger tips: the least taken for an arm, and the most
_TUBE = 0.05                   # an arm with its sleeve is at most this thick (its radius)
_CLEAR = (0.065, 0.11)         # and nothing else is between these distances from its middle
_BIN = 0.02                    # along a direction, the length judged at once
_CLEAN = 4.0                   # the bins that must be clear for an arm
_STEP = 0.012                  # along a limb that is followed
_TRIED = 40_000                # the points directions are tried on


def _neck(body: _Body) -> tuple[int, bool]:
    """
    The slice of the neck, and whether it was seen: going down from the crown, where the figure is narrowest once it
    has been a head wide, before it widens to the shoulders (or a scarf).
    """
    low, high = body.index(body.z0 + 0.55 * body.height), body.index(body.z0 + 0.98 * body.height)
    widths = np.array([torso.half_width if (torso := body.torso(i)) is not None else np.nan
                       for i in range(low, high + 1)])
    smooth = np.array([np.nanmedian(widths[max(0, i - 2):i + 3]) if np.isfinite(widths[max(0, i - 2):i + 3]).any()
                       else np.inf for i in range(len(widths))])
    head, narrowest, at = 0.0, math.inf, -1
    for i in range(len(smooth) - 1, -1, -1):
        width = float(smooth[i])
        if at < 0 or width < narrowest:
            head = max(head, width) if finite(width) and at < 0 else head
            if width < 0.8 * head:
                narrowest, at = width, i
        elif width > 1.25 * narrowest:
            return low + at, True
    return body.index(body.z0 + _NECK * body.height), False


def _direction(points: Array, start: Array, side: float, size: float) -> tuple[Array, float] | None:
    """The way from ``start`` a tube with nothing around it goes, and how far along its clear middle is."""
    bins = int((_ARM[1] + 0.1) / _BIN)
    best: tuple[float, Array, float] | None = None
    offset = (points - start) / size
    squared = np.einsum("ij,ij->i", offset, offset)
    for down in np.radians(np.arange(5.0, 120.0, 5.0)):
        for ahead in np.radians(np.arange(-30.0, 70.0, 10.0)):
            way = np.array([side * math.sin(down) * math.cos(ahead), math.sin(ahead), -math.cos(down) * math.cos(ahead)])
            along = offset @ way
            apart = np.sqrt(np.maximum(squared - along * along, 0.0))
            index = (along / _BIN).astype(np.int64)
            within = (along > 0.0) & (index < bins)
            near = np.bincount(index[within & (apart < _TUBE)], minlength=bins)
            around = np.bincount(index[within & (apart > _CLEAR[0]) & (apart < _CLEAR[1])], minlength=bins)
            there = near >= 8
            # From the shoulder on to the first gap, further out than the shoulder itself.
            first = int(0.1 / _BIN)
            gaps = np.flatnonzero(~there[first:-1] & ~there[first + 1:])
            end = first + int(gaps[0]) if len(gaps) else bins
            clear = np.clip((near / np.maximum(near + around, 1) - 0.55) / 0.35, 0.0, 1.0) * there
            clear[:first] = clear[end:] = 0.0
            score = float(clear.sum())
            if score >= _CLEAN and (best is None or score > best[0]):
                best = score, way, float((clear * (np.arange(bins) + 0.5)).sum() / score) * _BIN * size
    return None if best is None else (best[1], best[2])


def _follow(points: Array, at: Array, way: Array, size: float, longest: float) -> list[Array]:
    """The middle of a tube from ``at`` along ``way``, step by step, until it ends."""
    step = _STEP * size
    path = [at]
    while len(path) * step < longest:
        ahead = path[-1] + way * step
        offset = points - ahead
        near = points[(np.abs(offset @ way) < step) & (np.einsum("ij,ij->i", offset, offset) < (_TUBE * size) ** 2)]
        if len(near) < 10:
            break
        shift = near.mean(axis=0) - ahead
        shift -= way * float(shift @ way)
        reached = ahead + 0.7 * shift
        turned = 0.75 * way + 0.25 * (reached - path[-1]) / max(float(np.linalg.norm(reached - path[-1])), 1e-9)
        way = turned / float(np.linalg.norm(turned))
        path.append(reached)
    return path


def _arm(body: _Body, side: float, neck: Array, size: float) -> dict[str, Array] | None:
    """An arm's joints, by the end of its name (``shoulder``, ...); None when none is seen."""
    points = body.p[side * body.p[:, 0] > 0.02 * size]
    guess = neck + np.array([side * _SHOULDER * size, 0.0, -_BELOW_NECK * size])
    tried = points[::max(1, len(points) // _TRIED)]
    found = _direction(tried, guess, side, size)
    if found is None:
        return None
    way, clear = found
    middle = guess + way * clear
    close = tried[np.linalg.norm(tried - middle, axis=1) < _TUBE * size]
    middle = close.mean(axis=0) if len(close) else middle
    outward = _follow(points, middle, way, size, _ARM[1] * size - clear)
    inward = _follow(points, middle, -way, size, 0.7 * clear)
    path = np.array([*inward[:0:-1], *outward])
    last = path[-1]
    onward = last - path[max(0, len(path) - 5)]
    onward = onward / max(float(np.linalg.norm(onward)), 1e-9)
    beyond = (points - last) @ onward
    ends = beyond[(np.linalg.norm(points - last, axis=1) < _TUBE * size) & (beyond > 0.0)]
    tip = last + onward * (float(ends.max()) if len(ends) else 0.0)
    # The shoulder is where the upper arm's own line comes nearest to it.
    centre, along = _line_fit(path[:max(4, len(path) // 2)])
    shoulder = centre + along * float((guess - centre) @ along)
    line = np.array([shoulder, *path[np.linalg.norm(path - shoulder, axis=1) > 0.05 * size], tip])
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
    if not _ARM[0] * size <= lengths[-1] or float(np.linalg.norm(shoulder - guess)) > _SHOULDER * size:
        return None

    def on(share: float) -> Array:
        return np.array([np.interp(share * lengths[-1], lengths, line[:, k]) for k in range(3)])

    return {"shoulder": shoulder, "elbow": on(_ELBOW), "wrist": on(_WRIST), "hand_tip": tip}


def _leg(body: _Body, side: float, neck: Array, size: float) -> tuple[dict[str, Array], str]:
    """A leg's joints, by the end of its name, and what of them was not seen ("" for nothing but the hip)."""
    ankle_z = body.z0 + _ANKLE_HEIGHT * body.height
    seen: list[Array] = []
    widest, missed = 0.0, 0
    for i in range(body.index(ankle_z + 0.01 * body.height), body.index(body.z0 + 0.6 * body.height)):
        pieces = [piece for piece in body.slices[i] if side * piece.centre[0] > 0.0 and len(piece.points) >= 5
                  and side * (piece.x_min if side > 0 else piece.x_max) > -0.01 * size]
        if not pieces:
            missed += 1
        else:
            expected = seen[-1][:2] if seen else np.array([side * _HIP[0] * size, float(neck[1])])
            leg = min(pieces, key=lambda piece: float(np.linalg.norm(piece.centre - expected)))
            width = max(leg.x_max - leg.x_min, leg.y_max - leg.y_min)
            if seen and (np.linalg.norm(leg.centre - expected) > 0.03 * size or width > 1.6 * widest):
                missed += 1  # it runs into the cloth here
            else:
                widest, missed = max(widest, width) if len(seen) < 12 else widest * 1.01, 0
                seen.append(np.array([*leg.centre, body.z(i)]))
        if missed > 4:
            break
    hip_z = body.z0 + _HIP[1] * size
    if len(seen) < 6:
        hip = np.array([side * _HIP[0] * size, float(neck[1]), hip_z])
        ankle = np.array([hip[0], hip[1], ankle_z])
        return {"hip": hip, "knee": (hip + ankle) / 2.0, "ankle": ankle}, "the legs are not seen"
    path = np.array(seen)
    fit = np.polyfit(path[:, 2], path[:, :2], 1)

    def at(z: float) -> Array:
        """The leg's middle at a height: as seen, or on along its line."""
        xy = [np.interp(z, path[:, 2], path[:, k]) if path[0, 2] <= z <= path[-1, 2] else fit[0, k] * z + fit[1, k]
              for k in (0, 1)]
        return np.array([*xy, z])

    hip_z = min(max(hip_z, float(path[-1, 2])), body.z0 + 0.6 * body.height)
    hip = at(hip_z)
    hip[0] = side * float(np.clip(side * hip[0], 0.8 * _HIP[0] * size, 1.6 * _HIP[0] * size))
    hip[1] = float(np.clip(hip[1], neck[1] - 0.04 * size, neck[1] + 0.04 * size))
    ankle = at(ankle_z)
    knee_z = (hip_z + ankle_z) / 2.0
    # Seen up to there, or halfway along the line between.
    knee = at(knee_z) if path[-1, 2] >= knee_z else (hip + ankle) / 2.0
    return {"hip": hip, "knee": knee, "ankle": ankle}, "" if path[-1, 2] >= knee_z else "the knees are not seen"


@returns("markers", "guessed")
def guess_markers(obj: bpy.types.Object, *, forward: Sequence[float] = (0.0, -1.0, 0.0), samples: int = 150_000,
                  seed: int = 0) -> dict[str, Any]:
    """
    Body markers for ``build_rig`` on any figure on two legs, dressed ones too: ``markers_from_mesh`` where that finds
    them, or else what its clothes leave free (its arms, held away from the body, and its legs as far up as they show)
    with the joints between placed by a person's proportions. Look at those before animating.

    :param forward: The way the character faces (world; made horizontal).
    :param samples: Surface points sampled at least (more for a large surface; deterministic per seed).
    :param seed: Seed of the surface sampling.
    :return: {"markers": as ``markers_from_mesh``, "guessed": the parts of the body placed by proportions, each with
        why (empty when all were found)}.
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: If the mesh has no faces, ``forward`` is vertical, or no arm is held away from the body.
    """
    body = _body(obj, forward, samples, seed)
    try:
        return {"markers": _found(body), "guessed": {}}
    except ValueError as error:
        why = str(error)

    guessed: dict[str, str] = {"hips": why}
    neck_at, neck_seen = _neck(body)
    if not neck_seen:
        guessed["neck"] = "it is not seen between the head and the shoulders"
    neck_z = body.z(neck_at)
    size = (neck_z - body.z0) / _NECK
    piece = body.torso(neck_at)
    neck = np.array([0.0, float(piece.centre[1]) if piece is not None else 0.0, neck_z])

    arms = {side: _arm(body, side, neck, size) for side in (1.0, -1.0)}
    if arms[1.0] is None and arms[-1.0] is None:
        raise ValueError(f"{why}; and no arm is seen held away from the body")
    markers: dict[str, Vector] = {}
    for side, name in ((1.0, "l"), (-1.0, "r")):
        arm, other = arms[side], arms[-side]
        if arm is None:
            assert other is not None
            arm = {joint: at * (-1.0, 1.0, 1.0) for joint, at in other.items()}
            guessed[f"{'left' if side > 0 else 'right'} arm"] = "it is not seen: placed as the other one is"
        leg, hidden = _leg(body, side, neck, size)
        if hidden:
            guessed["legs"] = hidden
        markers.update({f"{joint}_{name}": body.world(*at) for joint, at in {**arm, **leg}.items()})
        ankle = leg["ankle"]
        low = body.p[(body.p[:, 2] < ankle[2]) & (side * body.p[:, 0] > 0.0)]
        try:
            markers.update(_foot(body, side, low))
        except ValueError:
            floor = body.z0 + 0.4 * _ANKLE_HEIGHT * body.height
            markers[f"ball_{name}"] = body.world(ankle[0], ankle[1] + 0.06 * size, floor)
            markers[f"toe_{name}"] = body.world(ankle[0], ankle[1] + 0.1 * size, floor)
            guessed["feet"] = "they are not seen"
    markers["neck"] = body.world(*neck)
    markers["chest"] = body.world(0.0, float(neck[1]), neck_z - _CHEST * size)
    return {"markers": _finished(body, markers, neck_z, float(neck[1])), "guessed": guessed}
