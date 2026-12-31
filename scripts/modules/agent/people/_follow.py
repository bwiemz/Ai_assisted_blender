# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What moves without the people: a car along a path, a dog by its bones, a lamp that swings. Where it is in other frames is
seen in a scene that has nothing else in it, for in the whole one that takes as long as playing it.
"""

from __future__ import annotations

__all__ = ("drifts", "followed", "keys_of")

from collections.abc import Iterator, Sequence
from typing import cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from ..mocap import _pose
from ._own import MOVES

Floats = npt.NDArray[np.float64]

_MOVES = ("location", "rotation", "scale", "delta_", "pose.bones")  # what the keys that move something begin with
_EVERY = 3  # frames between those that are looked at


def _movers(obj: bpy.types.Object) -> Iterator[bpy.types.Object]:
    """A thing, and all that it goes along with."""
    seen: set[bpy.types.Object] = set()
    queue = [obj]
    while queue:
        one = queue.pop()
        if one in seen:
            continue
        seen.add(one)
        yield one
        queue += [held for held in (one.parent, *(modifier.object for modifier in one.modifiers
                                                  if isinstance(modifier, bpy.types.ArmatureModifier))) if held is not None]


def _curves(obj: bpy.types.Object) -> list[bpy.types.FCurve]:
    """The keys that move an object, but for those of the people."""
    animation = obj.animation_data
    if animation is None or animation.action is None or MOVES in animation.action or animation.action_slot is None:
        return []
    bag = _pose.channelbag(animation.action, animation.action_slot)
    return [] if bag is None else [curve for curve in bag.fcurves if curve.data_path.startswith(_MOVES)]


def drifts(obj: bpy.types.Object) -> bool:
    """Whether something moves without the people, or may."""
    for one in _movers(obj):
        animation = one.animation_data
        if _curves(one) or any(not held.mute and held.influence > 0.0 for held in one.constraints):
            return True
        if animation is not None and (any(len(track.strips) and not track.mute for track in animation.nla_tracks)
                                      or any(curve.data_path.startswith(_MOVES[:-1]) for curve in animation.drivers)):
            return True
    return False


def keys_of(obj: bpy.types.Object) -> list[float]:
    """A few numbers that are others when the keys which move something are."""
    out: list[float] = []
    for one in _movers(obj):
        for curve in _curves(one)[:12]:
            first, last = curve.range()
            out += [round(float(curve.evaluate(first + part * (last - first))), 4) for part in (0.0, 0.3, 0.7, 1.0)] + [first, last]
    return out


def followed(obj: bpy.types.Object, first: int, last: int, point: Sequence[float], *, bone: str = "") -> Floats:
    """
    Where something is in each frame from ``first`` to ``last``.

    :param point: The place on it, in its own space; for a ``bone``, how far over its head in the world. What is bent by
        a skeleton has none that stays: there it is the middle.
    """
    held = bpy.context.scene
    assert held is not None
    bent = obj.type == 'ARMATURE' or any(isinstance(modifier, bpy.types.ArmatureModifier) for modifier in obj.modifiers)
    frames = [*range(first, last, _EVERY), last]
    out = np.zeros((len(frames), 3))
    beside = bpy.data.scenes.new("People look at this")
    try:
        beside.render.fps, beside.render.fps_base = held.render.fps, held.render.fps_base
        beside.collection.objects.link(obj)
        layer = beside.view_layers[0]
        for k, frame in enumerate(frames):
            beside.frame_set(frame)
            now = obj.evaluated_get(cast(bpy.types.Depsgraph, layer.depsgraph))
            matrix = now.matrix_world
            if bone and now.pose is not None:
                out[k] = np.array(matrix @ now.pose.bones[bone].head) + np.asarray(point)
            elif bent and now.pose is not None:
                out[k] = np.mean([(matrix @ one.head)[:] for one in now.pose.bones], axis=0)
            else:
                out[k] = (matrix @ (sum((Vector(corner) for corner in now.bound_box), Vector()) / 8.0 if bent else Vector(point)))[:]
    finally:
        bpy.data.scenes.remove(beside)
    return np.stack([np.interp(np.arange(first, last + 1), frames, column) for column in out.T], axis=1)
