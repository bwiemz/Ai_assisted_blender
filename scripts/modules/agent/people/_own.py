# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The actions a person's list writes: one each for the skeleton, the face, the eyes and whatever is moved. They are
filled anew each time, and what their owners had before is put back when the list is cleared.
"""

from __future__ import annotations

__all__ = ("BEFORE", "HELD", "MOVES", "curve", "give_back", "own", "remember", "take")

import json
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ..mocap import _pose

MOVES = "agent_people_moves"  # on an action: it was written here
BEFORE = "agent_people_before"  # on an owner: the action it had
HELD = "agent_people_held"  # on an owner: the values it had, of what is keyed

Owner = bpy.types.Object | bpy.types.Key


def own(owner: Owner) -> tuple[bpy.types.Action, bpy.types.ActionSlot] | None:
    """The action written here that something plays, when it has one."""
    animation = owner.animation_data
    if animation is None or animation.action is None or animation.action_slot is None or MOVES not in animation.action:
        return None
    return animation.action, animation.action_slot


def take(owner: Owner, name: str) -> tuple[bpy.types.Action, bpy.types.ActionSlot]:
    """An empty action for something to play: its own, or a new one in place of another that is kept."""
    mine = own(owner)
    if mine is not None:
        bag = _pose.channelbag(*mine)
        if bag is not None:
            for old in list(bag.fcurves):
                bag.fcurves.remove(old)
        return mine
    animation = owner.animation_data or owner.animation_data_create()
    assert animation is not None
    if animation.action is not None:
        animation.action.use_fake_user = True
        owner[BEFORE] = animation.action
    action = bpy.data.actions.new(name)
    action[MOVES] = True
    slot = action.slots.new(id_type='KEY' if isinstance(owner, bpy.types.Key) else 'OBJECT', name=owner.name)
    animation.action = action
    animation.action_slot = slot
    return action, slot


def curve(bag: Any, path: str, index: int, group: str, frames: npt.NDArray[np.float64], values: npt.NDArray[np.float64]) -> None:
    """A new curve through ``values``, straight from key to key."""
    new = bag.fcurves.new(path, index=index, group_name=group) if group else bag.fcurves.new(path, index=index)
    points = new.keyframe_points
    points.add(len(values))
    points.foreach_set("co", np.column_stack((frames[:len(values)], values)).ravel())
    points.foreach_set("interpolation", np.ones(len(values), dtype=np.int32))  # linear
    new.update()


def _parts(path: str) -> tuple[str, str]:
    """A property's path as its holder and its name."""
    if path.startswith("["):
        return "", path
    holder, _dot, name = path.rpartition(".")
    return holder, name


def remember(owner: Owner, bag: Any) -> None:
    """Keep the values of what ``bag`` keys, as they were before anything here keyed them."""
    text = owner.get(HELD)
    held = cast("list[list[Any]]", json.loads(text)) if isinstance(text, str) else []
    known = {(path, index) for path, index, _value in held}
    for one in bag.fcurves:
        if (one.data_path, one.array_index) in known:
            continue
        try:
            value: Any = owner.path_resolve(one.data_path)
        except ValueError:
            continue
        if not isinstance(value, int | float):
            value = value[one.array_index]
        held.append([one.data_path, one.array_index, round(float(value), 6)])
    owner[HELD] = json.dumps(held, separators=(",", ":"))


def give_back(owner: Owner) -> None:
    """Take the action off that was written here, and put back what there was."""
    mine = own(owner)
    if mine is not None:
        animation = owner.animation_data
        assert animation is not None
        animation.action = None
        bpy.data.actions.remove(mine[0])
        before = owner.get(BEFORE)
        if isinstance(before, bpy.types.Action):
            animation.action = before
            if animation.action_slot is None and len(animation.action_suitable_slots):
                animation.action_slot = animation.action_suitable_slots[0]
        elif not animation.nla_tracks and not animation.drivers:
            owner.animation_data_clear()
    text = owner.get(HELD)
    for path, index, value in json.loads(text) if isinstance(text, str) else ():
        holder, name = _parts(path)
        try:
            if not holder:
                owner[name[2:-2]] = value
                continue
            where = owner.path_resolve(holder)
            now = getattr(where, name)
            if isinstance(now, int | float):
                setattr(where, name, value)
            else:
                now[index] = value
        except (ValueError, AttributeError, IndexError):
            continue  # it is gone
    for key in (BEFORE, HELD):
        if key in owner:
            del owner[key]
