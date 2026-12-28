# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Shape keys kept when one mesh takes the place of another: a finer one, or the one a step is put back to.
What reads their values goes along: the clothes of a figure take the shape of their shoulders from the keys of its body.
"""

from __future__ import annotations

__all__ = ("add_keys", "key_shapes", "read_instead")

from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

Shapes = npt.NDArray[np.float32]


def key_shapes(mesh: bpy.types.Mesh) -> list[Shapes]:
    """Where each shape key of a mesh has its vertices, in the order of the keys."""
    keys = mesh.shape_keys
    out: list[Shapes] = []
    for block in keys.key_blocks if keys is not None else ():
        points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        cast(Any, block.points).foreach_get("co", points)
        out.append(points)
    return out


def add_keys(source: bpy.types.Key, made: bpy.types.Mesh, shapes: Sequence[Shapes]) -> None:
    """Give a mesh without shape keys those of ``source``, in ``shapes``, with their settings, their properties and what drives them."""
    holder = bpy.data.objects.new(".hand_keys", made)
    try:
        for block, shape in zip(source.key_blocks, shapes, strict=True):
            added = holder.shape_key_add(name=block.name, from_mix=False)
            assert added is not None
            cast(Any, added.points).foreach_set("co", shape)
    finally:
        bpy.data.objects.remove(holder)
    keys = made.shape_keys
    assert keys is not None
    for block, added in zip(source.key_blocks, keys.key_blocks, strict=True):
        added.relative_key = keys.key_blocks[block.relative_key.name]
        added.slider_min = -10.0  # the least there is, so that the greatest is never set below it
        added.slider_max, added.slider_min = block.slider_max, block.slider_min
        added.value, added.vertex_group, added.mute = block.value, block.vertex_group, block.mute
        added.interpolation, added.lock_shape = block.interpolation, block.lock_shape
    held = cast(Any, source)
    for name in list(held.keys()):
        cast(Any, keys)[name] = held[name]
    animation = source.animation_data
    if animation is None:
        return
    moves = keys.animation_data_create()
    assert moves is not None
    if animation.action is not None:
        moves.action = animation.action
        if animation.action_slot is not None:
            moves.action_slot = animation.action_slot
    for curve in animation.drivers:
        _ = moves.drivers.from_existing(src_driver=curve)


def read_instead(old: bpy.types.Mesh, new: bpy.types.Mesh) -> None:
    """Let every driver that reads the shape keys of ``old``, which is about to be removed, read those of ``new``."""
    was, now = old.shape_keys, new.shape_keys
    if was is None or now is None or was == now:
        return
    users = cast("dict[bpy.types.ID, set[Any]]", bpy.data.user_map(subset=[was]))
    for user in users.get(was, set[Any]()):
        for holder in (user, getattr(user, "node_tree", None)):
            animation = getattr(holder, "animation_data", None)
            for curve in animation.drivers if animation is not None else ():
                for variable in curve.driver.variables:
                    for target in variable.targets:
                        if target.id == was:
                            target.id = now
