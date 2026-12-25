# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get/foreach_set an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false

"""
Eyes of any size that still close: shape keys add up, so lids made to close a character's eyes as they were built leave a gap
once a slider makes the eyes larger, and cross once it makes them smaller. :func:`join` adds what is missing.

For each pair of a slider that sizes the eyes and a shape that closes them there is one more key, ``<lids>+<slider>``, driven
by the product of the two: the lids' move, stretched as the slider stretches the opening.
"""

from __future__ import annotations

__all__ = ("CLOSING", "SIZING", "join")

from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from . import _weights

Floats = npt.NDArray[np.float64]

#: The sliders that size the eyes, and (without its side) every shape that closes them.
SIZING = ("eye_size", "eye_width", "eye_openness", "eye_tilt")
CLOSING = ("eyeBlink", "eyeHappy", "eyeClosedFlat", "eyeSquint")
_SIDES = {"Left": "L", "Right": "R", "L": "L", "R": "R"}
_STILL = 1e-6  # metres: less is no move


def _positions(block: bpy.types.ShapeKey) -> Floats:
    co = np.zeros(len(block.data) * 3)
    block.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def _side(name: str) -> str | None:
    """The side of the eye that shape ``name`` closes, if it closes one."""
    for stem in CLOSING:
        if name.startswith(stem) and name[len(stem):] in _SIDES:
            return _SIDES[name[len(stem):]]
    return None


def _rim(obj: bpy.types.Object, side: str) -> npt.NDArray[np.int64]:
    """The vertices of an eye's opening: the open edges' among the loops round it."""
    group = obj.vertex_groups.get(f"eye_ring_{side}")
    if group is None:
        return np.empty(0, dtype=np.int64)
    mesh = cast(bpy.types.Mesh, obj.data)
    verts, groups, weights = _weights.sparse(mesh)
    loops = verts[(groups == group.index) & (weights > 0.99)]
    used = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("edge_index", used)
    ends = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", ends)
    open_edges = ends.reshape(-1, 2)[np.bincount(used, minlength=len(mesh.edges)) == 1]
    return np.unique(open_edges[np.isin(open_edges, loops).all(axis=1)])


def join(obj: bpy.types.Object) -> list[str]:
    """
    Make (or remake) the keys that let ``obj``'s lids close at every size of its eyes; nothing for a head without both
    sliders for its eyes and shapes that close them.

    :return: The keys' names.
    """
    mesh = cast(bpy.types.Mesh, obj.data)
    keys = mesh.shape_keys
    if keys is None:
        return []
    held = {block.name: block for block in keys.key_blocks}
    lids = [(name, side) for name in held if (side := _side(name)) is not None]
    sliders = [name for name in SIZING if name in held]
    if not lids or not sliders:
        return []
    rest = _positions(keys.reference_key)
    rims = {side: _rim(obj, side) for side in sorted({side for _, side in lids})}
    made: list[str] = []
    for slider in sliders:
        shift = _positions(held[slider]) - rest
        for name, side in lids:
            rim = rims[side]
            if len(rim) < 6:
                continue
            at = rest[rim] - rest[rim].mean(axis=0)
            # How the slider stretches and turns the opening: its best fit, in the opening's own plane.
            stretch = np.linalg.pinv(at, rcond=0.12) @ (shift[rim] - shift[rim].mean(axis=0))
            more = (_positions(held[name]) - rest) @ stretch
            if float(np.abs(more).max()) < _STILL:
                continue
            title = f"{name}+{slider}"
            block = held.get(title)
            if block is None:
                block = obj.shape_key_add(name=title, from_mix=False)
                block.value = 0.0
            block.slider_min, block.slider_max = -1.0, 1.0
            block.data.foreach_set("co", (rest + more).astype(np.float32).ravel())
            _drive(block, keys, name, slider)
            made.append(title)
    return made


def _drive(block: bpy.types.ShapeKey, keys: bpy.types.Key, first: str, second: str) -> None:
    """``block``'s value is the product of two others'."""
    _ = block.driver_remove("value")
    driver = cast(bpy.types.FCurve, block.driver_add("value")).driver
    assert driver is not None
    driver.type = 'SCRIPTED'
    for name, source in (("a", first), ("b", second)):
        variable = driver.variables.new()
        variable.name, variable.type = name, 'SINGLE_PROP'
        target = variable.targets[0]
        target.id_type = 'KEY'
        target.id = cast(Any, keys)
        target.data_path = f'key_blocks["{bpy.utils.escape_identifier(source)}"].value'
    driver.expression = "a * b"
