# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get/foreach_set an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false

"""
Points of a mesh that hang on its skin: the drawn lines of a face (``agent.hero.drawn``) are strips in the head's own mesh,
each point of which moves as a place on the skin does. The mesh records that place, so shape keys made later can carry the
lines along too.
"""

from __future__ import annotations

__all__ = ("ROOTS", "SHARES", "follow", "points", "slot_of")

import json
from typing import cast

import bpy
import numpy as np
import numpy.typing as npt

from .toon import OVERLAY_KEY

Floats = npt.NDArray[np.float64]

#: Point attributes: the three vertices of the skin a point hangs on, and the share it has in each (0 for the skin itself).
ROOTS, SHARES = "agent_hung_roots", "agent_hung_shares"


def _vectors(mesh: bpy.types.Mesh, name: str) -> Floats | None:
    found = mesh.attributes.get(name)
    if found is None or found.domain != 'POINT' or found.data_type != 'FLOAT_VECTOR':
        return None
    values = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    cast(bpy.types.FloatVectorAttribute, found).data.foreach_get("vector", values)
    return values.reshape(-1, 3).astype(np.float64)


def _positions(block: bpy.types.ShapeKey, count: int) -> Floats:
    co = np.zeros(count * 3)
    block.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def slot_of(obj: bpy.types.Object, kind: str) -> int | None:
    """The material slot of what is drawn on ``obj`` of one kind (``LINES``, or ``MOUTH`` for the inside of the mouth)."""
    for k, slot in enumerate(obj.material_slots):
        raw = slot.material.get(OVERLAY_KEY) if slot.material is not None else None
        if isinstance(raw, str) and json.loads(raw).get("kind") == kind:
            return k
    return None


def points(mesh: bpy.types.Mesh) -> npt.NDArray[np.bool_] | None:
    """Which of the mesh's points hang on its skin; None when none do."""
    shares = _vectors(mesh, SHARES)
    hung = None if shares is None else shares.sum(axis=1) > 0.5
    return hung if hung is not None and hung.any() else None


def follow(mesh: bpy.types.Mesh) -> int:
    """
    In every shape key of ``mesh``, move the points that hang on the skin as their places on it move.

    :return: How many points hang on the skin (0 for a mesh with none, or without shape keys).
    :raises ValueError: When they hang on vertices the mesh no longer has.
    """
    roots, shares = _vectors(mesh, ROOTS), _vectors(mesh, SHARES)
    keys = mesh.shape_keys
    hung = points(mesh)
    if roots is None or shares is None or keys is None or hung is None:
        return 0
    where = np.flatnonzero(hung)
    count = len(mesh.vertices)
    corners = np.rint(roots[where]).astype(np.int64)
    if int(corners.max()) >= count:
        raise ValueError(f"the lines of {mesh.name!r} hang on vertices it no longer has: draw them anew "
                         "(agent.hero.drawn.lines)")
    share = shares[where] / shares[where].sum(axis=1, keepdims=True)
    rest = _positions(keys.reference_key, count)
    for block in keys.key_blocks:
        if block != keys.reference_key:
            co = _positions(block, count)
            co[where] = rest[where] + ((co - rest)[corners] * share[:, :, None]).sum(axis=1)
            block.data.foreach_set("co", co.astype(np.float32).ravel())
    keys.update_tag()
    mesh.update_tag()
    return len(where)
