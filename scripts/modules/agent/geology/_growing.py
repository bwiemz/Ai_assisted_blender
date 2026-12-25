# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What grows on a formation: grass, ferns and bushes where earth can lie, on its tops and ledges."""

from __future__ import annotations

import bpy
import numpy as np

from ..landscape.plants import place
from ._rock import Floats

__all__ = ("grow",)

#: What grows there: how many to the square metre where all is grown over, how tall, metres, and how far up it may stand
#: beside another.
_PLANTS = (("GRASS", 1.6, 0.42), ("FERN", 0.12, 0.7), ("BUSH", 0.075, 1.35))
_MOST = 6000


def grow(mesh: bpy.types.Mesh, name: str, amount: float, above: float, warmth: float, seed: int,
         collection: bpy.types.Collection) -> list[bpy.types.Object]:
    """
    Plants on the faces of a formation that face up, ``above`` a height, metres.

    :param amount: How much of them is grown over, 0 to 1.
    :return: Their objects, standing as the mesh does about the origin.
    """
    if amount <= 0.0:
        return []
    rng = np.random.default_rng((seed, 77))
    count = len(mesh.polygons)
    middles, normals = (np.empty(3 * count, dtype=np.float32) for _ in range(2))
    areas = np.empty(count, dtype=np.float32)
    mesh.polygons.foreach_get("center", middles)
    mesh.polygons.foreach_get("normal", normals)
    mesh.polygons.foreach_get("area", areas)
    at, up = middles.reshape(-1, 3).astype(np.float64), normals.reshape(-1, 3).astype(np.float64)
    ready = np.where((up[:, 2] > 0.72) & (at[:, 2] > above), areas, 0.0).astype(np.float64)
    whole = float(ready.sum())
    if whole <= 0.0:
        return []
    made: list[bpy.types.Object] = []
    for kind, dense, tall in _PLANTS:
        many = min(_MOST, round(whole * dense * amount))
        if many == 0:
            continue
        picked = rng.choice(count, many, p=ready / whole)
        spots: Floats = at[picked] + rng.normal(0.0, 0.05, (many, 3)) * (1.0, 1.0, 0.0)
        heights = tall * np.exp(rng.normal(0.0, 0.25, many)) * (0.7 + 0.5 * amount)
        made.append(place(f"{name} {kind.title()}", kind, spots, heights, up[picked], collection, seed, np.full(many, warmth)))
    return made
