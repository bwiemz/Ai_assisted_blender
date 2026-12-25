# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What grows over a thing nobody looks after: ivy up its walls and over its ledges, grass, ferns, bushes and young trees
at its foot and in its rubble. The plants are the landscape's own, so they change with the seasons as those do.
"""

from __future__ import annotations

import math

import bpy
import numpy as np

from ..dressing import _noise  # pyright: ignore[reportPrivateUsage]
from ..landscape import plants
from ..landscape._make import make_mesh
from ._breaking import sampled
from ._masonry import Floats

__all__ = ("ivy", "undergrowth")

#: The most sprays of ivy on one thing.
_MOST_SPRAYS = 6000
_SPRAY = 0.85  # metres: how wide a spray is


def _eased(low: float, high: float, value: Floats) -> Floats:
    share = np.clip((value - low) / (high - low), 0.0, 1.0)
    return share * share * (3.0 - 2.0 * share)


def ivy(name: str, mesh: bpy.types.Mesh, overgrown: float, ground: float, seed: int, collection: bpy.types.Collection
        ) -> bpy.types.Object | None:
    """Sprays of ivy on the walls of a mesh, in patches that climb from the ground; None when too little grows."""
    if overgrown <= 0.0:
        return None
    rng = np.random.default_rng((seed, 81))
    points, normals, _, _, area = sampled(mesh, 0.36, 60_000, rng)
    if area <= 0.0:
        return None
    top = float(points[:, 2].max())
    up = np.clip((points[:, 2] - ground) / max(top - ground, 1.0), 0.0, 1.0)
    patch = _noise(points, max(2.2, 0.22 * (top - ground)), seed) * 0.7 + _noise(points, 0.9, seed + 1) * 0.3
    # Where it grows at all; how high it climbs; not under ledges, nor under the ground.
    dense = _eased(0.0, 0.16, patch - (0.78 - 0.5 * overgrown) - 0.34 * up * (1.25 - overgrown))
    dense *= (normals[:, 2] > -0.35) & (points[:, 2] > ground - 0.1)
    kept = np.flatnonzero(rng.random(len(points)) < dense)
    if len(kept) > _MOST_SPRAYS:
        kept = rng.choice(kept, _MOST_SPRAYS, replace=False)
    if len(kept) < 5:
        return None
    count = len(kept)
    at, out = points[kept], normals[kept]
    # A spray lies on the wall like a shingle, its tip a little out, and hangs from what is level.
    above = np.zeros((count, 3))
    above[:, 2] = 1.0
    level = np.abs(out[:, 2]) > 0.75
    heading = rng.uniform(0.0, 2.0 * math.pi, count)
    above[level] = np.column_stack((np.cos(heading), np.sin(heading), np.zeros(count)))[level]
    tip = above - np.sum(above * out, axis=1, keepdims=True) * out
    tip /= np.maximum(np.linalg.norm(tip, axis=1, keepdims=True), 1e-9)
    side = np.cross(tip, out)
    turn = rng.normal(0.0, 0.8, count)[:, None]
    tip, side = tip * np.cos(turn) + side * np.sin(turn), side * np.cos(turn) - tip * np.sin(turn)
    tip = tip + out * rng.uniform(0.08, 0.4, count)[:, None]
    size = _SPRAY * rng.uniform(0.6, 1.25, count)[:, None]
    foot = at + out * rng.uniform(0.015, 0.07, count)[:, None] - tip * size * 0.45
    corners = np.stack((foot - side * size / 2.0, foot + side * size / 2.0, foot + side * size / 2.0 + tip * size,
                        foot - side * size / 2.0 + tip * size), axis=1)
    cell = rng.integers(0, 4, count)
    u0, v0 = 0.5 * (cell % 2), 0.5 * (cell // 2)
    uvs = np.stack((np.stack((u0, v0), 1), np.stack((u0 + 0.5, v0), 1), np.stack((u0 + 0.5, v0 + 0.5), 1),
                    np.stack((u0, v0 + 0.5), 1)),
                   axis=1).reshape(-1, 2)
    made = make_mesh(name, corners.reshape(-1, 3).astype(np.float32), np.arange(4 * count, dtype=np.int32).reshape(-1, 4),
                     uvs=uvs.astype(np.float32))
    made.materials.append(plants.leaves("IVY"))
    obj = bpy.data.objects.new(name, made)
    collection.objects.link(obj)
    return obj


def undergrowth(name: str, places: Floats, overgrown: float, seed: int,
                collection: bpy.types.Collection) -> list[bpy.types.Object]:
    """Grass, ferns, bushes and, where nobody has been for long, young trees, at ``places`` (N x 3) of the ground."""
    if overgrown <= 0.0 or len(places) == 0:
        return []
    rng = np.random.default_rng((seed, 82))
    made: list[bpy.types.Object] = []
    patch = _noise(places, 2.4, seed + 2)
    for kind, most, start, tall in (("GRASS", 0.5, 0.0, (0.3, 0.75)), ("FERN", 0.1, 0.15, (0.4, 0.9)),
                                    ("BUSH", 0.03, 0.3, (0.7, 1.7)),
                                    ("BIRCH", 0.004, 0.6, (3.0, 6.0))):
        much = most * float(np.clip((overgrown - start) / (1.0 - start), 0.0, 1.0))
        chosen = np.flatnonzero(rng.random(len(places)) < much * np.clip(2.6 * patch - 0.4, 0.0, 2.0))
        if len(chosen) == 0:
            continue
        up = np.zeros((len(chosen), 3))
        up[:, 2] = 1.0
        obj = plants.place(f"{name} {kind.title()}", kind, places[chosen], rng.uniform(*tall, len(chosen)), up,
                           collection, seed)
        made.append(obj)
    return made
