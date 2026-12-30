# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""The light that shining things throw on what is round them, in LIT pictures: a window with light behind it, a rune, a lantern, a gem.

It is light as games fake it, and no radiosity: it is as wide as ``finish`` says with ``throws``, has the colour of the nearest part of what
shines, and is weaker on what turns away from that. Nothing stands in its way."""

from __future__ import annotations

__all__ = ("thrown",)

from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._eye import Sight
from .._surface import world_matrix
from ._eyes import own_faces, visible
from ._paint import in_pieces
from ._picture import colours_on, skin
from ._work import FINISHED, THROWS, linear

Floats = npt.NDArray[np.float64]

_SPOTS = 240  # at most so many places of a thing give light
_WORK = 40_000_000  # and at most so many pairs of a pixel and such a place are looked at for it: fewer places where it fills the picture
_STRONG = 0.9  # how bright what lies right beside it is, of what the sun's light makes of a white wall


@dataclass(eq=False)
class _Lamp:
    """A thing that gives light: places on it, their colours (linear), and how far it reaches."""

    places: Floats
    colours: Floats
    reach: float

    def on(self, places: Floats, normals: Floats) -> Floats:
        """How much light places get from it, linear, by which way they are turned."""
        step = -(-len(self.places) * len(places) // _WORK)  # rounded up
        spots, colours = self.places[::step], self.colours[::step]

        def light(piece: slice) -> Floats:
            way = spots[None] - places[piece][:, None]
            far = np.linalg.norm(way, axis=2)
            left = np.clip(1.0 - far.min(axis=1) / self.reach, 0.0, 1.0)
            weight = 1.0 / (far * far + (0.08 * self.reach) ** 2)
            weight /= weight.sum(axis=1, keepdims=True)
            # A stone beside a window is nearly in its plane, and yet it is lit: the light comes from before it, too.
            turned = np.einsum("nk,nk->n", np.einsum("ns,nsk->nk", weight / np.maximum(far, 1e-9), way), normals[piece])
            faces = np.clip((turned + 0.6) / 1.1, 0.0, 1.0)
            return (_STRONG * left * left * faces * faces * (3.0 - 2.0 * faces))[:, None] * (weight @ colours)

        return np.concatenate(in_pieces(len(places), light, max(200_000 // len(spots), 1)))


def _lamp_of(obj: bpy.types.Object, reach: float) -> _Lamp | None:
    """Places spread evenly over a thing's surface, the same ones each time."""
    evaluated = cast(bpy.types.Mesh, obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
    evaluated.calc_loop_triangles()
    count = len(evaluated.loop_triangles)
    if not count:
        return None
    tris, slots, points = np.empty(3 * count, dtype=np.int32), np.empty(count, dtype=np.int32), np.empty(3 * len(evaluated.vertices), dtype=np.float32)
    evaluated.loop_triangles.foreach_get("vertices", tris)
    evaluated.loop_triangles.foreach_get("material_index", slots)
    evaluated.vertices.foreach_get("co", points)
    tris = tris.reshape(-1, 3)
    placed = world_matrix(obj)
    world = points.reshape(-1, 3) @ placed[:3, :3].T + placed[:3, 3]
    a, b, c = (world[tris[:, k]] for k in range(3))
    size = np.where(own_faces(evaluated, tris), np.linalg.norm(np.cross(b - a, c - a), axis=1), 0.0)
    if size.sum() <= 0.0:
        return None
    along = np.cumsum(size) / size.sum()
    many = min(_SPOTS, max(count, 12))
    some = np.unique(np.searchsorted(along, (np.arange(many) + 0.5) / many))
    shares = np.full((len(some), 3), 1.0 / 3.0)
    colours = linear(colours_on(skin(evaluated), slots[some], some, tris[some], shares))
    return _Lamp((a[some] + b[some] + c[some]) / 3.0, colours, reach)


def thrown(sight: Sight, part: Any, places: Floats, normals: Floats, only: Any) -> Floats | None:
    """How much light the shining things throw on places that show, linear; None where there are none. ``part``: whose place each is."""
    out: Floats | None = None
    shining = np.array([entry.owner.get(FINISHED) == "GLOW" for entry in sight.parts])
    for obj in visible():
        reach = float(cast(Any, obj).get(THROWS, 0.0))
        if reach <= 0.0 or obj.get(FINISHED) != "GLOW" or obj.type != 'MESH' or (only is not None and obj.session_uid not in only):
            continue
        lamp = _lamp_of(obj, reach)
        if lamp is None:
            continue
        low, high = lamp.places.min(axis=0) - reach, lamp.places.max(axis=0) + reach
        near = np.flatnonzero(((places > low) & (places < high)).all(axis=1) & ~shining[part])
        if not len(near):
            continue
        out = np.zeros_like(places) if out is None else out
        out[near] += lamp.on(places[near], normals[near])
    return out
