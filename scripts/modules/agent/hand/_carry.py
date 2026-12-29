# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Paint kept when the mesh under it is laid out anew: a painted form can still be fused with another or
unwrapped, and each place of it takes the colour of the nearest place of what it was.
"""

from __future__ import annotations

__all__ = ("carried", "is_pictured")

from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._nearest import Surface
from ._layout import laid_flat, lay_out
from ._paint import TILE, bleed, new_image, with_image
from ._picture import colours_on, paints_of, skin
from ._pixels import write_part
from ._work import LAID_OUT, Work


def is_pictured(mesh: bpy.types.Mesh) -> bool:
    """Whether a picture gives a mesh its colours."""
    return len(mesh.uv_layers) > 0 and any(paints_of(material).image is not None for material in mesh.materials)


def _read(items: Any, prop: str, kind: Any, width: int) -> Any:
    out = np.empty(len(items) * width, dtype=kind)
    items.foreach_get(prop, out)
    return out.reshape(-1, width)


def carried(work: Work, obj: bpy.types.Object, before: bpy.types.Mesh, size: int | None = None) -> None:
    """Lay an object out anew, in a texture of its own (as wide as it was, or ``size`` pixels) with the paint of ``before``,
    the mesh it was, in the same space."""
    old = Surface.of(before)
    own = skin(before)
    slots = _read(before.polygons, "material_index", np.int32, 1)[old.faces, 0]
    if size is None:
        size = min(max(64, *(int(length) for paint in own.paints if paint.image is not None for length in paint.image.size)), 8192)
    _ = lay_out(obj, size)
    mesh = cast(bpy.types.Mesh, obj.data)
    mesh[LAID_OUT] = len(mesh.polygons)
    layer = next((entry for entry in mesh.uv_layers if entry.active_render), mesh.uv_layers[0])
    mesh.calc_loop_triangles()
    uvs = _read(layer.uv, "vector", np.float32, 2)[_read(mesh.loop_triangles, "loops", np.int32, 3)] * np.float32(size)
    spots = _read(mesh.vertices, "co", np.float32, 3).astype(np.float64)[_read(mesh.loop_triangles, "vertices", np.int32, 3)]
    low, high = uvs.min(axis=1), uvs.max(axis=1)
    image = new_image(work, obj, size, own.paints[0].colour)
    base = np.array([*np.round(255.0 * own.paints[0].colour), 255.0]).astype(np.uint8)
    for y in range(0, size, TILE):
        for x in range(0, size, TILE):
            wide, tall = min(TILE, size - x), min(TILE, size - y)
            here = np.flatnonzero((high[:, 0] >= x) & (low[:, 0] <= x + wide) & (high[:, 1] >= y) & (low[:, 1] <= y + tall))
            if not len(here):
                continue
            triangle, weights = laid_flat(uvs[here] - np.array((x, y), dtype=np.float32), wide, tall, every=True)
            texels = np.flatnonzero(triangle >= 0)
            if not len(texels):
                continue
            pair = weights[2 * texels[:, None] + np.arange(2)].astype(np.float64)
            share = np.column_stack([1.0 - pair[:, 0] - pair[:, 1], pair])
            hits = old.nearest(np.einsum("nk,nkj->nj", share, spots[here[triangle[texels]]]))
            verts, shares = old.weights(hits)
            part: npt.NDArray[np.uint8] = np.broadcast_to(base, (tall, wide, 4)).copy()
            colours = colours_on(own, slots[hits.triangle], hits.triangle, verts, shares)
            at = np.divmod(texels, wide)
            part[at[0], at[1], :3] = np.round(255.0 * colours)
            painted = (triangle >= 0).reshape(tall, wide)
            bleed(part, painted.copy(), ~painted)
            write_part(image, x, y, part)
    for index in range(max(len(obj.material_slots), 1)):
        with_image(work, obj, index, image, layer.name)
