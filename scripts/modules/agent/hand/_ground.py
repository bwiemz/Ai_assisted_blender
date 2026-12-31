# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What the steps of ``agent.hand.do`` that lay or grow something on a ground read of it: its colours, and where the sun reaches it."""

from __future__ import annotations

__all__ = ("ground_look", "in_shade")

from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from ._picture import Paints, paints_of, texels
from ._sun import light_of
from ._work import SHEER

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


def ground_look(ground: bpy.types.Object, triangle: Ints, places: Floats) -> tuple[Floats, Floats]:
    """The ground's own colours at places on its triangles, as displayed, and how many metres deep the sun shines into it there."""
    evaluated = ground.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    out, deep = np.full((len(places), 3), 0.5), np.zeros(len(places))
    try:
        assert mesh is not None
        mesh.calc_loop_triangles()

        def read(items: Any, prop: str, kind: Any, width: int) -> Any:
            found = np.empty(len(items) * width, dtype=kind)
            items.foreach_get(prop, found)
            return found.reshape(-1, width)

        hit = np.maximum(triangle, 0)
        loops, verts = read(mesh.loop_triangles, "loops", np.int32, 3)[hit], read(mesh.loop_triangles, "vertices", np.int32, 3)[hit]
        slots = read(mesh.polygons, "material_index", np.int32, 1)[read(mesh.loop_triangles, "polygon_index", np.int32, 1)[hit, 0], 0]
        matrix = np.array(cast(Any, ground.matrix_world), dtype=np.float64)
        points = read(mesh.vertices, "co", np.float32, 3).astype(np.float64)[verts] @ matrix[:3, :3].T + matrix[:3, 3]
        # Seen from above.
        a, b, c, p = points[:, 0, :2], points[:, 1, :2], points[:, 2, :2], places[:, :2]
        size = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        size = np.where(np.abs(size) < 1e-12, 1.0, size)
        second = ((p[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (p[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / size
        third = ((b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, 0] - a[:, 0])) / size
        shares = np.column_stack([1.0 - second - third, second, third])
        sheer = cast(Any, mesh.attributes.get(SHEER))
        if sheer is not None and sheer.domain == 'POINT' and sheer.data_type == 'FLOAT':
            deep = np.einsum("nk,nk->n", shares, read(sheer.data, "value", np.float32, 1)[verts, 0]) * abs(float(np.linalg.det(matrix[:3, :3]))) ** (1.0 / 3.0)
        paints = [paints_of(material) for material in mesh.materials] or [Paints()]
        for slot in np.unique(slots).tolist():
            here, paint = slots == slot, paints[min(slot, len(paints) - 1)]
            out[here] = paint.colour
            if paint.image is not None:
                layer = mesh.uv_layers.get(paint.uv_map) if paint.uv_map else next((entry for entry in mesh.uv_layers if entry.active_render), None)
                if layer is not None:
                    uv = np.einsum("nk,nkj->nj", shares[here], read(layer.uv, "vector", np.float32, 2)[loops[here]])
                    found = texels(paint.image, uv)
                    out[here] = out[here] if found is None else found
            elif paint.attribute is not None:
                kept = cast(Any, mesh.color_attributes.get(paint.attribute) if paint.attribute else mesh.color_attributes.active_color)
                if kept is not None:
                    values = read(kept.data, "color_srgb", np.float32, 4)[..., :3]
                    out[here] = np.einsum("nk,nkj->nj", shares[here], values[(loops if kept.domain == 'CORNER' else verts)[here]])
    finally:
        evaluated.to_mesh_clear()
    return np.clip(out, 0.0, 1.0), np.maximum(deep, 0.0)


def in_shade(places: Floats, cell: float) -> Floats:
    """How much of the sun each place lacks, 0 to 1, for what stands between: looked up in squares of ``cell`` metres, and soft between them."""
    toward = np.asarray(light_of(bpy.context.scene).comes, dtype=np.float64)
    if toward[2] <= 0.02:
        return np.ones(len(places))
    graph, scene = bpy.context.evaluated_depsgraph_get(), bpy.context.scene
    assert scene is not None
    low = places[:, :2].min(axis=0)
    spots = np.floor((places[:, :2] - low) / cell).astype(np.int64) + 1
    shape = tuple((spots.max(axis=0) + 2).tolist())
    count, high = np.zeros(shape), np.zeros(shape)
    np.add.at(count, (spots[:, 0], spots[:, 1]), 1.0)
    np.add.at(high, (spots[:, 0], spots[:, 1]), places[:, 2])
    dark = np.zeros(shape)
    way = Vector(toward.tolist())
    for i, j in np.argwhere(count > 0.0).tolist():
        place = np.append(low + (np.array((i, j)) - 0.5) * cell, high[i, j] / count[i, j] + 0.4 * cell)
        dark[i, j] = float(scene.ray_cast(graph, Vector(place.tolist()), way)[0])
    # The mean of a square and those beside it, of those that were looked at.
    seen = (count > 0.0).astype(np.float64)
    total, many = dark * seen, seen.copy()
    for axis in (0, 1):
        for values in (total, many):
            values[:] = values + np.roll(values, 1, axis) + np.roll(values, -1, axis)
    return (total / np.maximum(many, 1.0))[spots[:, 0], spots[:, 1]]
