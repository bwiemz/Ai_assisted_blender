# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Rivers on a terrain heightfield (``agent.terrain``): the course traced up the field's flow mask
from where the most water gathers, a water surface strip along it (v along the flow) that never
rises downstream, and the textures a stylized water shader reads, one texel per height sample
(as ``terrain.export_masks`` writes masks): a flow map and a shoreline mask for foam.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ._numbers import number, shown
from ._staged import move_in
from .checkpoint import RolledBack, transaction
from .parts import check_name, stamp
from .terrain import Heightfield, flow_map, masks
from .texture._png import write_png

__all__ = (
    "RECORD",
    "river",
)

#: The object record ``river`` leaves: {"width", "depth", "threshold", "flow", "shore", "course"}.
RECORD = "agent_river"
_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

Floats = npt.NDArray[np.float64]


def _text(value: object, arg: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{arg} must be a non-empty string, not {shown(value)}")
    return value


def _receivers(heights: npt.NDArray[np.float32], cell: float) -> npt.NDArray[np.int64]:
    """Each cell's way downstream (flat index): its steepest-descent neighbour; for a pit (no
    lower neighbour), the lowest neighbour not draining into it, where water filling the pit
    spills; -1 on the field's rim, where water leaves the map."""
    rows, columns = heights.shape
    data = heights.astype(np.float64)
    padded = np.pad(data, 1, mode="constant", constant_values=np.inf)
    best = np.zeros((rows, columns))
    receiver = np.full((rows, columns), -1, dtype=np.int64)
    index = np.arange(rows * columns, dtype=np.int64).reshape(rows, columns)
    for dy, dx in _NEIGHBOURS:
        drop = (data - padded[1 + dy:1 + dy + rows, 1 + dx:1 + dx + columns]) / (cell * math.hypot(dx, dy))
        steeper = drop > best
        best = np.where(steeper, drop, best)
        receiver = np.where(steeper, index + dy * columns + dx, receiver)
    receiver[[0, -1], :] = -1
    receiver[:, [0, -1]] = -1
    flat = receiver.ravel()
    interior = index[1:-1, 1:-1].ravel()  # once: a plateau makes every one of its cells a pit
    for here in interior[flat[interior] < 0].tolist():
        row, column = divmod(here, columns)
        spill = min(((float(data[row + dy, column + dx]), (row + dy) * columns + column + dx)
                     for dy, dx in _NEIGHBOURS if flat[(row + dy) * columns + column + dx] != here), default=None)
        if spill is not None:
            flat[here] = spill[1]
    return receiver


def _trace(flow: npt.NDArray[np.float32], heights: npt.NDArray[np.float32], cell: float,
           threshold: float) -> list[tuple[int, int]]:
    """The main stream's cells, source first: from the cell where the most water gathers, up its
    longest branch: each step to the neighbour in the mask whose way downstream
    (``_receivers``) is the cell and from which the longest run of such ways leads up."""
    mask = flow >= threshold
    if not mask.any():
        raise ValueError(f"no river: no cell's flow (masks) reaches threshold {threshold:g}")
    rows, columns = flow.shape
    receiver = _receivers(heights, cell).ravel()
    inside = mask.ravel()
    cells = np.flatnonzero(inside)
    # The longest run of ways up from each cell, sources first (in-degrees within the mask).
    down = receiver[cells]
    feeding = (down >= 0) & inside[np.maximum(down, 0)]
    waiting = np.bincount(down[feeding], minlength=rows * columns)
    longest = np.zeros(rows * columns, dtype=np.int64)
    ready = [c for c in cells.tolist() if waiting[c] == 0]
    while ready:
        here = ready.pop()
        below = int(receiver[here])
        if below < 0 or not inside[below]:
            continue
        longest[below] = max(longest[below], longest[here] + 1)
        waiting[below] -= 1
        if waiting[below] == 0:
            ready.append(below)
    outlet = int(np.argmax(np.where(inside, flow.ravel(), -np.inf)))
    path = [outlet]
    seen = {outlet}
    while True:
        row, column = divmod(path[-1], columns)
        best: int | None = None
        for dy, dx in _NEIGHBOURS:
            r, c = row + dy, column + dx
            if not (0 <= r < rows and 0 <= c < columns):
                continue
            other = r * columns + c
            if not inside[other] or receiver[other] != path[-1] or other in seen:
                continue
            if best is None or (longest[other], flow.flat[other]) > (longest[best], flow.flat[best]):
                best = other
        if best is None:
            break
        path.append(best)
        seen.add(best)
    path.reverse()
    found = [divmod(cell_index, columns) for cell_index in path]
    if len(found) < 3 or float(heights[found[0]]) <= float(heights[found[-1]]):
        raise ValueError(f"no river: the flow mask above threshold {threshold:g} gives no course falling over 3 "
                         "cells or more (a lower threshold, or a field with valleys)")
    return found


def _bilinear(field: npt.NDArray[np.float32], column: Floats, row: Floats) -> Floats:
    height, width = field.shape
    c = np.clip(column, 0.0, width - 1.0)
    r = np.clip(row, 0.0, height - 1.0)
    c0 = np.minimum(np.floor(c).astype(np.int64), width - 2)
    r0 = np.minimum(np.floor(r).astype(np.int64), height - 2)
    fc, fr = c - c0, r - r0
    data = field.astype(np.float64)
    return ((data[r0, c0] * (1.0 - fc) + data[r0, c0 + 1] * fc) * (1.0 - fr)
            + (data[r0 + 1, c0] * (1.0 - fc) + data[r0 + 1, c0 + 1] * fc) * fr)


def _course(hf: Heightfield, cells: list[tuple[int, int]], width: float) -> Floats:
    """The traced cells as a smooth polyline in world x, y: averaged over about a river's width,
    then resampled every quarter width (or cell)."""
    half_w, half_h = 0.5 * (hf.width - 1), 0.5 * (hf.height - 1)
    points = np.array([((c - half_w) * hf.cell_size, (r - half_h) * hf.cell_size) for r, c in cells])
    window = max(3, round(width / hf.cell_size) | 1)
    if len(points) > window:
        pad = window // 2
        padded = np.vstack((np.repeat(points[:1], pad, axis=0), points, np.repeat(points[-1:], pad, axis=0)))
        kernel = np.ones(window) / window
        points = np.column_stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(2)])
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    step = max(hf.cell_size, 0.25 * width)
    count = max(2, math.ceil(lengths[-1] / step) + 1)
    at = np.linspace(0.0, lengths[-1], count)
    return np.column_stack([np.interp(at, lengths, points[:, k]) for k in range(2)])


def _bed(hf: Heightfield, course: Floats, width: float) -> Floats:
    """The river bed along the course: the lowest ground across the river at each point, never
    rising downstream, averaged over about a width (an average of a falling run still falls)."""
    across = _tangents(course) @ np.array(((0.0, 1.0), (-1.0, 0.0)))
    offsets = np.linspace(-0.5, 0.5, 7) * width
    samples = course[:, None, :] + offsets[None, :, None] * across[:, None, :]
    half_w, half_h = 0.5 * (hf.width - 1), 0.5 * (hf.height - 1)
    ground = _bilinear(hf.data, samples[..., 0] / hf.cell_size + half_w,
                       samples[..., 1] / hf.cell_size + half_h).min(axis=1)
    bed = np.minimum.accumulate(ground)
    spacing = float(np.linalg.norm(course[-1] - course[0])) / max(len(course) - 1, 1)
    window = max(1, round(width / max(spacing, 1e-9)) | 1)
    if window > 1 and len(bed) > 1:
        pad = window // 2
        padded = np.concatenate((np.repeat(bed[:1], pad), bed, np.repeat(bed[-1:], pad)))
        bed = np.convolve(padded, np.ones(window) / window, mode="valid")
    return bed


def _tangents(points: Floats) -> Floats:
    ahead = np.gradient(points, axis=0)
    return ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-12)


def _textures(hf: Heightfield, course: Floats, width: float) -> tuple[Floats, Floats]:
    """Per height sample (bottom row first): the flow map's RGB (x, y as 0.5 + 0.5 v, blue 0) and
    the shoreline mask (distance from the course over half the width, 0 to 1)."""
    rows, columns = hf.height, hf.width
    half = 0.5 * width
    distance = np.full((rows, columns), np.inf)
    along = np.zeros((rows, columns, 2))
    x0, y0 = -0.5 * (columns - 1) * hf.cell_size, -0.5 * (rows - 1) * hf.cell_size
    margin = half + 2.0 * hf.cell_size
    for start, end in pairwise(course):
        segment = end - start
        length2 = float(segment @ segment)
        if length2 <= 0.0:
            continue
        low, high = np.minimum(start, end) - margin, np.maximum(start, end) + margin
        c0 = max(0, math.floor((low[0] - x0) / hf.cell_size))
        c1 = min(columns - 1, math.ceil((high[0] - x0) / hf.cell_size))
        r0 = max(0, math.floor((low[1] - y0) / hf.cell_size))
        r1 = min(rows - 1, math.ceil((high[1] - y0) / hf.cell_size))
        if c0 > c1 or r0 > r1:
            continue
        xs = x0 + np.arange(c0, c1 + 1) * hf.cell_size
        ys = y0 + np.arange(r0, r1 + 1) * hf.cell_size
        px, py = np.meshgrid(xs - start[0], ys - start[1])
        t = np.clip((px * segment[0] + py * segment[1]) / length2, 0.0, 1.0)
        d = np.hypot(px - t * segment[0], py - t * segment[1])
        window = distance[r0:r1 + 1, c0:c1 + 1]
        closer = d < window
        window[closer] = d[closer]
        along[r0:r1 + 1, c0:c1 + 1][closer] = segment / math.sqrt(length2)
    shore = np.clip(distance / half, 0.0, 1.0)
    flow = flow_map(hf).astype(np.float64)
    inside = np.clip((half + hf.cell_size - distance) / hf.cell_size, 0.0, 1.0)[..., None]
    mixed = along * inside + flow * (1.0 - inside)
    mixed /= np.maximum(np.linalg.norm(mixed, axis=2, keepdims=True), 1e-12)
    rgb = np.concatenate((0.5 + 0.5 * mixed, np.zeros((rows, columns, 1))), axis=2)
    return rgb, shore


def _strip(course: Floats, surface: Floats, width: float, label: str) -> bpy.types.Mesh:
    """The water surface: a vertex each side of every course point (left first, looking
    downstream), quads facing up, UVs u 0 (left bank) to 1, v the distance along over the width."""
    normal = _tangents(course) @ np.array(((0.0, 1.0), (-1.0, 0.0)))  # each tangent turned left
    left = course + normal * (0.5 * width)
    right = course - normal * (0.5 * width)
    verts = np.empty((len(course) * 2, 3))
    verts[0::2, :2], verts[1::2, :2] = left, right
    verts[0::2, 2] = verts[1::2, 2] = surface
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(course) - 1)]
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(verts.tolist(), [], faces)
    distance = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(course, axis=0), axis=1)))) / width
    layer = mesh.uv_layers.new(name="UVMap")
    assert layer is not None
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    uv = np.column_stack(((corner_verts % 2).astype(np.float64), distance[corner_verts // 2]))
    layer.uv.foreach_set("vector", uv.astype(np.float32).ravel())
    mesh.update()
    return mesh


def river(hf: Heightfield, *, threshold: float = 0.6, width: float = 6.0, depth: float = 0.5,
          name: str = "River", out_dir: str | None = None, part: str = "water",
          ) -> tuple[bpy.types.Object, dict[str, str]]:
    """
    A river on ``hf``: its course, a water surface along it, and its textures.

    - **Course.** From the cell where the most water gathers (``terrain.masks``' flow, at
      ``threshold`` or above), up its longest branch: a cell's way downstream is its steepest
      descent (a pit spills over its lowest neighbour), and each step goes up to the neighbour in
      the mask from which the longest run of such ways leads. Averaged over about the river's
      width and resampled every quarter width (or cell, if longer).
    - **Surface.** A strip ``width`` across, centred on the course: a vertex each side of every
      course point, quads facing up, UVs (``UVMap``) u from 0 at the left bank (looking
      downstream) to 1 at the right, v the distance downstream over the width. Its height is the
      bed's (the lowest ground across the river, never rising downstream, averaged over about a
      width) plus ``depth``: the banks rise through it.
    - **Textures**, one texel per height sample, rows south to north (north at the top of the
      PNG), 8-bit: ``<object name>_flow.png``, the flow map (red and green 0.5 + 0.5 times the
      flow's x and y: along the course in the river, ``terrain.flow_map`` outside; blue 0) and
      ``<object name>_shore.png``, the shoreline mask (the distance from the course over half the
      width: 0 at the centre, 1 at the banks and beyond), for foam.

    :param threshold: The flow mask's level the course keeps to, 0 to 1.
    :param width: The river's breadth in metres, over 0.
    :param depth: The water's depth over the ground along the course, metres, 0 or more.
    :param name: The object's and mesh's name; Blender adds ``.001`` and so on when taken.
    :param out_dir: The textures' folder (made if missing); default Blender's temporary folder.
        Files of their names there are replaced, both or neither: when one cannot be moved in,
        the other is taken out again and the file it replaced put back.
    :param part: The part (``agent.parts``) every face is in.
    :return: The new object in the active collection (``obj["agent_river"]`` = {"width",
        "depth", "threshold", "flow", "shore", "course": [x, y, z] per point}) and {"flow":
        path, "shore": path}.
    :raises TypeError: If ``hf`` is not a ``terrain.Heightfield``, or a setting is not a number.
    :raises ValueError: For settings out of range, an empty name or out_dir, a part name that is
        not one, or no river (no course falling over 3 cells or more).
    :raises IsADirectoryError: For a folder in ``out_dir`` named as a texture. Nothing is made then,
        nor when writing the textures fails.
    """
    if not isinstance(cast(object, hf), Heightfield):
        raise TypeError(f"hf must be a Heightfield, not {shown(hf)}")
    own_part = check_name(part)
    level = number(threshold, "threshold", low=0.0, high=1.0)
    across = number(width, "width", low=0.0, above=True)
    deep = number(depth, "depth", low=0.0)
    label = _text(name, "name")
    folder = Path(bpy.path.abspath(_text(out_dir, "out_dir"))) if out_dir is not None else Path(bpy.app.tempdir)
    cells = _trace(masks(hf)["flow"], hf.data, hf.cell_size, level)
    course = _course(hf, cells, across)
    surface = _bed(hf, course, across) + deep
    rgb, shore = _textures(hf, course, across)
    made: Path | None = None  # the outermost folder this call makes
    for candidate in (folder, *folder.parents):
        if candidate.exists():
            break
        made = candidate
    staging: Path | None = None
    obj: bpy.types.Object | None = None
    files: dict[str, Path] = {}
    try:
        with transaction():
            mesh = _strip(course, surface, across, label)
            obj = bpy.data.objects.new(label, mesh)
            bpy.context.collection.objects.link(obj)
            _ = stamp(obj, own_part)
            stem = bpy.path.clean_name(obj.name)
            folder.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".agent_river_", dir=folder))
            files = {"flow": folder / f"{stem}_flow.png", "shore": folder / f"{stem}_shore.png"}
            _ = write_png(staging / files["flow"].name, rgb, bit_depth=8)
            _ = write_png(staging / files["shore"].name, shore, bit_depth=8)
            record: dict[str, Any] = {"width": across, "depth": deep, "threshold": level,
                                      "flow": str(files["flow"]), "shore": str(files["shore"]),
                                      "course": [[float(x), float(y), float(z)] for (x, y), z in zip(course, surface,
                                                                                                    strict=True)]}
            obj[RECORD] = record
            move_in(staging, folder)  # both or neither: a texture replaced is put back if a move fails
    except RolledBack as rolled:
        if made is not None:
            shutil.rmtree(made, ignore_errors=True)
        raise rolled.original from None
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
    assert obj is not None
    return obj, {key: str(path) for key, path in files.items()}
