# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What a footpath is made of: the trodden earth, laid on the ground as it lies, and the steps, stepping stones,
footbridges, signposts and cairns on it."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from ..terrain import Heightfield, _bilinear
from ._make import make_mesh, material, set_attribute, shared
from ._routes import STEP, Crossing
from .ground import COLOUR, grain, seasoned
from .rivers import _smoothed
from .roads import Road, _spans
from .seasons import snowed, weather

__all__ = ("Pieces", "bridge", "cairn", "earth", "ford", "looks", "ribbon", "signpost", "steps", "surface", "tint")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]

#: How steep a path is before it has steps, and how high each is, metres.
STEEP, _RISE = 0.42, 0.17
#: The materials of ``Pieces``, by what a piece is of.
_STONE, _WOOD = 0, 1
#: A ribbon's columns across: how far out in half widths and metres more, and how high over the ground.
_ACROSS = ((-1.0, -0.4, -0.12), (-1.0, 0.0, 0.0), (-0.45, 0.0, 0.03), (0.0, 0.0, 0.03), (0.45, 0.0, 0.03),
           (1.0, 0.0, 0.0),
           (1.0, 0.4, -0.12))


def surface(hf: Heightfield, x: Floats, y: Floats) -> Floats:
    """How high the ground is at places as its faces are drawn: the higher of the two ways to cut a cell in two."""
    column = np.clip(x / hf.cell_size + 0.5 * (hf.width - 1), 0.0, hf.width - 1.0)
    row = np.clip(y / hf.cell_size + 0.5 * (hf.height - 1), 0.0, hf.height - 1.0)
    c, r = np.minimum(column.astype(np.int64), hf.width - 2), np.minimum(row.astype(np.int64), hf.height - 2)
    u, v = column - c, row - r
    data = hf.data.astype(np.float64)
    p, q, s, t = data[r, c], data[r, c + 1], data[r + 1, c + 1], data[r + 1, c]  # round the cell
    one = np.where(u >= v, p + u * (q - p) + v * (s - q), p + v * (t - p) + u * (s - t))
    other = np.where(u + v <= 1.0, p + u * (q - p) + v * (t - p), s + (1.0 - u) * (t - s) + (1.0 - v) * (q - s))
    return np.maximum(one, other)


def ribbon(name: str, points: Floats, crossings: Sequence[Crossing], width: float, hf: Heightfield, ways: Sequence[Road],
           rng: np.random.Generator) -> bpy.types.Mesh:
    """
    A path's trodden earth: N x 2 ``points`` along its middle, its edges ragged and under the ground.

    :param ways: The roads and paths it runs into: it goes under them.
    """
    count = len(points)
    ahead = np.gradient(points, axis=0)
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    side = np.column_stack((ahead[:, 1], -ahead[:, 0]))
    table = np.array(_ACROSS)
    # It is wider here and narrower there, each edge for itself.
    ragged = 1.0 + 0.22 * np.stack([_smoothed(rng.uniform(-1.6, 1.6, count), 5) for _ in range(2)])
    out = table[None, :, 0] * np.where(table[None, :, 0] < 0.0, ragged[0][:, None],
                                       ragged[1][:, None]) * 0.5 * width + table[None, :, 1]
    x, y = (points[:, None, k] + side[:, None, k] * out for k in (0, 1))
    over = surface(hf, x, y)
    lift = np.zeros_like(over)
    lift[:, 1:-1] = 0.012
    # No crease of the ground comes through between its vertices.
    for _ in range(2):
        z = over + lift
        for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :-1], np.s_[1:, 1:]),
                     (np.s_[1:, :-1], np.s_[:-1, 1:])):
            short = surface(hf, 0.5 * (x[a] + x[b]), 0.5 * (y[a] + y[b])) + 0.01 - 0.5 * (z[a] + z[b])
            for at in (a, b):
                lift[at] = np.maximum(lift[at], np.minimum(lift[at] + np.maximum(short, 0.0), 0.12))
    lift[:, [0, -1]] = 0.0
    lift[:, [1, -2]] = np.minimum(lift[:, [1, -2]], 0.02)  # no lip at its edges
    z = over + lift + table[None, :, 2]
    z[[0, -1, *(k for each in crossings for k in (each.first, each.last))]] -= 0.1  # nor at its ends
    for way in ways:
        inside = _apart(points, way.course[:, :2]) < 0.5 * way.width
        z[inside] -= 0.14
    index = np.arange(count * len(table)).reshape(count, -1)
    faces = np.stack((index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]), axis=-1)
    kept = np.ones(count - 1, dtype=np.bool_)
    for each in crossings:
        kept[each.first:each.last] = False
    faces = faces[kept].reshape(-1, 4)
    used, faces = np.unique(faces, return_inverse=True)
    uvs = np.stack(np.broadcast_arrays(0.5 + 0.5 * out / (0.5 * width), (np.arange(count) * STEP / width)[:, None]),
                   axis=-1).reshape(-1, 2)
    mesh = make_mesh(name, np.stack((x, y, z), axis=-1).reshape(-1, 3)[used], faces.reshape(-1, 4), uvs=uvs[used])
    # What goes under the ground at its edges does not bend the light on what shows.
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    column = (used % len(table))[ends.reshape(-1, 2)]
    sharp: Any = mesh.attributes.new("sharp_edge", 'BOOLEAN', 'EDGE')
    sharp.data.foreach_set("value", (column[:, 0] == column[:, 1]) & np.isin(column[:, 0], (1, len(table) - 2)))
    return mesh


def _apart(points: Floats, line: Floats) -> Floats:
    """How far each point is from a line's points."""
    out = np.full(len(points), np.inf)
    for first in range(0, len(line), 512):
        out = np.minimum(out, np.linalg.norm(points[:, None] - line[None, first:first + 512], axis=2).min(axis=1))
    return out


def tint(mesh: bpy.types.Mesh, points: Floats, hf: Heightfield, looks_: dict[str, npt.NDArray[np.float32]]) -> None:
    """Give a path, or what stands on it, the colour and the warmth of the ground under it.

    :param points: Its vertices in the ground's own frame.
    :param looks_: The ground's attributes on its grid.
    """
    column = np.clip(points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1), 0.0, hf.width - 1.0)
    row = np.clip(points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1), 0.0, hf.height - 1.0)
    for name, grid in looks_.items():
        if grid.ndim == 3:
            set_attribute(mesh, name, np.column_stack([_bilinear(grid[..., k], column, row)
                                                       for k in range(grid.shape[2])]))
        else:
            set_attribute(mesh, name, _bilinear(grid, column, row))


def earth() -> bpy.types.Material:
    """Trodden earth that goes over into the colour of the ground beside it."""
    found = shared("Footpath")
    if found is not None:
        return found
    made, nodes, shader = material("Footpath", (0.19, 0.145, 0.095), 0.95)
    links = nodes.tree.links
    u = nodes.add("ShaderNodeSeparateXYZ", {"Vector": nodes.add("ShaderNodeTexCoord").outputs["UV"]}).outputs[0]
    place = nodes.place()
    colour = nodes.add("ShaderNodeAttribute", attribute_name=COLOUR)
    factor, height = grain(nodes, place, colour.outputs["Alpha"])
    pebbles, tufts = nodes.noise(place, 9.0, 5.0, Roughness=0.7), nodes.noise(place, 1.7, 5.0, Roughness=0.65)
    now = weather(nodes)
    beside = nodes.vector('SCALE', seasoned(nodes, colour.outputs["Color"], now), scale=factor)
    bare = nodes.mix(nodes.ramp(pebbles, 0.35, 0.68), (0.115, 0.085, 0.055, 1.0), (0.27, 0.215, 0.15, 1.0))
    bare = nodes.mix(0.3, bare, colour.outputs["Color"])  # the earth is of the land it is in
    # 0 in the middle, 1 at the edges, which the grass grows into.
    out = nodes.math('ABSOLUTE', nodes.math('MULTIPLY', nodes.math('SUBTRACT', u, 0.5), 2.0))
    grown = nodes.ramp(nodes.math('ADD', out, nodes.math('MULTIPLY', nodes.math('SUBTRACT', tufts, 0.5), 1.1)), 0.35,
                       0.72)
    shade = nodes.mix(grown, bare, beside)
    # Feet keep the middle half bare of snow.
    lying = nodes.math('MULTIPLY', now["Snow"], nodes.ramp(out, 0.1, 0.8, 0.45, 1.0))
    _ = links.new(snowed(nodes, shade, lying), shader.inputs["Base Color"])
    # The clods of the ground beside it, trodden flat.
    clods = nodes.math('MULTIPLY', nodes.math('SUBTRACT', height, 0.15), nodes.ramp(grown, 0.0, 1.0, 0.3, 1.0))
    rough = nodes.math('ADD', clods, nodes.math('MULTIPLY', pebbles, 0.03))
    _ = links.new(nodes.add("ShaderNodeBump", {"Height": rough, "Distance": 1.0, "Strength": 0.7}).outputs[0],
                  shader.inputs["Normal"])
    shader.inputs["Specular IOR Level"].default_value = 0.25
    return made


def looks() -> tuple[bpy.types.Material, bpy.types.Material]:
    """The stone and the wood of what stands on a path."""
    out: list[bpy.types.Material] = []
    for name, dark, light, scale in (("Path Stone", (0.12, 0.115, 0.105), (0.34, 0.325, 0.295), (3.0, 3.0, 3.0)),
                                     ("Path Wood", (0.07, 0.05, 0.034), (0.23, 0.175, 0.125), (9.0, 9.0, 1.5))):
        look = shared(name)
        if look is None:
            look, nodes, shader = material(name, light, 0.9)
            links = nodes.tree.links
            vein = nodes.noise(nodes.vector('MULTIPLY', nodes.place(), scale), 1.0, 7.0, Roughness=0.66)
            shade = nodes.mix(nodes.ramp(vein, 0.3, 0.72), (*dark, 1.0), (*light, 1.0))
            shade = snowed(nodes, shade, weather(nodes)["Snow"], low=0.6, high=0.85, most=0.8)
            _ = links.new(shade, shader.inputs["Base Color"])
            _ = links.new(nodes.add("ShaderNodeBump", {"Height": vein, "Distance": 0.05, "Strength": 0.6}).outputs[0],
                          shader.inputs["Normal"])
        out.append(look)
    return out[0], out[1]


# -- Stones and timber ----------------------------------------------------------------------------

_BOX = np.array([(x, y, z) for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
_BOX_FACES = np.array(((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)),
                      dtype=np.int64)


def _cobble() -> tuple[Floats, Ints]:
    """A cube with each side in four, its corners drawn in: what every stone is made of."""
    at = [(x, y, z) for z in (-1, 0, 1) for y in (-1, 0, 1) for x in (-1, 0, 1) if x or y or z]
    cube = np.array(at, dtype=np.float64)
    faces: list[list[int]] = []
    for axis in range(3):
        for hand in (-1, 1):
            for i in (-1, 0):
                for j in (-1, 0):
                    corners = [[*pair[:axis], hand, *pair[axis:]]
                               for pair in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
                    face = [at.index((x, y, z)) for x, y, z in corners]
                    a, b, c = cube[face[:3]]
                    faces.append(face if np.cross(b - a, c - b)[axis] * hand > 0.0 else face[::-1])
    return cube / np.linalg.norm(cube, axis=1, keepdims=True) ** 0.75, np.array(faces, dtype=np.int64)


_BALL, _BALL_FACES = _cobble()


@dataclass
class Pieces:
    """Stones and timbers put together into one mesh."""

    points: list[Floats] = field(default_factory=list[Floats])
    faces: list[Ints] = field(default_factory=list[Ints])
    of: list[Ints] = field(default_factory=list[Ints])
    count: int = 0

    def add(self, points: Floats, faces: Ints, of: int) -> None:
        self.points.append(points)
        self.faces.append(faces + self.count)
        self.of.append(np.full(len(faces), of))
        self.count += len(points)

    def box(self, at: Floats, size: Sequence[float], ahead: Floats, of: int = _WOOD, taper: float = 1.0) -> None:
        """A box about ``at``, its length along ``ahead``: ``size`` is its length, width and height. ``taper``: how wide its
        far end is beside the near one."""
        run = ahead / max(float(np.linalg.norm(ahead)), 1e-9)
        side = np.array((-run[1], run[0], 0.0))
        side = side / max(float(np.linalg.norm(side)), 1e-9) if np.abs(side).max() > 1e-6 else np.array((0.0, 1.0, 0.0))
        up = np.cross(run, side)
        corners = _BOX * np.array(size)
        corners[_BOX[:, 0] > 0.0, 1] *= taper
        self.add(at + corners @ np.stack((run, side, up)), _BOX_FACES, of)

    def stone(self, at: Floats, size: Sequence[float], turn: float, rng: np.random.Generator) -> None:
        """A stone about ``at``: ``size`` is its length, width and height."""
        c, s = math.cos(turn), math.sin(turn)
        shape = _BALL * rng.uniform(0.86, 1.12, (len(_BALL), 1)) * 0.5 * np.array(size)
        shape[:, 2] = np.minimum(shape[:, 2], 0.42 * size[2])  # worn flat on top
        self.add(at + shape @ np.array(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0))), _BALL_FACES, _STONE)

    def mesh(self, name: str) -> bpy.types.Mesh:
        points, faces = np.concatenate(self.points), np.concatenate(self.faces)
        uvs = np.column_stack((points[:, 0] + 0.5 * points[:, 2], points[:, 1] + 0.5 * points[:, 2]))
        mesh = make_mesh(name, points, faces, uvs=uvs, smooth=False)
        for look in looks():
            mesh.materials.append(look)
        mesh.polygons.foreach_set("material_index", np.concatenate(self.of).astype(np.int32))
        return mesh


def steps(pieces: Pieces, course: Floats, width: float, hf: Heightfield, off: Mask, rng: np.random.Generator
          ) -> tuple[int, list[tuple[int, int]]]:
    """Stone steps wherever a path is steep. ``off``: the points where there are none. How many there are, and the first and
    the last point of each flight."""
    if len(course) < 5:
        return 0, []
    flights: list[tuple[int, int]] = []
    rise = np.gradient(_smoothed(course[:, 2], 3)) / STEP
    count = 0
    for first, last in _spans((np.abs(_smoothed(rise, 5)) > STEEP) & ~off):
        if (last - first) * STEP < 1.5:
            continue
        flights.append((first, last))
        run = course[first:last + 1]
        if run[-1, 2] < run[0, 2]:
            run = run[::-1]
        up = np.maximum.accumulate(run[:, 2])
        for level in np.arange(up[0] + _RISE, up[-1], _RISE):
            k = min(int(np.searchsorted(up, level)), len(run) - 1)
            back = max(k - 1, 0)
            share = (level - up[back]) / max(up[k] - up[back], 1e-6) if k else 0.0
            at = run[back] + share * (run[k] - run[back])
            ahead = run[min(k + 1, len(run) - 1)] - run[max(back - 1, 0)]
            flat = np.array((ahead[0], ahead[1], 0.0))
            grade = max(abs(float(ahead[2])) / max(float(np.linalg.norm(flat)), 1e-6), 0.1)
            deep = min(max(_RISE / grade + 0.1, 0.3), 0.6)
            flat = flat / max(float(np.linalg.norm(flat)), 1e-9)
            bend = float(rng.normal(0.0, 0.05))
            flat = np.array((flat[0] - bend * flat[1], flat[1] + bend * flat[0], 0.0))
            # Its back is let into the slope. As wide as there is ground for on either side, and down into it.
            side = np.array((-flat[1], flat[0]))
            out = np.linspace(-0.5, 0.5, 9) * width * float(rng.uniform(0.86, 1.04))
            under = surface(hf, at[0] + side[0] * out, at[1] + side[1] * out)
            fit = np.flatnonzero((under > level - 0.55) & (under < level + 0.25))
            left, right = (float(out[fit[0]]), float(out[fit[-1]])) if len(fit) > 2 else (-0.25, 0.25)
            high = float(np.clip(level - under[fit].min(initial=level - 0.2), 0.12, 0.55)) + 0.1 + _RISE
            middle = at[:2] + side * 0.5 * (left + right)
            pieces.box(np.array((middle[0], middle[1], level + 0.95 * _RISE - 0.5 * high)) + flat * (0.5 * deep - 0.08),
                       (deep, right - left, high), flat, _STONE, float(rng.uniform(0.9, 1.08)))
            count += 1
    return count, flights


def ford(pieces: Pieces, points: Floats, crossing: Crossing, hf: Heightfield, rng: np.random.Generator) -> None:
    """Stepping stones through shallow water."""
    a, b = points[crossing.first], points[crossing.last]
    long = float(np.linalg.norm(b - a))
    count = max(2, round(long / 0.72))
    ahead = (b - a) / max(long, 1e-9)
    side = np.array((-ahead[1], ahead[0]))
    turn = math.atan2(float(ahead[1]), float(ahead[0]))
    for k in range(count + 1):
        at = a + (b - a) * k / count + side * float(rng.uniform(-0.13, 0.13))
        bed = float(surface(hf, at[0:1], at[1:2])[0])
        top = max(crossing.level + float(rng.uniform(0.07, 0.13)), bed + 0.04)
        high = top - bed + 0.2
        size = float(rng.uniform(0.5, 0.68))
        pieces.stone(np.array((at[0], at[1], top - 0.42 * high)), (size, size * float(rng.uniform(0.8, 1.1)), high),
                     turn + float(rng.uniform(-0.6, 0.6)), rng)


def bridge(pieces: Pieces, points: Floats, crossing: Crossing, width: float, hf: Heightfield) -> None:
    """A footbridge of two logs with planks on them, and a rail; higher in the middle, clear of the water."""
    a, b = points[crossing.first], points[crossing.last]
    long = float(np.linalg.norm(b - a))
    ends = surface(hf, np.array((a[0], b[0])), np.array((a[1], b[1])))
    count = max(4, round(long / 1.4))
    t = np.linspace(0.0, 1.0, count + 1)
    bow = 4.0 * t * (1.0 - t)
    line = ends[0] + (ends[1] - ends[0]) * t
    inner = (t > 0.2) & (t < 0.8)
    arch = max(0.02 * long, float(((crossing.level + 0.5 - line[inner]) / bow[inner]).max(initial=0.0)))
    course = np.column_stack((a + (b - a) * t[:, None], line + arch * bow + 0.09))
    ahead = np.append(b - a, 0.0) / max(long, 1e-9)
    side = np.array((-ahead[1], ahead[0], 0.0))
    wide = max(1.1, 0.95 * width)

    def beam(offset: float, up: float, thick: float) -> None:
        line_ = course + side * offset + np.array((0.0, 0.0, up))
        for p, q in pairwise(line_):
            pieces.box(0.5 * (p + q), (float(np.linalg.norm(q - p)) + 0.02, thick, thick), q - p)

    for hand in (-1.0, 1.0):
        beam(hand * 0.36 * wide, -0.16, 0.22)
    planks = max(4, round(long / 0.21))
    along = (np.arange(planks) + 0.5) / planks
    for share in along:
        k = min(int(share * count), count - 1)
        at = course[k] + (course[k + 1] - course[k]) * (share * count - k)
        pieces.box(at + np.array((0.0, 0.0, -0.025)), (0.18, wide, 0.05), course[k + 1] - course[k])
    deep = course[:, 2] - surface(hf, course[:, 0], course[:, 1])
    for hand in (-1.0, 1.0) if max(float(deep.max()), arch) > 1.2 or long > 9.0 else (1.0,):
        off = hand * (0.5 * wide - 0.05)
        for at in course:
            pieces.box(at + side * off + np.array((0.0, 0.0, 0.38)), (1.1, 0.09, 0.09), np.array((0.0, 0.0, 1.0)))
        beam(off, 0.93, 0.08)
        beam(off, 0.5, 0.06)


def signpost(pieces: Pieces, at: Floats, ahead: Floats, rng: np.random.Generator) -> None:
    """A post with a board that points along ``ahead`` (a unit x, y)."""
    up, run = np.array((0.0, 0.0, 1.0)), np.array((ahead[0], ahead[1], float(rng.uniform(-0.06, 0.06))))
    pieces.box(at + 0.8 * up, (2.2, 0.11, 0.11), up)
    pieces.box(at + 1.62 * up + 0.24 * run, (0.72, 0.035, 0.19), run)
    pieces.box(at + 1.62 * up + 0.665 * run, (0.13, 0.035, 0.19), run)
    tip = _BOX * np.array((0.16, 0.035, 0.19))
    tip[_BOX[:, 0] > 0.0, 2] *= 0.05
    side = np.array((-ahead[1], ahead[0], 0.0))
    pieces.add(at + 1.62 * up + 0.81 * run + tip @ np.stack((run, side, up)), _BOX_FACES, _WOOD)


def cairn(pieces: Pieces, at: Floats, hf: Heightfield, rng: np.random.Generator) -> None:
    """A heap of stones, as walkers leave on a summit."""
    for ring, (count, out, up) in enumerate(((9, 0.62, 0.0), (7, 0.4, 0.24), (4, 0.22, 0.48), (1, 0.0, 0.7))):
        first = float(rng.uniform(0.0, 2.0 * math.pi))
        for k in range(count):
            turn = first + 2.0 * math.pi * k / count
            x, y = at[0] + out * math.cos(turn), at[1] + out * math.sin(turn)
            foot = float(surface(hf, np.array((x,)), np.array((y,)))[0]) if ring == 0 else float(at[2])
            size = float(rng.uniform(0.34, 0.5)) * (1.0 - 0.1 * ring)
            pieces.stone(np.array((x, y, foot + up + 0.1)), (size * 1.2, size, 0.32),
                         turn + float(rng.uniform(-0.5, 0.5)), rng)
