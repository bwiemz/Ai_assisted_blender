# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Steps of ``agent.hand.do`` that dress a form: a band that goes round it as it is there, and cloth that hangs in folds."""

from __future__ import annotations

__all__ = ("band", "cloth", "evenly", "softened", "spans", "swept", "walked")

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from .._strokes import inside
from ..snapshot import SKIP_ATTRIBUTE
from ._eyes import place_at
from ._faces import surface
from ._make import (
    Build,
    depth_of,
    faced_out,
    new_object,
    section_of,
    soften,
    told_of,
    with_nearer,
)
from ._work import Work, path_arg, smoothed, symmetry

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


# -- Round a form ---------------------------------------------------------------------------------


@dataclass
class _Ring:
    """Where a form is cut by a line drawn across it."""

    places: Floats
    normals: Floats
    closed: bool
    #: Along the line, and away from the viewer, in pixels.
    flat: Floats


def _outer(obj: bpy.types.Object) -> tuple[Floats, Ints, Floats]:
    """An object as it is drawn: its vertices in the world, its triangles and their corners' normals."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    if mesh is None:
        raise ValueError(f"on: {obj.name!r} has no surface to go round")
    try:
        mesh.calc_loop_triangles()
        count, corners = len(mesh.vertices), 3 * len(mesh.loop_triangles)
        co, verts, loops = np.empty(3 * count, dtype=np.float32), np.empty(corners, dtype=np.int32), np.empty(corners, dtype=np.int32)
        normals = np.empty(3 * len(mesh.corner_normals), dtype=np.float32)
        mesh.vertices.foreach_get("co", cast(Any, co))
        mesh.loop_triangles.foreach_get("vertices", cast(Any, verts))
        mesh.loop_triangles.foreach_get("loops", cast(Any, loops))
        mesh.corner_normals.foreach_get("vector", cast(Any, normals))
        kept = np.ones(corners // 3, dtype=np.bool_)
        extra = cast(Any, mesh.attributes.get(SKIP_ATTRIBUTE))
        if extra is not None and extra.domain == 'POINT':  # a toon outline
            left = np.empty(count, dtype=np.bool_)
            extra.data.foreach_get("value", left)
            kept = ~left[verts.reshape(-1, 3)].any(axis=1)
    finally:
        evaluated.to_mesh_clear()
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    turned = normals.reshape(-1, 3)[loops].astype(np.float64) @ np.linalg.pinv(matrix[:3, :3])
    turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
    return (co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3], verts.reshape(-1, 3)[kept].astype(np.int64),
            turned.reshape(-1, 3, 3)[kept])


def walked(links: dict[int, list[int]]) -> list[tuple[list[int], bool]]:
    """The chains that links between points make, and whether each comes back to its start."""
    left = set(links)
    out: list[tuple[list[int], bool]] = []
    for start in sorted(links, key=lambda node: len(links[node]) != 1):  # open ones from their ends
        if start not in left:
            continue
        chain = [start]
        left.discard(start)
        while True:
            onward = next((node for node in links[chain[-1]] if node in left), None)
            if onward is None:
                break
            chain.append(onward)
            left.discard(onward)
        out.append((chain, len(chain) > 2 and chain[0] in links[chain[-1]]))
    return out


def _rings(work: Work, obj: bpy.types.Object, line: Floats) -> tuple[list[_Ring], tuple[Floats, Floats, Floats]]:
    """Where a line drawn across a thing cuts it, straight through to its back; and the line as (along it, off it) with the
    ways those run in the picture."""
    world, triangles, normals = _outer(obj)
    along = line[-1] - line[0]
    length = float(np.linalg.norm(along))
    if length < 2.0:
        raise ValueError("path must run across the thing, from one side of it to the other")
    along = along / length
    off = np.array((-along[1], along[0]))
    laid = np.column_stack([(line - line[0]) @ along, (line - line[0]) @ off])
    if (np.diff(laid[:, 0]) <= 0.0).any():
        raise ValueError("path must run across the thing without turning back")
    pixels = np.nan_to_num(work.view.project(world)[0], nan=1e9)
    u, w = (pixels - line[0]) @ along, (pixels - line[0]) @ off
    height = w - np.interp(u, laid[:, 0], laid[:, 1])
    height = np.where(np.abs(height) < 1e-7, 1e-7, height)
    above = height[triangles] > 0.0
    cut = np.flatnonzero(above.any(axis=1) & ~above.all(axis=1))
    if not len(cut):
        raise ValueError(f"path: the line does not run across {obj.name!r}")
    # In each cut triangle one corner is alone on its side: the cut runs through the two edges at it.
    side = above[cut]
    lone = np.where(side.sum(axis=1) == 1, side.argmax(axis=1), (~side).argmax(axis=1))
    row = np.arange(len(cut))
    ends: list[tuple[Ints, Floats, Floats]] = []
    for way in (1, 2):
        a, b = triangles[cut, lone], triangles[cut, (lone + way) % 3]
        t = (height[a] / (height[a] - height[b]))[:, None]
        key = np.minimum(a, b) * len(world) + np.maximum(a, b)
        corner = normals[cut][row, lone] * (1.0 - t) + normals[cut][row, (lone + way) % 3] * t
        ends.append((key, world[a] * (1.0 - t) + world[b] * t, corner))
    keys, index = np.unique(np.concatenate([ends[0][0], ends[1][0]]), return_inverse=True)
    places, faced = np.zeros((len(keys), 3)), np.zeros((len(keys), 3))
    places[index] = np.concatenate([ends[0][1], ends[1][1]])
    np.add.at(faced, index, np.concatenate([ends[0][2], ends[1][2]]))
    faced /= np.maximum(np.linalg.norm(faced, axis=1, keepdims=True), 1e-12)
    links: dict[int, list[int]] = {}
    for one, other in zip(index[:len(cut)].tolist(), index[len(cut):].tolist(), strict=True):
        if one != other:
            links.setdefault(one, []).append(other)
            links.setdefault(other, []).append(one)
    seen, far = work.view.project(places)
    size = work.view.pixel_size(float(np.median(far)))
    flat = np.column_stack([(seen - line[0]) @ along, far / size])
    found = [_Ring(places[chain], faced[chain], closed, flat[chain]) for chain, closed in walked(links) if len(chain) > 2]
    return _under_line(obj, found, length), (laid, along, off)


def _under_line(obj: bpy.types.Object, found: list[_Ring], length: float) -> list[_Ring]:
    """The cuts that a line of this length was drawn across: not the other leg's, and not a lining's."""
    def share(ring: _Ring) -> float:
        low, high = float(ring.flat[:, 0].min()), float(ring.flat[:, 0].max())
        return (min(high, length) - max(low, 0.0)) / max(high - low, 1e-9)

    under = [ring for ring in found if share(ring) >= 0.6]
    if not under:
        best = max(found, key=share, default=None)
        if best is None or share(best) <= 0.0:
            raise ValueError(f"path: the line does not run across {obj.name!r}")
        under = [best]
    wide = max(float(np.ptp(ring.flat, axis=0).max()) for ring in under)
    under = [ring for ring in under if float(np.ptp(ring.flat, axis=0).max()) >= 0.15 * wide]
    return [ring for ring in under if not any(
        other is not ring and other.closed and np.ptp(other.flat, axis=0).max() > np.ptp(ring.flat, axis=0).max()
        and inside(ring.flat, other.flat).mean() > 0.9 for other in under)]


def _hull(points: Floats) -> Floats:
    """The corners of the tight line round points, in order."""
    ordered = sorted({(float(x), float(y)) for x, y in points})
    halves: list[list[tuple[float, float]]] = []
    for way in (ordered, ordered[::-1]):
        half: list[tuple[float, float]] = []
        for x, y in way:
            while len(half) > 1 and (half[-1][0] - half[-2][0]) * (y - half[-2][1]) <= (half[-1][1] - half[-2][1]) * (x - half[-2][0]):
                _ = half.pop()
            half.append((x, y))
        halves.append(half[:-1])
    return np.array(halves[0] + halves[1])


def evenly(points: Floats, *others: Floats, closed: bool, step: float) -> list[Floats]:
    """Points along a chain a ``step`` apart, and what goes with them."""
    if closed:
        points, others = np.concatenate([points, points[:1]]), tuple(np.concatenate([entry, entry[:1]]) for entry in others)
    far = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    many = min(max(math.ceil(far[-1] / max(step, 1e-12)), 24), 240)
    at = np.linspace(0.0, far[-1], many, endpoint=not closed)
    return [np.column_stack([np.interp(at, far, entry[:, k]) for k in range(entry.shape[1])]) for entry in (points, *others)]


def softened(values: Floats, wide: float, *, closed: bool) -> Floats:
    """Values along a chain, each the mean of those within ``wide`` places of it, the near ones counting more."""
    reach = max(int(2.0 * wide), 1)
    shares = np.exp(-0.5 * (np.arange(-reach, reach + 1) / max(wide, 0.3)) ** 2)
    index = np.arange(len(values))[:, None] + np.arange(-reach, reach + 1)
    index = index % len(values) if closed else np.clip(index, 0, len(values) - 1)
    return np.einsum("nkj,k->nj", values[index], shares / shares.sum())


def band(work: Work, *, path: object, width: float = 14, thick: float | None = None, section: str = "FLAT", flare: float = 0.0,
         lift: float = 0.0, taut: bool = False, on: str | None = None, name: str = "Band", colour: object = None,
         mirror: object = None) -> dict[str, Any]:
    """A band right round a thing where a line is drawn across it: belts, cuffs, hems, collars, hoops."""
    kind = section.upper() if isinstance(cast(object, section), str) else ""
    if kind not in {"FLAT", "ROUND", "BLADE"}:
        raise ValueError(f"section must be FLAT (a strap), ROUND (a cord) or BLADE (sharp at both rims), not {shown(section)}")
    points = path_arg(path, "path", least=2)
    wide = number(width, "width", low=0.5, high=4000.0)
    deep = {"FLAT": 0.3, "ROUND": 1.0, "BLADE": 0.4}[kind] * wide if thick is None else number(thick, "thick", low=0.1, high=4000.0)
    out, up_by = number(lift, "lift", low=-1e4, high=1e4), number(flare, "flare", low=-1e4, high=1e4)
    obj = work.target(points, on, edit=False)
    line = smoothed(points)
    rings, (laid, along, off) = _rings(work, obj, line)
    work.marks.append(line)
    steep = abs(along[1]) > abs(along[0])  # a line drawn up and down has a right rim in place of an upper one
    turn = work.view.view_to_world[:3, :3]
    upper = turn[:, 0] if steep else turn[:, 1]
    sides = 12 if kind == "ROUND" else 16
    profile, _closed = section_of(kind, sides)
    build = Build()
    centre = np.concatenate([ring.places for ring in rings])
    size = work.view.pixel_size(float(np.median(work.view.project(centre)[1])))
    for count, ring in enumerate(rings):
        around = float(np.linalg.norm(np.diff(ring.places, axis=0), axis=1).sum())
        step = min(max(0.35 * wide * size, around / 240.0), around / 40.0)
        if taut and ring.closed:
            flat = evenly(_hull(ring.flat), closed=True, step=step / size)[0]
            spots = line[0] + flat[:, :1] * along + np.interp(flat[:, 0], laid[:, 0], laid[:, 1])[:, None] * off
            places = place_at(work.view, spots, flat[:, 1] * size)
            outward = softened(places - places.mean(axis=0), 1.0, closed=True)
        else:
            places, outward = evenly(ring.places, ring.normals, closed=ring.closed, step=step)
            outward = softened(outward, max(0.3 * wide * size / step, 0.5), closed=ring.closed)
        ahead = np.roll(places, -1, axis=0) - np.roll(places, 1, axis=0) if ring.closed else np.gradient(places, axis=0)
        ahead = softened(ahead, 0.7, closed=ring.closed)
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-12)
        if taut and ring.closed:  # square to the band and to the way the thing is cut
            across = np.cross(ahead, outward).mean(axis=0)
            outward = np.cross(np.broadcast_to(across, ahead.shape), ahead)
        outward = outward - np.einsum("nk,nk->n", outward, ahead)[:, None] * ahead
        outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-12)
        rim = np.cross(outward, ahead)
        rim *= 1.0 if float((rim @ upper).sum()) >= 0.0 else -1.0
        middle = places + outward * (size * (out + 0.35 * deep))
        x, y = 0.5 * wide * profile[:, 0], 0.5 * deep * profile[:, 1]
        y = y + abs(up_by) * 0.5 * (1.0 + math.copysign(1.0, up_by) * profile[:, 0])
        swept(build, middle, size * x[:, None, None] * rim + size * y[:, None, None] * outward, ring.closed, (count, len(rings)))
    axes = work.mirror if mirror is None else symmetry(mirror)
    axes = "".join(axis for axis in axes if not spans(centre[:, "XYZ".index(axis)]))
    made = new_object(work, build, name, colour=colour, axes=axes)
    faced_out(made)
    soften(made, 40.0)
    return {**told_of(work, made), "round": obj.name}


def swept(build: Build, middle: Floats, off: Floats, closed: bool, part: tuple[int, int]) -> None:
    """A strap along a line: ``off``, for each point round its section, how far that is off each place of the line. ``part``: which
    of how many it is, for its place in the UV map."""
    sides, count = off.shape[:2]
    table = np.arange(count * sides).reshape(count, sides) + build.add((middle + off).transpose(1, 0, 2))
    table = np.column_stack([table, table[:, 0]])
    if closed:
        table = np.concatenate([table, table[:1]])
    low, high = part[0] / part[1], (part[0] + 1) / part[1]
    build.grid(table.T, (0.02, 0.02 + 0.8 * low, 0.98, 0.8 * high))
    if not closed:
        build.fan([int(v) for v in table[0, :-1]][::-1], None, (0.02, 0.86, 0.1, 0.96))
        build.fan([int(v) for v in table[-1, :-1]], None, (0.12, 0.86, 0.2, 0.96))


def spans(values: Floats) -> bool:
    """Whether something lies on both sides of the middle already, so that its other half is there."""
    return bool(min(-values.min(), values.max()) > 0.15 * max(np.ptp(values), 1e-12))


# -- Hanging --------------------------------------------------------------------------------------


def _waves(across: Floats, down: Floats, folds: int, seed: int) -> Floats:
    """How far cloth stands out at places across it and down it (0 to 1): folds with round crests, no two alike, most of them
    from where it is held and some from lower down."""
    chance = np.random.default_rng(seed)
    widths = chance.uniform(0.7, 1.3, folds)
    edges = np.concatenate(([0.0], np.cumsum(widths))) / widths.sum()
    out = np.zeros((len(down), len(across)))
    for k in range(folds):
        t = np.clip((across - edges[k]) / (edges[k + 1] - edges[k]), 0.0, 1.0)
        ridge = np.sin(math.pi * t) ** 1.4  # a round crest between two narrow valleys
        begins = 0.0 if k % 3 else chance.uniform(0.0, 0.3)
        grown = np.clip((down - begins) / (1.0 - begins), 0.0, 1.0) ** 0.75
        out += (chance.uniform(0.7, 1.0) * grown)[:, None] * ridge
    return out


def cloth(work: Work, *, lines: object, folds: int = 0, fold: float | None = None, onto: object = None, lift: float = 6,
          depth: object = None, nearer: float = 0.0, thick: float = 3, seed: int = 0, name: str = "Cloth", colour: object = None,
          mirror: object = None) -> dict[str, Any]:
    """A cloth that hangs: through the ``lines`` given from where it is held to its hem, in folds that open toward the hem."""
    if isinstance(lines, str) or not isinstance(lines, Sequence) or len(lines) < 2:
        raise ValueError("lines must be two or more paths, each running the same way across the cloth: the edge it is held by first, its hem last")
    many = whole(folds, "folds", low=0, high=64)
    drawn: list[tuple[Floats, Floats]] = []
    for k, entry in enumerate(cast("Sequence[Any]", lines)):
        flat, ahead = with_nearer(entry, f"lines[{k}]")
        spots = path_arg(flat, f"lines[{k}]", least=2)
        drawn.append((spots, ahead + number(nearer, "nearer", low=-1e5, high=1e5)))
    first, last = drawn[0][0], drawn[-1][0]
    if float((first[-1] - first[0]) @ (last[-1] - last[0])) < 0.0:
        raise ValueError("lines: the hem runs the other way than the edge it is held by; give them from the same side")
    broad = max(float(np.linalg.norm(np.diff(spots, axis=0), axis=1).sum()) for spots, _ahead in drawn)
    columns = min(max(10 * many, 24), 240) + 1
    host = None if onto is None or onto is False or onto is True else work.named(onto)
    laid = onto is not None and onto is not False
    if laid:
        work.alone = host
    far = depth_of(work, first, depth) if depth is not None or not laid else work.depth_near(first, host)
    size = work.view.pixel_size(far)
    # Each line at the same shares of its length: then down through them, one soft run for each column.
    level: list[Floats] = []
    for spots, ahead in drawn:
        run = smoothed(np.column_stack([spots, ahead]))
        gone = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(run[:, :2], axis=0), axis=1))))
        level.append(np.column_stack([np.interp(np.linspace(0.0, gone[-1], columns), gone, run[:, k]) for k in range(3)]))
    held = np.stack(level)
    lengths = np.linalg.norm(np.diff(held[:, :, :2], axis=0), axis=2).mean(axis=1)
    tall = float(lengths.sum())
    if tall < 2.0:
        raise ValueError("lines: they lie on each other; the cloth would have no length")
    rows = min(max(round(tall / max(broad / columns, 1.0) * 0.6), 12), 120)
    runs = np.stack([smoothed(held[:, k]) for k in range(columns)], axis=1)
    knots = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(runs[:, :, :2], axis=0), axis=2).mean(axis=1))))
    share = np.linspace(0.0, 1.0, rows + 1)
    low = np.clip(np.searchsorted(knots, share * knots[-1], side="right") - 1, 0, len(knots) - 2)
    t = ((share * knots[-1] - knots[low]) / np.maximum(knots[low + 1] - knots[low], 1e-9))[:, None, None]
    sheet = runs[low] * (1.0 - t) + runs[low + 1] * t
    spots = sheet[:, :, :2].reshape(-1, 2)
    depths = far - size * sheet[:, :, 2]
    if laid:
        work.alone = None  # it is held by the one, and lies on all there is under it
        depths = _over(work, spots, depths, size * number(lift, "lift", low=-1e4, high=1e4))
    places = place_at(work.view, spots, depths.ravel()).reshape(rows + 1, columns, 3)
    if many:
        stands = number(fold, "fold", low=0.0, high=1e4) if fold is not None else 0.35 * broad / many
        wave = _waves(np.linspace(0.0, 1.0, columns), share, many, whole(seed, "seed", low=0, high=1_000_000))
        down, over = np.gradient(places, axis=0), np.gradient(places, axis=1)
        out = np.cross(over, down)
        out /= np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-12)
        out *= 1.0 if float((out.reshape(-1, 3) @ -work.view.direction).sum()) >= 0.0 else -1.0
        down /= np.maximum(np.linalg.norm(down, axis=2, keepdims=True), 1e-12)
        places += size * stands * wave[:, :, None] * (out + 0.25 * down)  # what stands out hangs a little lower too
    build = Build()
    table = np.arange((rows + 1) * columns).reshape(rows + 1, columns) + build.add(places)
    build.grid(table[::-1], (0.02, 0.02, 0.98, 0.98))
    axes = work.mirror if mirror is None else symmetry(mirror)
    axes = "".join(axis for axis in axes if not spans(places[:, :, "XYZ".index(axis)].ravel()))
    made = new_object(work, build, name, colour=colour, axes=axes)
    work.marks += [line[:, :2] for line in level]
    if number(thick, "thick", low=0.0, high=1e4) > 0.0:
        _ = surface(work, op="SHELL", on=made.name, thick=thick)
    return told_of(work, made)


def _wide(values: Floats, reach: int) -> Floats:
    """The most within so many places, every way."""
    out = values.copy()
    for axis in (0, 1):
        width = [(reach, reach) if k == axis else (0, 0) for k in range(2)]
        padded = np.pad(out, width, mode="edge")
        out = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis=axis).max(axis=-1)
    return out


def _soft(values: Floats, reach: int) -> Floats:
    """The mean within so many places, every way, nearer ones counting more."""
    share = np.concatenate([np.arange(1, reach + 2), np.arange(reach, 0, -1)]).astype(np.float64)
    out = values
    for axis in (0, 1):
        width = [(reach, reach) if k == axis else (0, 0) for k in range(2)]
        out = np.lib.stride_tricks.sliding_window_view(np.pad(out, width, mode="edge"), 2 * reach + 1, axis=axis) @ (share / share.sum())
    return out


def _over(work: Work, spots: Floats, depths: Floats, gap: float) -> Floats:
    """Cloth depths (rows x columns) with none of it inside what it hangs over: it lies on what stands out."""
    covered = work.parts_of(None)
    view = work.view
    column, row = np.floor(spots[:, 0]).astype(np.int64), np.floor(spots[:, 1]).astype(np.int64)
    within = (column >= 0) & (column < view.width) & (row >= 0) & (row < view.height)
    shows = within & covered[np.where(within, row, 0), np.where(within, column, 0)]
    surface_ = np.where(shows, work.sight.depth[np.where(within, row, 0), np.where(within, column, 0)], np.inf).reshape(depths.shape)
    least = np.maximum(depths - surface_ + gap, 0.0)  # how far each place must come out, as it was drawn
    # It spans what stands out, dents and all, and from the edge of a ledge it falls on down instead of going back in under it.
    reach = max(2, depths.shape[1] // 14)
    out = _wide(least, reach)
    grid = spots.reshape(*depths.shape, 2)
    falls = view.pixel_size(float(np.median(depths))) * np.linalg.norm(np.diff(grid, axis=0), axis=2)
    for row in range(1, len(out)):  # it hangs near to straight down
        out[row] = np.maximum(out[row], out[row - 1] - 0.08 * falls[row - 1])
    least = np.maximum(_soft(out, reach), least)
    out = least
    for _round in range(80):  # and what lies between comes with it, as cloth is drawn from one to the next
        padded = np.pad(out, 1, mode="edge")
        out = np.maximum(0.25 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]), least)
    return depths - out
