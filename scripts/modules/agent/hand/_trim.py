# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Trims: a strap or a cord along the open edge of a cloth or a line drawn on a form, or a row of small things there."""

from __future__ import annotations

__all__ = ("nearest_rim", "trim")

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ._build import Build
from ._cloth import evenly, softened, swept, walked
from ._coat import Thing, filled, thing_of, wound
from ._eyes import things
from ._make import faced_out, new_object, section_of, soften, spans, told_of
from ._work import LAID_OUT, Work, flips, path_arg, resampled, smoothed, symmetry

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_NEAR = 40.0  # pixels an open edge may be from where it is asked for
_EACH = 3.0  # pixels from one place of a drawn line to the next
_MOST = 4000  # copies in a row
_SHARP = math.radians(38.0)  # an edge that turns more than this within the width of its trim has a corner there
_MOST_CORNERS = 4_000_000


@dataclass(eq=False)
class _Line:
    """Where a trim runs."""

    places: Floats
    normals: Floats
    #: From an open edge into its cloth, or across a drawn line, towards the picture's top.
    inward: Floats
    closed: bool
    #: The vertices of an open edge.
    verts: Ints


def _rims(work: Work, obj: bpy.types.Object, world: Floats | None = None) -> list[_Line]:
    """The open edges of a mesh, each all along; ``world``: where its vertices are, if not where they were made."""
    mesh = cast(bpy.types.Mesh, obj.data)
    count = len(mesh.loops)
    if not count:
        raise ValueError(f"on: {obj.name!r} has no faces")
    verts, edges = np.empty(count, dtype=np.int32), np.empty(count, dtype=np.int32)
    starts, totals = np.empty(len(mesh.polygons), dtype=np.int32), np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", cast(Any, verts))
    mesh.loops.foreach_get("edge_index", cast(Any, edges))
    mesh.polygons.foreach_get("loop_start", cast(Any, starts))
    mesh.polygons.foreach_get("loop_total", cast(Any, totals))
    world = work.world(obj, mesh) if world is None else world
    open_ = np.flatnonzero(np.bincount(edges, minlength=len(mesh.edges))[edges] == 1)  # the corner that begins each open edge
    if not len(open_):
        return []
    face = np.searchsorted(starts, open_, side="right") - 1
    onward = np.where(open_ + 1 == starts[face] + totals[face], starts[face], open_ + 1)
    sums = np.zeros((len(starts), 3))
    np.add.at(sums, np.repeat(np.arange(len(starts)), totals), world[verts])
    a, b = verts[open_], verts[onward]
    towards = sums[face] / totals[face][:, None] - 0.5 * (world[a] + world[b])
    inward = np.zeros_like(world)
    np.add.at(inward, a, towards)
    np.add.at(inward, b, towards)
    normals = np.empty(3 * len(world), dtype=np.float32)
    mesh.vertex_normals.foreach_get("vector", cast(Any, normals))
    turned = normals.reshape(-1, 3).astype(np.float64) @ np.linalg.pinv(np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3])
    links: dict[int, list[int]] = {}
    for one, other in zip(a.tolist(), b.tolist(), strict=True):
        links.setdefault(one, []).append(other)
        links.setdefault(other, []).append(one)
    return [_Line(world[chain], turned[chain], inward[chain], closed, np.asarray(chain, dtype=np.int64)) for chain, closed in walked(links) if len(chain) > 1]


def nearest_rim(work: Work, obj: bpy.types.Object, points: Floats, world: Floats | None = None) -> _Line:
    """The open edge at a pixel, all of it, or the stretch of it that a line is drawn beside."""
    best: tuple[float, _Line, Floats] | None = None
    for rim in _rims(work, obj, world):
        pixels = np.nan_to_num(work.view.project(rim.places)[0], nan=1e9)
        away = np.linalg.norm(pixels[None] - points[:, None], axis=2)
        far = float(away.min(axis=1).mean())
        if best is None or far < best[0]:
            best = far, rim, away
    if best is None:
        raise ValueError(f"{obj.name!r} has no open edge: it is closed all round. Give 'rim' false to follow the line itself")
    far, rim, away = best
    if far > _NEAR:
        raise ValueError(f"path: the nearest open edge of {obj.name!r} is {far:.0f} pixels off; draw along the edge, or give 'rim' false "
                         "to follow the line itself")
    if len(points) == 1:
        return rim
    first, last = int(away[0].argmin()), int(away[-1].argmin())
    count = len(rim.places)
    if first == last:
        return rim
    one = np.arange(min(first, last), max(first, last) + 1)
    if rim.closed:
        other = np.concatenate([np.arange(max(first, last), count), np.arange(min(first, last) + 1)])

        def beside(run: Ints) -> tuple[float, int]:
            return float(away[:, run].min(axis=1).mean()), len(run)

        if beside(other) < beside(one):
            one = other
    return _Line(rim.places[one], rim.normals[one], rim.inward[one], False, rim.verts[one])


def _drawn(work: Work, obj: bpy.types.Object, points: Floats, wide: float) -> _Line:
    """A line drawn on a thing, laid on it as piping is sewn: it goes with the form, but over folds as small as it is ``wide`` it is taut."""
    if len(points) < 2:
        raise ValueError("path must have at least 2 pixels when 'rim' is false")
    line, _along = resampled(smoothed(points), _EACH)
    places, normals = work.places(line, obj)
    good = np.isfinite(places).all(axis=1)
    if good.sum() < 2:
        raise ValueError(f"path: the line is not on {obj.name!r}")
    places, normals = places[good], normals[good]
    reach = min(max(2.0 * wide, 14.0) / _EACH, 0.2 * len(places))
    if reach >= 1.0:
        normals = softened(normals, reach, closed=False)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        high = np.einsum("nk,nk->n", places - softened(places, reach, closed=False), normals)
        # Fill the folds: as high as the lowest that a stretch of that length lies over them. An end that falls away is no fold.
        half = round(reach)
        over = np.lib.stride_tricks.sliding_window_view(np.pad(high, 2 * half, constant_values=-np.inf), 2 * half + 1).max(axis=1)
        most = np.lib.stride_tricks.sliding_window_view(over, 2 * half + 1).min(axis=1)
        far = min(half + 1, len(places) - 1)
        eased = softened(np.pad(most, far, mode="reflect", reflect_type="odd")[:, None], 0.5 * reach, closed=False)[far:-far, 0]
        places = places + (eased - high)[:, None] * normals
    ahead = np.gradient(places, axis=0)
    across = np.cross(normals, ahead)
    up = work.view.view_to_world[:3, 1] if abs(points[-1][0] - points[0][0]) >= abs(points[-1][1] - points[0][1]) else work.view.view_to_world[:3, 0]
    return _Line(places, normals, across * (1.0 if float((across @ up).sum()) >= 0.0 else -1.0), False, np.empty(0, dtype=np.int64))


def _framed(line: _Line, step: float, soft: float) -> tuple[Floats, Floats, Floats, Floats]:
    """Places evenly along a line, and there the ways ahead, out of the surface and to its inner side."""
    if line.closed:
        away = np.linalg.norm(line.places - np.roll(line.places, 1, axis=0), axis=1)
    else:
        away = np.append(1.0, np.linalg.norm(np.diff(line.places, axis=0), axis=1))
    own = away > 1e-9
    places, outward, inward = evenly(line.places[own], line.normals[own], line.inward[own], closed=line.closed, step=step)
    outward, inward = softened(outward, soft, closed=line.closed), softened(inward, soft, closed=line.closed)
    ahead = np.roll(places, -1, axis=0) - np.roll(places, 1, axis=0) if line.closed else np.gradient(places, axis=0)
    ahead = softened(ahead, 0.7, closed=line.closed)
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-12)
    outward = outward - np.einsum("nk,nk->n", outward, ahead)[:, None] * ahead
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-12)
    side = np.cross(outward, ahead)
    return places, ahead, outward, side * np.where(np.einsum("nk,nk->n", side, inward) >= 0.0, 1.0, -1.0)[:, None]


def _corners(line: _Line, reach: float) -> tuple[Floats, Ints]:
    """How far each place lies along a line, its end too when it is closed; and which are corners. Only a turn within the cloth is one:
    a fold turns out of it, and a trim goes over that."""
    count = len(line.places)
    round_ = np.concatenate([line.places, line.places[:1]]) if line.closed else line.places
    far = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(round_, axis=0), axis=1))))
    if not reach < 0.2 * far[-1]:
        return far, np.empty(0, dtype=np.int64)
    before, beyond = far[:count] - reach, far[:count] + reach
    if line.closed:
        before, beyond = before % far[-1], beyond % far[-1]
    back, on = (np.column_stack([np.interp(at, far, round_[:, k]) for k in range(3)]) for at in (before, beyond))
    up = line.normals / np.maximum(np.linalg.norm(line.normals, axis=1, keepdims=True), 1e-12)
    ways = [way - np.einsum("nk,nk->n", way, up)[:, None] * up for way in (line.places - back, on - line.places)]
    longs = [np.linalg.norm(way, axis=1) for way in ways]
    turn = np.arccos(np.clip(np.einsum("nk,nk->n", ways[0], ways[1]) / np.maximum(longs[0] * longs[1], 1e-18), -1.0, 1.0))
    turn[np.minimum(*longs) < 0.4 * reach] = 0.0
    if not line.closed:
        turn[(far < reach) | (far > far[-1] - reach)] = 0.0
    found: list[int] = []
    for at in np.argsort(-turn, kind="stable").tolist():
        if turn[at] < _SHARP:
            break
        gaps = np.abs(far[found] - far[at])
        if not found or float(np.minimum(gaps, far[-1] - gaps if line.closed else gaps).min()) > 1.5 * reach:
            found.append(at)
    return far, np.sort(np.array(found, dtype=np.int64))


def _mitred(line: _Line, step: float, soft: float, inner: float, outer: float) -> tuple[Floats, Floats, Floats]:
    """As ``_framed``, with a place right in every corner, where the way to the inner side runs aslant and is longer, so that a strap keeps
    its width on both sides of it. ``inner`` and ``outer``: how far the strap reaches to its two sides, for near a corner it has no room."""
    far, corners = _corners(line, 0.6 * (inner + outer))
    if not len(corners):
        places, _ahead, outward, inward = _framed(line, step, soft)
        return places, outward, inward
    entries = [line.places, line.normals, line.inward]
    if line.closed:  # from corner to corner
        entries = [np.concatenate([entry[corners[0]:], entry[:corners[0] + 1]]) for entry in entries]
        ends = np.append(far[corners] - far[corners[0]], far[-1])
        far = np.concatenate([far[corners[0]:-1] - far[corners[0]], far[:corners[0] + 1] + far[-1] - far[corners[0]]])
    else:
        ends = np.concatenate(([0.0], far[corners], far[-1:]))
    runs: list[tuple[Floats, Floats, Floats, Floats, Floats]] = []
    for low, high in pairwise(ends.tolist()):
        at = np.linspace(low, high, max(math.ceil((high - low) / step), 3) + 1)
        places, outward, inward = (np.column_stack([np.interp(at, far, entry[:, k]) for k in range(3)]) for entry in entries)
        ahead = softened(np.gradient(places, axis=0), 0.7, closed=False)
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-12)
        outward = softened(outward, soft, closed=False)
        outward -= np.einsum("nk,nk->n", outward, ahead)[:, None] * ahead
        outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-12)
        side = np.cross(outward, ahead)
        runs.append((at - low, places, ahead, outward, side if float(np.einsum("nk,nk->", side, inward)) >= 0.0 else -side))
    many = len(runs)
    turns: list[tuple[Floats, Floats, float]] = []  # at the start of each run: out, to the inner side, and how near it the next place may be
    for k in range(many):
        if k == 0 and not line.closed:
            turns.append((runs[0][3][0], runs[0][4][0], 0.0))
            continue
        (_a, _b, _c, out, side), (_d, _e, onward, out_on, side_on) = runs[k - 1], runs[k]
        up = out[-1] + out_on[0]
        up /= max(float(np.linalg.norm(up)), 1e-12)
        one, other = (way - (way @ up) * up for way in (side[-1], side_on[0]))
        one, other = one / max(float(np.linalg.norm(one)), 1e-12), other / max(float(np.linalg.norm(other)), 1e-12)
        both = max(1.0 + float(one @ other), 0.35)  # a needle's point would be endless
        slope = math.sqrt(max(2.0 / both - 1.0, 0.0))
        turns.append((up, (one + other) / both, slope * (inner if float(side[-1] @ onward[0]) > 0.0 else outer)))
    kept: list[tuple[Floats, Floats, Floats]] = []
    for k, (at, places, _ahead, outward, inward) in enumerate(runs):
        last = k == many - 1
        room = 0.0 if last and not line.closed else turns[(k + 1) % many][2]
        fits = (at > turns[k][2]) & (at < at[-1] - room)
        fits[0], fits[-1] = True, last and not line.closed
        outward[0], inward[0] = turns[k][0], turns[k][1]
        kept.append((places[fits], outward[fits], inward[fits]))
    places, outward, inward = (np.concatenate(parts) for parts in zip(*kept, strict=True))
    return places, outward, inward


def trim(work: Work, *, path: object, rim: bool = True, what: object = None, width: float = 10, thick: float | None = None,
         section: str = "FLAT", lift: float = 0.0, apart: float | None = None, count: int | None = None, size: float = 1.0,
         turn: float = 0.0, hang: bool | None = None, on: str | None = None, name: str = "Trim", colour: object = None,
         mirror: object = None) -> dict[str, Any]:
    """A strap or a cord along an open edge, or along a drawn line on a form; with ``what``, a row of small things."""
    kind = section.upper() if isinstance(cast(object, section), str) else ""
    if kind not in {"FLAT", "ROUND", "BLADE"}:
        raise ValueError(f"section must be FLAT (a strap), ROUND (a cord) or BLADE (sharp at both rims), not {shown(section)}")
    points = path_arg(path, "path")
    wide = number(width, "width", low=0.5, high=4000.0)
    deep = {"FLAT": 0.35, "ROUND": 1.0, "BLADE": 0.45}[kind] * wide if thick is None else number(thick, "thick", low=0.1, high=4000.0)
    off = number(lift, "lift", low=-1e4, high=1e4)
    obj = work.target(points, on, edit=False, reach=_NEAR)
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"on: {obj.name!r} is a {obj.type.lower()}, not a mesh")
    line = nearest_rim(work, obj, points) if rim else _drawn(work, obj, points, wide)
    pixels, depths = work.view.project(line.places)
    pixel = work.view.pixel_size(float(np.nanmedian(depths)))
    if np.isfinite(pixels).all():
        work.marks.append(pixels)
    axes = work.mirror if mirror is None else symmetry(mirror)
    axes = "".join(axis for axis in axes if not spans(line.places[:, "XYZ".index(axis)]))
    if what is not None:
        return _row(work, line, [thing_of(work, source) for source in things(what, "what")], pixel=pixel, off=off, apart=apart, count=count,
                    size=number(size, "size", low=1e-3, high=1e3), turn=math.radians(number(turn, "turn", low=-360.0, high=360.0)),
                    hang=rim if hang is None else hang, name=name, axes=axes)
    if apart is not None or count is not None:
        raise ValueError("'apart' and 'count' are for a row of things: name them with 'what'")
    around = float(np.linalg.norm(np.diff(line.places, axis=0), axis=1).sum())
    # As fine as it is wide: a longer step cuts across the folds of a hem, and the cloth comes through it there.
    step = min(max(0.35 * wide * pixel, around / 1200.0), around / 12.0)
    # Round the edge of a cloth it shows on both sides; on a form it lies on top.
    in_by = 0.0 if not rim or kind == "ROUND" else 0.42 * wide
    places, outward, inward = _mitred(line, step, max(0.4 * wide * pixel / step, 0.5), (0.5 * wide + in_by) * pixel, (0.5 * wide - in_by) * pixel)
    if rim:  # round the whole thickness of a sheet that has one
        shells = [entry for entry in obj.modifiers if isinstance(entry, bpy.types.SolidifyModifier) and entry.show_viewport]
        deep += sum(abs(entry.thickness) for entry in shells) / pixel
        places = places + outward * sum(0.5 * entry.thickness * entry.offset for entry in shells)
    profile, _closed = section_of(kind, 10 if kind == "ROUND" else 16)
    x, y = 0.5 * wide * profile[:, 0], 0.5 * deep * profile[:, 1]
    middle = places + outward * (pixel * (off + (0.0 if rim else 0.35 * deep))) + inward * (pixel * in_by)
    build = Build()
    swept(build, middle, pixel * x[:, None, None] * inward + pixel * y[:, None, None] * outward, line.closed, (0, 1))
    made = new_object(work, build, name, colour=colour, axes=axes)
    faced_out(made)
    soften(made, 40.0)
    return {**told_of(work, made), "along": obj.name}


def _row(work: Work, line: _Line, copied: list[Thing], *, pixel: float, off: float, apart: float | None, count: int | None, size: float,
         turn: float, hang: bool, name: str, axes: str) -> dict[str, Any]:
    """Copies of things one after another along a line, in turn, as one mesh."""
    wide = max(float(np.ptp(thing.places[:, 0])) for thing in copied) * size
    around = float(np.linalg.norm(np.diff(line.places, axis=0), axis=1).sum())
    if line.closed:
        around += float(np.linalg.norm(line.places[0] - line.places[-1]))
    if count is not None:
        many = whole(count, "count", low=1, high=_MOST)
    else:
        gap = max(wide, 1e-9) if apart is None else number(apart, "apart", low=0.1, high=1e5) * pixel
        many = max(round(around / gap) + (0 if line.closed else 1), 1)
        if line.closed and len(copied) > 1:  # no two alike where it closes
            many = max(len(copied) * round(many / len(copied)), len(copied))
    if many > _MOST:
        raise ValueError(f"that is a row of {many} copies; {_MOST} are the most: give a larger 'apart'")
    if many * max(len(thing.faces) for thing in copied) * 2 ** len(axes) > _MOST_CORNERS:
        raise ValueError(f"that is over {_MOST_CORNERS:,} face corners: give a larger 'apart', or draw 'what' with fewer faces")
    step = max(around / 240.0, 1e-9)
    places, _ahead, outward, inward = _framed(line, step, max(0.5 * wide / step, 0.5))
    far = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(places, axis=0), axis=1))))
    if line.closed:
        far = np.append(far, far[-1] + float(np.linalg.norm(places[0] - places[-1])))
        places, outward, inward = (np.concatenate([entry, entry[:1]]) for entry in (places, outward, inward))
    at = np.linspace(0.0, far[-1], many, endpoint=not line.closed) if many > 1 else np.array([0.5 * far[-1]])
    spots, outs, ups = (np.column_stack([np.interp(at, far, entry[:, k]) for k in range(3)]) for entry in (places, outward, inward))
    outs /= np.maximum(np.linalg.norm(outs, axis=1, keepdims=True), 1e-12)
    ups = -ups if hang else ups  # tips hang off the edge
    ups = ups - np.einsum("nk,nk->n", ups, outs)[:, None] * outs
    ups /= np.maximum(np.linalg.norm(ups, axis=1, keepdims=True), 1e-12)
    ups = ups * math.cos(turn) + np.cross(outs, ups) * math.sin(turn)
    frames = np.stack([np.cross(ups, outs), ups, outs], axis=2)

    verts: list[Floats] = []
    corners: list[Ints] = []
    starts: list[Ints] = []
    smooth: list[npt.NDArray[np.bool_]] = []
    slots: list[Ints] = []
    uvs: list[Any] = []
    materials: list[bpy.types.Material | None] = []
    first_vert = first_corner = 0
    signs = flips(axes)
    centre = 0.5 * (spots.min(axis=0) + spots.max(axis=0))
    for axis in axes:
        centre["XYZ".index(axis)] = 0.0
    for kind, thing in enumerate(copied):
        mine = np.arange(kind, many, len(copied))
        if not len(mine):
            continue
        local = thing.places.copy()
        local[:, 2] -= local[:, 2].min() if not hang else 0.5 * (local[:, 2].min() + local[:, 2].max())
        if not hang:
            local[:, 1] -= 0.5 * float(np.ptp(local[:, 1]))
        table, begin, order = wound(thing)
        ends = np.append(begin[1:], len(table))
        at_slot = len(materials)
        materials.extend(thing.materials or [None])
        stands = spots[mine][:, None] + np.einsum("nij,vj->nvi", frames[mine], local) * size + (outs[mine] * (off * pixel))[:, None] - centre
        for sign in signs:
            turned, spot = table, order
            if float(np.prod(sign)) < 0.0:
                back = np.concatenate([np.arange(a, b)[::-1] for a, b in zip(begin.tolist(), ends.tolist(), strict=True)])
                turned, spot = table[back], order[back]
            verts.append((stands * sign).reshape(-1, 3))
            corners.append((np.arange(len(mine))[:, None] * len(local) + turned + first_vert).ravel())
            starts.append((np.arange(len(mine))[:, None] * len(table) + begin + first_corner).ravel())
            smooth.append(np.tile(thing.smooth, len(mine)))
            slots.append(np.tile(thing.slots.astype(np.int64) + at_slot, len(mine)))
            uvs.append(np.tile(np.zeros((len(table), 2)) if thing.uvs is None else thing.uvs[spot], (len(mine), 1)))
            first_vert += len(mine) * len(local)
            first_corner += len(mine) * len(table)
    mesh = filled(name, np.concatenate(verts), np.concatenate(corners), np.concatenate(starts), np.concatenate(smooth), np.concatenate(slots))
    cast(Any, mesh.uv_layers.new(name="UVMap")).uv.foreach_set("vector", np.concatenate(uvs).astype(np.float32).ravel())
    for material in materials:
        mesh.materials.append(material)
    mesh[LAID_OUT] = 0  # its copies lie over each other in the UV map: painted, it is laid out anew
    obj = bpy.data.objects.new(name, mesh)
    obj.location = centre.tolist()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    return {"made": obj.name, "copies": many * len(signs), "faces": len(mesh.polygons), "pixels_apart": round(around / max(many, 1) / pixel, 1)}
