# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Steps of ``agent.hand.do`` that make new things where they are drawn in the picture: a form swept along a line
(limbs, locks of hair, ribbons, branches), one blown up from its outline, one turned round an axis, simple solids,
faces given point by point, and a mountain ridge raised to a drawn skyline. All have UVs laid out in 0..1, so that
they can be painted at once.
"""

from __future__ import annotations

__all__ = ("add", "draw", "form", "poly", "revolve", "ridge")

import itertools
import math
from collections.abc import Sequence
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from .._eye import View
from .._numbers import number, shown, whole
from ..schema import suggest
from ..shapes.core import frames
from ._build import Build
from ._eyes import held, place_at, visible
from ._form import offset
from ._paint import filled, noise_at, own_material
from ._sheet import rounded, sheet
from ._work import (
    FLOW,
    LAID_OUT,
    LOCK,
    Work,
    box_of,
    check_colour,
    flips,
    path_arg,
    point_arg,
    resampled,
    smoothed,
    symmetry,
    through,
)

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

SECTIONS = ("ROUND", "FLAT", "LOCK", "BLADE", "RIBBON", "BRAID")
ENDS = ("ROUND", "POINT", "FLAT", "OPEN")
SOLIDS = ("BALL", "BOX", "CYLINDER", "CONE", "PLANE", "RING")


def _one_of(value: object, arg: str, options: Sequence[str]) -> str:
    if not isinstance(value, str) or value.upper() not in options:
        raise ValueError(f"{arg} must be one of {', '.join(options)}, not {shown(value)}{suggest(str(value).upper(), options)}")
    return value.upper()


# -- Meshes ---------------------------------------------------------------------------------------


def new_object(work: Work, build: Build, name: str, *, origin: Floats | None = None, smooth: bool = True, colour: object = None,
            axes: str = "") -> bpy.types.Object:
    """Make the object; ``axes``: with its mirrored other half too, its origin between them."""
    places = build.points()
    if not np.isfinite(places).all():
        raise ValueError("part of it would be behind the viewer: draw it where the picture shows the scene")
    faces, uvs = build.faces, build.uvs
    middle = 0.5 * (places.min(axis=0) + places.max(axis=0)) if origin is None else np.asarray(origin, dtype=np.float64).copy()
    for axis in axes:
        middle["XYZ".index(axis)] = 0.0
    local = places - middle
    verts, count = [local], len(local)
    if axes:
        plain, plain_uvs = list(faces), list(uvs)
        for number_, sign in enumerate(flips(axes)[1:], start=1):
            verts.append(local * sign)
            turned = float(np.prod(sign)) < 0.0
            at = 0
            for face in plain:
                corners, spots = [entry + number_ * count for entry in face], plain_uvs[at:at + len(face)]
                at += len(face)
                faces.append(corners[::-1] if turned else corners)
                uvs.extend(spots[::-1] if turned else spots)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(entry) for entry in np.concatenate(verts).tolist()], [], faces, shade_flat=not smooth)
    layer = cast(Any, mesh.uv_layers.new(name="UVMap"))
    flat = np.clip(np.array(uvs, dtype=np.float32), 0.0, 1.0)
    layer.uv.foreach_set("vector", flat.ravel())
    _ = mesh.validate()
    mesh[LAID_OUT] = len(mesh.polygons)
    if build.flow:
        runs = np.zeros((count, 3), dtype=np.float32)
        for first, flow in build.flow.items():
            runs[first:first + len(flow)] = flow
        own = cast(Any, mesh.attributes.new(FLOW, 'FLOAT_VECTOR', 'POINT'))
        own.data.foreach_set("vector", np.tile(runs, (len(verts), 1)).ravel())
    obj = bpy.data.objects.new(name, mesh)
    obj.location = middle.tolist()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    if colour is not None:
        _ = own_material(work, obj, 0, check_colour(colour))
    return obj


def spans(values: Floats) -> bool:
    """Whether something lies on both sides of the middle already, so that its other half is there."""
    return bool(min(-values.min(), values.max()) > 0.15 * max(np.ptp(values), 1e-12))


def told_of(work: Work, obj: bpy.types.Object) -> dict[str, Any]:
    mesh = cast(bpy.types.Mesh, obj.data)
    del work
    return {"made": obj.name, "faces": len(mesh.polygons), "metres": [round(v, 4) for v in obj.dimensions]}


def with_nearer(points: Sequence[Any], arg: str) -> tuple[list[Any], Floats]:
    """Split [x, y, nearer] points into pixels and how far towards the viewer each is, in pixels."""
    if isinstance(points, str) or not isinstance(cast(object, points), (Sequence, np.ndarray)):
        raise TypeError(f"{arg} must be pixels of the picture, [[x, y], ...], not {shown(points)}")
    if len(points) in {2, 3} and all(isinstance(v, (int, float)) for v in points):
        points = [points]
    flat: list[Any] = []
    lift: list[float] = []
    for k, entry in enumerate(points):
        if isinstance(entry, (Sequence, np.ndarray)) and not isinstance(entry, str) and len(entry) == 3:
            flat.append(list(entry[:2]))
            lift.append(number(entry[2], f"{arg}[{k}]", low=-1e5, high=1e5))
        else:
            flat.append(entry)
            lift.append(0.0)
    return flat, np.array(lift)


def depth_of(work: Work, points: Floats, depth: object) -> float:
    """How far off to make something: as far as what shows at a pixel, or at the first of its own pixels that is on
    something, else where the view looks."""
    if depth is None:
        return work.depth_near(points)
    if isinstance(depth, str):
        obj = work.named(depth)
        middle = np.array([corner[:] for corner in obj.bound_box]).mean(axis=0)
        return float(work.view.project(np.array(cast(Any, obj.matrix_world) @ Vector(middle.tolist()))[None])[1][0])
    if isinstance(depth, (int, float)):
        return number(depth, "depth", low=1e-6)
    return work.depth_near(point_arg(depth, "depth")[None])


def _depth_round(work: Work, axis: Floats) -> float:
    """How far off to turn something on an axis: through the middle of what shows along it, so that it goes round it."""
    found = work.parts_at(axis)
    return work.held.focus_depth if not found else depth_of(work, axis, work.sight.parts[max(set(found), key=found.count)].owner.name)


def _leaning(work: Work, spots: Floats, along: Floats, name: str | None) -> tuple[float, float] | None:
    """How far off the middle of a limb is along an axis drawn over it: at its start, and how much further for each pixel. None
    where it goes round nothing. An arm held forward leads its sleeve forward, though that does not show from the front."""
    if name is None:
        found = work.parts_at(spots)
        if not found:
            return None
        obj = work.sight.parts[max(set(found), key=found.count)].owner
    else:
        obj = work.named(name)
    if obj.type != 'MESH':
        return None
    middles = [work.middle_of(obj, spot) for spot in spots]
    known = [k for k, middle in enumerate(middles) if middle is not None]
    if len(known) < 3:
        return None
    far, at = work.view.project(np.array([middles[k] for k in known]))[1], along[known]
    # The slope between any two, and the middle one of those: a hand or a hip among them does not turn it.
    a, b = np.triu_indices(len(at), 1)
    slope = float(np.median((far[b] - far[a]) / (at[b] - at[a])))
    return float(np.median(far - slope * at)), slope


def per_point(value: object, arg: str, count: int, default: float, *, low: float, high: float) -> Floats:
    """One number for all points, or some spread evenly over them."""
    if value is None:
        return np.full(count, default)
    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, str):
        given = np.array([number(v, arg, low=low, high=high) for v in value])
        if not len(given):
            raise ValueError(f"{arg} is empty")
        return np.interp(np.linspace(0.0, 1.0, count), np.linspace(0.0, 1.0, len(given)), given) if len(given) != count else given
    return np.full(count, number(value, arg, low=low, high=high))


# -- Along a line ---------------------------------------------------------------------------------


def section_of(kind: str, sides: int) -> tuple[Floats, bool]:
    """The cross-section as (across, out) in -1..1; and whether it is closed."""
    turn = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    x, y = -np.cos(turn), -np.sin(turn)
    if kind == "FLAT":
        x, y = np.sign(x) * np.abs(x) ** 0.35, np.sign(y) * np.abs(y) ** 0.35
    elif kind == "BLADE":
        x, y = np.sign(x) * np.abs(x) ** 1.8, np.sign(y) * np.abs(y) ** 1.8
        size = np.maximum(np.abs(x) + np.abs(y), 1e-9)
        x, y = x / size, y / size
    elif kind == "LOCK":  # a lock of hair: full and softly ridged in front, hollow behind
        front = y > 0.0
        y = np.where(front, np.abs(np.sin(turn)) ** 0.8, 0.45 * y * (1.0 - 0.9 * np.abs(y)))
    elif kind == "RIBBON":
        x = np.linspace(1.0, -1.0, max(3, sides // 4 + 1))  # this way round it faces out
        return np.column_stack([x, 1.0 - x * x]), False
    return np.column_stack([x, y]), True


_FINEST = 0.05  # pixels: what is narrower is no outline of a form
_ACROSS = 6.0  # as many pixels wide as a form is worked out at least
_STEEP = 2.0  # pixels away from the viewer for each along the line: a lock no longer lies on what falls off faster


def _borne(work: Work, spots: Floats, good: npt.NDArray[np.bool_], normals: Floats, depths: Floats, width: float, size: float) -> npt.NDArray[np.bool_]:
    """Where a form bears hair that runs over it: from its root to where the form ends, turns under, goes behind something
    or drops away. Further on it is only in the way. Depths and ``width`` are in pixels, ``size`` metres each."""
    out = good & (np.nan_to_num(normals[:, 2]) > -0.1) & np.isfinite(depths)
    rows, columns = np.floor(spots[:, 1]).astype(int), np.floor(spots[:, 0]).astype(int)
    within = (rows >= 0) & (rows < work.view.height) & (columns >= 0) & (columns < work.view.width)
    before = np.where(within, work.bare().depth[np.where(within, rows, 0), np.where(within, columns, 0)], np.inf) / size
    out &= ~(np.nan_to_num(depths, nan=np.inf) - before > 0.6 * width)
    first = int(np.flatnonzero(good)[0])
    out[:first + 1] = True  # its root is on the form, though it be drawn a little past the crown
    # As far as the form goes on as it faces, and not where another part of it shows behind.
    across, up, back = (np.nan_to_num(normals) @ work.view.view_to_world[:3, :3]).T
    step = np.diff(spots, axis=0)
    slope = (across[:-1] * step[:, 0] - up[:-1] * step[:, 1]) / np.maximum(np.abs(back[:-1]), 0.05)
    whole_ = np.where(good, depths, np.inf)
    after = np.minimum(np.minimum(whole_[1:], np.append(whole_[2:], np.inf)), np.append(whole_[3:], (np.inf, np.inf)))  # not at one bad pixel
    drops = after - np.where(good, depths, 0.0)[:-1] > 3.0 * np.abs(slope) + 0.4 * width
    drops[:first + 1] = False
    out[1:] &= ~drops
    ends = np.flatnonzero(~out[:-1] & ~out[1:]).tolist() + (np.flatnonzero(drops) + 1).tolist()
    if ends:
        out[min(ends):] = False
    return out


def _hanging(work: Work, spots: Floats, depths: Floats, good: npt.NDArray[np.bool_], normals: Floats,
             width: float, size: float, reach: float) -> tuple[Floats, npt.NDArray[np.bool_]]:
    """How far off a lock of hair is along its line, in pixels, and where it lies on the form. It lies where the form bears it,
    hangs straight down where that ends or turns under, never runs into what is there, and bends as little as all that allows."""
    count = len(spots)
    steps = np.diff(spots, axis=0)
    far = np.maximum(np.linalg.norm(steps, axis=1), 1e-6)
    turn = work.view.view_to_world[:3, :3]
    # How fast what hangs straight down goes away from the viewer, for each pixel along the line.
    falls = -(steps[:, 0] * turn[2, 0] - steps[:, 1] * turn[2, 1]) / far
    sinks = -float(work.view.direction[2])
    plumb = np.where(falls > 0.05, np.clip(sinks / np.maximum(falls, 0.05), -_STEEP, _STEEP), _STEEP if sinks > 0.5 else 0.0)
    # What is in its way: the form it lies on, and whatever else shows there, under its middle and a little beside it.
    around = work.bare().depth
    beside = np.column_stack([-np.gradient(spots[:, 1]), np.gradient(spots[:, 0])])
    beside /= np.maximum(np.linalg.norm(beside, axis=1, keepdims=True), 1e-9)
    lies = _borne(work, spots, good, normals, depths, width, size)
    nearest = np.where(lies, depths, np.inf)
    level = np.interp(np.arange(count), np.flatnonzero(lies), depths[lies])
    for aside in (0.0, -0.3, 0.3):
        rows, columns = np.floor((spots + aside * width * beside)[:, ::-1]).astype(int).T
        within = (rows >= 0) & (rows < work.view.height) & (columns >= 0) & (columns < work.view.width)
        shows = np.where(within, around[np.where(within, rows, 0), np.where(within, columns, 0)], np.inf) / size
        shows = np.where(level - shows < min(2.5 * width, reach), shows, np.inf)  # an arm held before it is not under it
        nearest = np.minimum(nearest, shows + (0.0 if aside == 0.0 else 0.15 * width))
    # The least of: how far from where it would lie, how far from plumb where it hangs, and how much it bends.
    step = float(np.hypot(far, np.diff(np.where(lies, depths, level))).mean())
    second = np.zeros((max(count - 2, 0), count))
    for k in range(count - 2):
        second[k, k:k + 3] = (1.0, -2.0, 1.0)
    free = ~(lies[1:] & lies[:-1])
    bend = np.where(free[1:] | free[:-1], (width / step) ** 4, (0.35 * width / step) ** 4)
    hang = (width / step) ** 4 / (1.3 * width / step) ** 2
    slope = (np.eye(count, k=1) - np.eye(count))[:-1][free]
    known = np.where(lies, depths, 0.0)
    matrix = np.diag(np.where(lies, 1.0, 1e-9)) + (second.T * bend) @ second + hang * slope.T @ slope
    wanted = known + hang * slope.T @ (plumb * far)[free]
    out = np.linalg.solve(matrix, wanted)
    stiff = 1e4 * float(np.diag(matrix).max())
    held_ = np.zeros(count, dtype=np.bool_)
    for _round in range(40):  # what it would run into bears it, as long as it presses on that
        presses = wanted - matrix @ out  # how strongly each place would sink further
        now = np.where(held_, presses > 0.0, out > nearest + 1e-3) & np.isfinite(nearest)
        if (now == held_).all():
            break
        held_ = now
        out = np.linalg.solve(matrix + stiff * np.diag(held_.astype(np.float64)), wanted + stiff * np.where(held_, nearest, 0.0))
    return out, lies


def _edge_near(work: Work, spot: Floats, host: bpy.types.Object | None, reach: float) -> Floats | None:
    """The pixel of a thing that is nearest to a spot beside it; None if it is farther than ``reach``."""
    rows, columns = np.nonzero(work.parts_of(host))
    if not len(rows):
        return None
    pixels = np.column_stack([columns, rows]) + 0.5
    away = np.linalg.norm(pixels - spot, axis=1)
    nearest = int(np.argmin(away))
    return pixels[nearest] if away[nearest] <= reach else None


def draw(work: Work, *, path: object, width: object = 40, thick: object = None, section: str = "ROUND", ends: object = "ROUND",
         name: str = "Form", onto: object = None, lift: object = None, depth: object = None, nearer: float = 0.0,
         lean: object = None, sides: int | None = None, steps: int | None = None, smooth: bool = True, curl: float = 0.0, strands: int = 0,
         tips: object = None, part: object = None, colour: object = None, mirror: object = None) -> dict[str, Any]:
    """A form along a line: ``width`` across (one number, or several along it), ``thick`` towards the viewer."""
    kind = _one_of(section, "section", SECTIONS)
    flat, ahead = with_nearer(cast("Sequence[Any]", path), "path")
    ahead = ahead + number(nearer, "nearer", low=-1e5, high=1e5)
    points = path_arg(flat, "path", least=2)
    if (np.linalg.norm(np.diff(points, axis=0), axis=1) + np.abs(np.diff(ahead)) < 1e-6).any():
        raise ValueError("path has the same pixel twice in a row")
    count = len(points)
    half = 0.5 * per_point(width, "width", count, 40.0, low=0.0, high=8000.0)
    share = {"ROUND": 1.0, "FLAT": 0.35, "LOCK": 0.4, "BLADE": 0.3, "RIBBON": 0.0, "BRAID": 0.55}[kind]
    deep = half * share if thick is None else 0.5 * per_point(thick, "thick", count, 1.0, low=0.0, high=8000.0)
    turn = np.radians(per_point(lean, "lean", count, 0.0, low=-3600.0, high=3600.0))
    off_ = per_point(lift, "lift", count, 0.0, low=-1e4, high=1e4)
    caps = [ends, ends] if isinstance(ends, str) else list(cast("Sequence[object]", ends))
    if len(caps) != 2:
        raise ValueError("ends must be one of " + ", ".join(ENDS) + ", or two of them: the start's and the end's")
    first, last = (_one_of(entry, "ends", ENDS) for entry in caps)
    reach = _reaches(tips, part, kind)

    # Everything runs along one soft line.
    every = np.column_stack([points, ahead, half, deep, turn, off_])
    if smooth and count > 2:
        soft = smoothed(every[:, :3])
        run = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(soft, axis=0), axis=1))))
        every = np.column_stack([soft, through(run, run[::len(run) // (count - 1)], every[:, 3:])])
    length = float(np.linalg.norm(np.diff(every[:, :3], axis=0), axis=1).sum())
    broad = max(float(every[:, 3].max()), 1e-3)
    fine = 0.3 if kind in ("LOCK", "RIBBON") else 0.6  # these bend all along
    if kind == "BRAID":
        fine = 2.0 * _PLAIT / 14.0
    pieces = min(max(4, round(length / max(fine * broad, 3.0 if kind != "BRAID" else 0.5))), 160 if kind != "BRAID" else 600) if steps is None else whole(steps, "steps", low=1, high=1000)
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(every[:, :3], axis=0), axis=1))))
    at = np.linspace(0.0, along[-1], pieces + 1)
    every = np.column_stack([np.interp(at, along, every[:, k]) for k in range(7)])
    spots, ahead, half, deep, turn, off_ = every[:, :2], every[:, 2], every[:, 3], every[:, 4], every[:, 5], every[:, 6]

    toward = -work.view.direction
    up = np.broadcast_to(toward, (len(spots), 3)).copy()
    host = None
    lies_on = onto is not None and onto is not False
    if lies_on and not (kind == "LOCK" and depth is not None):
        host = work.alone = None if onto is True else work.named(onto)
        places, normals = work.places(spots, host)
        good = np.isfinite(places).all(axis=1)
        if kind == "LOCK" and not good.any() and (edge := _edge_near(work, spots[0], host, 0.3 * length)) is not None:
            spots[0] = edge  # it falls right beside the head: from its edge, then
            places, normals = work.places(spots, host)
            good = np.isfinite(places).all(axis=1)
        if not good.any():
            raise ValueError("onto: the line is not on " + ("anything" if host is None else repr(host.name)))
        if kind == "LOCK":  # as many steps where it goes over the crown, away from the viewer, as where it is seen from the side
            off = np.zeros(len(spots))
            off[good] = work.view.project(places[good])[1]
            off[:int(np.flatnonzero(good)[0])] = off[int(np.flatnonzero(good)[0])]
            scale = work.view.pixel_size(float(np.median(off[good])))
            lies = _borne(work, spots, good, normals, off / scale, 2.0 * broad, scale)
            off = np.interp(np.arange(len(spots)), np.flatnonzero(lies), off[lies]) / scale
            along = np.concatenate(([0.0], np.cumsum(np.hypot(np.linalg.norm(np.diff(spots, axis=0), axis=1), np.diff(off)))))
            if steps is None:
                pieces = min(max(4, round(float(along[-1]) / max(fine * broad, 3.0))), 160)
            at = np.linspace(0.0, along[-1], pieces + 1)
            every = np.column_stack([np.interp(at, along, every[:, k]) for k in range(7)])
            spots, ahead, half, deep, turn, off_ = every[:, :2], every[:, 2], every[:, 3], every[:, 4], every[:, 5], every[:, 6]
            places, normals = work.places(spots, host)
            good = np.isfinite(places).all(axis=1)
            if not good.any():
                raise ValueError("onto: the line only touches " + ("something" if host is None else repr(host.name)))
        depths = np.interp(np.arange(len(spots)), np.flatnonzero(good), work.view.project(places[good])[1])
        size = work.view.pixel_size(float(np.median(depths)))
        gone_on = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(spots, axis=0), axis=1))))
        if kind == "LOCK":
            most = math.inf if host is None else 0.2 * float(np.subtract(*box_of(host)[::-1]).max()) / size  # a shoulder bears it, an arm does not
            depths, good = _hanging(work, spots, depths / size, good, normals, 2.0 * broad, size, most)
            depths = depths * size
        line = work.on_plane(spots, cast(Any, depths))
        # What lies on a bumpy thing turns with the form under it, not with each bump.
        faced, there, gentle = normals[good], gone_on[good], 0.5 * broad
        if kind == "LOCK":  # what hangs does not turn under with a nape or a chin: it faces away from the head
            faced = np.where(good[:, None], np.nan_to_num(normals), 0.0)
            faced = faced * (1.0, 1.0, 0.0) + np.maximum(faced * (0.0, 0.0, 1.0), 0.0)
            if not good.all():
                upto = np.flatnonzero(good)[np.searchsorted(np.flatnonzero(good), np.flatnonzero(~good)).clip(1, int(good.sum())) - 1]
                away = faced[upto] if host is None else (line[~good] - 0.5 * np.sum(box_of(host), axis=0)) * (1.0, 1.0, 0.0)
                faced[~good] = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
            there, gentle = gone_on, 1.5 * broad
        near = np.exp(-0.5 * ((gone_on[:, None] - there) / max(gentle, 1.0)) ** 2) + 1e-30 * (1.0 / (1.0 + np.abs(gone_on[:, None] - there)))
        up = near @ faced
        up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
        raised = 0.5 * deep if lift is None else off_
        line = line + up * (size * (raised + ahead))[:, None]
    else:
        far = depth_of(work, points, depth)
        size = work.view.pixel_size(far)
        # Nearer the viewer along the way it is seen, so that it stays under its own line.
        line = work.on_plane(spots, far - size * ahead)
        if lies_on:  # just where it is drawn: of the head it only takes which way is out
            host = work.target(points, None if onto is True else str(onto), edit=False)
            low, high = box_of(host)
            away = line - 0.5 * (low + high)
            away[:, 2] = np.maximum(away[:, 2], 0.0)
            up = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
        if lift is not None:
            line = line + up * (size * off_)[:, None]
    tangent, _normal, _arc = frames(line, closed=False, up=None)
    out = up - np.einsum("nk,nk->n", up, tangent)[:, None] * tangent
    short = np.linalg.norm(out, axis=1) < 0.05
    if short.any():  # it runs at the viewer there: carry on as beside it
        out = np.where(short[:, None], frames(line, closed=False, up=toward)[1], out)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    side = np.cross(out, tangent)
    cos, sin = np.cos(turn)[:, None], np.sin(turn)[:, None]
    side, out = side * cos + out * sin, out * cos - side * sin

    round_ = min(max(8, 4 * round(0.12 * broad ** 0.8 + 1.5)), 48) if sides is None else whole(sides, "sides", low=3, high=256)
    profile, closed = section_of(kind, round_)
    half, deep = half * size, deep * size
    bent = number(curl, "curl", low=-4.0, high=4.0)

    build = Build()
    more = whole(strands, "strands", low=0, high=24)
    if more and kind != "LOCK":
        raise ValueError("strands: only a LOCK has thin ones beside it")
    split = 0.6 if more else 0.98
    rng = np.random.default_rng(np.abs(np.round(points[[0, -1]].ravel() * 8.0)).astype(np.int64))
    begin = float(rng.uniform(1.0, 50.0))  # no two locks have the same strands
    if kind == "BRAID":
        _plaited(build, (line, tangent, side, out), half, deep, (profile, closed), (first, last), begin)
    elif reach is None:
        _swept(build, (line, tangent, side, out), half, deep, (profile, closed), (first, last), bent, (0.02, split), begin if kind == "LOCK" else None)
    else:
        sheet(build, (line, tangent, side, out), half, deep, *reach, (0.02, split), rng)
    if more:
        for j in range(more):
            _swept(build, *_strand((line, tangent, side, out), half, deep, j, rng), section_of(kind, max(6, round_ // 2)), ("POINT", "POINT"), 0.0,
                   (split + 0.02 + (0.36 / more) * j, split + 0.02 + (0.36 / more) * (j + 0.9)), begin + 1.0 + j)
    axes = work.mirror if mirror is None else symmetry(mirror)
    axes = "".join(axis for axis in axes if float(np.abs(line[:, "XYZ".index(axis)]).max()) > 0.35 * float(half.max()))
    obj = new_object(work, build, name, colour=colour, axes=axes, smooth=kind not in {"FLAT", "BLADE"})
    if kind in {"LOCK", "BRAID"}:
        obj[LOCK] = True
    if kind == "LOCK":
        if host is not None:
            rounded(work, obj, host)
        if last == "POINT" and reach is None and (short := _knife(half / size, along[-1] - at)) is not None:
            work.note(f"the tip narrows within {shown(short[0])} pixels from a width of {shown(short[1])}, like a knife's; as a brush leaves it, it does so over "
                      + f"{3 * short[1]} or more: give the path a few more points there, and `width` falling numbers")
    if smooth and (where := _folded(line, tangent, half)) is not None:
        work.note(f"near [{spots[where, 0]:.0f}, {spots[where, 1]:.0f}] the path turns back so sharply that {obj.name!r} folds over itself: look at the points there, one may lie "
                  + "before the one it follows")
    if kind in {"FLAT", "BLADE"} or "FLAT" in {first, last}:
        soften(obj, 40.0)
    work.marks.append(spots)
    return told_of(work, obj)


def _reaches(tips: object, part: object, kind: str) -> tuple[Floats, Floats] | None:
    """How far along a lock each of its tips ends, and where each two of them part; None for a lock with one tip."""
    if tips is None or (isinstance(tips, int) and tips == 1):
        if part is not None:
            raise ValueError("part: it says where the `tips` of a LOCK part; give 2 or more of them")
        return None
    if kind != "LOCK":
        raise ValueError("tips: only a LOCK parts into tips")
    if isinstance(tips, (Sequence, np.ndarray)) and not isinstance(tips, str):
        if not 2 <= len(tips) <= 12:
            raise ValueError(f"tips: how far along the lock each of 2 to 12 tips ends, not {len(tips)} numbers")
        reach = np.array([number(entry, "tips", low=0.1, high=1.0) for entry in tips])
    else:
        count = whole(tips, "tips", low=1, high=12)
        reach = 1.0 - np.array([0.26, 0.0, 0.16, 0.08, 0.3, 0.04, 0.2, 0.1, 0.28, 0.02, 0.18, 0.12])[:count]
    parts = per_point(part, "part", len(reach) - 1, 0.55, low=0.05, high=0.95)
    late = parts > np.minimum(reach[1:], reach[:-1]) - 0.08
    if late.any():
        raise ValueError(f"part: tips {int(np.argmax(late))} and {int(np.argmax(late)) + 1} (from 0) would part after one of them has ended: "
                         + "it must be 0.08 or more before the shorter one's end")
    return reach, parts


def _folded(line: Floats, tangent: Floats, half: Floats) -> int | None:
    """Where a form is wider than the bend it takes, if anywhere; not at its ends, where it is thin or closed."""
    step = np.linalg.norm(np.diff(line, axis=0), axis=1)
    turned = np.arccos(np.clip(np.einsum("nk,nk->n", tangent[1:], tangent[:-1]), -1.0, 1.0))
    tight = turned * 0.5 * (half[1:] + half[:-1]) / np.maximum(step, 1e-12)
    inner = np.flatnonzero((turned > math.radians(25.0)) & (tight > 1.2))
    inner = inner[(inner > 0) & (inner < len(step) - 1)]
    return int(inner[np.argmax(tight[inner])]) if len(inner) else None


def _knife(half: Floats, left: Floats) -> tuple[int, int] | None:
    """How short the tip of a lock is for its width, both in pixels; None for one that is slender."""
    wide = 0.6 * float(half.max())
    full = np.flatnonzero(half >= wide)
    short = float(left[min(int(full[-1]) + 1, len(half) - 1)])
    return (round(short), round(2.0 * wide)) if wide > 6.0 and short < 2.4 * wide else None


_Frame = tuple[Floats, Floats, Floats, Floats]  # places along a line, and the way on, across and out at each


def _strand(frame: _Frame, half: Floats, deep: Floats, index: int, rng: np.random.Generator) -> tuple[_Frame, Floats, Floats]:
    """A thin strand of a lock: it starts within it, goes along beside the others and leaves it towards the tip."""
    line, _tangent, side, out = frame
    count = len(line)
    at = np.linspace(rng.uniform(0.12, 0.55), rng.uniform(0.76, 1.0), max(round(0.75 * count), 6)) * (count - 1)
    own = np.linspace(0.0, 1.0, len(at))

    def between(values: Floats) -> Floats:
        return np.column_stack([np.interp(at, np.arange(count), column) for column in values.reshape(count, -1).T])

    room, depth = between(half)[:, 0], between(deep)[:, 0]
    broad = float(half.max())
    which = (1.0 if index % 2 else -1.0) * rng.uniform(0.3, 0.75)
    across = which * room * (0.7 + 0.3 * np.sin(own * rng.uniform(2.0, 4.5) + rng.uniform(0.0, 6.0)))
    across = across + math.copysign(broad, which) * rng.uniform(0.25, 0.8) * own ** 2.5
    thin = broad * rng.uniform(0.2, 0.38) * np.clip(np.minimum(own / 0.3, (1.0 - own) / 0.62), 0.0, 1.0) ** 0.75
    over = depth * np.sqrt(np.clip(1.0 - (across / np.maximum(room, 1e-9)) ** 2, 0.0, 1.0)) + 0.1 * thin
    places = between(line) + between(side) * across[:, None] + between(out) * over[:, None]
    tangent: Floats = frames(places, closed=False, up=None)[0]
    out_: Floats = between(out)
    out_ -= np.einsum("nk,nk->n", out_, tangent)[:, None] * tangent
    out_ /= np.maximum(np.linalg.norm(out_, axis=1, keepdims=True), 1e-12)
    beside: Floats = np.cross(out_, tangent)
    return (places, tangent, beside, out_), thin, 0.6 * thin


def _swept(build: Build, frame: _Frame, half: Floats, deep: Floats, section: tuple[Floats, bool], ends: tuple[str, str], bent: float,
           columns: tuple[float, float], hair: float | None = None) -> None:
    """Sweep a cross-section along a line; its UVs lie between two columns of the picture. ``hair``: it is a lock, whose strands
    are to be painted, and where among all strands they begin."""
    line, tangent, side, out = frame
    profile, closed = section
    first, last = ends

    def ring(k: int, scale: float = 1.0, ahead: float = 0.0) -> Floats:
        x, y = profile[:, 0] * half[k] * scale, profile[:, 1] * (deep[k] if closed else 0.0) * scale
        y = y + (bent * profile[:, 1] * half[k] * scale if not closed else bent * (1.0 - profile[:, 0] ** 2) * half[k] * scale)
        return line[k] + ahead * tangent[k] + x[:, None] * side[k] + y[:, None] * out[k]

    rows: list[Floats] = []
    start_tip = end_tip = None
    order = range(len(line))
    if closed and first == "ROUND":
        rows += [ring(0, math.cos(a), -math.sin(a) * float(min(half[0], max(deep[0], 0.3 * half[0])))) for a in np.radians((67.5, 45.0, 22.5))]
        start_tip = line[0] - tangent[0] * min(half[0], max(deep[0], 0.3 * half[0]))
    elif first == "POINT":
        order, start_tip = range(1, len(line)), line[0]
    if last == "POINT":
        order, end_tip = range(order.start, len(line) - 1), line[-1]
    rows += [ring(k) for k in order]
    if closed and last == "ROUND":
        k = len(line) - 1
        reach = float(min(half[k], max(deep[k], 0.3 * half[k])))
        rows += [ring(k, math.cos(a), math.sin(a) * reach) for a in np.radians((22.5, 45.0, 67.5))]
        end_tip = line[k] + tangent[k] * reach
    gone = np.concatenate(([0.0], np.cumsum([float(np.linalg.norm(b.mean(axis=0) - a.mean(axis=0))) for a, b in itertools.pairwise(rows)])))
    flows: list[Floats | None] = [None] * len(rows)
    if hair is not None:
        across = hair + profile[:, 0] * float(half.max())
        flows = [np.column_stack([across, np.full(len(profile), far), np.abs(profile[:, 0]) ** 2]) for far in gone]
    table = np.array([np.arange(len(profile)) + build.add(row, flow) for row, flow in zip(rows, flows, strict=True)])
    around = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([profile, profile[:1]]) if closed else profile, axis=0), axis=1))))
    gone = gone / max(float(gone[-1]), 1e-12) if len(rows) > 1 else np.zeros(1)
    box = (columns[0], 0.1, columns[1], 0.9)
    if closed:
        table = np.column_stack([table, table[:, 0]])
    build.grid(table, box, across=around / around[-1], along=gone)
    u = box[0] + around / around[-1] * (box[2] - box[0])
    for at_start, tip, row, edge, beyond in ((True, start_tip, table[0], box[1], 0.02), (False, end_tip, table[-1], box[3], 0.98)):
        if tip is not None:
            point = build.add(tip, None if hair is None else np.array([[hair, 0.0 if at_start else float(np.linalg.norm(line[-1] - line[0])), 0.5]]))
            for c in range(len(row) - 1):
                pair = [int(row[c + 1]), int(row[c]), point] if at_start else [int(row[c]), int(row[c + 1]), point]
                spots_ = [(u[c + 1], edge), (u[c], edge)] if at_start else [(u[c], edge), (u[c + 1], edge)]
                build.face(pair, [*spots_, (0.5 * (u[c] + u[c + 1]), beyond)])
        elif closed and (first if at_start else last) == "FLAT":
            corners = [int(v) for v in row[:-1]]
            left = 0.02 if at_start else 0.12
            build.fan(corners[::-1] if at_start else corners, None, (left, 0.91, left + 0.08, 0.99))


_PLAIT = 2.7  # how many of its widths a plait takes until each strand is where it was


def _plaited(build: Build, frame: _Frame, half: Floats, deep: Floats, section: tuple[Floats, bool], ends: tuple[str, str], hair: float) -> None:
    """Three strands that cross over each other in turn along a line, together as wide and as thick as asked."""
    line, _tangent, side, out = frame
    gone = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1) / np.maximum(half[:-1] + half[1:], 1e-9))))
    for k in range(3):
        turn = 2.0 * math.pi * (gone / _PLAIT + k / 3.0)
        # Over and under twice for each time from side to side: so each goes over the middle, and under the next.
        place: Floats = line + (0.56 * half * np.sin(turn))[:, None] * side + (0.5 * deep * np.sin(2.0 * turn))[:, None] * out
        ahead, _normal, _arc = frames(place, closed=False, up=None)
        up: Floats = out - np.einsum("nk,nk->n", out, ahead)[:, None] * ahead
        up = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
        beside: Floats = np.cross(up, ahead)
        _swept(build, (place, ahead, beside, up), 0.52 * half, 0.6 * deep, section, ends, 0.0, (0.02 + 0.32 * k, 0.32 + 0.32 * k), hair + 3.0 * k)


def soften(obj: bpy.types.Object, angle: float) -> None:
    """Smooth faces, with edges sharper than ``angle`` degrees kept sharp."""
    mesh = cast(bpy.types.Mesh, obj.data)
    mesh.shade_smooth()
    mesh.set_sharp_from_angle(angle=math.radians(angle))


# -- From an outline ------------------------------------------------------------------------------


def _blown(mask: npt.NDArray[np.bool_]) -> Floats:
    """How far a skin held at a mask's border bulges at each cell: half a ball over a disc, soft everywhere."""
    height = np.zeros(mask.shape)
    right = mask.astype(np.float64)

    def spread(x: Floats) -> Floats:
        out = 4.0 * x
        out[1:] -= x[:-1]
        out[:-1] -= x[1:]
        out[:, 1:] -= x[:, :-1]
        out[:, :-1] -= x[:, 1:]
        return out * mask

    left = right.copy()
    way, size = left.copy(), float((left * left).sum())
    start = size
    for _round in range(4 * max(mask.shape)):
        if size <= 1e-8 * start:
            break
        moved = spread(way)
        step = size / float((way * moved).sum())
        height += step * way
        left -= step * moved
        after = float((left * left).sum())
        way, size = left + after / size * way, after
    return np.sqrt(np.maximum(height, 0.0))


def _apart(places: Floats, others: Floats) -> Floats:
    """How far each place is from the nearest of some others."""
    away = np.full(len(places), np.inf)
    for part in np.array_split(np.arange(len(others)), max(1, len(others) * len(places) // 4_000_000)):
        away = np.minimum(away, np.linalg.norm(places[:, None] - others[part][None], axis=2).min(axis=1))
    return away


def _beside(border: Floats, rows: Floats) -> Floats:
    """Places in rows that run within a closed line, so far off it each; none where the line's other side is nearer than that."""
    ahead = np.roll(border, -1, axis=0) - border
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    across = np.column_stack([-ahead[:, 1], ahead[:, 0]])
    ax, ay = border.T
    if float((ax * np.roll(ay, -1) - np.roll(ax, -1) * ay).sum()) < 0.0:  # which way round it was drawn
        across = -across
    inward = across + np.roll(across, 1, axis=0)
    inward /= np.maximum(0.5 * (inward ** 2).sum(axis=1, keepdims=True), 0.25)  # farther in at a corner, to be as far off both sides
    out = [np.empty((0, 2))]
    for row in rows:
        places = border + row * inward
        out.append(places[_apart(places, border) > 0.97 * row])
    return np.concatenate(out)


def _width_of(outline: Floats) -> float:
    """How wide a closed line is where it is narrow, about: that of its box, or less for a strip that lies aslant in it."""
    x, y = outline.T
    ahead = np.roll(outline, -1, axis=0)
    area = 0.5 * abs(float((x * ahead[:, 1] - ahead[:, 0] * y).sum()))
    long = float(np.linalg.norm(ahead - outline, axis=1).sum())
    return min(float(min(np.ptp(outline, axis=0))), 4.0 * area / max(long, 1e-9))


def form(work: Work, *, outline: object, thick: float | None = None, back: float = 1.0, profile: str = "ROUND", rim: float = 6,
         name: str = "Form", cell: float | None = None, depth: object = None, nearer: float = 0.0, smooth: bool = True,
         colour: object = None, mirror: object = None) -> dict[str, Any]:
    """A solid from its outline: blown up like a cushion (ROUND) or a plate with a soft rim (FLAT)."""
    kind = _one_of(profile, "profile", ("ROUND", "FLAT"))
    points = path_arg(outline, "outline", least=3)
    edge = smoothed(points, closed=True) if smooth and len(points) > 3 else points
    if min(np.ptp(edge, axis=0)) < _FINEST:
        raise ValueError(f"outline is under {_FINEST:g} pixels across: look closer, draw it larger, or use draw for a line")
    # What is small in the picture is worked out enlarged: a rib or a stone of a ruin far off has a form too.
    narrow = max(_width_of(edge), _FINEST)
    fine = max(_ACROSS / narrow, 1.0)
    edge = edge * fine
    span = np.ptp(edge, axis=0)
    grid = max(float(max(span)) / 48.0, 2.0) if cell is None else fine * number(cell, "cell", low=0.05, high=1000.0)
    if float(np.prod(span)) / grid ** 2 > 250_000:
        raise ValueError(f"cell: {grid / fine:g} pixels would make over half a million faces; use a larger one")
    closed = np.concatenate([edge, edge[:1]])
    border = resampled(closed, grid)[0][:-1]
    cover = filled(edge, 0.0, _Wide())
    scale = min(cover.scale, max(160.0, min(3.0 * float(max(span)) / (fine * narrow), 480.0)) / float(max(span)))
    shape = np.maximum(np.ceil(span * scale).astype(np.int64) + 4, 8)
    y, x = np.mgrid[0:shape[1], 0:shape[0]]
    low = edge.min(axis=0) - 2.0 / scale
    centres = np.column_stack([(x.ravel() + 0.5) / scale + low[0], (y.ravel() + 0.5) / scale + low[1]])
    bulge = _blown((cover.at(centres) > 0.5).reshape(x.shape))
    peak = float(bulge.max())
    if peak <= 0.0:
        raise ValueError("outline is too narrow to fill: use draw for a line")
    thickest = 2.0 * peak / (scale * fine)  # that of a ball, for a round outline
    half = 0.5 * (thickest if thick is None and kind == "ROUND" else number(12 if thick is None else thick, "thick", low=0.0, high=1e5))

    # Along the border, rows that run beside it, closer to each other where the form turns faster; inside a square grid. A rim
    # that is cut out of the grid alone is ragged.
    soft = fine * number(rim, "rim", low=0.0, high=1e4) if kind == "FLAT" else 0.0
    many = min(max(round(2.0 * soft / grid), 2), 4)
    rows = soft * (1.0 - np.cos(np.linspace(0.0, 0.5 * math.pi, many + 1)[1:])) if kind == "FLAT" else grid * np.array((0.2, 0.7))
    beside = _beside(border, rows[rows > 0.02 * grid])
    beside = beside[cover.at(beside) > 0.5]
    gx, gy = np.arange(edge[:, 0].min(), edge[:, 0].max(), grid) + 0.5 * grid, np.arange(edge[:, 1].min(), edge[:, 1].max(), grid) + 0.5 * grid
    inner = np.array(np.meshgrid(gx, gy)).reshape(2, -1).T
    inner = inner[cover.at(inner) > 0.99]
    if len(inner):
        away = _apart(inner, np.concatenate([border, beside]))
        inner = inner[away > 0.6 * grid]
    flat = np.concatenate([border, beside, inner])
    ring = [(k, (k + 1) % len(border)) for k in range(len(border))]
    spots_, _edges, faces, origin, _oe, _of = delaunay_2d_cdt([Vector(p) for p in flat.tolist()], ring, [], 1, 1e-5)
    found = np.array([spot[:] for spot in spots_], dtype=np.float64)
    on_border = np.array([any(k < len(border) for k in entry) for entry in origin])

    def between(spots: Floats) -> Floats:
        at = (spots - low) * scale - 0.5
        c, r = (np.clip(np.floor(at[:, k]).astype(np.int64), 0, bulge.shape[1 - k] - 2) for k in (0, 1))
        fx, fy = at[:, 0] - c, at[:, 1] - r
        return (1 - fy) * ((1 - fx) * bulge[r, c] + fx * bulge[r, c + 1]) + fy * ((1 - fx) * bulge[r + 1, c] + fx * bulge[r + 1, c + 1])

    high = between(found) / peak
    if kind == "FLAT":
        share = np.clip(_apart(found, border) / max(soft, 1e-6), 0.0, 1.0)
        high = np.sqrt(np.clip(share * (2.0 - share), 0.0, 1.0))
    high = np.where(on_border, 0.0, high)
    if _doubled(found):
        raise ValueError("outline crosses itself: draw it round once")

    far = depth_of(work, points, depth)
    size = work.view.pixel_size(far)
    toward = -work.view.direction
    middle = work.on_plane(found / fine, far - size * number(nearer, "nearer", low=-1e5, high=1e5))
    behind = number(back, "back", low=0.0, high=4.0)
    build = Build()
    wall = 0.25 * half if kind == "FLAT" else 0.0  # a plate has a side; a cushion comes to an edge
    front = build.add(middle + ((wall + (half - wall) * high) * size)[:, None] * toward)
    rear = build.add(middle - ((wall + (half - wall) * high * behind) * size)[:, None] * toward) if kind == "FLAT" else \
        build.add(middle[~on_border] - (half * high[~on_border] * behind * size)[:, None] * toward)
    if kind == "FLAT":
        other = rear + np.arange(len(found))
    else:
        other = np.where(on_border, front + np.arange(len(found)), 0)
        other[~on_border] = rear + np.arange(int((~on_border).sum()))
    wide = float(max(span))
    laid = 0.02 + 0.46 * (found - edge.min(axis=0)) / wide
    laid[:, 1] = 0.48 - laid[:, 1] + 0.02
    for face in faces:
        corners = list(face)
        a, b, c = found[corners[0]], found[corners[1]], found[corners[2]]
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0.0:  # y runs down in a picture
            corners.reverse()
        build.face([front + k for k in corners], [(float(laid[k, 0]), float(laid[k, 1])) for k in corners])
        build.face([int(other[k]) for k in reversed(corners)], [(float(laid[k, 0]) + 0.5, float(laid[k, 1])) for k in reversed(corners)])
    if kind == "FLAT":
        loop = _loop(faces, on_border)
        for k, (a, b) in enumerate(loop):
            u = 0.02 + 0.96 * np.array((k, k + 1)) / len(loop)
            build.face([front + a, front + b, int(other[b]), int(other[a])], [(u[0], 0.56), (u[1], 0.56), (u[1], 0.52), (u[0], 0.52)])
    axes = work.mirror if mirror is None else symmetry(mirror)
    axes = "".join(axis for axis in axes if not spans(middle[:, "XYZ".index(axis)]))
    obj = new_object(work, build, name, colour=colour, axes=axes)
    _quads(obj)
    if kind == "FLAT":
        soften(obj, 40.0)
    work.marks.append(closed / fine)
    return told_of(work, obj)


class _Wide:
    """A picture without edges, for outlines that go beyond the one shown."""

    width: int = 10**6
    height: int = 10**6


def _doubled(points: Floats) -> bool:
    return len(np.unique(np.round(points, 6), axis=0)) != len(points)


def _loop(faces: Sequence[Sequence[int]], on_border: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """The border's edges in order, as the faces go round them (y down)."""
    ways: dict[int, int] = {}
    seen: set[tuple[int, int]] = {(face[k - 1], face[k]) for face in faces for k in range(len(face))}
    for a, b in seen:
        if (b, a) not in seen and on_border[a] and on_border[b]:
            ways[a] = b
    if not ways:
        return []
    start = next(iter(ways))
    out, at = [], start
    while at in ways and len(out) <= len(ways):
        out.append((at, ways[at]))
        at = ways[at]
        if at == start:
            break
    return out


def _quads(obj: bpy.types.Object) -> None:
    """Join pairs of triangles into quads."""
    mesh = cast(bpy.types.Mesh, obj.data)
    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        _ = bmesh.ops.join_triangles(graph, faces=graph.faces[:], angle_face_threshold=math.radians(60.0),
                                     angle_shape_threshold=math.radians(50.0), cmp_uvs=True)
        graph.to_mesh(mesh)
    finally:
        graph.free()


# -- Round an axis --------------------------------------------------------------------------------


def _spans(line: Floats, heights: Floats) -> tuple[Floats, Floats]:
    """The middle and half the width of a closed (across, height) line at each height."""
    a, b = line, np.roll(line, -1, axis=0)
    crossed = (a[None, :, 1] <= heights[:, None]) != (b[None, :, 1] <= heights[:, None])
    rise = np.where(a[:, 1] == b[:, 1], 1.0, b[:, 1] - a[:, 1])
    at = a[None, :, 0] + (heights[:, None] - a[None, :, 1]) / rise * (b[:, 0] - a[:, 0])
    low, high = np.where(crossed, at, np.inf).min(axis=1), np.where(crossed, at, -np.inf).max(axis=1)
    return 0.5 * (low + high), 0.5 * (high - low)


def _completed(points: Floats, view: View, axes: str) -> Floats:
    """An outline drawn on one side of the middle and up to it, with its other half when it is to be mirrored there."""
    right = view.view_to_world[:3, 0]
    if not any(abs(float(right["XYZ".index(axis)])) > 0.99 for axis in axes):
        return points
    middle = float(view.project(np.zeros((1, 3)))[0][0, 0])
    away = points[:, 0] - middle
    slack = max(2.0, 0.05 * float(np.abs(away).max()))
    near = np.abs(away) <= slack
    if near.sum() < 2 or near.all() or (away.min() < -slack and away.max() > slack):
        return points
    start = int(np.flatnonzero(near & ~np.roll(near, -1))[0])
    turned, at_middle = np.roll(points, -start, axis=0), np.roll(near, -start)
    end = int(np.flatnonzero(at_middle[1:])[0]) + 1
    if not at_middle[end:].all():
        return points  # it leaves the middle twice
    half = turned[:end + 1].copy()
    half[[0, -1], 0] = middle
    other = half[-2:0:-1].copy()
    other[:, 0] = 2.0 * middle - other[:, 0]
    return np.concatenate([half, other])


def block(work: Work, *, outline: object, side: object, side_view: str, square: float = 0.0, rows: int = 24, around: int = 24,
          smooth: bool = True, name: str = "Form", colour: object = None, mirror: object = None) -> dict[str, Any]:
    """A solid from its outlines in two views square to each other: rings from top to bottom, as wide as the one and as
    deep as the other says. Seen from above, they run from back to front: a foot has its form from its sole and its side."""
    first, second = work.view, held(side_view).view
    turns = [view.view_to_world[:3, :3] for view in (first, second)]
    up = turns[0][:, 1]
    lies = abs(float(up @ turns[1][:, 0])) > 0.999  # what is up in this view runs across in the other
    if first.perspective or second.perspective or abs(float(turns[0][:, 2] @ turns[1][:, 2])) > 0.02 or not (lies or float(up @ turns[1][:, 1]) > 0.999):
        raise ValueError("block needs two views without perspective and square to each other, such as 'front' and 'right', or 'top' and 'right': "
                         "'outline' in this one, 'side' in 'side_view'")
    across = (turns[0][:, 0], turns[1][:, 1 if lies else 0])
    axes = work.mirror if mirror is None else symmetry(mirror)
    lines: list[Floats] = []
    for arg, given, view, way in (("outline", outline, first, across[0]), ("side", side, second, across[1])):
        points = _completed(path_arg(given, arg, least=3), view, axes)
        places = place_at(view, smoothed(points, closed=True) if smooth else points, 1.0)
        lines.append(np.column_stack([places @ way, places @ up]))
    tops, lows = [float(line[:, 1].max()) for line in lines], [float(line[:, 1].min()) for line in lines]
    if min(tops[0] - lows[0], tops[1] - lows[1]) <= 0.0:
        raise ValueError("block: an outline has no height")
    if max(abs(tops[0] - tops[1]), abs(lows[0] - lows[1])) > 0.15 * (tops[0] - lows[0]):
        work.note("the two outlines are not as high as each other: the side was stretched to fit the first")
    lines[1][:, 1] = lows[0] + (lines[1][:, 1] - lows[1]) * (tops[0] - lows[0]) / (tops[1] - lows[1])
    count, cells = whole(rows, "rows", low=3, high=512), whole(around, "around", low=4, high=512)
    heights = 0.5 * (tops[0] + lows[0]) + 0.5 * (tops[0] - lows[0]) * np.cos((np.arange(count) + 0.5) * math.pi / count)
    wide, deep = _spans(lines[0], heights), _spans(lines[1], heights)
    turn = np.linspace(0.0, 2.0 * math.pi, cells, endpoint=False)
    power = 2.0 / (2.0 + 6.0 * number(square, "square", low=0.0, high=1.0))
    x, y = np.sign(np.cos(turn)) * np.abs(np.cos(turn)) ** power, np.sign(np.sin(turn)) * np.abs(np.sin(turn)) ** power
    right, back = across
    build = Build()

    def ring(k: int) -> Floats:
        return heights[k] * up + (wide[0][k] + wide[1][k] * x)[:, None] * right + (deep[0][k] + deep[1][k] * y)[:, None] * back

    table = np.array([np.arange(cells) + build.add(ring(k)) for k in range(count)])
    tips = [build.add(ring(k).mean(axis=0) + (end - heights[k]) * up) for k, end in ((0, tops[0]), (-1, lows[0]))]
    if float(np.linalg.det(np.array((right, back, up)))) > 0.0:
        table = table[:, ::-1]
    build.grid(np.column_stack([table, table[:, 0]]), (0.02, 0.1, 0.98, 0.9))
    build.fan([int(v) for v in table[0][::-1]], tips[0], (0.02, 0.91, 0.1, 0.99))
    build.fan([int(v) for v in table[-1]], tips[1], (0.12, 0.91, 0.2, 0.99))
    middle = np.concatenate(build.verts).mean(axis=0)
    size = np.ptp(np.concatenate(build.verts), axis=0)
    axes = "".join(axis for axis in axes if abs(float(middle["XYZ".index(axis)])) > 0.35 * float(size["XYZ".index(axis)]))
    obj = new_object(work, build, name, colour=colour, axes=axes)
    soften(obj, 60.0)
    work.marks.append(path_arg(outline, "outline"))
    return told_of(work, obj)


def _pleated(round_: int, many: int, vary: float, seed: int) -> tuple[Floats, Floats, Floats]:
    """Round a form with pleats: the angle of each corner, how far in it lies (0 a crest, 1 the deepest valley), and how far down that begins."""
    if not many:
        return np.linspace(0.0, 2.0 * math.pi, round_, endpoint=False), np.zeros(round_), np.zeros(round_)
    chance = np.random.default_rng(seed)
    widths = 1.0 + 0.5 * vary * chance.uniform(-1.0, 1.0, many)
    edges = 2.0 * math.pi * np.concatenate(([0.0], np.cumsum(widths))) / widths.sum()
    deep = 1.0 - 0.6 * vary * chance.uniform(0.0, 1.0, many)
    starts = np.where(np.arange(many) % 3 == 1, 0.5 * vary * chance.uniform(0.0, 1.0, many), 0.0)
    phase = np.arange(round_) * (many / round_)
    pleat = np.floor(phase + 1e-9).astype(np.int64)
    within = phase - pleat
    valley = (pleat + (within > 0.5)) % many
    wave = (1.0 - vary) * np.abs(2.0 * within - 1.0) + vary * (0.5 + 0.5 * np.cos(2.0 * math.pi * within))  # pressed pleats are sharp, falling cloth is round
    return edges[pleat] + (edges[pleat + 1] - edges[pleat]) * within, wave * deep[valley], starts[valley]


def revolve(work: Work, *, profile: object, axis: object = None, sides: int = 32, deep: float = 1.0, name: str = "Form",
            depth: object = None, nearer: float = 0.0, smooth: bool = True, close: bool | None = None, pleats: int = 0,
            fold: float | None = None, vary: float = 0.0, seed: int = 0, hang: float = 0.0, petals: int = 0, cut: float | None = None,
            tip: float = 0.4, shift: float = 0.0, colour: object = None, mirror: object = None) -> dict[str, Any]:
    """A form turned on an axis from the line of its side: vases, columns, domes, skirts, hats, wheels."""
    points = path_arg(profile, "profile", least=2)
    round_ = whole(sides, "sides", low=3, high=1024)
    many = whole(pleats, "pleats", low=0, high=128)
    if many:  # a row of faces' corners on each crest and in each valley
        round_ = 2 * many * max(2, math.ceil(round_ / (2 * many)))
    leaves = whole(petals, "petals", low=0, high=128)
    if leaves == 1:
        raise ValueError("petals: 2 or more, or 0 for a level end")
    if leaves and not many:  # the same on each tip and in each notch
        round_ = 2 * leaves * max(4, math.ceil(round_ / (2 * leaves)))
    if axis is None:
        start = np.array((points[0, 0] if abs(points[0, 0] - points[-1, 0]) < 1.0 else points[:, 0].min(), points[0, 1]))
        ends = np.array([start, start + (0.0, 100.0)])
    else:
        ends = path_arg(axis, "axis", least=2)[:2]
        if np.allclose(ends[0], ends[1]):
            raise ValueError("axis: its two pixels are the same")
    line = smoothed(points) if smooth and len(points) > 2 else points
    way = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    along = (line - ends[0]) @ way
    signed = (line - ends[0]) @ np.array((-way[1], way[0]))
    if signed.max() > 1.0 and signed.min() < -1.0:
        raise ValueError("profile crosses the axis: draw only one side of the form")
    away = np.abs(signed)
    if len(line) > len(points):  # a soft line swings out past its points: next to nothing on a vase, twice its width on a pole
        drawn = np.abs((points - ends[0]) @ np.array((-way[1], way[0])))
        each = (len(line) - 1) // (len(points) - 1)
        low, high = np.repeat(np.minimum(drawn[:-1], drawn[1:]), each), np.repeat(np.maximum(drawn[:-1], drawn[1:]), each)
        away[:-1] = np.clip(away[:-1], 0.9 * low, 1.1 * high)
    marks = np.linspace(along.min(), along.max(), 9)
    spots = ends[0] + marks[:, None] * way
    leans = _leaning(work, spots, marks, depth if isinstance(depth, str) else None) if depth is None or isinstance(depth, str) else None
    far, slope = leans if leans is not None else (depth_of(work, points, depth) if depth is not None else _depth_round(work, spots), 0.0)
    size = work.view.pixel_size(far)
    base = work.on_plane(ends[:1], far - size * number(nearer, "nearer", low=-1e5, high=1e5))[0]
    ahead = work.step(way, far)[0]
    ahead = ahead / np.linalg.norm(ahead)
    toward = -work.view.direction
    side = np.cross(ahead, toward)
    if slope:  # its length as drawn, its way as the limb goes
        slope = min(max(slope / size, -1.5), 1.5)
        ahead = ahead - slope * toward
        toward = np.cross(side, ahead) / np.linalg.norm(ahead)
    turn, waves, begins = _pleated(round_, many, number(vary, "vary", low=0.0, high=1.0), whole(seed, "seed", low=0, high=1_000_000))
    off = np.zeros(round_)  # from the middle of its petal, 0 to 1
    if leaves:
        first = 0.5 * math.pi + (number(shift, "shift", low=-1.0, high=1.0) - 0.5) * 2.0 * math.pi / leaves  # a tip before the viewer
        if not many:
            turn = first + turn
        off = np.abs(2.0 * np.mod((turn - first) * leaves / (2.0 * math.pi) + 1e-9, 1.0) - 1.0)
        if not many:  # each is a leaf that is round across: it lies further in towards its notches
            waves = off * off
    squash = number(deep, "deep", low=0.0, high=100.0)
    build = Build()
    rows: list[Any] = []
    gone = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(np.column_stack([along, away]), axis=0), axis=1))))
    # Cloth held at its start: the folds open towards the end, crests out and valleys in.
    deepest = 0.18 * float(away.max()) if fold is None else number(fold, "fold", low=0.0, high=1e4)
    share = gone / max(float(gone[-1]), 1e-9)
    folds = deepest * np.power(np.clip((share[:, None] - begins) / (1.0 - begins), 0.0, 1.0), 0.8)
    # Cloth on a limb that lies: what is under it falls straight down, the farther from where it is held the more.
    down = np.array((0.0, 0.0, -1.0)) - ahead * -float(ahead[2])
    under = 0.5 + 0.5 * (np.cos(turn) * float(side @ down) + np.sin(turn) * float(toward @ down)) / max(float(np.linalg.norm(down)), 1e-9)
    falls = np.array((0.0, 0.0, -1.0)) * (size * number(hang, "hang", low=0.0, high=1e4) * float(np.linalg.norm(down)) * np.power(under, 1.6))[:, None]
    if leaves:
        # The rows of the cloth end sooner beside the notches: its edge is a row of its faces, however deep the cut.
        most = float(gone[-1])
        deep_cut = number(0.25 * most if cut is None else cut, "cut", low=0.0, high=1e5)
        if deep_cut > 0.9 * most:
            raise ValueError(f"cut: {deep_cut:g} pixels, but the cloth is only {most:.0f} long")
        sharp = number(tip, "tip", low=0.0, high=1.0)
        shares = share[:, None] * (1.0 - deep_cut / most * (sharp * off + (1.0 - sharp) * (1.0 - np.sqrt(np.maximum(1.0 - off * off, 0.0)))))
        along, away = np.interp(shares, share, along), np.interp(shares, share, away)
        folds = deepest * np.power(np.clip((shares - begins) / (1.0 - begins), 0.0, 1.0), 0.8 if many else 1.5)
        if away.min() < 0.75:
            raise ValueError("petals: the profile must not touch the axis")
        for step, reach, inward, late in zip(along, away, folds, shares, strict=True):
            circle = np.cos(turn)[:, None] * side + squash * np.sin(turn)[:, None] * toward
            out = reach - np.minimum(inward, 0.9 * reach) * waves
            rows.append(build.add(base + size * step[:, None] * ahead + size * out[:, None] * circle + falls * late[:, None]**1.5) + np.arange(round_))
    for step, reach, inward, late in zip(along, away, folds, share, strict=True) if not leaves else ():
        middle = base + ahead * step * size
        if reach < 0.75:
            rows.append(np.full(round_, build.add(middle)))
        else:
            circle = np.cos(turn)[:, None] * side + squash * np.sin(turn)[:, None] * toward
            out = reach - np.minimum(inward, 0.9 * reach) * waves
            rows.append(build.add(middle + size * out[:, None] * circle + falls * late**1.5) + np.arange(round_))
    table = np.array(rows)
    if signed.sum() * 1.0 == 0.0:
        raise ValueError("profile lies on the axis")
    table = np.column_stack([table, table[:, 0]])
    box = (0.02, 0.22, 0.98, 0.98)
    build.grid(table[:, ::-1], box, along=gone / gone[-1])
    if not (many or leaves) if close is None else close:
        for row, left, back in ((table[0], 0.02, False), (table[-1], 0.24, True)):
            corners = [int(v) for v in row[:-1]]
            if len(set(corners)) > 1:
                build.fan(corners if not back else corners[::-1], None, (left, 0.02, left + 0.18, 0.2))
    axes = work.mirror if mirror is None else symmetry(mirror)
    axes = "".join(entry for entry in axes if abs(float(base["XYZ".index(entry)])) > size * float(np.max(away)))
    obj = new_object(work, build, name, colour=colour, axes=axes)
    faced_out(obj)
    soften(obj, 50.0)
    work.marks += [points, ends]
    return told_of(work, obj)


def faced_out(obj: bpy.types.Object) -> None:
    mesh = cast(bpy.types.Mesh, obj.data)
    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        _ = bmesh.ops.recalc_face_normals(graph, faces=graph.faces[:])
        graph.to_mesh(mesh)
    finally:
        graph.free()


# -- Solids ---------------------------------------------------------------------------------------


def _solid(kind: str, build: Build, size: Floats, cells: int) -> None:
    half = 0.5 * size
    if kind in {"BALL", "BOX"}:
        # Six squares, laid out three by two; a ball is a box drawn onto a sphere, which sculpts evenly.
        steps = cells if kind == "BALL" else 1
        line = np.linspace(-1.0, 1.0, steps + 1)
        if kind == "BALL":
            line = np.tan(line * math.pi / 4.0)
        known: dict[tuple[float, ...], int] = {}
        for k, (axis, sign) in enumerate((axis, sign) for axis in range(3) for sign in (1.0, -1.0)):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            table = np.zeros((steps + 1, steps + 1), dtype=np.int64)
            for r in range(steps + 1):
                for c in range(steps + 1):
                    point = np.zeros(3)
                    point[axis], point[a], point[b] = sign, line[c] * sign, line[r]
                    if kind == "BALL":
                        point /= np.linalg.norm(point)
                    key = tuple(np.round(point, 6) + 0.0)
                    if key not in known:
                        known[key] = build.add(point * half)
                    table[r, c] = known[key]
            left, low = (k % 3) / 3.0, (k // 3) / 2.0
            build.grid(table, (left + 0.01, low + 0.01, left + 1.0 / 3.0 - 0.01, low + 0.49))
        return
    if kind == "PLANE":
        line = np.linspace(-1.0, 1.0, cells + 1)
        x, y = np.meshgrid(line, line)
        build.add(np.column_stack([x.ravel() * half[0], y.ravel() * half[1], np.zeros(x.size)]))
        build.grid(np.arange(x.size).reshape(x.shape), (0.0, 0.0, 1.0, 1.0))
        return
    turn = np.linspace(0.0, 2.0 * math.pi, cells, endpoint=False)
    circle = np.column_stack([np.cos(turn), np.sin(turn)])
    if kind == "RING":
        tube = np.linspace(0.0, 2.0 * math.pi, max(cells // 3, 8), endpoint=False)
        thick = float(half[2])
        table = np.array([build.add(np.column_stack([circle * (half[:2] - thick + thick * math.cos(a)), np.full(cells, thick * math.sin(a))]))
                          + np.arange(cells) for a in tube])
        table = np.column_stack([np.concatenate([table, table[:1]]), np.concatenate([table[:, 0], table[:1, 0]])])
        build.grid(table, (0.02, 0.02, 0.98, 0.98))
        return
    low = build.add(np.column_stack([circle * half[:2], np.full(cells, -half[2])])) + np.arange(cells)
    build.fan([int(v) for v in low[::-1]], None, (0.02, 0.02, 0.4, 0.4))
    if kind == "CONE":
        tip = build.add(np.array((0.0, 0.0, half[2])))
        build.fan([int(v) for v in low], tip, (0.45, 0.02, 0.98, 0.98))
        return
    high = build.add(np.column_stack([circle * half[:2], np.full(cells, half[2])])) + np.arange(cells)
    build.fan([int(v) for v in high], None, (0.42, 0.02, 0.8, 0.4))
    build.grid(np.array([np.append(low, low[0]), np.append(high, high[0])]), (0.02, 0.45, 0.98, 0.98))


def add(work: Work, *, kind: str = "BALL", at: object = None, size: object = None, metres: object = None, cells: int | None = None,
        name: str | None = None, rest: bool = False, depth: object = None, nearer: float = 0.0, colour: object = None,
        mirror: object = None) -> dict[str, Any]:
    """A simple solid, square to the world, at a pixel: BALL, BOX, CYLINDER, CONE, PLANE or RING."""
    form_ = _one_of(kind, "kind", SOLIDS)
    spot = np.array((0.5 * work.view.width, 0.5 * work.view.height)) if at is None else point_arg(at, "at")
    if size is not None and metres is not None:
        raise ValueError("give 'size' (pixels) or 'metres', not both")
    given = metres if metres is not None else 200 if size is None else size
    label = "metres" if metres is not None else "size"
    listed = isinstance(given, (Sequence, np.ndarray)) and not isinstance(given, str)
    values = [number(v, label, low=1e-6, high=1e6) for v in cast("Sequence[object]", given)] if listed else [number(given, label, low=1e-6, high=1e6)] * 3
    if len(values) == 2 and form_ != "PLANE":  # as wide as it is deep
        values = [values[0], *values]
    if len(values) not in ((2, 3) if form_ == "PLANE" else (3,)):
        raise ValueError(f"{label} must be one number, [width, height] or [width, depth, height]")
    box = np.array([*values, 0.0][:3])
    if form_ == "RING" and not listed:
        box[2] *= 0.15
    if rest:
        places, _normals = work.places(spot[None], None)
        if not np.isfinite(places).all():
            raise ValueError("rest: nothing shows at that pixel to stand on")
        centre: Floats = places[0]
        far = float(work.view.project(places)[1][0])
    else:
        far = depth_of(work, spot[None], depth)
        centre = work.on_plane(spot[None], far)[0]
        if form_ == "PLANE" and depth is None and work.view.perspective and not np.isfinite(work.places(spot[None], None)[0]).all():
            # Where nothing is yet, a ground lies at height 0, on which one stands ('stand').
            way = centre - work.view.eye
            if centre[2] != work.view.eye[2] and 0.0 < (reach := -float(work.view.eye[2]) / float(way[2])) < 1e4:
                centre = work.view.eye + way * reach
                centre[2] = 0.0
                far = float(work.view.project(centre[None])[1][0])
    pixel = work.view.pixel_size(far)
    if metres is None:
        box = box * pixel
    centre = centre - work.view.direction * pixel * number(nearer, "nearer", low=-1e5, high=1e5)
    if rest:
        centre = centre + np.array((0.0, 0.0, 0.5 * (box[2] if form_ != "PLANE" else 0.0)))
    default = {"BALL": 16, "BOX": 1, "PLANE": 32}.get(form_, 32)
    count = default if cells is None else whole(cells, "cells", low=3 if form_ in {"CYLINDER", "CONE", "RING"} else 1, high=1024)
    build = Build()
    _solid(form_, build, box, count)
    build.verts = [entry + centre for entry in build.verts]
    axes = work.mirror if mirror is None else symmetry(mirror)
    axes = "".join(axis for axis in axes if abs(float(centre["XYZ".index(axis)])) > 0.05 * float(box["XYZ".index(axis)]))
    obj = new_object(work, build, name or form_.title(), origin=centre, smooth=form_ in {"BALL", "RING", "PLANE"}, colour=colour, axes=axes)
    if form_ in {"CYLINDER", "CONE"}:
        soften(obj, 40.0)
    return told_of(work, obj)


# -- Point by point -------------------------------------------------------------------------------


def poly(work: Work, *, points: object, faces: object = None, on: str | None = None, name: str = "Form", space: str = "PICTURE",
         depth: object = None, nearer: float = 0.0, onto: object = None, foot: float | None = None, spread: float = 0, colour: object = None,
         smooth: bool = False, mirror: object = None) -> dict[str, Any]:
    """Faces given corner by corner: a new thing, or more of an old one (``on``), its near points welded to it. Or a solid round the points."""
    kind = _one_of(space, "space", ("PICTURE", "WORLD"))
    if kind == "WORLD":
        given = np.array([[number(v, f"points[{k}]") for v in cast("Sequence[object]", entry)]
                          for k, entry in enumerate(cast("Sequence[object]", points))])
        if given.ndim != 2 or given.shape[1] != 3:
            raise ValueError("points must be [x, y, z] each, in metres, for space 'WORLD'")
        places = given
    else:
        flat, off = with_nearer(cast("Sequence[Any]", points), "points")
        off = off + number(nearer, "nearer", low=-1e5, high=1e5)
        spots = path_arg(flat, "points", least=3)
        far = depth_of(work, spots, depth)
        size = work.view.pixel_size(far)
        places = work.on_plane(spots, far - size * off)
        if onto is not None and onto is not False:
            host = work.alone = None if onto is True else work.named(onto)
            shown_, normals = work.places(spots, host)
            good = np.isfinite(shown_).all(axis=1)
            places[good] = shown_[good] + normals[good] * (size * off[good])[:, None]
        work.marks.append(spots)
    solid = isinstance(faces, str)
    if solid and faces.upper() != "HULL":
        raise ValueError(f"faces must be lists of point numbers, or HULL for a solid round the points, not {shown(faces)}")
    if solid:
        if foot is not None:
            places = _down_to(places, number(foot, "foot"), number(spread, "spread", low=0.0))
        places, faces = _hull(places)
    elif foot is not None or spread:
        raise ValueError("foot and spread go with faces HULL: a solid that stands on the ground")
    listed = [list(range(len(places)))] if faces is None else [list(cast("Sequence[int]", face)) for face in cast("Sequence[object]", faces)]
    for k, face in enumerate(listed):
        if len(face) < 3 or any(isinstance(v, bool) or not isinstance(cast(object, v), int) or not 0 <= v < len(places) for v in face) or len(set(face)) != len(face):
            raise ValueError(f"faces[{k}] must be 3 or more different numbers of points, 0 to {len(places) - 1}, not {shown(face)}")
    build = Build()
    build.add(places)
    low, high = places.min(axis=0), places.max(axis=0)
    turn = work.view.view_to_world[:3, :3]
    laid = places @ turn[:, :2]
    laid = 0.02 + 0.96 * (laid - laid.min(axis=0)) / max(float(np.ptp(laid, axis=0).max()), 1e-12)
    for face in listed:
        spots_ = [(float(laid[k, 0]), float(laid[k, 1])) for k in face]
        if solid:  # what is turned from the viewer beside what is turned to them, or both would lie on one place
            (ax, ay), (bx, by), (cx, cy) = spots_
            away = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0.0
            spots_ = [(0.5 * u + (0.5 if away else 0.0), v) for u, v in spots_]
        build.face(face, spots_)
    axes = work.mirror if mirror is None else symmetry(mirror)
    if on is None:
        axes = "".join(a for a in axes if low["XYZ".index(a)] > 0.0 or high["XYZ".index(a)] < 0.0)
        obj = new_object(work, build, name, smooth=bool(smooth), colour=colour, axes=axes)
        return told_of(work, obj)
    obj = work.named(on)
    mesh = work.editable(obj)
    if mesh.shape_keys is not None:
        raise ValueError(f"{obj.name!r} has shape keys: adding faces to it would break them")
    _joined(work, obj, build, -1.0 if solid else 0.35 * _shortest(places, listed))  # a solid stays one of its own
    work.touch(obj)
    return {"on": obj.name, "faces": len(cast(bpy.types.Mesh, obj.data).polygons), "added": len(listed)}


def _down_to(places: Floats, foot: float, spread: float) -> Floats:
    """Places, and each again at the height ``foot``, that many metres farther out from their middle."""
    if not (places[:, 2] > foot).any():
        raise ValueError(f"foot: all points lie below {foot:g} metres")
    away = places[:, :2] - places[:, :2].mean(axis=0)
    away *= spread / np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
    down = np.column_stack([places[:, :2] + away, np.full(len(places), foot)])
    return np.concatenate([places, down[places[:, 2] > foot]])


def _hull(places: Floats) -> tuple[Floats, list[list[int]]]:
    """The convex solid round places: its corners, and its triangles, turned outwards."""
    graph = bmesh.new()
    try:
        for place in places:
            _ = graph.verts.new(place.tolist())
        _ = bmesh.ops.convex_hull(graph, input=list(graph.verts))
        bmesh.ops.delete(graph, geom=[vert for vert in graph.verts if not vert.link_faces], context='VERTS')
        _ = bmesh.ops.recalc_face_normals(graph, faces=list(graph.faces))
        graph.verts.index_update()
        corners = np.array([vert.co[:] for vert in graph.verts], dtype=np.float64).reshape(-1, 3)
        size = float(np.ptp(places, axis=0).max())
        if len(corners) < 4 or abs(graph.calc_volume()) < 1e-6 * size ** 3:
            raise ValueError("faces HULL: the points lie in one plane; give some a 'nearer', or a 'foot'")
        return corners, [[vert.index for vert in face.verts] for face in graph.faces]
    finally:
        graph.free()


def _shortest(places: Floats, faces: Sequence[Sequence[int]]) -> float:
    return min(float(np.linalg.norm(places[face[k]] - places[face[k - 1]])) for face in faces for k in range(len(face)))


def _joined(work: Work, obj: bpy.types.Object, build: Build, weld: float) -> None:
    """Add faces to a mesh; new points within ``weld`` metres of its own become those."""
    mesh = cast(bpy.types.Mesh, obj.data)
    del work
    matrix = np.linalg.inv(np.array(cast(Any, obj.matrix_world), dtype=np.float64))
    local = build.points() @ matrix[:3, :3].T + matrix[:3, 3]
    limit = weld * float(np.cbrt(abs(np.linalg.det(matrix[:3, :3]))))
    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        old = np.array([vert.co[:] for vert in graph.verts]).reshape(-1, 3)
        graph.verts.ensure_lookup_table()
        corners: list[Any] = []
        for point in local:
            near = int(np.linalg.norm(old - point, axis=1).argmin()) if len(old) else -1
            corners.append(graph.verts[near] if near >= 0 and np.linalg.norm(old[near] - point) <= limit else None)
        for k, corner in enumerate(corners):
            if corner is None:
                corners[k] = graph.verts.new(local[k].tolist())
        layer = graph.loops.layers.uv.active
        at = 0
        for face in build.faces:
            verts = [corners[k] for k in face]
            spots, at = build.uvs[at:at + len(face)], at + len(face)
            if len(set(verts)) < 3 or graph.faces.get(verts) is not None:
                continue
            made = graph.faces.new(verts)
            made.smooth = bool(len(mesh.polygons)) and mesh.polygons[0].use_smooth
            if layer is not None:
                for loop, spot in zip(made.loops, spots, strict=True):
                    loop[layer].uv = spot
        graph.normal_update()
        graph.to_mesh(mesh)
    finally:
        graph.free()


# -- Landscape ------------------------------------------------------------------------------------


def _spacing(mesh: bpy.types.Mesh, ground: Floats, near: Ints) -> float:
    """How far apart a ground's vertices are, by its edges between some of them."""
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, ends))
    ends = ends.reshape(-1, 2)
    chosen = np.zeros(len(ground), dtype=bool)
    chosen[near] = True
    ends = ends[chosen[ends].all(axis=1)]
    return float(np.median(np.linalg.norm(ground[ends[:, 0]] - ground[ends[:, 1]], axis=1))) if len(ends) else 0.0


def ridge(work: Work, *, skyline: object, away: object = None, width: float = 200, sharp: float = 0.5, rough: float = 0.3,
          on: str | None = None, seed: int = 0) -> dict[str, Any]:
    """Raise a ground mesh into hills or mountains whose top follows a line drawn in the picture."""
    points = path_arg(skyline, "skyline", least=2)
    view = work.view
    if on is None and work.on is None:
        found = [obj for obj in visible() if obj.type == 'MESH']
        if len(found) != 1:
            raise ValueError("ridge needs 'on', the ground's name")
        on = found[0].name
    obj = work.named(on if on is not None else work.on)
    mesh = work.editable(obj)
    line, _along = resampled(smoothed(points), 3.0)
    if away is None:
        far = work.held.focus_depth
    elif isinstance(away, (int, float)):
        far = number(away, "away", low=1e-3)
    else:
        far = work.depth_near(point_arg(away, "away")[None], obj)
    tops = work.on_plane(line, far)
    reach = 0.5 * number(width, "width", low=1.0, high=1e5) * view.pixel_size(far)
    if view.perspective and reach > 0.8 * far:
        raise ValueError("width: the ridge would reach the viewer; make it narrower, or further 'away'")
    world = work.world(obj, mesh)
    # Along the ground, the line is a wall square to the view; heights fall away from it on both sides.
    a, b = tops[:-1], tops[1:]
    ground = world[:, :2]
    best, height = np.full(len(world), np.inf), np.zeros(len(world))
    low, high = tops[:, :2].min(axis=0) - reach, tops[:, :2].max(axis=0) + reach
    near = np.flatnonzero(((ground > low) & (ground < high)).all(axis=1))
    for k in range(len(a)):
        along = b[k, :2] - a[k, :2]
        t = np.clip(((ground[near] - a[k, :2]) @ along) / max(float(along @ along), 1e-12), 0.0, 1.0)
        gap = np.linalg.norm(ground[near] - a[k, :2] - t[:, None] * along, axis=1)
        closer = gap < best[near]
        at = near[closer]
        best[at] = gap[closer]
        height[at] = (a[k, 2] + t * (b[k, 2] - a[k, 2]))[closer]
    share = np.clip((best - 0.75 * _spacing(mesh, ground, near)) / reach, 0.0, 1.0)  # the vertices next to the line are its crest
    peak = number(sharp, "sharp", low=0.0, high=1.0)
    fall = (1.0 - peak) * (1.0 - share * share * (3.0 - 2.0 * share)) + peak * (1.0 - share) ** 1.6
    break_ = number(rough, "rough", low=0.0, high=1.0)
    if break_ > 0.0:
        flat = np.column_stack([ground, np.zeros(len(ground))])
        lumps = sum(0.5 ** k * (noise_at(flat / (reach * 0.35 / 2.1 ** k), whole(seed, "seed", low=0, high=10**6) + 7 * k) - 0.5) for k in range(3))
        # None on the crest itself: it is to be where it was drawn.
        fall = np.clip(fall * (1.0 + 1.1 * break_ * cast(Any, lumps) * np.clip(4.0 * share, 0.0, 1.0)), 0.0, 1.0)
    target = np.where(np.isfinite(best), world[:, 2] + (height - world[:, 2]) * fall, world[:, 2])
    raised = np.maximum(target, world[:, 2])
    step = np.zeros(world.shape)
    step[:, 2] = raised - world[:, 2]
    moved = offset(work, obj, step)
    if not moved:
        raise ValueError(f"nothing of {obj.name!r} is under this line {far:.3g} m away, or it is higher already; the ground there "
                         "must be within the ridge's 'width'")
    crest = int((best < 1.5 * reach * 0.1).sum())
    if crest < 0.3 * len(np.unique(np.round(tops[:, :2] / (0.2 * reach)), axis=0)):
        work.note(f"{obj.name!r} is coarse for a ridge this narrow: its top will not follow the line closely")
    work.marks.append(line)
    return {"on": obj.name, "vertices": moved, "highest": round(float(raised.max()), 3), "metres_away": round(far, 2)}
