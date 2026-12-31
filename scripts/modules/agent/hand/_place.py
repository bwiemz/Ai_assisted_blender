# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Steps of ``agent.hand.do`` that arrange whole things in the picture: put, turn, size, copy, scatter, remove."""

from __future__ import annotations

__all__ = ("apart_from", "place", "remove", "scatter", "size_range", "taken_out")

import math
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Quaternion, Vector

from .._numbers import number, shown, whole
from .._strokes import inside
from ._eyes import things, visible
from ._work import Work, path_arg, point_arg, resampled

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

_MOST_COPIES = 5000
_GONE = ".hand_gone"


def taken_out(work: Work, obj: bpy.types.Object) -> None:
    """Take an object out of the scene; it is deleted once this can no longer be undone."""
    homes, name = list(obj.users_collection), obj.name
    children = [(child, child.matrix_world.copy()) for child in obj.children]
    for collection in homes:
        collection.objects.unlink(obj)
    obj.name = _GONE  # its own name is free for what replaces it
    for child, matrix in children:
        child.parent = None
        child.matrix_world = matrix

    def back() -> None:
        for collection in homes:
            collection.objects.link(obj)
        other = bpy.data.objects.get(name)
        if other is not None and other != obj:
            other.name = _GONE  # what took its place, about to go
        obj.name = name
        for child, matrix in children:
            child.parent = obj
            child.matrix_parent_inverse = obj.matrix_world.inverted()
            child.matrix_world = matrix

    work.journal.ways.append(back)
    work.journal.gone.append(obj)
    bpy.context.view_layer.update()
    work.moved()


def remove(work: Work, *, on: object) -> dict[str, Any]:
    """Take things out of the scene."""
    found = things(on, "on")
    names = [obj.name for obj in found]
    for obj in found:
        taken_out(work, obj)
    return {"removed": names}


def _moved(work: Work, obj: bpy.types.Object, matrix: Matrix) -> None:
    was = obj.matrix_world.copy()
    work.journal.ways.append(lambda: setattr(obj, "matrix_world", was))
    obj.matrix_world = matrix
    if obj.name not in work.changed:
        work.changed.append(obj.name)
    work.moved()


def _bottom(obj: bpy.types.Object, matrix: Matrix) -> float:
    """How far the lowest point of an object's box is under its origin."""
    turned = matrix.to_3x3()
    return max((-(turned @ Vector(corner[:])).z for corner in obj.bound_box), default=0.0)


def _copy(work: Work, obj: bpy.types.Object, name: str | None, *, own: bool) -> bpy.types.Object:
    made = cast(bpy.types.Object, obj.copy())
    made.name = name or obj.name
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(made)
    if own and obj.data is not None:
        made.data = obj.data.copy()
        return work.made(made)
    work.journal.made.append(made)
    if work.held.only is not None:
        work.held.only = work.held.only | {made.session_uid}
    work.moved()
    return made


def place(work: Work, *, on: object, to: object = None, start: object = None, rest: bool = False, nearer: float = 0.0,
          turn: float = 0.0, about: str = "Z", around: object = None, tilt: bool = False, scale: object = None, metres: object = None,
          copy: bool = False, name: str | None = None) -> dict[str, Any]:
    """Move, turn and size things: ``to`` a pixel, or standing on what shows there (``rest``)."""
    found = things(on, "on")
    if copy:
        found = [_copy(work, obj, name if len(found) == 1 else None, own=True) for obj in found]
        bpy.context.view_layer.update()
    elif name is not None:
        if len(found) != 1:
            raise ValueError("name: give it to one thing at a time")
        obj, old = found[0], found[0].name
        work.journal.ways.append(lambda: setattr(obj, "name", old))
        obj.name = name
    matrices = [obj.matrix_world.copy() for obj in found]
    pivot = sum((matrix.translation for matrix in matrices), start=Vector((0.0, 0.0, 0.0))) / len(found)
    if around is not None:
        if rest:
            raise ValueError("around: what is put to rest on something turns on its own middle; do the turn in a step before")
        hold = point_arg(around, "around")[None]
        on_it = [place_ for place_ in (work.middle_of(obj, hold[0]) for obj in found) if place_ is not None]
        pivot = Vector((on_it[0] if on_it else work.on_plane(hold, float(work.view.project(np.array([pivot[:]]))[1][0]))[0]).tolist())
    change = Matrix.Identity(4)
    if scale is not None:
        listed = isinstance(scale, (Sequence, np.ndarray)) and not isinstance(scale, str)
        sizes = [number(v, "scale", low=1e-6, high=1e6) for v in cast("Sequence[object]", scale)] if listed else [
            number(scale, "scale", low=1e-6, high=1e6)] * 3
        if len(sizes) != 3:
            raise ValueError("scale must be one number, or [x, y, z]")
        change = Matrix.Diagonal((*sizes, 1.0)) @ change
    angle = math.radians(number(turn, "turn", low=-36000.0, high=36000.0))
    if angle:
        axes = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1)),
                "VIEW": Vector((-work.view.direction).tolist())}
        if not isinstance(cast(object, about), str) or about.upper() not in axes:
            raise ValueError(f"about must be X, Y, Z or VIEW, not {shown(about)}")
        change = Matrix.Rotation(angle, 4, cast(Any, axes[about.upper()])) @ change
    step = Vector((0.0, 0.0, 0.0))
    if metres is not None:
        given = [number(v, "metres") for v in cast("Sequence[object]", metres)]
        if len(given) != 3:
            raise ValueError("metres must be [x, y, z] to move by")
        step += Vector(given)
    lean = Matrix.Identity(4)
    if to is not None or nearer:
        own = np.array([pivot[:]])
        depth = float(work.view.project(own)[1][0])
        if to is not None:
            goal = point_arg(to, "to")
            if rest:
                others = _without(work, found)
                spot, normal = _under(work, goal, others)
                low = min((matrix.translation.z - _bottom(obj, change.to_3x3().to_4x4() @ matrix) for obj, matrix in
                           zip(found, matrices, strict=True)), default=pivot.z)
                step += Vector((spot[0] - pivot.x, spot[1] - pivot.y, spot[2] - low))
                if tilt:
                    lean = Vector((0.0, 0.0, 1.0)).rotation_difference(Vector(normal.tolist())).to_matrix().to_4x4()
                    step.z = float(spot[2] - pivot.z) + float((pivot.z - low) * normal[2])
            else:
                held = work.view.project(own)[0][0] if start is None else point_arg(start, "start")
                step += Vector(work.step(goal - held, depth)[0].tolist())
        step += Vector((-work.view.direction * number(nearer, "nearer", low=-1e5, high=1e5) * work.view.pixel_size(depth)).tolist())
    whole_ = Matrix.Translation((pivot + step)[:]) @ lean @ change @ Matrix.Translation((-pivot)[:])
    for obj, matrix in zip(found, matrices, strict=True):
        _moved(work, obj, whole_ @ matrix)
    bpy.context.view_layer.update()
    first = found[0]
    return {"on": [obj.name for obj in found], "at": [round(v, 4) for v in first.matrix_world.translation]}


def _without(work: Work, found: Sequence[bpy.types.Object]) -> frozenset[int]:
    """The objects that show, but for some."""
    out = {obj.session_uid for obj in found}
    for obj in found:
        out |= {child.session_uid for child in obj.children_recursive}
    return frozenset(obj.session_uid for obj in visible() if obj.session_uid not in out
                     and (work.held.only is None or obj.session_uid in work.held.only))


def _under(work: Work, goal: Floats, others: frozenset[int]) -> tuple[Floats, Floats]:
    from .._eye import see

    sight = see(work.view, only=others)
    column, row = (int(v) for v in np.floor(goal))
    _part, _face, places, normals = sight.at(np.array([row]), np.array([column]))
    if not np.isfinite(places).all():
        raise ValueError(f"to: nothing shows at [{goal[0]:g}, {goal[1]:g}] to rest on")
    return places[0], normals[0]


def apart_from(places: Floats, many: int, gap: float) -> npt.NDArray[np.int64]:
    """The first ``many`` of some places that are ``gap`` from all taken before them."""
    taken: list[int] = []
    if gap <= 0.0:
        return np.arange(min(many, len(places)))
    cells: dict[tuple[int, int, int], list[int]] = {}
    square = gap * gap
    keys = np.floor(places / gap).astype(np.int64).tolist()
    points = places.tolist()
    for k, ((a, b, c), (x, y, z)) in enumerate(zip(keys, points, strict=True)):
        free = True
        for i in (a - 1, a, a + 1):
            for j in (b - 1, b, b + 1):
                for m in (c - 1, c, c + 1):
                    for other in cells.get((i, j, m), ()):
                        p, q, r = points[other]
                        if (p - x) ** 2 + (q - y) ** 2 + (r - z) ** 2 < square:
                            free = False
                            break
                    if not free:
                        break
                if not free:
                    break
            if not free:
                break
        if free:
            taken.append(k)
            cells.setdefault((a, b, c), []).append(k)
            if len(taken) == many:
                break
    return np.array(taken, dtype=np.int64)


def scatter(work: Work, *, what: object, area: object = None, path: object = None, width: float = 60, count: int = 20,
            apart: float | None = None, size: object = (0.8, 1.2), turn: float = 180, tilt: float = 0.0, sink: float = 0.0,
            where: str | None = None, on: str | None = None, seed: int = 0) -> dict[str, Any]:
    """Copies of things over what shows in an area, or along a stroke; they share their meshes."""
    sources = things(what, "what")
    if (area is None) == (path is None):
        raise ValueError("scatter needs 'area' (an outline) or 'path' (a stroke)")
    many = whole(count, "count", low=1, high=_MOST_COPIES)
    rng = np.random.default_rng(whole(seed, "seed", low=0, high=2**31))
    ground = None if on is None else work.named(on)
    view = work.view
    rows, columns = np.nonzero(work.parts_of(ground))
    spots = cast(Any, np.column_stack([columns + 0.5, rows + 0.5]))
    if area is not None:
        line = path_arg(area, "area", least=3)
        within = inside(spots, cast(Any, line))
        work.marks.append(np.concatenate([line, line[:1]]))
    else:
        line, _along = resampled(path_arg(path, "path"), 3.0)
        reach = 0.5 * number(width, "width", low=1.0, high=4000.0)
        within = np.zeros(len(spots), dtype=np.bool_)
        for point in line:
            within |= np.hypot(*(spots - point).T) <= reach
        work.marks.append(line)
    if where is not None and (not isinstance(cast(object, where), str) or where.upper() not in {"FLAT", "STEEP"}):
        raise ValueError(f"where must be FLAT or STEEP, not {shown(where)}")
    own = [k for k, entry in enumerate(work.sight.parts) if entry.owner in sources or entry.source in sources]

    def fit(rows_: Ints, columns_: Ints) -> tuple[Bools, Floats, Floats, Ints]:
        part, _face, places_, normals_ = work.sight.at(rows_, columns_)
        good = ~np.isin(part, own)
        if where is not None:
            good &= (normals_[:, 2] > 0.8) if where.upper() == "FLAT" else (normals_[:, 2] < 0.75)
        return good, places_, normals_, part.astype(np.int64)

    good, places, normals, under = fit(rows[within], columns[within])
    places, normals, under = places[good], normals[good], under[good]
    if not len(places):
        ground_ = f"{'ground' if ground is None else repr(ground.name)}{'' if where is None else f' that is {where.upper()}'}"
        else_ = np.flatnonzero(fit(rows, columns)[0]) if len(rows) else np.zeros(0, dtype=np.int64)
        if not len(else_):
            raise ValueError(f"there is no {ground_} in the whole picture to scatter on")
        nearest = spots[else_[np.linalg.norm(spots[else_] - line.mean(axis=0), axis=1).argmin()]]
        raise ValueError(f"there is no {ground_} in that area to scatter on; the nearest is at [{nearest[0]:.0f}, {nearest[1]:.0f}]")
    # As many per square metre near and far: a pixel far off is more ground, and more still seen at a slant.
    depth = view.project(places)[1]
    toward = (view.eye - places) if view.perspective else np.broadcast_to(-view.direction, places.shape)
    toward = toward / np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-9)
    slant = np.clip(np.abs(np.einsum("nk,nk->n", normals, toward)), 0.05, 1.0)
    pixel = depth * view.pixel_size(1.0) if view.perspective else np.full(len(places), view.pixel_size(1.0))
    spread = pixel ** 2 / slant
    ground_area = float(spread.sum())
    gap = 0.6 * math.sqrt(ground_area / many) if apart is None else number(apart, "apart", low=0.0, high=1e5)
    tries = rng.choice(len(places), size=min(12 * many, 60_000), p=spread / spread.sum())
    taken = tries[apart_from(places[tries], many, gap)].tolist()
    if len(taken) < many:
        work.note(f"there was room for {len(taken)} of {many}, {gap:.3g} m apart; give a smaller 'apart' for more")
    if ground is None:
        # A bridge or a ledge in the area is as good as the ground: say so, or the trees on it are a riddle.
        parts, many_ = np.unique(under[taken], return_counts=True)
        stood: dict[str, int] = {}
        for k, some in zip(parts.tolist(), many_.tolist(), strict=True):
            named = (work.sight.parts[k].source or work.sight.parts[k].owner).name
            stood[named] = stood.get(named, 0) + some
        if len(stood) > 1:
            work.note("they stand on " + ", ".join(f"{name!r} ({some})" for name, some in sorted(stood.items(), key=lambda entry: -entry[1])[:6]) + "; 'on' keeps them to one of these")
    low, high = size_range(size, "size")
    lean = number(tilt, "tilt", low=0.0, high=1.0)
    deep = number(sink, "sink", low=-1e4, high=1e4)
    swing = math.radians(number(turn, "turn", low=0.0, high=360.0))
    collection = bpy.data.collections.new(f"{sources[0].name} scattered")
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.children.link(collection)
    work.journal.made.append(collection)
    for k in taken:
        source = sources[int(rng.integers(len(sources)))]
        made = cast(bpy.types.Object, source.copy())
        collection.objects.link(made)
        up = Vector((0.0, 0.0, 1.0)).lerp(Vector(normals[k].tolist()), lean).normalized()
        rotation = Vector((0.0, 0.0, 1.0)).rotation_difference(up) @ Quaternion((0.0, 0.0, 1.0), rng.uniform(-swing, swing))
        base = source.matrix_world.to_3x3().to_4x4()
        scale = rng.uniform(low, high)
        turned = rotation.to_matrix().to_4x4() @ Matrix.Scale(scale, 4) @ base
        stand = _bottom(source, base) * scale - deep * scale
        made.matrix_world = Matrix.Translation((Vector(places[k].tolist()) + up * stand)[:]) @ turned
        work.journal.made.append(made)
        if work.held.only is not None:
            work.held.only = work.held.only | {made.session_uid}
    bpy.context.view_layer.update()
    work.changed.append(collection.name)
    work.moved()
    return {"made": len(taken), "collection": collection.name, "metres_apart": round(gap, 3)}


def size_range(value: object, arg: str) -> tuple[float, float]:
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{arg} must be one number, or [least, most]")
        low, high = (number(v, arg, low=1e-4, high=1e4) for v in value)
        return min(low, high), max(low, high)
    both = number(value, arg, low=1e-4, high=1e4)
    return both, both
