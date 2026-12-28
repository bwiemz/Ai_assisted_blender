# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Steps of ``agent.hand.do`` that change the form of a mesh: strokes, pulls, a drawn outline, and finer mesh."""

from __future__ import annotations

__all__ = ("across_from", "bend", "coarse", "depths_along", "detail", "in_step", "move", "offset", "outline", "sculpt", "spots_arg")

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .. import sculpt as _sculpt
from .._links import components
from .._nearest import Surface
from .._numbers import number, shown, whole
from ..schema import suggest
from ._carry import carried, is_pictured
from ._eyes import things
from ._keys import add_keys, key_shapes
from ._picture import outline_of
from ._pose import posed, unposed
from ._work import (
    LAID_OUT,
    Work,
    flips,
    off_line,
    path_arg,
    point_arg,
    replaced,
    resampled,
    smoothed,
    symmetry,
)

Floats = npt.NDArray[np.float64]

_FEW = 12  # vertices under a brush: fewer do not hold a form


def _choice(value: object, arg: str, options: Sequence[str]) -> str:
    if not isinstance(value, str) or value.upper() not in options:
        raise ValueError(f"{arg} must be one of {', '.join(options)}, not {shown(value)}{suggest(str(value).upper(), options)}")
    return value.upper()


def _soft(share: Floats) -> Floats:
    """How much a pull takes along at a share of its reach: all in the middle, none at the rim."""
    left = np.clip(1.0 - share * share, 0.0, 1.0)
    return left * left * (3.0 - 2.0 * left)


def coarse(work: Work, obj: bpy.types.Object, moved: int) -> None:
    if moved < _FEW:
        work.note(f"only {moved} vertices of {obj.name!r} were under the brush: it is too coarse there to hold a form. "
                  "Give it a finer mesh first ({'do': 'detail'}), or use a wider stroke")


def sculpt(work: Work, *, path: object, brush: str = "CLAY", width: float = 60, strength: float = 0.5,
           pressure: object = None, falloff: str = "SMOOTH", invert: bool = False, on: str | None = None,
           mirror: object = None) -> dict[str, Any]:
    """A brush stroke along pixels on a thing."""
    kind = _choice(brush, "brush", _sculpt.BRUSHES)
    points = path_arg(path, "path")
    across = number(width, "width", low=1.0, high=4000.0)
    axes = work.mirror if mirror is None else symmetry(mirror)
    obj = work.target(points, on)
    drag = kind in {"GRAB", "SNAKE_HOOK"}
    if drag and len(points) < 2:
        raise ValueError(f"path: {kind} drags what is under the first pixel to the last; give at least two")
    line, along = resampled(points, max(0.15 * across, 2.0)) if len(points) > 1 else (points, np.zeros(1))
    places, _normals = work.places(line, obj)
    good = np.isfinite(places).all(axis=1)
    if drag:
        if not good[0]:
            raise ValueError(f"path: {obj.name!r} does not show at the first pixel, [{points[0][0]:g}, {points[0][1]:g}]")
        depth = float(work.view.project(places[:1])[1][0])
        places = places[0] + work.on_plane(line, depth) - work.on_plane(line[:1], depth)
        good[:] = True
    elif not good.any():
        raise ValueError(f"path: {obj.name!r} does not show at any of these pixels")
    depth = float(np.median(work.view.project(places[good])[1]))
    pressures = None
    if pressure is not None:
        given = np.array([number(v, "pressure", low=0.0, high=10.0) for v in cast("Sequence[object]", pressure)])
        if not len(given):
            raise ValueError("pressure is empty")
        if len(given) != len(points):  # spread evenly along the path
            given = np.interp(np.linspace(0.0, 1.0, len(points)), np.linspace(0.0, 1.0, len(given)), given)
        far = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))) if len(points) > 1 else np.zeros(1)
        pressures = np.interp(along, far / max(float(far[-1]), 1e-9), given)[good]
    radius, force = 0.5 * across * work.view.pixel_size(depth), number(strength, "strength", low=0.0, high=10.0)
    soft = _choice(falloff, "falloff", _sculpt.FALLOFFS)
    spots = _resting(work, obj, places[good], drag).tolist()
    result = _sculpt.stroke(obj, kind, spots, radius, force, pressure=None if pressures is None else pressures.tolist(),
                            falloff=soft, symmetry=axes, invert=bool(invert))
    if kind == "SMOOTH" and not invert:
        # One pass evens out what is an edge or two wide: on a fine mesh, as many as it takes to be felt over the brush.
        for _round in range(_more_rounds(obj, radius)):
            _ = _sculpt.stroke(obj, kind, spots, radius, force, pressure=None if pressures is None else pressures.tolist(),
                               falloff=soft, symmetry=axes)
    if kind != "MASK":
        coarse(work, obj, int(result["verts_moved"]))
    if "warning" in result:
        work.note(str(result["warning"]))
    if (~good).any():
        work.note(f"{int((~good).sum())} of {len(good)} points along a stroke were off {obj.name!r} and left out")
    work.touch(obj)
    work.marks.append(line[good])
    return {"on": obj.name, "vertices": int(result["verts_moved"]),
            "moved_px": round(float(result.get("max_displacement", 0.0)) / work.view.pixel_size(depth), 1)}


def _resting(work: Work, obj: bpy.types.Object, places: Floats, drag: bool) -> Floats:
    """Places on a posed thing, where a brush has to go on its own mesh; one that drags goes on as it began."""
    mesh = cast(bpy.types.Mesh, obj.data)
    now, carries = posed(work, obj, mesh)
    if carries is None:
        return places
    surface = Surface.of(mesh, now)
    index = surface.triangles[surface.nearest(places[:1] if drag else places).triangle, 0]
    index = np.broadcast_to(index, len(places))
    return unposed(places - carries[index, :, 3], carries[index])


def _more_rounds(obj: bpy.types.Object, radius: float) -> int:
    """How many more passes a smoothing stroke of a radius takes, by how many edges long that is."""
    mesh = cast(bpy.types.Mesh, obj.data)
    areas = np.empty(len(mesh.polygons), dtype=np.float32)
    mesh.polygons.foreach_get("area", cast(Any, areas))
    if not len(areas):
        return 0
    edge = math.sqrt(max(float(np.median(areas)), 1e-20)) * float(np.cbrt(abs(obj.matrix_world.to_3x3().determinant())))
    return min(int((radius / max(edge, 1e-12) / 7.0) ** 2 + 0.5) - 1, 14) if radius > 7.0 * edge else 0


def offset(work: Work, obj: bpy.types.Object, wanted: Floats) -> int:
    """Move an object's own vertices by world-space steps (its active shape key, as sculpting does)."""
    mesh = cast(bpy.types.Mesh, obj.data)
    key = obj.active_shape_key if mesh.shape_keys is not None else None
    moving = np.flatnonzero(np.abs(wanted).max(axis=1) > 1e-9)
    if not len(moving):
        return 0
    linear = np.linalg.inv(np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3])
    layer = None if key is None else key.name
    _places, mask = _agent.sculpt_gather(mesh, moving.astype(np.int32), layer_key=layer)
    free = 1.0 - np.frombuffer(mask, dtype=np.float32).astype(np.float64)
    steps = np.ascontiguousarray((wanted[moving] @ linear.T) * free[:, None], dtype=np.float64)
    _ = _agent.sculpt_offset(mesh, moving.astype(np.int32), steps.ravel(), layer_key=layer)
    work.touch(obj)
    return len(moving)


def _pulled(work: Work, obj: bpy.types.Object, axes: str, pull: Any) -> Floats:
    """``pull`` (world places to steps and how strongly they count) over an object and its mirrored sides. It is asked about places
    as the picture shows them, posed; which place is the other side of which is a matter of the pose the thing was built in."""
    mesh = cast(bpy.types.Mesh, obj.data)
    now, carries = posed(work, obj, mesh)
    built = now if carries is None else work.world(obj, mesh)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    local = (built - matrix[:3, 3]) @ np.linalg.inv(matrix[:3, :3]).T
    total, counted = np.zeros(built.shape), np.zeros(len(built))
    for sign in flips(axes):
        places = (local * sign) @ matrix[:3, :3].T + matrix[:3, 3]
        there = carries
        if carries is not None:
            if len(mesh.polygons) and (sign < 0.0).any():  # as the pose carries what lies on the other side
                surface = Surface.of(mesh, built)
                there = carries[surface.triangles[surface.nearest(places).triangle, 0]]
            places = np.einsum("nij,nj->ni", cast(Floats, there)[:, :, :3], places) + cast(Floats, there)[:, :, 3]
        steps, weight = pull(places)
        back = ((unposed(steps, there) @ np.linalg.inv(matrix[:3, :3]).T) * sign) @ matrix[:3, :3].T
        total += back * weight[:, None] ** 2
        counted += weight
    return total / np.maximum(counted, 1e-12)[:, None]


def spots_arg(value: object, arg: str) -> Floats:
    """A pixel, or a line of them: always as rows."""
    several = isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, str) and len(value) > 0 and not isinstance(value[0], (int, float))
    return path_arg(value, arg) if several else point_arg(value, arg)[None]


def in_step(first: Floats, last: Floats, count: int = 33) -> tuple[Floats, Floats]:
    """Two lines as the same number of points, each as far along its own line as its partner is along the other."""
    at = np.linspace(0.0, 1.0, count)

    def spread(points: Floats) -> Floats:
        along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        return np.column_stack([np.interp(at, along / max(float(along[-1]), 1e-9), points[:, k]) for k in range(2)])

    return spread(smoothed(first)), spread(smoothed(last))


def depths_along(work: Work, places: Floats, reach: float) -> Floats:
    """How far off each place of a line is. Where it does not show (over an eye, along its lid) it is as far off as where it does,
    nearest by along it. What shows more than ``2 * reach`` pixels behind the rest of it is seen through a gap, such as the inside
    of the head past a lid."""
    shown_at = np.flatnonzero(np.isfinite(places).all(axis=1))
    depths = work.view.project(places[shown_at])[1]
    order = np.argsort(depths)
    gaps = np.flatnonzero(np.diff(depths[order]) > 2.0 * reach * work.view.pixel_size(float(depths.min())))
    front = np.sort(order[:gaps[0] + 1] if len(gaps) else order)
    return np.interp(np.arange(len(places)), shown_at[front], depths[front])


def move(work: Work, *, start: object, to: object, width: float = 120, through: bool = False, nearer: float = 0.0,
         on: str | None = None, mirror: object = None) -> dict[str, Any]:
    """Take hold of a place, or of a line, and pull it to other pixels, what is round it following softly."""
    first, last = spots_arg(start, "start"), spots_arg(to, "to")
    if len(first) == 1 and len(last) > 1:
        raise ValueError("to: a line needs a line to come from; give 'from' as the line that is there now, [[x, y], ...]")
    if len(first) > 1:
        if len(last) == 1:  # all of the line goes as its middle does
            last = first + (last - resampled(first, 1.0)[0].mean(axis=0))
        first, last = in_step(first, last)
    reach = 0.5 * number(width, "width", low=1.0, high=8000.0)
    ahead = number(nearer, "nearer", low=-4000.0, high=4000.0)
    axes = work.mirror if mirror is None else symmetry(mirror)
    obj = work.target(first, on)
    places, _normals = work.places(first, obj)
    good = np.isfinite(places).all(axis=1)
    if not good.any() and not through:
        raise ValueError(f"start: {obj.name!r} does not show at [{first[0, 0]:g}, {first[0, 1]:g}]; give a pixel on it, or "
                         "'through': true to move all that lies under the width")
    fars = depths_along(work, places, reach) if good.any() else np.full(len(first), work.depth_near(first, obj))
    depth = float(np.median(fars))
    size = work.view.pixel_size(depth)
    gone = last - first
    steps = gone[:, :1] * work.step(np.array((1.0, 0.0)), depth) + gone[:, 1:] * work.step(np.array((0.0, 1.0)), depth) - ahead * size * work.view.direction

    def pull(world: Floats) -> tuple[Floats, Floats]:
        if len(first) == 1 and not through:
            return np.broadcast_to(steps, world.shape), _soft(np.linalg.norm(world - places, axis=1) / (reach * size))
        spots, depths = work.view.project(world)
        spots = np.nan_to_num(spots, nan=1e9)
        if len(first) == 1:
            return np.broadcast_to(steps, world.shape), _soft(np.linalg.norm(spots - first, axis=1) / reach)
        away, at = off_line(spots, first)
        weight = _soft(away / reach)
        if not through:
            weight *= _soft((depths - np.interp(at, np.arange(len(first)), fars)) / (2.0 * reach * size))
        return np.column_stack([np.interp(at, np.arange(len(steps)), steps[:, k]) for k in range(3)]), weight

    moved = offset(work, obj, _pulled(work, obj, axes, pull))
    coarse(work, obj, moved)
    if abs(ahead) > 0.5 * reach:
        work.note(f"{abs(ahead):g} pixels {'out of' if ahead > 0 else 'into'} a place only {2.0 * reach:g} across is a knob with a rim: for a nose, a cheek or a dent take "
                  "a finer mesh there ('detail' LOCAL) and a 'sculpt' stroke with DRAW, or a wider pull")
    work.marks += [first, last] if len(first) > 1 else [np.concatenate([first, last])]
    return {"on": obj.name, "vertices": moved, "moved_px": round(math.hypot(float(np.linalg.norm(gone, axis=1).max()), ahead), 1)}


def _pieces(mesh: bpy.types.Mesh, moving: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """The vertices past a joint by what holds together there: a number for each vertex."""
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, ends))
    pairs = ends.reshape(-1, 2)
    return components(len(moving), pairs[moving[pairs].all(axis=1)])


def _middles(label: npt.NDArray[np.int64], there: npt.NDArray[np.int64], world: Floats) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], Floats]:
    """The pieces some vertices are of, which one each is of, and the middle of each piece."""
    kinds, index = np.unique(label[there], return_inverse=True)
    return kinds, index, np.column_stack([np.bincount(index, world[there, k]) for k in range(3)]) / np.bincount(index)[:, None]


@dataclass(frozen=True)
class _Limb:
    """What swings round a joint: which way it runs from there, how far and how thick it is, and where the thing's other
    limbs are (the other arm), beside it."""

    pivot: Floats
    way: Floats
    thick: float
    end: float
    others: Floats

    @classmethod
    def of(cls, pivot: Floats, held: Floats, label: npt.NDArray[np.int64], past: npt.NDArray[np.bool_], world: Floats) -> _Limb:
        there = np.flatnonzero(past)
        mine = label[there[int(np.linalg.norm(world[there] - held, axis=1).argmin())]]
        places = world[past & (label == mine)] - pivot
        way = places.mean(axis=0) / max(float(np.linalg.norm(places.mean(axis=0))), 1e-12)
        thick = float(np.linalg.norm(places - (places @ way)[:, None] * way, axis=1).max())
        kinds, _index, middles = _middles(label, there, world)
        middles = middles[kinds != mine] - pivot
        beside = middles - (middles @ way)[:, None] * way
        return cls(pivot, way, thick, float((places @ way).max()), beside[np.linalg.norm(beside, axis=1) > 1.5 * thick])

    def with_(self, label: npt.NDArray[np.int64], past: npt.NDArray[np.bool_], world: Floats) -> tuple[npt.NDArray[np.bool_], _Limb]:
        """Which vertices past the joint are of pieces that sit on the limb or go on from its end, a sleeve or a hand, and the
        limb with those."""
        there = np.flatnonzero(past)
        if not len(there):
            return past, self
        kinds, index, middles = _middles(label, there, world)
        middles = middles - self.pivot
        along = (world[there] - self.pivot) @ self.way
        first, last = np.full(len(kinds), np.inf), np.full(len(kinds), -np.inf)
        np.minimum.at(first, index, along)
        np.maximum.at(last, index, along)
        aside = middles - (middles @ self.way)[:, None] * self.way
        beside = np.linalg.norm(aside, axis=1)
        ours = (np.linalg.norm(aside[:, None] - self.others, axis=2) > beside[:, None]).all(axis=1)
        taken, end = np.zeros(len(kinds), dtype=np.bool_), self.end
        for kind in np.argsort(first):  # one after the other, as fingers follow a hand
            further = max(0.5 * float(first[kind] + last[kind]) - self.end, 0.0)  # past its end it may run off to a side
            if ours[kind] and first[kind] <= end + 0.1 * self.end and beside[kind] <= 2.5 * self.thick + 0.5 * further:
                taken[kind], end = True, max(end, float(last[kind]))
        return past & np.isin(label, kinds[taken]), replace(self, end=end)


def bend(work: Work, *, at: object, start: object, to: object = None, turn: float | None = None, about: str = "VIEW",
         width: float | None = None, with_: object = None, on: str | None = None, mirror: object = None) -> dict[str, Any]:
    """Bend a limb at a joint: what lies past it, on the side of ``start``, swings round it as one."""
    joint, first = point_arg(at, "at"), point_arg(start, "from")
    if (to is None) == (turn is None):
        raise ValueError("bend needs 'to', the pixel that what is at 'from' swings toward, or 'turn' degrees")
    if np.linalg.norm(first - joint) < 2.0:
        raise ValueError("from: give a pixel on the part that swings, well away from the joint 'at'")
    axes = work.mirror if mirror is None else symmetry(mirror)
    obj = work.target(first[None], on)
    pivot, held = work.middle_of(obj, joint), work.middle_of(obj, first)
    if pivot is None or held is None:
        spot, arg = (joint, "at") if pivot is None else (first, "from")
        raise ValueError(f"{arg}: {obj.name!r} does not show at [{spot[0]:g}, {spot[1]:g}]; give a pixel on it")
    ways = {"VIEW": -work.view.direction, "X": np.array((1.0, 0.0, 0.0)), "Y": np.array((0.0, 1.0, 0.0)), "Z": np.array((0.0, 0.0, 1.0))}
    way = ways[_choice(about, "about", tuple(ways))]
    if to is not None:
        if way is not ways["VIEW"]:
            raise ValueError("to: it swings in the plane of the picture; for another axis give 'turn' degrees")
        goal = point_arg(to, "to")
        if np.linalg.norm(goal - joint) < 1.0:
            raise ValueError("to is the joint itself: give the pixel to swing toward")
        old, new = first - joint, goal - joint
        angle = -math.atan2(float(old[0] * new[1] - old[1] * new[0]), float(old @ new))  # pixels run down
    else:
        angle = math.radians(number(turn, "turn", low=-360.0, high=360.0))
    limb = held - pivot
    limb = limb / max(float(np.linalg.norm(limb)), 1e-12)
    size = work.view.pixel_size(float(work.view.project(pivot[None])[1][0]))
    reach = (_across(work, obj, joint, first - joint) if width is None else number(width, "width", low=1.0, high=8000.0)) * size
    others = [] if with_ is None else [other for other in things(with_, "with") if other != obj]

    def shares(world: Floats) -> Floats:
        share = np.clip((world - pivot) @ limb / reach + 0.5, 0.0, 1.0)
        return share * share * (3.0 - 2.0 * share)

    # The limb itself: what holds together with the place at 'from', past the joint.
    mesh = work.editable(obj)
    world = posed(work, obj, mesh)[0]
    past = shares(world) > 0.0
    if not past.any():
        raise ValueError(f"nothing of {obj.name!r} lies past the joint")
    swinging = _Limb.of(pivot, held, _pieces(mesh, past), past, world)
    for _round in range(2):  # in whichever order they are named
        for thing in others:
            mesh = work.editable(thing)
            world = posed(work, thing, mesh)[0]
            past = shares(world) > 0.0
            swinging = swinging.with_(_pieces(mesh, past), past, world)[1]
    swung, went = 0, list[str]()
    for thing in (obj, *others):
        mesh = work.editable(thing)

        def pull(world: Floats, mesh: bpy.types.Mesh = mesh) -> tuple[Floats, Floats]:
            share = shares(world)
            moving = swinging.with_(_pieces(mesh, share > 0.0), share > 0.0, world)[0]
            turned = angle * share
            arm = world - pivot
            cos, sin = np.cos(turned)[:, None], np.sin(turned)[:, None]
            swing = arm * cos + np.cross(way, arm) * sin + way * (arm @ way)[:, None] * (1.0 - cos)
            return swing - arm, moving.astype(np.float64)

        count = offset(work, thing, _pulled(work, thing, axes, pull))
        if count:
            swung += count
            went.append(thing.name)
        else:
            work.note(f"with: {thing.name!r} stayed as it was: nothing of it is on this limb past the joint")
    work.marks.append(np.array([joint, first]))
    return {"on": went, "vertices": swung, "degrees": round(math.degrees(angle), 1)}


def _across(work: Work, obj: bpy.types.Object, joint: Floats, limb: Floats) -> float:
    """How many pixels wide a limb is at a joint, square to the way it runs."""
    mask = work.parts_of(obj)
    side = np.array((-limb[1], limb[0])) / max(float(np.linalg.norm(limb)), 1e-9)
    total = 0
    for way in (side, -side):
        for step in range(1, 400):
            column, row = np.floor(joint + way * step).astype(int)
            if not (0 <= row < mask.shape[0] and 0 <= column < mask.shape[1] and mask[row, column]):
                break
            total += 1
    return min(max(float(total), 8.0), float(np.linalg.norm(limb)))


def across_from(border: Floats, line: Floats, search: float) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Which place of a border lies straight across from each point of a line, rather than nearest to it: it is that which should
    come there. And whether there is one within ``search`` pixels."""
    ways = np.gradient(line, axis=0)
    gap = border[None] - line[:, None]
    far = np.linalg.norm(gap, axis=2)
    beside = np.abs(np.einsum("nmk,nk->nm", gap, ways / np.maximum(np.linalg.norm(ways, axis=1), 1e-9)[:, None]))
    cost = np.where(far <= search, far + 3.0 * beside, np.inf)
    nearest = cost.argmin(axis=1)
    return nearest, np.isfinite(cost[np.arange(len(line)), nearest])


def outline(work: Work, *, path: object, width: float = 120, strength: float = 1.0, smooth: bool = True, on: str | None = None,
            mirror: object = None) -> dict[str, Any]:
    """Bring the edge of a thing, as this view shows it, to a line drawn beside it."""
    points = path_arg(path, "path", least=2)
    reach = 0.5 * number(width, "width", low=2.0, high=8000.0)
    force = number(strength, "strength", low=0.0, high=1.0)
    axes = work.mirror if mirror is None else symmetry(mirror)
    obj = work.target(points, on, reach=2.0 * reach)
    line, _along = resampled(smoothed(points) if smooth else points, 3.0)
    ways = np.gradient(line, axis=0)
    square = np.column_stack([-ways[:, 1], ways[:, 0]]) / np.maximum(np.linalg.norm(ways, axis=1), 1e-9)[:, None]
    before = after = math.nan
    moved, search = 0, 2.0 * reach
    for _round in range(4):
        border = outline_of(work.parts_of(obj)) + 0.5
        if not len(border):
            raise ValueError(f"{obj.name!r} does not show in this view")
        nearest, found = across_from(border, line, search)
        if not found.any():
            raise ValueError(f"path: the edge of {obj.name!r} is not within {search:g} pixels of this line; draw nearer, or "
                             "give more 'width'")
        steps = np.einsum("nk,nk->n", line - border[nearest], square)[:, None] * square
        # A form that follows over less than this would fold.
        reach = max(reach, 2.5 * float(np.abs(np.einsum("nk,nk->n", steps, square))[found].max()) * force)
        after = float(np.abs(np.einsum("nk,nk->n", steps, square))[found].mean())
        before = after if math.isnan(before) else before
        if after < 0.7:
            break
        spots, wanted = border[nearest][found], steps[found] * force
        depth = work.depth_near(spots[:: max(len(spots) // 24, 1)], obj)

        def pull(world: Floats, spots: Floats = spots, wanted: Floats = wanted, depth: float = depth,
                 reach: float = reach) -> tuple[Floats, Floats]:
            seen, depths = work.view.project(world)
            seen = np.nan_to_num(seen, nan=1e9)
            out, weight = np.zeros(world.shape), np.zeros(len(world))
            near = np.flatnonzero(((seen > spots.min(axis=0) - reach) & (seen < spots.max(axis=0) + reach)).all(axis=1))
            for part in np.array_split(near, max(1, len(near) * len(spots) // 4_000_000)):
                away = np.linalg.norm(seen[part][:, None] - spots[None], axis=2)
                close = np.exp(-0.5 * (away / (0.22 * reach)) ** 2 - 0.0)
                close /= np.maximum(close.sum(axis=1, keepdims=True), 1e-300)
                flat = close @ wanted
                each = work.step(np.array((1.0, 0.0)), depths[part] if work.view.perspective else depth)
                down = work.step(np.array((0.0, 1.0)), depths[part] if work.view.perspective else depth)
                out[part] = flat[:, :1] * each + flat[:, 1:] * down
                weight[part] = _soft(away.min(axis=1) / reach)
            return out, weight

        moved = max(moved, offset(work, obj, _pulled(work, obj, axes, pull)))
        if force < 1.0:
            break
    coarse(work, obj, moved)
    work.marks.append(line)
    if after > 3.0 and force == 1.0:
        work.note(f"the edge of {obj.name!r} is still {after:.0f} pixels from the line on average: draw it again, or add detail")
    return {"on": obj.name, "vertices": moved, "off_before_px": round(before, 1), "off_after_px": round(after, 1)}


def detail(work: Work, *, how: str = "SUBDIVIDE", at: object = None, times: int = 1, size: float = 6, width: float = 120,
           on: str | None = None) -> dict[str, Any]:
    """A finer mesh: SUBDIVIDE all of it (keeps UVs), REMESH to an even one of ``size`` pixels, or LOCAL under ``width``."""
    kind = _choice(how, "how", ("SUBDIVIDE", "REMESH", "LOCAL"))
    if at is None and on is None and work.on is None:
        raise ValueError("detail needs 'on' (an object's name) or 'at' (a pixel on it)")
    point = None if at is None else point_arg(at, "at")
    obj = work.target(np.zeros((1, 2)) if point is None else point[None], on)
    mesh = cast(bpy.types.Mesh, obj.data)
    before = len(mesh.polygons)
    if kind == "SUBDIVIDE":
        levels = whole(times, "times", low=1, high=4)
        if before * 4 ** levels > 8_000_000:
            raise ValueError(f"times: that would make {before * 4 ** levels:,} faces; REMESH to a size, or do it LOCAL")
        _subdivided(work, obj, levels)
    else:
        middle = work.depth_near(np.array([[0.5 * work.view.width, 0.5 * work.view.height]]) if point is None else point[None], obj)
        edge = number(size, "size", low=0.5, high=500.0) * work.view.pixel_size(middle)
        if mesh.shape_keys is not None:
            raise ValueError(f"{obj.name!r} has shape keys, which a new mesh would lose: SUBDIVIDE keeps them")
        if kind == "REMESH":
            box = np.ptp(work.world(obj, mesh), axis=0)
            if float(np.sum(box[[0, 1, 2]] * box[[1, 2, 0]])) * 2.0 / edge ** 2 > 8_000_000:
                raise ValueError("size: that would make over 8 million faces; use a larger one, or LOCAL")
            before_ = cast(bpy.types.Mesh, mesh.copy()) if is_pictured(mesh) else None
            if before_ is None and mesh.color_attributes:
                work.note(f"REMESH made {obj.name!r} a new mesh: the colours painted on its vertices are gone")
            try:
                _sculpt.remesh(obj, edge)
                cast(bpy.types.Mesh, obj.data)[LAID_OUT] = 0
                if before_ is not None:
                    carried(work, obj, before_)
            finally:
                if before_ is not None:
                    bpy.data.meshes.remove(before_)
        else:
            if point is None:
                raise ValueError("detail LOCAL needs 'at', the pixel to refine round")
            places, _normals = work.places(point[None], obj)
            if not np.isfinite(places).all():
                raise ValueError(f"at: {obj.name!r} does not show there")
            _ = _sculpt.densify(obj, places[0].tolist(), 0.5 * number(width, "width", low=1.0, high=8000.0)
                                * work.view.pixel_size(middle), edge)
    work.touch(obj)
    return {"on": obj.name, "faces_before": before, "faces": len(cast(bpy.types.Mesh, obj.data).polygons)}


def _subdivided(work: Work, obj: bpy.types.Object, levels: int) -> None:
    """Subdivide a mesh in place, rounding it as a subdivision surface does (sharp and creased edges stay), and each of its shape keys with it."""
    mesh = cast(bpy.types.Mesh, obj.data)
    keys, shapes = mesh.shape_keys, key_shapes(mesh)
    if len(mesh.polygons) * 4 ** levels * len(shapes) > 40_000_000:
        raise ValueError(f"{obj.name!r} has {len(shapes)} shape keys: {4 ** levels} times the faces in each of them are too many; do it fewer times")
    scene = bpy.context.scene
    assert scene is not None
    plain = mesh if keys is None else cast(bpy.types.Mesh, mesh.copy())
    copy = bpy.data.objects.new(".hand_finer", plain)
    scene.collection.objects.link(copy)
    try:
        if keys is not None:
            copy.shape_key_clear()
        modifier = cast(bpy.types.SubsurfModifier, copy.modifiers.new("Finer", 'SUBSURF'))
        modifier.levels = modifier.render_levels = levels
        modifier.use_limit_surface = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        made = bpy.data.meshes.new_from_object(copy.evaluated_get(depsgraph), depsgraph=depsgraph)
        finer: list[npt.NDArray[np.float32]] = []
        for shape in shapes:  # a finer mesh is the same sum of its old places in every shape, so any mix of them stays what it was
            plain.vertices.foreach_set("co", shape)
            plain.update()
            depsgraph.update()
            points = np.empty(3 * len(made.vertices), dtype=np.float32)
            cast(bpy.types.Mesh, copy.evaluated_get(depsgraph).data).vertices.foreach_get("co", points)
            finer.append(points)
    finally:
        bpy.data.objects.remove(copy)
        if plain != mesh:
            bpy.data.meshes.remove(plain)
    if keys is not None:
        made.vertices.foreach_set("co", finer[0])
        add_keys(keys, made, finer)
    if LAID_OUT in mesh:  # what was laid out well still is, and what was not is not
        made[LAID_OUT] = len(made.polygons) if mesh[LAID_OUT] == len(mesh.polygons) else mesh[LAID_OUT]
    take_over(work, mesh, made)


def take_over(work: Work, mesh: bpy.types.Mesh, made: bpy.types.Mesh) -> None:
    """Put a new mesh in the place of one: same name, same users, and every journal knows."""
    del work
    name = mesh.name
    mesh.user_remap(made)
    replaced(mesh, made)
    bpy.data.meshes.remove(mesh)
    made.name = name
