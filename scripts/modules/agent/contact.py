# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
How objects sit against each other, measured on their evaluated surfaces: what floats, what sinks
into what, what almost touches, and which faces flicker (z-fighting). Pictures hide a handle two
millimetres off its mug; ``report`` names it, and ``drop`` sets an object down on what is under it.

World space, in metres. Modifiers, and instances made by Geometry Nodes or collection instances,
count as part of the object that makes them. What is hidden in the viewport, or drawn there only as
wires or a box (boolean cutters, collision shapes), is left out unless it is asked for by name.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from ._links import by_label, components
from ._numbers import number, shown, whole
from ._result import returns
from .job import _resolve  # pyright: ignore[reportPrivateUsage]

__all__ = (
    "drop",
    "report",
    "scene_objects",
    "triangle_counts",
)

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int32]

#: Types with a surface to touch.
_GEOMETRY = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT"})
#: Objects over this many triangles are left out unless asked for by name.
_MOST_TRIANGLES = 3_000_000
#: Without a ``reach``: two objects are near each other within this part of the smaller one's size.
_REACH = 0.02
_GROUND = "GROUND"


@dataclass(frozen=True)
class _Solid:
    """An object's triangles, world space."""

    obj: bpy.types.Object
    co: Floats
    tris: Ints


def _surface(evaluated: Any, matrix: Matrix) -> tuple[Floats, Ints]:
    mesh = evaluated.to_mesh()
    if mesh is None:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    try:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
    finally:
        evaluated.to_mesh_clear()
    world = np.array(matrix, dtype=np.float64)
    faces = tris.reshape(-1, 3)
    if np.linalg.det(world[:3, :3]) < 0.0:  # Mirrored: keep the faces turned outwards.
        faces = faces[:, ::-1]
    return co.reshape(-1, 3).astype(np.float64) @ world[:3, :3].T + world[:3, 3], faces


def _makes_instances(obj: bpy.types.Object) -> bool:
    return obj.instance_type != 'NONE' or any(m.type == 'NODES' and m.show_viewport for m in obj.modifiers)


@returns(dynamic=True)
def triangle_counts(objects: Sequence[bpy.types.Object]) -> dict[bpy.types.Object, int]:
    """How many triangles each mesh object has with its modifiers and instances, before any is copied."""
    depsgraph = bpy.context.evaluated_depsgraph_get()

    def count(evaluated: bpy.types.Object | None) -> int:
        mesh = None if evaluated is None else evaluated.data
        return len(mesh.loops) - 2 * len(mesh.polygons) if isinstance(mesh, bpy.types.Mesh) else 0

    # An object that instances onto its own faces or vertices is not drawn itself.
    counts = {obj: count(obj.evaluated_get(depsgraph)) if obj.instance_type in {'NONE', 'COLLECTION'} else 0 for obj in objects}
    if any(_makes_instances(obj) for obj in objects):
        for instance in depsgraph.object_instances:
            if instance.is_instance and instance.parent is not None:
                owner = cast(bpy.types.Object, instance.parent.original)
                if owner in counts:
                    counts[owner] += count(instance.object)
    return counts


def _solids(objects: Sequence[bpy.types.Object]) -> list[_Solid]:
    """The surfaces of ``objects``, those without one left out."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    pieces: dict[bpy.types.Object, list[tuple[Floats, Ints]]] = {obj: [] for obj in objects}
    for obj in objects:
        # An object that instances onto its own faces or vertices is not drawn itself.
        if obj.type in _GEOMETRY and obj.instance_type in {'NONE', 'COLLECTION'}:
            evaluated = obj.evaluated_get(depsgraph)
            pieces[obj].append(_surface(evaluated, evaluated.matrix_world))
    if any(_makes_instances(obj) for obj in objects):
        for instance in depsgraph.object_instances:
            if not instance.is_instance or instance.parent is None or instance.object is None:
                continue
            owner = cast(bpy.types.Object, instance.parent.original)
            if owner in pieces and instance.object.type in _GEOMETRY:
                pieces[owner].append(_surface(instance.object, instance.matrix_world))
    solids: list[_Solid] = []
    for obj, parts in pieces.items():
        firsts = np.cumsum([0, *(len(co) for co, _tris in parts)])
        if not any(len(tris) for _co, tris in parts):
            continue
        solids.append(_Solid(obj, np.concatenate([co for co, _tris in parts]),
                             np.concatenate([tris + int(first)
                                             for (_co, tris), first in zip(parts, firsts[:-1], strict=True)])))
    return solids


def scene_objects() -> list[bpy.types.Object]:
    """What is seen of the scene that can have a surface."""
    bpy.context.view_layer.update()  # Its list still holds what was just removed.
    return [obj for obj in bpy.context.scene.objects
            if (obj.type in _GEOMETRY or obj.instance_type == 'COLLECTION')
            and obj.display_type not in {'WIRE', 'BOUNDS'} and obj.visible_get()]


def _given(objects: object, arg: str) -> list[bpy.types.Object]:
    items = [objects] if isinstance(objects, (str, bpy.types.Object)) else list(cast("Iterable[object]", objects))
    found = list(dict.fromkeys(_resolve(item) for item in items))
    if not found:
        raise ValueError(f"{arg} is empty")
    return found


def _buffers(solids: Sequence[_Solid], centre: Floats) -> tuple[npt.NDArray[np.float32], Ints, Ints, Ints]:
    """What the native kernels read: float32, from ``centre`` so a scene far from the origin keeps its digits."""
    verts = np.cumsum([0, *(len(s.co) for s in solids)])
    faces = np.cumsum([0, *(len(s.tris) for s in solids)])
    co = np.concatenate([s.co for s in solids]) - centre
    tris = np.concatenate([s.tris + int(first) for s, first in zip(solids, verts[:-1], strict=True)])
    return (np.ascontiguousarray(co, dtype=np.float32), np.ascontiguousarray(tris, dtype=np.int32),
            verts.astype(np.int32), faces.astype(np.int32))


def _place(point: Floats) -> list[float]:
    return [round(float(v), 5) for v in point]


@returns("objects", "contacts", "floating", "z_fighting", "counts", "left_out",
         nested={"contacts": ("a", "b", "relation", "gap", "depth", "at"), "floating": ("objects", "above", "gap"),
                 "z_fighting": ("a", "b", "area", "at"),
                 "counts": ("INTERSECTING", "INSIDE", "NEAR", "TOUCHING")})
def report(objects: Iterable[bpy.types.Object | str] | bpy.types.Object | str | None = None, *,
           reach: float | None = None, tolerance: float = 1e-4, ground: float | None = None,
           limit: int = 40) -> dict[str, Any]:
    """
    How objects sit against each other.

    ``contacts`` lists every pair that is near or touches, each with its ``relation``:

    - ``INTERSECTING``: one reaches ``depth`` metres into the other.
    - ``INSIDE``: ``a`` is within ``b`` without touching its surface, ``depth`` deep.
    - ``NEAR``: they do not touch, but are only ``gap`` apart: often a part that was meant to.
    - ``TOUCHING``: they meet within ``tolerance``.

    ``floating`` lists the groups of touching objects that nothing holds up: neither the ground nor
    anything standing on it touches them. ``z_fighting`` lists pairs with faces turned the same way
    in one plane, which flicker; move one by a millimetre.

    :param objects: What to check, against each other and everything else seen in the scene.
        Default: everything seen.
    :param reach: How near is ``NEAR``. Default: within 2 % of the smaller object's size.
    :param tolerance: How near counts as touching.
    :param ground: The height of the ground. Default: the lowest point of the scene, so what is
        there needs nothing under it.
    :param limit: The most entries in ``contacts``, ``floating`` and ``z_fighting`` each, the worst
        first. ``counts`` has the contacts' true numbers.
    :return: ``objects`` (how many were checked), ``contacts`` (``[{"a", "b", "relation", "gap",
        "depth", "at"}]``, ``at`` a point where it is), ``floating`` (``[{"objects", "above",
        "gap"}]``: how far below them lies what is under them, and its name, ``GROUND`` or None),
        ``z_fighting`` (``[{"a", "b", "area", "at"}]``), ``counts`` per relation, and ``left_out``
        (objects over 3 million triangles that were not asked for by name).
    :raises ValueError: For an unknown object, one without a surface, or a bad number.
    """
    near = None if reach is None else number(reach, "reach", low=0.0)
    slack = number(tolerance, "tolerance", low=0.0)
    level = None if ground is None else number(ground, "ground")
    most = whole(limit, "limit", low=0)
    named = None if objects is None else _given(objects, "objects")
    seen = scene_objects()
    left_out = [obj.name for obj, count in triangle_counts(seen).items()
                if count > _MOST_TRIANGLES and obj not in (named or [])]
    solids = _solids([obj for obj in dict.fromkeys((named or []) + seen) if obj.name not in left_out])
    if named is not None and (bare := set(named) - {s.obj for s in solids}):
        raise ValueError(f"objects without a surface: {', '.join(sorted(obj.name for obj in bare))}")
    contacts: list[tuple[float, dict[str, Any]]] = []
    fighting: list[dict[str, Any]] = []
    counts = {"INTERSECTING": 0, "INSIDE": 0, "NEAR": 0, "TOUCHING": 0}
    floating: list[dict[str, Any]] = []
    if solids:
        low = np.array([s.co.min(axis=0) for s in solids])
        high = np.array([s.co.max(axis=0) for s in solids])
        centre = (low.min(axis=0) + high.max(axis=0)) * 0.5
        sizes = np.linalg.norm(high - low, axis=1)
        names = [s.obj.name for s in solids]
        checked = np.array([named is None or s.obj in named for s in solids])
        reaches = np.full(len(solids), near) if near is not None else sizes * _REACH
        # Everything is measured, not only the pairs with a checked object: what holds one up may
        # itself stand on others.
        pair_bytes, value_bytes = _agent.contact_pairs(
            *_buffers(solids, centre), np.ascontiguousarray(reaches, dtype=np.float64),
            np.ones(len(solids), dtype=np.uint8), slack)
        pairs = np.frombuffer(pair_bytes, dtype=np.int32).reshape(-1, 2)
        values = np.frombuffer(value_bytes, dtype=np.float64).reshape(-1, 13)
        joined = (values[:, 0] <= slack) | (values[:, 4] > slack)
        for (a, b), row in zip(pairs.tolist(), values, strict=True):
            if not (checked[a] or checked[b]):
                continue
            gap, depth, within, area = float(row[0]), float(row[4]), int(row[8]), float(row[9])
            # By name, except that what is inside comes first.
            if within == 2 or (not within and names[a] > names[b]):
                a, b = b, a
            relation = ("INSIDE" if within else "INTERSECTING" if depth > slack else
                        "TOUCHING" if gap <= slack else "NEAR")
            counts[relation] += 1
            size = float(min(sizes[a], sizes[b])) or 1.0
            # The deepest first, then the nearest misses; what only touches last.
            rank = -1.0 - depth / size if depth > slack else gap / size if relation == "NEAR" else 1e9
            contacts.append((rank, {
                "a": names[a], "b": names[b], "relation": relation, "gap": 0.0 if depth > slack else round(gap, 6),
                "depth": round(depth, 6) if depth > slack else 0.0,
                "at": _place((row[5:8] if depth > slack else row[1:4]) + centre)}))
            if area > slack * slack:
                fighting.append({"a": names[a], "b": names[b], "area": round(area, 8), "at": _place(row[10:13] + centre)})
        floating = _floating(solids, pairs[joined], low[:, 2], level, slack, checked)
    contacts.sort(key=lambda item: (item[0], item[1]["a"], item[1]["b"]))
    fighting.sort(key=lambda item: (-item["area"], item["a"], item["b"]))
    return {"objects": len(solids) if named is None else len(named), "contacts": [entry for _rank, entry in contacts[:most]],
            "floating": floating[:most], "z_fighting": fighting[:most], "counts": counts, "left_out": left_out}


def _floating(solids: Sequence[_Solid], joined: Ints, low: Floats, level: float | None, slack: float,
              checked: npt.NDArray[np.bool_]) -> list[dict[str, Any]]:
    """The groups of objects joined to each other but not, through any, to the ground; the largest gap first."""
    ground = float(low.min()) if level is None else level
    groups = [group for group in by_label(components(len(solids), joined))
              if float(low[group].min()) > ground + slack and checked[group].any()]
    if not groups:
        return []
    labels = np.full(len(solids), -1, dtype=np.int32)
    for k, group in enumerate(groups):
        labels[group] = k
    found: list[dict[str, Any]] = []
    for group, (gap, under) in zip(groups, _falls(solids, labels, 0.0), strict=True):
        above = solids[under].obj.name if under >= 0 else None
        to_ground = float(low[group].min()) - ground
        if to_ground < gap:
            gap, above = to_ground, _GROUND
        found.append({"objects": sorted(solids[k].obj.name for k in group), "above": above, "gap": round(gap, 6)})
    found.sort(key=lambda entry: (-entry["gap"], entry["objects"]))
    return found


def _falls(solids: Sequence[_Solid], groups: Ints, allowed: float) -> list[tuple[float, int]]:
    """
    How far each of the ``groups`` (one label per solid, -1 for none) goes down Z until it lands,
    and on which solid (inf and -1: on none).
    """
    centre = (np.min([s.co.min(axis=0) for s in solids], axis=0) + np.max([s.co.max(axis=0) for s in solids], axis=0)) * 0.5
    falls = np.frombuffer(_agent.fall_distances(*_buffers(solids, centre), np.ascontiguousarray(groups, dtype=np.int32),
                                                allowed), dtype=np.float64).reshape(-1, 5)
    return [(float(row[0]), int(row[1])) for row in falls]


@returns("moved", "onto")
def drop(objects: Iterable[bpy.types.Object | str] | bpy.types.Object | str, *,
         onto: Iterable[bpy.types.Object | str] | bpy.types.Object | str | None = None,
         direction: Sequence[float] = (0.0, 0.0, -1.0), gap: float = 0.0,
         ground: float | None = None) -> dict[str, Any]:
    """
    Move objects straight along ``direction`` until they meet what is in their way: set a cup on a
    table, push a shelf against a wall. Several objects move together, as one. They stop at the
    first contact of the surfaces; nothing is turned to lie flat.

    :param onto: What they can land on. Default: everything else seen in the scene.
    :param direction: World space; its length does not matter.
    :param gap: Stop this far short (negative: press in this deep).
    :param ground: Also land on a floor at this height (only with a ``direction`` straight down).
    :return: ``{"moved": metres, "onto": the object's name, or "GROUND"}``. An object already
        up to a tenth of its size into what it lands on is lifted out: ``moved`` is negative.
    :raises ValueError: When there is nothing in the way, for an unknown object or one without a
        surface, or a bad number.
    """
    moving = _given(objects, "objects")
    margin = number(gap, "gap")
    way = Vector([number(v, "direction") for v in direction])
    if len(way) != 3 or way.length < 1e-9:
        raise ValueError(f"direction must be three numbers, not all 0, not {shown(direction)}")
    way.normalize()
    level = None if ground is None else number(ground, "ground")
    if level is not None and way.z > -1.0 + 1e-6:
        raise ValueError("ground needs a direction straight down")
    # Children come along with their parents, and are part of what lands.
    family = list(dict.fromkeys([*moving, *(child for obj in moving for child in obj.children_recursive
                                            if child.visible_get())]))
    targets = [obj for obj in (scene_objects() if onto is None else _given(onto, "onto")) if obj not in family]
    solids = _solids(family)
    if not solids:
        raise ValueError(f"objects without a surface: {', '.join(obj.name for obj in moving)}")
    still = _solids(targets)
    if onto is not None and not still:
        raise ValueError(f"onto has no surface to land on: {', '.join(obj.name for obj in targets) or 'nothing left'}")
    low = np.min([s.co.min(axis=0) for s in solids], axis=0)
    high = np.max([s.co.max(axis=0) for s in solids], axis=0)
    # Turned so that ``way`` is down. What moves is made a hair narrower, so that it slides down a
    # wall it stands flush against and does not land on the edge of its trim.
    turn = np.array(way.to_track_quat('-Z', 'Y').to_matrix() if way.z > -1.0 + 1e-6 else Matrix.Identity(3))
    middle = ((low + high) * 0.5) @ turn
    slim = np.array([1.0 - 1e-5, 1.0 - 1e-5, 1.0])
    turned = ([_Solid(s.obj, middle + (s.co @ turn - middle) * slim, s.tris) for s in solids]
              + [_Solid(s.obj, s.co @ turn, s.tris) for s in still])
    groups = np.array([0] * len(solids) + [-1] * len(still), dtype=np.int32)
    distance, landed = _falls(turned, groups, 0.1 * float(np.linalg.norm(high - low)))[0]
    name = turned[landed].obj.name if landed >= 0 else None
    if level is not None and float(low[2]) - level < distance:
        distance, name = float(low[2]) - level, _GROUND
    if name is None:
        raise ValueError(f"nothing is in the way of {', '.join(obj.name for obj in moving)} along {tuple(round(v, 3) for v in way)}")
    distance -= margin
    shift = Matrix.Translation((way.x * distance, way.y * distance, way.z * distance))
    moved = set(family)
    for obj in moving:
        if not any(parent in moved for parent in _parents(obj)):
            obj.matrix_world = shift @ obj.matrix_world
    bpy.context.view_layer.update()
    return {"moved": round(distance, 6), "onto": name}


def _parents(obj: bpy.types.Object) -> list[bpy.types.Object]:
    found: list[bpy.types.Object] = []
    parent = obj.parent
    while parent is not None:
        found.append(parent)
        parent = parent.parent
    return found
