# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The polish operators' framework: bounded parameters, operators, their registry, the arrays an
operator works on (:class:`Region`) and :func:`apply`, which runs one as a transaction.
"""

from __future__ import annotations

__all__ = (
    "DOMAINS",
    "OPERATORS",
    "STRONGER",
    "UNITS",
    "Operator",
    "Param",
    "PolishFailed",
    "Region",
    "apply",
    "register",
)

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from .._result import returns
from ..checkpoint import RolledBack, transaction
from ..critique import DEFECTS
from ..health import report as health_report
from ..parts import PART_ATTRIBUTE, faces_of, has_parts
from ..schema import suggest
from ._masks import positions, vertex_normals

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: What an operator changes: the part's geometry, or its material.
DOMAINS: tuple[str, ...] = ("GEOMETRY", "MATERIAL")
#: Which way the defect router strengthens a parameter: towards ``high``, towards ``low``,
#: ``both`` ways (a signed parameter, tried each way in turn) or not at all (``none``).
STRONGER: tuple[str, ...] = ("high", "low", "both", "none")
#: A parameter's unit: ``size`` is a fraction of the part's size (the largest side of its bounding
#: box, mesh space), ``count`` a whole number and ``choice`` one of its ``choices``.
UNITS: tuple[str, ...] = ("size", "factor", "fraction", "deg", "m", "count", "choice")
#: How far (mesh units) a vertex outside the part may move before an operator is undone.
_OUTSIDE_TOLERANCE = 1e-6
#: The counts of a health report that ``apply`` returns.
_HEALTH: tuple[str, ...] = ("verts", "faces", "boundary_edges", "non_manifold_edges", "inconsistent_winding_edges",
                            "degenerate_faces")


class PolishFailed(RuntimeError):
    """
    An operator made the mesh worse in a way :func:`apply` checks (new non-manifold or
    inconsistently wound edges, or faces outside the part changed). Raised after the file was
    restored.
    """


@dataclass(frozen=True)
class Param:
    """
    One bounded parameter of an operator.

    :ivar name: Its keyword.
    :ivar low: The least value (0 for a ``choice``).
    :ivar high: The greatest value (0 for a ``choice``).
    :ivar default: The value used when the caller gives none.
    :ivar unit: One of :data:`UNITS`.
    :ivar choices: A ``choice`` parameter's names.
    :ivar stronger: One of :data:`STRONGER`: which way the defect router strengthens it.
    :ivar reach: How far the defect router moves it at severity 3, when that is short of its
        bound (None: the bound): past its default towards the bound it is strengthened to
        (``stronger`` ``high`` or ``low``), at most that bound.
    """

    name: str
    low: float
    high: float
    default: float | str
    unit: str
    choices: tuple[str, ...] = ()
    stronger: str = "high"
    reach: float | None = None

    def check(self, value: object) -> float | int | str:
        """``value`` as this parameter takes it, else an error naming the parameter."""
        if self.choices:
            if not isinstance(value, str) or value not in self.choices:
                raise ValueError(f"{self.name} must be one of {', '.join(self.choices)}, not {shown(value)}")
            return value
        if self.unit == "count":
            return whole(value, self.name, low=int(self.low), high=int(self.high))
        return number(value, self.name, low=self.low, high=self.high)


#: What an operator runs: it changes ``region`` (and the mesh's attributes) in place.
Run = Callable[[bpy.types.Object, "Region", Mapping[str, Any]], None]


@dataclass(frozen=True)
class Operator:
    """
    A polish operator: what it fixes, its bounded parameters and the function that runs it.

    :ivar name: Its name in :data:`OPERATORS`.
    :ivar defects: The critique defects (``agent.critique.DEFECTS``) it addresses.
    :ivar params: Its parameters, each bounded.
    :ivar domain: One of :data:`DOMAINS`.
    :ivar run: ``run(obj, region, params)``: changes the part in place; ``params`` holds every
        parameter, checked, defaults filled in.
    """

    name: str
    defects: tuple[str, ...]
    params: tuple[Param, ...]
    domain: str
    run: Run


#: Every operator by name; each module of ``agent.polish`` adds its own on import.
OPERATORS: dict[str, Operator] = {}


def register(operator: Operator) -> Operator:
    """
    Add ``operator`` to :data:`OPERATORS`, after checking it is well formed.

    :raises ValueError: For a name already taken, an unknown defect or domain, or a parameter
        whose bounds, default, unit, choices, ``stronger`` or ``reach`` do not agree.
    """
    if operator.name in OPERATORS:
        raise ValueError(f"an operator called {operator.name!r} is registered already")
    if not operator.defects or any(d not in DEFECTS for d in operator.defects):
        raise ValueError(f"{operator.name}: defects must name critique defects ({', '.join(DEFECTS)}), "
                         f"not {operator.defects!r}")
    if operator.domain not in DOMAINS:
        raise ValueError(f"{operator.name}: domain must be one of {', '.join(DOMAINS)}, not {operator.domain!r}")
    seen: set[str] = set()
    for param in operator.params:
        where = f"{operator.name}.{param.name}"
        if param.name in seen:
            raise ValueError(f"{where} is given twice")
        seen.add(param.name)
        if param.unit not in UNITS or param.stronger not in STRONGER:
            raise ValueError(f"{where}: unit must be one of {', '.join(UNITS)} and stronger one of "
                             f"{', '.join(STRONGER)}, not {param.unit!r} and {param.stronger!r}")
        if (param.unit == "choice") != bool(param.choices):
            raise ValueError(f"{where}: a choice parameter, and only one, has choices")
        if param.choices:
            if param.default not in param.choices:
                raise ValueError(f"{where}: the default {param.default!r} is not one of its choices")
        elif not (param.low < param.high and isinstance(param.default, int | float)
                  and param.low <= param.default <= param.high):
            raise ValueError(f"{where}: needs low < high and the default between them")
        if param.reach is not None:
            bound = param.high if param.stronger == "high" else param.low
            if param.stronger not in ("high", "low") or isinstance(param.default, str) or param.reach == param.default \
                    or not min(param.default, bound) <= param.reach <= max(param.default, bound):
                raise ValueError(f"{where}: reach must lie past the default towards the bound it is strengthened to "
                                 f"(stronger {param.stronger!r}), not {param.reach!r}")
    OPERATORS[operator.name] = operator
    return operator


def _ints(collection: Any, prop: str, count: int, width: int = 1) -> Ints:
    found = np.zeros(count * width, dtype=np.int32)
    collection.foreach_get(prop, found)
    return found.astype(np.int64).reshape(-1, width) if width > 1 else found.astype(np.int64)


class Region:
    """
    One part of a mesh object as arrays, for an operator to change.

    ``co`` holds every vertex's position (mesh space; the basis shape key's on a mesh with keys).
    An operator changes the rows of ``movable``, the vertices only the part's faces use, and
    calls :meth:`write`; the vertices the part shares with other parts stay where they are, so no
    seam opens. ``size`` is the part's size: the largest side of its bounding box.
    """

    def __init__(self, obj: bpy.types.Object, part: str) -> None:
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.obj: bpy.types.Object = obj
        self.mesh: bpy.types.Mesh = mesh
        self.part: str = part
        self.faces: Ints = faces_of(obj, part)
        self.co: Floats = positions(mesh)
        self.written: Floats = self.co.copy()
        face_count = len(mesh.polygons)
        self.face_sizes: Ints = _ints(mesh.polygons, "loop_total", face_count)
        self.corner_verts: Ints = _ints(mesh.loops, "vertex_index", len(mesh.loops))
        self.corner_edges: Ints = _ints(mesh.loops, "edge_index", len(mesh.loops))
        self.corner_faces: Ints = np.repeat(np.arange(face_count, dtype=np.int64), self.face_sizes)
        self.edges: Ints = _ints(mesh.edges, "vertices", len(mesh.edges), 2)
        mesh.calc_loop_triangles()
        self.tris: Ints = _ints(mesh.loop_triangles, "vertices", len(mesh.loop_triangles), 3)
        self.tri_faces: Ints = _ints(mesh.loop_triangles, "polygon_index", len(mesh.loop_triangles))
        self.in_part: Bools = np.zeros(face_count, dtype=np.bool_)
        self.in_part[self.faces] = True
        corner_in = self.in_part[self.corner_faces]
        self.verts: Bools = np.zeros(len(self.co), dtype=np.bool_)
        self.verts[self.corner_verts[corner_in]] = True
        others = np.zeros(len(self.co), dtype=np.bool_)
        others[self.corner_verts[~corner_in]] = True
        self.movable: Bools = self.verts & ~others
        points = self.co[self.verts]
        self.size: float = float(np.ptp(points, axis=0).max()) if len(points) else 0.0
        self.centroid: Floats = points.mean(axis=0) if len(points) else np.zeros(3)

    def edge_faces(self) -> tuple[Ints, Ints, Ints]:
        """The mesh's edges two faces share: each one's index and its two faces."""
        order = np.argsort(self.corner_edges, kind="stable")
        edges, faces = self.corner_edges[order], self.corner_faces[order]
        first = np.flatnonzero(np.r_[True, edges[1:] != edges[:-1]])
        two = first[np.diff(np.r_[first, len(edges)]) == 2]
        return edges[two], faces[two], faces[two + 1]

    @property
    def part_edges(self) -> Ints:
        """The edges of the part's faces, (E, 2) vertex pairs."""
        used = np.unique(self.corner_edges[self.in_part[self.corner_faces]])
        return self.edges[used]

    def normals(self) -> Floats:
        """Each vertex's normal at ``co`` now (area-weighted over its triangles; zero when it has none)."""
        return vertex_normals(self.co, self.tris)

    def neighbour_mean(self) -> Floats:
        """The mean position of each vertex's edge neighbours at ``co`` now (its own, when it has none)."""
        first, second = self.edges[:, 0], self.edges[:, 1]
        total = np.zeros_like(self.co)
        np.add.at(total, first, self.co[second])
        np.add.at(total, second, self.co[first])
        count = np.bincount(self.edges.ravel(), minlength=len(self.co)).astype(np.float64)
        return np.where(count[:, None] > 0.0, total / np.maximum(count, 1.0)[:, None], self.co)

    def write(self) -> None:
        """
        Move the mesh's vertices, and every shape key, by how far ``co`` moved since the last
        write: what each key adds to the basis is kept.
        """
        moved = self.co - self.written
        keys = self.mesh.shape_keys
        for data in [*(block.data for block in (keys.key_blocks if keys is not None else ())), self.mesh.vertices]:
            co = np.zeros(len(self.mesh.vertices) * 3, dtype=np.float32)
            data.foreach_get("co", co)
            data.foreach_set("co", (co.reshape(-1, 3) + moved).astype(np.float32).ravel())
        self.written = self.co.copy()
        self.mesh.update()


def _params(operator: Operator, given: Mapping[str, object]) -> dict[str, Any]:
    known = {p.name: p for p in operator.params}
    for key in given:
        if key not in known:
            raise ValueError(f"op {operator.name!r} has no parameter {key!r}{suggest(key, known)}; its parameters: "
                             f"{', '.join(known) or 'none'}")
    return {p.name: p.check(given[p.name]) if p.name in given else p.default for p in operator.params}


def _health(obj: bpy.types.Object) -> dict[str, int]:
    found = health_report(obj, evaluated=False, check_uv=False, self_intersections=False)
    return {key: int(found[key]) for key in _HEALTH}


def _faces_outside(obj: bpy.types.Object, part: str) -> tuple[Ints, Floats]:
    """The size of each face outside ``part`` and their corners' positions, in face order."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    inside = np.zeros(len(mesh.polygons), dtype=np.bool_)
    inside[faces_of(obj, part)] = True
    sizes = _ints(mesh.polygons, "loop_total", len(mesh.polygons))
    corner_faces = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    verts = _ints(mesh.loops, "vertex_index", len(mesh.loops))
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return sizes[~inside], co.reshape(-1, 3)[verts[~inside[corner_faces]]]


def _face_corners(obj: bpy.types.Object) -> tuple[Ints, Ints, Floats]:
    """Each face's size, each corner's vertex and each corner's position."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    sizes = _ints(mesh.polygons, "loop_total", len(mesh.polygons))
    verts = _ints(mesh.loops, "vertex_index", len(mesh.loops))
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return sizes, verts, co.reshape(-1, 3)[verts]


def _changed_faces(before: tuple[Ints, Ints, Floats], after: tuple[Ints, Ints, Floats], part_faces: int) -> int:
    """
    How many faces changed: those whose corners moved, when the faces and corners are the same;
    every face of the part, when the operator changed them.
    """
    sizes, verts, corners = before
    if not (np.array_equal(sizes, after[0]) and np.array_equal(verts, after[1])):
        return part_faces
    moved = np.abs(after[2] - corners).max(axis=1) > 0.0 if len(corners) else np.zeros(0, dtype=np.bool_)
    per_face = np.add.reduceat(moved.astype(np.int64), np.r_[0, np.cumsum(sizes)[:-1]]) if len(sizes) else sizes
    return int((per_face > 0).sum())


def _check(op: str, part: str, before: Mapping[str, int], after: Mapping[str, int],
           outside: tuple[Ints, Floats], now: tuple[Ints, Floats]) -> None:
    """Raise :class:`PolishFailed` when the operator broke the mesh or reached outside the part."""
    undone = f"polish op {op!r} on part {part!r} was undone"
    for key, what in (("non_manifold_edges", "non-manifold edges"),
                      ("inconsistent_winding_edges", "edges between faces wound inconsistently")):
        if after[key] > before[key]:
            raise PolishFailed(f"{undone}: it made {after[key] - before[key]} new {what}")
    same = np.array_equal(outside[0], now[0]) and outside[1].shape == now[1].shape
    if not same or (len(now[1]) and float(np.abs(now[1] - outside[1]).max()) > _OUTSIDE_TOLERANCE):
        raise PolishFailed(f"{undone}: it changed faces outside the part")


@returns("op", "part", "params", "changed_faces", "health_before", "health_after",
         nested={"health_before": _HEALTH, "health_after": _HEALTH})
def apply(obj: bpy.types.Object, op: str, part: str, **params: Any) -> dict[str, Any]:
    """
    Run polish operator ``op`` (:data:`OPERATORS`) on ``part`` of ``obj`` as one transaction:
    on any failure the file is restored and the error raised, so references to the mesh may be
    stale afterwards (look the object up again by name).

    The operator moves only the part's own vertices (those it shares with other parts stay), so
    no seam opens. It is undone with :class:`PolishFailed` when the mesh gains non-manifold or
    inconsistently wound edges, or any face outside the part moves more than 1e-6.

    :param obj: A mesh object with parts (``agent.parts``), in Object mode.
    :param op: The operator's name.
    :param part: One of the object's parts.
    :param params: The operator's parameters, each within its bounds; the rest take defaults.
    :return: ``op``, ``part``, ``params`` (every parameter as used), ``changed_faces`` (faces
        whose corners moved; every face of the part when the operator changed the faces),
        ``health_before`` and ``health_after`` (``verts``, ``faces``, ``boundary_edges``,
        ``non_manifold_edges``, ``inconsistent_winding_edges``, ``degenerate_faces``).
    :raises TypeError: For an ``obj`` that is not a mesh object, or an ``op``, ``part`` or
        parameter of the wrong type.
    :raises ValueError: For an unknown operator, part or parameter, a parameter out of bounds, an
        object in Edit mode or without parts (``agent_part``), or a part the operator cannot
        change.
    :raises PolishFailed: After restoring, when the operator broke the mesh as above.
    """
    if not isinstance(cast(object, obj), bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"obj must be a mesh object, not {shown(obj)}")
    if not isinstance(cast(object, op), str):
        raise TypeError(f"op must be an operator's name, not {shown(op)}; operators: {', '.join(sorted(OPERATORS))}")
    operator = OPERATORS.get(op)
    if operator is None:
        raise ValueError(f"unknown op {op!r}{suggest(op, OPERATORS)}; operators: {', '.join(sorted(OPERATORS))}")
    if obj.mode == 'EDIT':
        raise ValueError(f"obj {obj.name!r} is in Edit mode: polish works on the mesh data, so leave Edit mode first")
    if not has_parts(obj):
        raise ValueError(f"obj {obj.name!r} has no parts (no {PART_ATTRIBUTE} face attribute): name them first with "
                         "agent.parts.auto or agent.parts.assign")
    resolved = _params(operator, params)
    region = Region(obj, part)
    if not len(region.faces):
        raise ValueError(f"part {part!r} of {obj.name!r} has no faces")
    before = _health(obj)
    outside = _faces_outside(obj, part)
    corners = _face_corners(obj)
    try:
        with transaction():
            operator.run(obj, region, resolved)
            after = _health(obj)
            _check(op, part, before, after, outside, _faces_outside(obj, part))
            changed = _changed_faces(corners, _face_corners(obj), len(faces_of(obj, part)))
    except RolledBack as rolled:
        raise rolled.original from None
    return {"op": op, "part": part, "params": resolved, "changed_faces": changed, "health_before": before,
            "health_after": after}
